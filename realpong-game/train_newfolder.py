"""train_newfolder.py -- PPO trainer on the arena env (arena.PongSym). DOES NOT change the arena.

Why PPO: plain REINFORCE needed thousands of episodes and drifted at ~50%. PPO reuses each
rollout with clipped, multi-epoch, GAE-advantage updates -> far more sample-efficient, so it
actually climbs. Uses the SAME model as the arena Agent (newfolder.Net: [frame+motion] input).

Keeps: difficulty curriculum (random -> weak..real bf, reset on real bf), reward shaping,
checkpoints, CSV data log, per-game WIN/LOSS + accuracy. Submit:  newfolder.py:newfolder_trained_best.pt

Run:  python train_newfolder.py            (resume)   |   --fresh
"""
from __future__ import annotations
import argparse, csv, os
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(max(1, (os.cpu_count() or 4)))

from arena import PongSym, TrackerAgent, RandomAgent, UP, DOWN, D, SIZE, PADDLE_H, BALL_VY_MAX
from newfolder import Net, features            # same model the arena uses

HERE = Path(__file__).resolve().parent
SAVE = HERE / os.environ.get("SAVE_NAME", "newfolder_trained.pt")      # resume checkpoint (full state)
BEST = HERE / os.environ.get("BEST_NAME", "newfolder_trained_best.pt") # best vs the REAL bf -> SUBMIT THIS
LOG  = HERE / os.environ.get("LOG_NAME", "newfolder_train_log.csv")
CKPT_DIR = HERE / "newfolder_ckpts"


# ── curriculum: vs random (5->21), then weak->real bf (5->21), reset to weak on real bf ──
class WeakTracker:
    def __init__(self, noise=0.0, seed=0):
        self.tracker = TrackerAgent(); self.noise = float(noise); self.rng = np.random.default_rng(seed)
    def reset(self): self.tracker.reset()
    def act(self, frame):
        if self.noise and self.rng.random() < self.noise:
            return int(self.rng.choice([UP, DOWN]))
        return self.tracker.act(frame)            # noise=0 -> identical to arena 'bf'

PTS_RAND = [5, 7, 10, 15, 21]                      # vs random: ramp points; games finish fine
BF_CAP   = int(os.environ.get("BF_CAP", "12"))     # modest cap at bf stages so games FINISH (no 8000-step truncation)
# 7-stage noise ramp (smoother early; reaches real bf instead of getting trapped in redundant levels)
BF_NOISE = [0.80, 0.60, 0.45, 0.30, 0.15, 0.05, 0.0]
ADVANCE_WINDOW = int(os.environ.get("ADVANCE_WINDOW", "75"))   # bigger window filters blow-up-game variance
ADVANCE_WR     = float(os.environ.get("ADVANCE_WR", "0.90"))   # random phase: advance on win rate
ADVANCE_CONC   = float(os.environ.get("ADVANCE_CONC", "2.5"))  # bf phase: loosen so it REACHES the real bf (was 1.5 -> stuck @n0.16)
SCHEDULE = [("random", p, None) for p in PTS_RAND] + [("bf", BF_CAP, n) for n in BF_NOISE]
LOOP_START = len(PTS_RAND)                          # after real bf -> loop to weakest bf (keep grinding defense)

def stage_label(idx):
    kind, pts, noise = SCHEDULE[idx]
    if kind == "random":   return f"A:rand@{pts}"
    if noise and noise > 0: return f"B:bf@{pts}(n{noise:.2f})"
    return f"B:bf@{pts}(REAL)"

def make_opponent(idx, seed):
    kind, pts, noise = SCHEDULE[idx]
    return RandomAgent(seed) if kind == "random" else WeakTracker(noise or 0.0, seed)


# ── reward shaping: TRACK_COEF boosted 8x -> dense per-frame "stay aligned with the ball" signal,
#    the core of never-miss DEFENSE (was 0.01, drowned out by the +-1 point reward). ──
TRACK_COEF, HIT_BONUS, ANGLE_COEF = float(os.environ.get("TRACK_COEF", "0.08")), 0.10, 0.10

def shape_reward(env, hit, hit_bvy):
    s = 0.0
    if env.bvx > 0:                                # ball heading toward our (right) paddle
        pad_c = env.pad_r + PADDLE_H / 2.0
        closeness = 1.0 - abs(pad_c - env.by) / (SIZE / 2.0)   # +1 aligned ... negative when far
        s += TRACK_COEF * max(-1.0, min(1.0, closeness))
    if hit:
        s += HIT_BONUS + ANGLE_COEF * (hit_bvy / BALL_VY_MAX)  # critical-angle bonus
    return s


# ── PPO hyperparameters (tuned for the hard low-noise/defense regime) ──
ROLLOUT_STEPS, PPO_EPOCHS, MINIBATCH, CLIP = int(os.environ.get("ROLLOUT_STEPS", "2560")), 4, 256, 0.2
LR, GAMMA, LAM, ENTROPY_COEF, VALUE_COEF, GRAD_CLIP = float(os.environ.get("LR", "2.0e-4")), 0.99, 0.95, float(os.environ.get("ENTROPY_COEF", "0.006")), 0.5, 0.5


def play_one_game(net, opponent, seed, points, rng, buf):
    """Play one game, append per-step transitions to buf. Returns (score_r, score_l)."""
    env = PongSym(seed=seed, points=points)
    obs = env.reset(seed=seed)
    prev = None
    while True:
        cur = obs["right"].ravel().astype(np.float32)
        x = features(cur, prev); prev = cur
        with torch.no_grad():
            prob, value = net(torch.from_numpy(x).unsqueeze(0))
        prob = float(prob.item()); value = float(value.item())
        up = rng.random() < prob                              # sample (explore) during training
        action = UP if up else DOWN
        logp = np.log(prob + 1e-8) if up else np.log(1.0 - prob + 1e-8)
        obs, rew, done, info = env.step(action, opponent.act(obs["left"]))
        hit = bool(info["hit_r"]); hit_bvy = abs(env.bvy) if hit else 0.0
        r = rew["right"] + shape_reward(env, hit, hit_bvy)
        buf["x"].append(x); buf["a"].append(1.0 if up else 0.0); buf["logp"].append(logp)
        buf["v"].append(value); buf["r"].append(r); buf["done"].append(1.0 if done else 0.0)
        if done:
            return env.score_r, env.score_l


def compute_gae(r, v, done):
    n = len(r); adv = np.zeros(n, np.float32); gae = 0.0
    for t in reversed(range(n)):
        nonterm = 1.0 - done[t]
        nextv = v[t + 1] if t + 1 < n else 0.0
        delta = r[t] + GAMMA * nextv * nonterm - v[t]
        gae = delta + GAMMA * LAM * nonterm * gae
        adv[t] = gae
    return adv, adv + np.asarray(v, np.float32)


def ppo_update(net, opt, buf, adv, ret):
    X = torch.tensor(np.asarray(buf["x"]), dtype=torch.float32)
    A = torch.tensor(buf["a"], dtype=torch.float32)
    OLD = torch.tensor(buf["logp"], dtype=torch.float32)
    ADV = torch.tensor(adv, dtype=torch.float32); ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
    RET = torch.tensor(ret, dtype=torch.float32)
    n = len(X); idx = np.arange(n)
    for _ in range(PPO_EPOCHS):
        np.random.shuffle(idx)
        for s in range(0, n, MINIBATCH):
            mb = torch.from_numpy(idx[s:s + MINIBATCH])
            prob, value = net(X[mb])
            dist = torch.distributions.Bernoulli(probs=prob.clamp(1e-6, 1 - 1e-6))
            new_logp = dist.log_prob(A[mb])
            ratio = (new_logp - OLD[mb]).exp()
            s1 = ratio * ADV[mb]; s2 = ratio.clamp(1 - CLIP, 1 + CLIP) * ADV[mb]
            loss = (-torch.min(s1, s2).mean()
                    + VALUE_COEF * (value - RET[mb]).pow(2).mean()
                    - ENTROPY_COEF * dist.entropy().mean())
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP); opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--start-stage", type=int, default=-1,
                    help="override the (resumed) stage index, e.g. 11 = bf@%d(n0.20)" % 12)
    args = ap.parse_args()

    torch.manual_seed(0); rng = np.random.default_rng(0)
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=LR)
    episode, stage, best_wr, best_conc = 0, 0, -1.0, float("inf")
    if SAVE.exists() and not args.fresh:
        ck = torch.load(SAVE, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        try: opt.load_state_dict(ck["optimizer"])
        except Exception: pass
        for g in opt.param_groups: g["lr"] = LR     # honor the new LR on resume (reward landscape changed)
        episode = int(ck.get("episode", 0)); stage = min(int(ck.get("stage", 0)), len(SCHEDULE) - 1)  # clamp: schedule may have shrunk
        best_wr = float(ck.get("best_wr", -1.0)); best_conc = float(ck.get("best_conc", float("inf")))
        print(f"resumed @ ep {episode}, stage {stage} ({stage_label(stage)})")
    else:
        print("fresh PPO net ([frame+motion] input; comp4's old net is a different shape, so fresh)")
    if args.start_stage >= 0:                       # continue exactly where the old run left off (n0.20)
        stage = max(0, min(args.start_stage, len(SCHEDULE) - 1))
        print(f"   start-stage override -> {stage} ({stage_label(stage)})")

    CKPT_DIR.mkdir(exist_ok=True)
    win25 = deque(maxlen=ADVANCE_WINDOW); acc25 = deque(maxlen=ADVANCE_WINDOW); conc25 = deque(maxlen=ADVANCE_WINDOW)
    fresh_log = args.fresh or not LOG.exists()
    logf = open(LOG, "w" if fresh_log else "a", newline=""); writer = csv.writer(logf)
    if fresh_log:
        writer.writerow(["episode", "stage", "label", "sr", "sl", "reward", "win25", "acc25", "conc25"])

    def save(path=SAVE):
        torch.save({"model": net.state_dict(), "optimizer": opt.state_dict(),
                    "episode": episode, "stage": stage, "best_wr": best_wr, "best_conc": best_conc}, path)

    print(f"PPO | rollout {ROLLOUT_STEPS} steps, {PPO_EPOCHS} epochs | curriculum A(rand)->B(bf {len(BF_NOISE)} gentle noise steps, cap {BF_CAP})")
    print(f"advance: random @>= {ADVANCE_WR*100:.0f}% win  /  bf @ conceded <= {ADVANCE_CONC}/game, over last {ADVANCE_WINDOW} games\n")

    stop = False
    while not stop:
        buf = {k: [] for k in ("x", "a", "logp", "v", "r", "done")}
        while len(buf["r"]) < ROLLOUT_STEPS:
            kind, points, noise = SCHEDULE[stage]
            opponent = make_opponent(stage, int(rng.integers(1 << 30)))
            sr, sl = play_one_game(net, opponent, int(rng.integers(1 << 30)), points, rng, buf)
            episode += 1
            won = sr > sl
            win25.append(1 if won else 0); acc25.append(sr / max(1, sr + sl)); conc25.append(sl)
            wr25 = float(np.mean(win25)) * 100; acc = float(np.mean(acc25)) * 100
            conc = float(np.mean(conc25))         # avg points CONCEDED -- the key metric vs the unbeatable bf
            print(f"ep {episode:5d} | {stage_label(stage):16s} | {sr:2d}-{sl:2d} | "
                  f"{'WIN ' if won else 'LOSS'} | rew {sr - sl:+3d} | win25 {wr25:4.0f}% | acc {acc:4.0f}% | conc {conc:4.1f}", flush=True)
            writer.writerow([episode, stage, stage_label(stage), sr, sl, sr - sl,
                             round(wr25, 1), round(acc, 1), round(conc, 2)])
            if episode % 10 == 0: logf.flush()

            # bf is UNBEATABLE (perfect tracker, faster than the ball -> never misses). So vs the
            # REAL bf the goal is DEFENSE: minimize points conceded toward a 0-0 tie. Save the best
            # DEFENDER (fewest conceded) -- that model also beats every imperfect opponent.
            if noise == 0.0 and len(conc25) == ADVANCE_WINDOW and conc < best_conc:
                best_conc = conc
                torch.save({"model": net.state_dict()}, BEST)
                print(f"   ** new best DEFENSE vs REAL bf: conceded {conc:.1f}/game -> {BEST.name}", flush=True)

            # advance criterion by phase: random -> beat it (win%); noisy bf -> MASTER DEFENSE
            # (avg conceded <= target, so 0-0 / close games count as success); real bf -> never (grind).
            full = len(conc25) == ADVANCE_WINDOW
            if kind == "random":
                advance = full and (wr25 / 100) >= ADVANCE_WR
            elif noise and noise > 0.0:
                advance = full and conc <= ADVANCE_CONC
            else:                                       # real bf (noise 0): unbeatable -> stay & save best defender
                advance = False
            if advance:
                save(CKPT_DIR / f"ep{episode}_{stage_label(stage).replace(':','_').replace('@','').replace('(','').replace(')','')}.pt")
                why = f"win {wr25:.0f}%" if kind == "random" else f"defense conc {conc:.2f}/game"
                stage = stage + 1 if stage + 1 < len(SCHEDULE) else LOOP_START
                win25.clear(); acc25.clear(); conc25.clear()
                print(f"\n>>> STAGE UP -> {stage_label(stage)}  (advanced on {why})\n", flush=True)

            if episode % args.save_every == 0: save()
            if args.episodes and episode >= args.episodes: stop = True; break

        adv, ret = compute_gae(buf["r"], buf["v"], buf["done"])
        ppo_update(net, opt, buf, adv, ret)
        print(f"   -- ppo update @ ep {episode} ({len(buf['r'])} steps) --", flush=True)

    save()
    try: logf.flush(); logf.close()
    except Exception: pass
    print(f"saved {SAVE.name} (ep {episode}) + {LOG.name}. Submit: newfolder.py:{BEST.name}")


if __name__ == "__main__":
    main()
