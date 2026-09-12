"""Offense fine-tune ON TOP of the BC defense floor (newfolder_bc.pt) -- familiar per-game layout.

Keeps perfect defense (KL-anchored to the frozen BC clone) while PPO learns steep returns aimed
AWAY from the opponent, to score on imperfect AIs. Trains vs a MIX of beatable opponents.

Per-game line (like train_newfolder.py):
    g  123 | weak.30  |  5- 0 W | rew +5 | win50 100.0% [####################] | conc50 0.00
Every EVAL_EVERY iterations it checks DEFENSE (conceded vs the real bf) and OFFENSE (points vs
weak-30, an UNcapped measure) and ONLY promotes to the submission if it STILL draws bf.

Resumes newfolder_offense.pt if present (else BC floor).  Run:  python offense_finetune.py
"""
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from arena import PongSym, TrackerAgent, RandomAgent, UP, DOWN, PADDLE_H, SIZE, BALL_VY_MAX, play_game
from newfolder import Net, features, Agent

HERE = os.path.dirname(os.path.abspath(__file__))
BC   = os.path.join(HERE, "newfolder_bc.pt")
SAVE = os.path.join(HERE, "newfolder_offense.pt")
BEST = os.path.join(HERE, "newfolder_trained_best.pt")

ROLLOUT, EPOCHS, MB, CLIP = 2560, 4, 256, 0.2
LR, GAMMA, LAM, ENT, VCO, GC = 2e-4, 0.99, 0.95, 0.01, 0.5, 0.5
KL = float(os.environ.get("KL_COEF", "0.03"))
TRACK, HIT = 0.05, 0.05
ANGLE = float(os.environ.get("ANGLE_COEF", "0.20"))
PTS = int(os.environ.get("PTS", "5"))
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "3"))
DRAW_TOL = float(os.environ.get("DRAW_TOL", "0.05"))
MAXIT = int(os.environ.get("ITERS", "0")) or None
# gradual difficulty ramp: opponent noise (higher = easier) drops in VERY SMALL steps as it dominates
NOISE_START = float(os.environ.get("NOISE_START", "0.50"))
NOISE_STEP  = float(os.environ.get("NOISE_STEP", "0.02"))   # very small increments
NOISE_FLOOR = float(os.environ.get("NOISE_FLOOR", "0.04"))  # below this the opponent ~never misses
ADV_WR      = float(os.environ.get("ADV_WR", "0.90"))       # harden when dominating the current level
ADV_WIN     = int(os.environ.get("ADV_WIN", "30"))


class Weak:
    def __init__(self, noise, seed): self.t = TrackerAgent(); self.noise = noise; self.rng = np.random.default_rng(seed)
    def reset(self): self.t.reset()
    def act(self, f):
        if self.noise and self.rng.random() < self.noise: return int(self.rng.choice([UP, DOWN]))
        return self.t.act(f)


def shape(env, hit, bvy):
    s = 0.0
    if env.bvx > 0:
        pad_c = env.pad_r + PADDLE_H / 2.0
        s += TRACK * max(-1.0, min(1.0, 1.0 - abs(pad_c - env.by) / (SIZE / 2.0)))
    if hit:
        opp_c = env.pad_l + PADDLE_H / 2.0
        away = 1.0 if ((env.bvy > 0 and opp_c < SIZE / 2) or (env.bvy < 0 and opp_c >= SIZE / 2)) else 0.3
        s += HIT + ANGLE * (abs(bvy) / BALL_VY_MAX) * away
    return s


def play(net, opp, seed, rng, buf, bc_net):
    env = PongSym(seed=seed, points=PTS); obs = env.reset(seed=seed); prev = None
    while True:
        cur = obs["right"].ravel().astype(np.float32); x = features(cur, prev); prev = cur
        with torch.no_grad():
            prob, val = net(torch.from_numpy(x).unsqueeze(0)); bcp, _ = bc_net(torch.from_numpy(x).unsqueeze(0))
        prob = float(prob.item()); val = float(val.item())
        up = rng.random() < prob; a = UP if up else DOWN
        lp = np.log(prob + 1e-8) if up else np.log(1 - prob + 1e-8)
        obs, rew, done, info = env.step(a, opp.act(obs["left"]))
        hit = bool(info["hit_r"]); bvy = abs(env.bvy) if hit else 0.0
        r = rew["right"] + shape(env, hit, bvy)
        buf["x"].append(x); buf["a"].append(1.0 if up else 0.0); buf["lp"].append(lp)
        buf["v"].append(val); buf["r"].append(r); buf["d"].append(1.0 if done else 0.0); buf["bc"].append(float(bcp.item()))
        if done:
            return env.score_r, env.score_l


def gae(r, v, d):
    n = len(r); adv = np.zeros(n, np.float32); g = 0.0
    for t in reversed(range(n)):
        nt = 1.0 - d[t]; nv = v[t + 1] if t + 1 < n else 0.0
        delta = r[t] + GAMMA * nv * nt - v[t]; g = delta + GAMMA * LAM * nt * g; adv[t] = g
    return adv, adv + np.asarray(v, np.float32)


def update(net, opt, buf, adv, ret):
    X = torch.tensor(np.asarray(buf["x"]), dtype=torch.float32); A = torch.tensor(buf["a"], dtype=torch.float32)
    OLD = torch.tensor(buf["lp"], dtype=torch.float32); BC_ = torch.tensor(buf["bc"], dtype=torch.float32)
    ADV = torch.tensor(adv, dtype=torch.float32); ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
    RET = torch.tensor(ret, dtype=torch.float32)
    n = len(X); idx = np.arange(n)
    for _ in range(EPOCHS):
        np.random.shuffle(idx)
        for s in range(0, n, MB):
            mb = torch.from_numpy(idx[s:s + MB]); prob, val = net(X[mb])
            dist = torch.distributions.Bernoulli(probs=prob.clamp(1e-6, 1 - 1e-6))
            ratio = (dist.log_prob(A[mb]) - OLD[mb]).exp()
            s1 = ratio * ADV[mb]; s2 = ratio.clamp(1 - CLIP, 1 + CLIP) * ADV[mb]
            bcd = torch.distributions.Bernoulli(probs=BC_[mb].clamp(1e-6, 1 - 1e-6))
            kl = torch.distributions.kl_divergence(dist, bcd).mean()
            loss = (-torch.min(s1, s2).mean() + VCO * (val - RET[mb]).pow(2).mean()
                    - ENT * dist.entropy().mean() + KL * kl)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), GC); opt.step()


def conceded_vs_bf(path, games=3):
    ag = Agent(path); c = 0
    for i in range(games):
        ag.reset(); _, sl = play_game(ag, TrackerAgent(), seed=5000 + i); c += sl
    return c / games


def scored_vs(path, noise, games=2):
    ag = Agent(path); f = 0
    for i in range(games):
        ag.reset(); o = Weak(noise, 700 + i); o.reset()
        sr, _ = play_game(ag, o, seed=9000 + i); f += sr
    return f


def main():
    torch.manual_seed(0); rng = np.random.default_rng(0)
    bc_net = Net(); bc_net.load_state_dict(torch.load(BC, map_location="cpu", weights_only=False)["model"]); bc_net.eval()
    net = Net()
    resume = SAVE if (os.path.exists(SAVE) and os.environ.get("FRESH", "0") == "0") else BC
    net.load_state_dict(torch.load(resume, map_location="cpu", weights_only=False)["model"])
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    print(f"offense fine-tune | init={os.path.basename(resume)} | KL={KL} ANGLE={ANGLE} | "
          f"per-game log; DEFENSE+OFFENSE eval every {EVAL_EVERY} iters; promote only if conceded(bf)<= {DRAW_TOL}\n")

    cur_noise = NOISE_START                              # current difficulty level (ramps down)
    advwin = deque(maxlen=ADV_WIN)
    wins50 = deque(maxlen=50); conc50 = deque(maxlen=50)
    gi = it = 0; best_off = -1.0
    print(f"difficulty ramp: opponent noise {NOISE_START:.2f} -> {NOISE_FLOOR:.2f} in {NOISE_STEP:.2f} steps; "
          f"harden when win rate >= {ADV_WR*100:.0f}% over last {ADV_WIN} games\n")
    while MAXIT is None or it < MAXIT:
        buf = {k: [] for k in ("x", "a", "lp", "v", "r", "d", "bc")}
        while len(buf["r"]) < ROLLOUT:
            if rng.random() < 0.20:                      # 20% random: fast scoring games + stability
                name, opp, counts = "random", RandomAgent(int(rng.integers(1 << 30))), False
            else:                                        # 80% at the current curriculum difficulty
                name, opp, counts = f"n{cur_noise:.2f}", Weak(cur_noise, int(rng.integers(1 << 30))), True
            opp.reset()
            sr, sl = play(net, opp, int(rng.integers(1 << 30)), rng, buf, bc_net)
            gi += 1
            won = sr > sl
            wins50.append(1 if won else 0); conc50.append(sl)
            if counts: advwin.append(1 if won else 0)
            wr = float(np.mean(wins50)) * 100; c = float(np.mean(conc50))
            bw = int(wr / 100 * 20); bar = "#" * bw + "." * (20 - bw)
            print(f"g {gi:5d} | {name:8s} | {sr:2d}-{sl:2d} {'W' if won else 'L'} | rew {sr-sl:+3d} | "
                  f"win50 {wr:5.1f}% [{bar}] | conc50 {c:.2f} | lvl n{cur_noise:.2f}", flush=True)
            if len(advwin) == ADV_WIN and float(np.mean(advwin)) >= ADV_WR and cur_noise > NOISE_FLOOR + 1e-9:
                cur_noise = max(NOISE_FLOOR, round(cur_noise - NOISE_STEP, 2)); advwin.clear()
                print(f"\n>>> DIFFICULTY UP: opponent noise -> {cur_noise:.2f}  (dominated previous level)\n", flush=True)
        adv, ret = gae(buf["r"], buf["v"], buf["d"]); update(net, opt, buf, adv, ret); it += 1
        torch.save({"model": net.state_dict()}, SAVE)
        if it % EVAL_EVERY == 0:
            bfc = conceded_vs_bf(SAVE, 3); off = scored_vs(SAVE, 0.30, 2)
            promo = ""
            if bfc <= DRAW_TOL and off > best_off:
                best_off = off; torch.save({"model": net.state_dict()}, BEST); promo = "  ** PROMOTED (draws bf + best offense)"
            print(f"\n  == iter {it} | DEFENSE conceded vs REAL bf: {bfc:.2f} | "
                  f"OFFENSE scored vs weak.30: {off} (best {best_off:.0f}){promo} ==\n", flush=True)


if __name__ == "__main__":
    main()
