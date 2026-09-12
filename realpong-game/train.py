""" train.py -- indefinite trainer for realpong (Karpathy policy-gradient, pong_v3 / ALE v3).

Trains the RIGHT paddle in PettingZoo's two-player Atari Pong (pong_v3) and ONLY that.

  * SERVES the ball (FIRE when out of play) -- the original never did, so the right
    paddle couldn't win and training collapsed to "always UP". This is the key fix.
  * POINTS RAMP per opponent-phase (gradual): 5 -> 7 -> 10 -> 15 -> 21, and it RESETS to 5
    whenever the opponent gets harder (random -> ball_follower) so it never meets a new
    opponent at long games (see CURRICULUM list).
  * FRAME-SKIP: act once per N frames (default 4, as the agent was trained).
  * OPPONENT CURRICULUM: bootstrap vs RANDOM, graduate to ball_follower once the
    rolling win rate is high.
  * Trains INDEFINITELY and stops when the rolling win rate vs ball_follower reaches
    STOP_WINRATE (default 0.98). Ctrl-C also stops and saves at any time.

Resumes from realpong_trained.pt if present (else realpong.pt); saves to realpong_trained.pt.

Points ramp, measured in episodes SINCE THE CURRENT OPPONENT STARTED (resets on graduation):
  5 (first 2000) -> 7 (next 1000) -> 10 -> 15 -> 21    (edit the CURRICULUM list to change)
  STOP_WINRATE=0.98  STOP_WINDOW=100
Env: LR, FRAMESKIP, MAX_EPISODES (0=infinite), GRAD_WINRATE, STOP_WINRATE, SAVE, RESUME_FROM.
"""
import os
from collections import deque

import numpy as np
import torch
from pettingzoo.atari import pong_v3

from agent_ale import PolicyNet, preprocess, ball_follower_action, UP, DOWN, NOOP, D, DEVICE

HERE = os.path.dirname(os.path.abspath(__file__))
batch_size    = 10
learning_rate = float(os.environ.get("LR", "1e-3"))
gamma         = 0.99
value_coef    = 0.5
ENTROPY_COEF  = float(os.environ.get("ENTROPY_COEF", "0.03"))    # anti-collapse: reward staying exploratory
FRAMESKIP     = int(os.environ.get("FRAMESKIP", "4"))
# Gradual points ramp, measured in episodes-SINCE-THE-CURRENT-OPPONENT-STARTED.
# (episodes-into-phase <= threshold) -> cap.  Beyond the last threshold -> FINAL_CAP.
# Ramp: 5 -> 7 -> 10 -> 15 -> 21.  It RESETS to 5 each time the opponent gets harder
# (random -> ball_follower), so it never faces a new opponent at long games.
CURRICULUM = [(2000, 5), (3000, 7), (4000, 10), (5000, 15)]
FINAL_CAP  = 21
MAX_EPISODES  = int(os.environ.get("MAX_EPISODES", "0")) or None     # 0 = train forever
STOP_WINRATE  = float(os.environ.get("STOP_WINRATE", "0.98"))        # stop at >=98% vs follower
GRAD_WINRATE  = float(os.environ.get("GRAD_WINRATE", "0.98"))        # graduate random->follower at 98% win over 100
STOP_WINDOW   = int(os.environ.get("STOP_WINDOW", "100"))            # rolling window for win rate
CKPT_EVERY    = int(os.environ.get("CKPT_EVERY", "20"))              # save resume checkpoint every N episodes
SAVE          = os.path.join(HERE, os.environ.get("SAVE", "realpong_trained.pt"))
BEST          = os.path.join(HERE, os.environ.get("BEST", "realpong_best.pt"))   # best-by-winrate; submit THIS
RESUME_FROM   = os.environ.get("RESUME_FROM") or (
    SAVE if os.path.exists(SAVE) else os.path.join(HERE, "realpong.pt"))
SEED          = 1

PT, PB, BALL_RED = 34, 194, 236


def ball_in_play(frame):
    return bool((frame[PT:PB, :, 0] == BALL_RED).any())


def points_cap(ep, phase_start):          # ramp restarts at each opponent phase
    e = ep - phase_start                  # episodes elapsed within the CURRENT opponent phase
    for thresh, cap in CURRICULUM:
        if e <= thresh:
            return cap
    return FINAL_CAP


def discount_rewards(r):
    out = np.zeros_like(r, dtype=np.float64)
    add = 0.0
    for t in reversed(range(r.size)):
        if r[t] != 0:
            add = 0.0
        add = add * gamma + r[t]
        out[t] = add
    return out


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = PolicyNet().to(DEVICE)
    resume_ep, resume_opt, resume_opp, resume_best_wr, resume_wins = 0, None, "random", 0.0, []
    resume_phase_start = None
    if os.environ.get("RESUME", "1") != "0" and os.path.exists(RESUME_FROM):
        ck = torch.load(RESUME_FROM, map_location=DEVICE, weights_only=False)
        net.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        if isinstance(ck, dict) and "model" in ck:           # new full-checkpoint format -> resume state
            resume_ep      = ck.get("episode", 0)
            resume_opt     = ck.get("opt")
            resume_opp     = ck.get("opp_mode", "random")
            resume_best_wr = ck.get("best_wr", 0.0)
            resume_wins    = ck.get("wins", [])
            resume_phase_start = ck.get("phase_start")       # None on pre-phase-reset checkpoints
        print(f"resumed from {os.path.basename(RESUME_FROM)} @ ep {resume_ep} (opp {resume_opp})")
    else:
        print("fresh PolicyNet")
    # If resuming mid-follower from an old checkpoint (no phase_start), restart the points
    # ramp now -> drops to 5 pts vs ball_follower from here.
    if resume_phase_start is None:
        resume_phase_start = resume_ep if resume_opp == "follower" else 0
    opt = torch.optim.Adam(net.parameters(), lr=learning_rate)
    if resume_opt is not None:
        try: opt.load_state_dict(resume_opt)
        except Exception: pass

    env = pong_v3.parallel_env(max_cycles=8000)
    opp_mode = resume_opp
    phase_start = resume_phase_start          # episode at which the current opponent phase began
    running = None
    wins = deque(resume_wins, maxlen=STOP_WINDOW)   # control window (graduation / stop logic)
    best_wr = resume_best_wr                        # best rolling win rate vs the STRONG opponent
    recent_rewards = deque(maxlen=100)        # display: avg100
    recent_wins50  = deque(maxlen=50)         # display: wr50 bar
    recent_acc     = deque(maxlen=50)         # display: accuracy = point share, avg over last 50
    recent_ent     = deque(maxlen=50)         # display: policy entropy (collapse indicator)
    best_avg = float("-inf")                  # display: best avg100 seen
    ep = resume_ep
    opt.zero_grad()
    sched = " -> ".join(f"{cap}@{t}" for t, cap in CURRICULUM) + f" -> {FINAL_CAP}"
    print(f"pong_v3 (ALE v3), RIGHT, serve on | lr={learning_rate:g} | frameskip={FRAMESKIP} | "
          f"points ramp/opponent-phase: {sched}  (resets to 5 on graduation)")
    print(f"goal: stop at >={STOP_WINRATE*100:.0f}% win over last {STOP_WINDOW} vs ball_follower | "
          f"{'infinite' if MAX_EPISODES is None else MAX_EPISODES} ep cap | Ctrl-C to stop\n")
    try:
        while MAX_EPISODES is None or ep < MAX_EPISODES:
            cap = points_cap(ep + 1, phase_start)
            obs, _ = env.reset(seed=SEED + ep)
            prev = None
            logps, values, rewards, probs = [], [], [], []
            bf_last = None
            sa = sb = 0
            while env.agents and max(sa, sb) < cap:
                frame = obs["first_0"]
                if not ball_in_play(frame):
                    obs, rew, term, trunc, _ = env.step({"first_0": 1, "second_0": 1})  # serve
                    prev = None
                    r = rew.get("first_0", 0.0)
                    if r > 0: sa += 1
                    elif r < 0: sb += 1
                    continue
                cur = preprocess(frame)
                diff = cur - prev if prev is not None else np.zeros(D, np.float32)
                prev = cur
                prob, value = net(torch.from_numpy(diff).unsqueeze(0).to(DEVICE))
                prob = prob.squeeze(0)
                up = torch.rand((), device=DEVICE) < prob
                action = UP if up.item() else DOWN
                logps.append(torch.log((prob if up else 1 - prob) + 1e-8))
                values.append(value.squeeze(0))
                probs.append(prob)
                if opp_mode == "follower":
                    a_left, bf_last = ball_follower_action(frame, "left", bf_last)
                else:
                    a_left = int(rng.choice([UP, DOWN, NOOP]))
                r_sum = 0.0
                for _ in range(FRAMESKIP):
                    obs, rew, term, trunc, _ = env.step({"first_0": action, "second_0": a_left})
                    r = rew.get("first_0", 0.0)
                    r_sum += r
                    if r > 0: sa += 1
                    elif r < 0: sb += 1
                    if not env.agents or r != 0:
                        break
                rewards.append(r_sum)

            if not rewards:
                ep += 1
                continue

            returns = torch.tensor(discount_rewards(np.array(rewards)), dtype=torch.float32, device=DEVICE)
            values_t = torch.stack(values)
            adv = returns - values_t.detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            policy_loss = -(torch.stack(logps) * adv).sum()
            value_loss = value_coef * (values_t - returns).pow(2).mean()
            probs_t = torch.stack(probs)
            ent_steps = -(probs_t * torch.log(probs_t + 1e-8) + (1 - probs_t) * torch.log(1 - probs_t + 1e-8))
            (policy_loss + value_loss - ENTROPY_COEF * ent_steps.sum()).backward()
            ep_entropy = float(ent_steps.mean().detach())   # 0..0.693 nats; low = collapsed

            ep += 1
            if ep % batch_size == 0:
                opt.step(); opt.zero_grad()

            won = 1 if sa > sb else 0
            wins.append(won)                      # control window (graduation / stop)
            win_rate = sum(wins) / len(wins)
            reward_sum = float(sum(rewards))
            running = reward_sum if running is None else running * 0.99 + reward_sum * 0.01

            # ── display metrics (comp4 style) ──
            recent_rewards.append(reward_sum)
            recent_wins50.append(won)
            acc = sa / max(1, sa + sb) * 100      # accuracy = share of points won this game
            recent_acc.append(acc)
            recent_ent.append(ep_entropy)
            avg100 = float(np.mean(recent_rewards))
            wr50   = sum(recent_wins50) / len(recent_wins50) * 100
            acc50  = float(np.mean(recent_acc))         # point accuracy over last 50 games
            if len(recent_rewards) >= 50 and avg100 > best_avg:
                best_avg = avg100
            bar_w = int(wr50 / 100 * 20)
            bar   = "#" * bar_w + "." * (20 - bar_w)
            print(f"ep {ep:5d} | {'WIN ' if won else 'LOSS'} {sa:2d}-{sb:2d} | rew {reward_sum:+4.0f} | "
                  f"avg {avg100:+5.1f} | wr [{bar}] {wr50:4.1f}% | acc {acc50:4.1f}%  pts={cap}", flush=True)
            if ep % 25 == 0:
                print(f"\n  --- ep {ep}  avg100={avg100:+.2f}  wr50={wr50:.1f}%  acc50={acc50:.1f}%  "
                      f"H={float(np.mean(recent_ent)):.3f}  best={best_avg:+.2f}  opp={opp_mode} ---\n", flush=True)

            # graduate random -> ball_follower once it dominates random
            if opp_mode == "random" and len(wins) >= STOP_WINDOW and win_rate >= GRAD_WINRATE:
                opp_mode = "follower"
                wins.clear()
                phase_start = ep                  # restart the points ramp at 5 vs the new (harder) opponent
                print(f">>> graduating to ball_follower (won {GRAD_WINRATE*100:.0f}%+ vs random) -- points reset to 5\n")

            # "do the best": keep the BEST model by rolling win rate vs the STRONG opponent
            # (arena-relevant) -- not just the latest net, which can drift down from a peak.
            if opp_mode == "follower" and len(wins) >= STOP_WINDOW and win_rate > best_wr:
                best_wr = win_rate
                torch.save({"model": net.state_dict()}, BEST)
                print(f"   ** new best {win_rate*100:.1f}% vs follower -> {os.path.basename(BEST)}")

            # stop when it dominates the strong opponent
            if opp_mode == "follower" and len(wins) >= STOP_WINDOW and win_rate >= STOP_WINRATE:
                print(f"\n*** TARGET REACHED: {win_rate*100:.1f}% win over last {len(wins)} vs ball_follower ***")
                break

            if ep % CKPT_EVERY == 0:
                torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "episode": ep,
                            "opp_mode": opp_mode, "best_wr": best_wr, "wins": list(wins),
                            "phase_start": phase_start}, SAVE)
                print(f"   .. checkpoint ep {ep} -> {os.path.basename(SAVE)}")
    except KeyboardInterrupt:
        print("\nstopped")
    torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "episode": ep,
                "opp_mode": opp_mode, "best_wr": best_wr, "wins": list(wins),
                "phase_start": phase_start}, SAVE)
    print(f"saved {SAVE}  (after {ep} episodes)")
    if os.path.exists(BEST):
        print(f"BEST-by-winrate model -> {BEST}  (copy to realpong.pt to submit)")


if __name__ == "__main__":
    main()
