""" train_ppo.py -- PPO trainer for realpong on pong_v3 (ALE v3).

Vanilla REINFORCE (train.py) peaks then regresses -- high-variance updates walk the
policy back off its best. PPO fixes that with a CLIPPED objective: updates can't move
the policy too far per step, so gains stick. Same env / agent / serve / points-curriculum
/ opponent-curriculum / live wr+acc bars as train.py.

Collects GAMES_PER_UPDATE games, then does EPOCHS passes of clipped minibatch updates.
Trains the RIGHT paddle, serves the ball, bootstraps vs RANDOM then graduates to
ball_follower at GRAD_WINRATE over 100, stops at STOP_WINRATE vs follower.

Saves realpong_ppo.pt (full ckpt) + realpong_ppo_best.pt (best vs follower).
Env: LR, ENTROPY_COEF, CLIP, PPO_EPOCHS, MINIBATCH, GAMES_PER_UPDATE, FRAMESKIP,
     MAX_EPISODES (0=inf), GRAD_WINRATE, STOP_WINRATE, RESUME.
"""
import os
from collections import deque

import numpy as np
import torch
from pettingzoo.atari import pong_v3

from agent_ale import PolicyNet, preprocess, ball_follower_action, UP, DOWN, NOOP, D, DEVICE

HERE = os.path.dirname(os.path.abspath(__file__))
LR          = float(os.environ.get("LR", "3e-4"))
GAMMA       = 0.99
CLIP        = float(os.environ.get("CLIP", "0.2"))
EPOCHS      = int(os.environ.get("PPO_EPOCHS", "4"))
MINIBATCH   = int(os.environ.get("MINIBATCH", "512"))
ENT_COEF    = float(os.environ.get("ENTROPY_COEF", "0.01"))
VALUE_COEF  = 0.5
GAMES_PER_UPDATE = int(os.environ.get("GAMES_PER_UPDATE", "8"))
FRAMESKIP   = int(os.environ.get("FRAMESKIP", "4"))
CURRICULUM  = [(2000, 5), (3000, 7), (4000, 10), (5000, 15)]
FINAL_CAP   = 21
MAX_EPISODES = int(os.environ.get("MAX_EPISODES", "0")) or None
STOP_WINRATE = float(os.environ.get("STOP_WINRATE", "0.98"))
GRAD_WINRATE = float(os.environ.get("GRAD_WINRATE", "0.98"))
STOP_WINDOW  = int(os.environ.get("STOP_WINDOW", "100"))
SAVE = os.path.join(HERE, os.environ.get("SAVE", "realpong_ppo.pt"))
BEST = os.path.join(HERE, os.environ.get("BEST", "realpong_ppo_best.pt"))
SEED = 1
PT, PB, BALL_RED = 34, 194, 236


def ball_in_play(frame):
    return bool((frame[PT:PB, :, 0] == BALL_RED).any())


def points_cap(ep):
    for last_ep, cap in CURRICULUM:
        if ep <= last_ep:
            return cap
    return FINAL_CAP


def discount_returns(rews):           # per-point reset (Pong-specific)
    out = np.zeros(len(rews), np.float64); add = 0.0
    for t in reversed(range(len(rews))):
        if rews[t] != 0: add = 0.0
        add = add * GAMMA + rews[t]; out[t] = add
    return out


@torch.no_grad()
def play_game(env, net, opp_mode, rng, cap):
    """One game -> per-decision transitions (diff, up, old_logp, value, reward) + score."""
    obs, _ = env.reset()
    diffs, ups, logps, vals, rews = [], [], [], [], []
    prev = None; bf_last = None; sa = sb = 0
    while env.agents and max(sa, sb) < cap:
        frame = obs["first_0"]
        if not ball_in_play(frame):
            obs, rew, _, _, _ = env.step({"first_0": 1, "second_0": 1}); prev = None
            r = rew.get("first_0", 0.0)
            if r > 0: sa += 1
            elif r < 0: sb += 1
            continue
        cur = preprocess(frame)
        diff = cur - prev if prev is not None else np.zeros(D, np.float32)
        prev = cur
        prob, value = net(torch.from_numpy(diff).unsqueeze(0).to(DEVICE))
        p = float(prob.item()); v = float(value.item())
        up = rng.random() < p
        action = UP if up else DOWN
        logp = float(np.log((p if up else 1 - p) + 1e-8))
        if opp_mode == "follower":
            a_left, bf_last = ball_follower_action(frame, "left", bf_last)
        else:
            a_left = int(rng.choice([UP, DOWN, NOOP]))
        r_sum = 0.0
        for _ in range(FRAMESKIP):
            obs, rew, _, _, _ = env.step({"first_0": action, "second_0": a_left})
            r = rew.get("first_0", 0.0); r_sum += r
            if r > 0: sa += 1
            elif r < 0: sb += 1
            if not env.agents or r != 0:
                break
        diffs.append(diff); ups.append(up); logps.append(logp); vals.append(v); rews.append(r_sum)
    return diffs, ups, logps, vals, rews, sa, sb


def main():
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    net = PolicyNet().to(DEVICE)
    if os.environ.get("RESUME", "0") != "0" and os.path.exists(SAVE):
        ck = torch.load(SAVE, map_location=DEVICE, weights_only=False)
        net.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        print(f"resumed from {os.path.basename(SAVE)}")
    else:
        print("fresh PolicyNet (PPO)")
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    env = pong_v3.parallel_env(max_cycles=8000)
    opp_mode = "random"; ep = 0; best_wr = 0.0
    wins = deque(maxlen=STOP_WINDOW)
    recent_wins50 = deque(maxlen=50); recent_acc = deque(maxlen=50); recent_ent = deque(maxlen=50)
    last_ent = 0.0
    print(f"PPO | pong_v3 (ALE v3), RIGHT, serve on | lr={LR:g} clip={CLIP} epochs={EPOCHS} "
          f"games/update={GAMES_PER_UPDATE} ent={ENT_COEF} frameskip={FRAMESKIP}")
    print(f"goal: stop at >={STOP_WINRATE*100:.0f}% over last {STOP_WINDOW} vs ball_follower | "
          f"{'infinite' if MAX_EPISODES is None else MAX_EPISODES} eps | Ctrl-C to stop\n")
    try:
        while MAX_EPISODES is None or ep < MAX_EPISODES:
            B_diff, B_up, B_logp, B_ret, B_adv = [], [], [], [], []
            for _ in range(GAMES_PER_UPDATE):
                cap = points_cap(ep + 1)
                diffs, ups, logps, vals, rews, sa, sb = play_game(env, net, opp_mode, rng, cap)
                if not rews:
                    ep += 1; continue
                rets = discount_returns(rews); advs = rets - np.array(vals)
                B_diff += diffs; B_up += ups; B_logp += logps; B_ret += list(rets); B_adv += list(advs)
                ep += 1
                won = 1 if sa > sb else 0
                wins.append(won); recent_wins50.append(won); recent_acc.append(sa / max(1, sa + sb) * 100)
                win_rate = sum(wins) / len(wins)
                wr50 = sum(recent_wins50) / len(recent_wins50) * 100
                acc50 = float(np.mean(recent_acc))
                bw = int(wr50 / 100 * 20); bar = "#" * bw + "." * (20 - bw)
                print(f"ep {ep:5d} | {'WIN ' if won else 'LOSS'} {sa:2d}-{sb:2d} | "
                      f"wr [{bar}] {wr50:4.1f}% | acc {acc50:4.1f}% | H {last_ent:.3f} | "
                      f"opp {opp_mode} pts={cap}", flush=True)
                if opp_mode == "random" and len(wins) >= STOP_WINDOW and win_rate >= GRAD_WINRATE:
                    opp_mode = "follower"; wins.clear()
                    print(f">>> graduating to ball_follower (won {GRAD_WINRATE*100:.0f}%+ vs random)\n")
                elif opp_mode == "follower" and len(wins) >= STOP_WINDOW and win_rate > best_wr:
                    best_wr = win_rate; torch.save({"model": net.state_dict()}, BEST)
                    print(f"   ** new best {win_rate*100:.1f}% vs follower -> {os.path.basename(BEST)}")
                if opp_mode == "follower" and len(wins) >= STOP_WINDOW and win_rate >= STOP_WINRATE:
                    print(f"\n*** TARGET REACHED: {win_rate*100:.1f}% vs ball_follower ***"); raise KeyboardInterrupt

            if not B_diff:
                continue
            # ── PPO update (clipped) ──
            diff_t = torch.tensor(np.array(B_diff), dtype=torch.float32, device=DEVICE)
            up_t   = torch.tensor(B_up, dtype=torch.bool, device=DEVICE)
            oldlp  = torch.tensor(B_logp, dtype=torch.float32, device=DEVICE)
            ret_t  = torch.tensor(B_ret, dtype=torch.float32, device=DEVICE)
            adv_t  = torch.tensor(B_adv, dtype=torch.float32, device=DEVICE)
            adv_t  = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
            N = diff_t.shape[0]
            for _ in range(EPOCHS):
                idx = torch.randperm(N, device=DEVICE)
                for s in range(0, N, MINIBATCH):
                    mb = idx[s:s + MINIBATCH]
                    prob, value = net(diff_t[mb])
                    logp = torch.where(up_t[mb], torch.log(prob + 1e-8), torch.log(1 - prob + 1e-8))
                    ratio = torch.exp(logp - oldlp[mb])
                    s1 = ratio * adv_t[mb]
                    s2 = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv_t[mb]
                    pol = -torch.min(s1, s2).mean()
                    val = VALUE_COEF * (value - ret_t[mb]).pow(2).mean()
                    ent = -(prob * torch.log(prob + 1e-8) + (1 - prob) * torch.log(1 - prob + 1e-8)).mean()
                    (pol + val - ENT_COEF * ent).backward()
                    opt.step(); opt.zero_grad()
                    last_ent = float(ent.detach())
            recent_ent.append(last_ent)
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "episode": ep,
                        "opp_mode": opp_mode, "best_wr": best_wr}, SAVE)
    except KeyboardInterrupt:
        print("\nstopped")
    torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "episode": ep,
                "opp_mode": opp_mode, "best_wr": best_wr}, SAVE)
    print(f"saved {SAVE} (after {ep} episodes)")
    if os.path.exists(BEST):
        print(f"BEST vs follower -> {BEST}")


if __name__ == "__main__":
    main()
