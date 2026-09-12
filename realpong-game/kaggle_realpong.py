"""
kaggle_realpong.py — self-contained realpong trainer for Kaggle Notebooks (pong_v3 / ALE v3).

HOW TO USE ON KAGGLE
  1. New Notebook.  Settings (right panel):
       * Accelerator: GPU is fine but NOT needed — this is emulator(CPU)-bound, so a plain
         CPU notebook works and doesn't burn your GPU quota. Either is OK.
       * Internet: ON  (required — installs packages + downloads Atari ROMs).
  2. Paste this ENTIRE file into ONE code cell and Run.  (Or: + Add Data is not needed.)
  3. Watch the live table.  Best model is saved to /kaggle/working/realpong_best.pt —
     download it from the right panel (Output), rename to realpong.pt, submit to the arena.

It installs the SAME stack that works in our Docker (plain pettingzoo + multi_agent_ale_py
0.1.12 + pygame + AutoROM) — NOT `pettingzoo[atari]`, which pins 0.1.11 and fails to build
(that is the exact reason a naive Colab/Kaggle install dies).

Resumes from /kaggle/working/realpong_trained.pt if you re-run in the same session.
"""
import os, sys, subprocess

# ── 1. install the v3 stack (idempotent; skips if already importable) ──────────
def _pip(*pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

try:
    import pettingzoo, multi_agent_ale_py, pygame  # noqa
except Exception:
    print(">>> installing pettingzoo + multi_agent_ale_py 0.1.12 + pygame + AutoROM ...", flush=True)
    _pip("pettingzoo==1.24.3", "multi_agent_ale_py==0.1.12", "autorom[accept-rom-license]", "pygame")
    # download the Atari ROMs into the multi_agent_ale_py ROM dir (non-interactive)
    subprocess.run("AutoROM --accept-license", shell=True, check=False)

import numpy as np
import torch
import torch.nn as nn
from collections import deque
from pettingzoo.atari import pong_v3

# ── 2. agent_ale contract (network + preprocessing + scripted opponent) ────────
# Identical to the arena's agent_ale.py so the saved weights load straight into it.
UP, DOWN, NOOP = 2, 3, 0
D = 80 * 80
BG = 144
TOP, BOT = 34, 194
LEFT_BAND, RIGHT_BAND, BALL_BAND = (0, 30), (130, 160), (30, 130)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess(frame):
    f = frame[35:195][::2, ::2, 0].copy()
    f[f == BG] = 0
    f[f != 0] = 1
    return f.astype(np.float32).ravel()


class PolicyNet(nn.Module):
    def __init__(self, hidden=200, d_in=D):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.policy_head = nn.Linear(hidden, 1)
        self.value_head = nn.Linear(hidden, 1)
        nn.init.normal_(self.fc1.weight, 0, 1 / np.sqrt(d_in)); nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.policy_head.weight, 0, 1 / np.sqrt(hidden)); nn.init.zeros_(self.policy_head.bias)
        nn.init.zeros_(self.value_head.weight); nn.init.zeros_(self.value_head.bias)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        return torch.sigmoid(self.policy_head(h)).squeeze(-1), self.value_head(h).squeeze(-1)


def _foreground(frame):
    g = frame[:, :, 0]
    m = (g != BG).copy()
    m[:TOP] = False; m[BOT:] = False
    return m


def _band_y(mask, band):
    ys, _ = np.nonzero(mask[:, band[0]:band[1]])
    return float(ys.mean()) if len(ys) else None


def ball_follower_action(frame, side="left", last_ball_y=None):
    m = _foreground(frame)
    ball_y = _band_y(m, BALL_BAND)
    if ball_y is None:
        ball_y = last_ball_y
    pad_y = _band_y(m, LEFT_BAND if side == "left" else RIGHT_BAND)
    if ball_y is None or pad_y is None:
        return NOOP, ball_y
    if ball_y < pad_y - 3: return UP, ball_y
    if ball_y > pad_y + 3: return DOWN, ball_y
    return NOOP, ball_y


# ── 3. training config (same curriculum as the local run) ──────────────────────
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
SAVE = os.path.join(OUT, "realpong_trained.pt")     # resume / latest (full state)
BEST = os.path.join(OUT, "realpong_best.pt")        # best-by-winrate -> SUBMIT THIS

batch_size    = 10
learning_rate = float(os.environ.get("LR", "5e-3"))
gamma         = 0.99
value_coef    = 0.5
FRAMESKIP     = int(os.environ.get("FRAMESKIP", "4"))
CURRICULUM    = [(2000, 5), (3000, 7), (4000, 10), (5000, 15)]   # 5->7->10->15->21
FINAL_CAP     = 21
MAX_EPISODES  = int(os.environ.get("MAX_EPISODES", "0")) or None  # 0 = until you stop the cell
STOP_WINRATE  = float(os.environ.get("STOP_WINRATE", "0.90"))
GRAD_WINRATE  = float(os.environ.get("GRAD_WINRATE", "0.95"))
STOP_WINDOW   = int(os.environ.get("STOP_WINDOW", "100"))
CKPT_EVERY    = int(os.environ.get("CKPT_EVERY", "20"))
SEED          = 1
PT, PB, BALL_RED = 34, 194, 236


def ball_in_play(frame):
    return bool((frame[PT:PB, :, 0] == BALL_RED).any())


def points_cap(ep):
    for last_ep, cap in CURRICULUM:
        if ep <= last_ep:
            return cap
    return FINAL_CAP


def discount_rewards(r):
    out = np.zeros_like(r, dtype=np.float64); add = 0.0
    for t in reversed(range(r.size)):
        if r[t] != 0: add = 0.0
        add = add * gamma + r[t]; out[t] = add
    return out


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = PolicyNet().to(DEVICE)
    resume_ep, resume_opt, resume_opp, resume_best_wr, resume_wins = 0, None, "random", 0.0, []
    if os.path.exists(SAVE):
        ck = torch.load(SAVE, map_location=DEVICE, weights_only=False)
        net.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        if isinstance(ck, dict) and "model" in ck:
            resume_ep, resume_opt = ck.get("episode", 0), ck.get("opt")
            resume_opp, resume_best_wr, resume_wins = ck.get("opp_mode", "random"), ck.get("best_wr", 0.0), ck.get("wins", [])
        print(f"resumed @ ep {resume_ep} (opp {resume_opp})", flush=True)
    else:
        print("fresh PolicyNet", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=learning_rate)
    if resume_opt is not None:
        try: opt.load_state_dict(resume_opt)
        except Exception: pass

    env = pong_v3.parallel_env(max_cycles=8000)
    opp_mode, running = resume_opp, None
    wins = deque(resume_wins, maxlen=STOP_WINDOW)
    best_wr = resume_best_wr
    recent_rewards, recent_wins50, recent_acc = deque(maxlen=100), deque(maxlen=50), deque(maxlen=50)
    best_avg, ep = float("-inf"), resume_ep
    opt.zero_grad()
    sched = " -> ".join(f"{c}@{l}" for l, c in CURRICULUM) + f" -> {FINAL_CAP}"
    print(f"device={DEVICE} | lr={learning_rate:g} | frameskip={FRAMESKIP} | curriculum {sched}", flush=True)
    print(f"stop at >={STOP_WINRATE*100:.0f}% vs ball_follower | best-by-winrate -> {BEST}\n", flush=True)

    try:
        while MAX_EPISODES is None or ep < MAX_EPISODES:
            cap = points_cap(ep + 1)
            obs, _ = env.reset(seed=SEED + ep)
            prev, logps, values, rewards, bf_last, sa, sb = None, [], [], [], None, 0, 0
            while env.agents and max(sa, sb) < cap:
                frame = obs["first_0"]
                if not ball_in_play(frame):
                    obs, rew, term, trunc, _ = env.step({"first_0": 1, "second_0": 1})  # serve
                    prev = None; r = rew.get("first_0", 0.0)
                    sa += (r > 0); sb += (r < 0); continue
                cur = preprocess(frame)
                diff = cur - prev if prev is not None else np.zeros(D, np.float32)
                prev = cur
                prob, value = net(torch.from_numpy(diff).unsqueeze(0).to(DEVICE))
                prob = prob.squeeze(0)
                up = torch.rand((), device=DEVICE) < prob
                action = UP if up.item() else DOWN
                logps.append(torch.log((prob if up else 1 - prob) + 1e-8))
                values.append(value.squeeze(0))
                if opp_mode == "follower":
                    a_left, bf_last = ball_follower_action(frame, "left", bf_last)
                else:
                    a_left = int(rng.choice([UP, DOWN, NOOP]))
                r_sum = 0.0
                for _ in range(FRAMESKIP):
                    obs, rew, term, trunc, _ = env.step({"first_0": action, "second_0": a_left})
                    r = rew.get("first_0", 0.0); r_sum += r
                    sa += (r > 0); sb += (r < 0)
                    if not env.agents or r != 0: break
                rewards.append(r_sum)

            if not rewards:
                ep += 1; continue

            returns = torch.tensor(discount_rewards(np.array(rewards)), dtype=torch.float32, device=DEVICE)
            values_t = torch.stack(values)
            adv = returns - values_t.detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            (-(torch.stack(logps) * adv).sum() + value_coef * (values_t - returns).pow(2).mean()).backward()

            ep += 1
            if ep % batch_size == 0:
                opt.step(); opt.zero_grad()

            won = 1 if sa > sb else 0
            wins.append(won); win_rate = sum(wins) / len(wins)
            reward_sum = float(sum(rewards))
            running = reward_sum if running is None else running * 0.99 + reward_sum * 0.01
            recent_rewards.append(reward_sum); recent_wins50.append(won)
            recent_acc.append(sa / max(1, sa + sb) * 100)
            avg100 = float(np.mean(recent_rewards))
            wr50 = sum(recent_wins50) / len(recent_wins50) * 100
            acc50 = float(np.mean(recent_acc))
            if len(recent_rewards) >= 50 and avg100 > best_avg: best_avg = avg100
            bar = "#" * int(wr50 / 100 * 20) + "." * (20 - int(wr50 / 100 * 20))
            print(f"ep {ep:5d} | {'WIN ' if won else 'LOSS'} {sa:2d}-{sb:2d} | avg {avg100:+5.1f} | "
                  f"wr [{bar}] {wr50:4.1f}% | acc {acc50:4.1f}% (last 50)  pts={cap}", flush=True)
            if ep % 25 == 0:
                print(f"\n  --- ep {ep}  avg100={avg100:+.2f}  wr50={wr50:.1f}%  acc50={acc50:.1f}%  "
                      f"best={best_avg:+.2f}  opp={opp_mode} ---\n", flush=True)

            if opp_mode == "random" and len(wins) >= STOP_WINDOW and win_rate >= GRAD_WINRATE:
                opp_mode = "follower"; wins.clear()
                print(f">>> graduating to ball_follower (won {GRAD_WINRATE*100:.0f}%+ vs random)\n", flush=True)

            if opp_mode == "follower" and len(wins) >= STOP_WINDOW and win_rate > best_wr:
                best_wr = win_rate
                torch.save({"model": net.state_dict()}, BEST)
                print(f"   ** new best {win_rate*100:.1f}% vs follower -> {os.path.basename(BEST)}", flush=True)

            if opp_mode == "follower" and len(wins) >= STOP_WINDOW and win_rate >= STOP_WINRATE:
                print(f"\n*** TARGET REACHED: {win_rate*100:.1f}% vs ball_follower ***", flush=True); break

            if ep % CKPT_EVERY == 0:
                torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "episode": ep,
                            "opp_mode": opp_mode, "best_wr": best_wr, "wins": list(wins)}, SAVE)
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "episode": ep,
                "opp_mode": opp_mode, "best_wr": best_wr, "wins": list(wins)}, SAVE)
    print(f"saved {SAVE} (ep {ep}).  BEST (submit this): {BEST}", flush=True)


if __name__ == "__main__":
    main()
