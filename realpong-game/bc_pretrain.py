"""Behavior-cloning pre-train: clone the IDEAL ball-tracker into newfolder.Net.

A perfectly-tracking paddle never misses -> it DRAWS the unbeatable bf (0-0) AND beats every
imperfect AI (they miss, it doesn't). We clone the optimal-defense rule ("move toward the ball")
which bf itself uses. Data is collected under an EPSILON-GREEDY tracker (so the net sees diverse
ball/paddle configs, not just well-tracked ones) and labelled with the ideal move-toward-ball action.

Run:  python bc_pretrain.py        ->  newfolder_bc.pt  (+ validates vs bf)
"""
import os
import numpy as np
import torch
import torch.nn as nn

from arena import PongSym, TrackerAgent, RandomAgent, UP, DOWN, PADDLE_H
from newfolder import Net, features, Agent

HERE = os.path.dirname(os.path.abspath(__file__))
SAVE = os.path.join(HERE, "newfolder_bc.pt")
TARGET_FRAMES = int(os.environ.get("BC_FRAMES", "100000"))
EPOCHS = int(os.environ.get("BC_EPOCHS", "10"))
BATCH = 256
EPS = 0.25                         # exploration during collection -> state coverage


def collect():
    rng = np.random.default_rng(0)
    X, Y = [], []
    g = 0
    while len(X) < TARGET_FRAMES:
        env = PongSym(seed=g, points=21)
        obs = env.reset(seed=g)
        left = TrackerAgent() if g % 2 == 0 else RandomAgent(1000 + g)
        left.reset()
        prev = None
        steps = 0
        while steps < 6000 and len(X) < TARGET_FRAMES:
            cur = obs["right"].ravel().astype(np.float32)
            X.append(features(cur, prev)); prev = cur
            pad_c = env.pad_r + PADDLE_H / 2.0
            ideal = UP if env.by < pad_c else DOWN          # the optimal-defense target
            Y.append(1.0 if ideal == UP else 0.0)
            a_r = int(rng.choice([UP, DOWN])) if rng.random() < EPS else ideal
            a_l = left.act(obs["left"])
            obs, _, done, _ = env.step(a_r, a_l)
            steps += 1
            if done:
                break
        g += 1
    return np.asarray(X, np.float32), np.asarray(Y, np.float32)


def validate():
    from arena import play_game
    print("\n=== VALIDATE: cloned agent vs bf (5 games) and vs random ===")
    ag = Agent(SAVE)
    bf = TrackerAgent()
    cf = ca = 0
    for i in range(5):
        ag.reset()
        sr, sl = play_game(ag, bf, seed=5000 + i)           # ag = right, bf = left
        cf += sr; ca += sl
        print(f"  vs bf  game {i+1}: clone {sr:2d} - {sl:2d} bf   (conceded {sl})")
    print(f"  vs bf TOTAL: clone {cf} - {ca} bf  |  avg conceded/game = {ca/5:.2f}   (~0 => DRAWS bf)")
    rnd = RandomAgent(99)
    sr, sl = play_game(Agent(SAVE), rnd, seed=42)
    print(f"  vs random: clone {sr} - {sl} random   (should be ~21-low)")


def main():
    print(f"collecting ~{TARGET_FRAMES} frames (eps={EPS} tracker for coverage)...")
    X, Y = collect()
    print(f"  collected {len(X)} frames | label balance: UP={Y.mean()*100:.1f}%")
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    n = len(Xt)
    for ep in range(EPOCHS):
        idx = np.random.permutation(n)
        tot = 0.0; correct = 0
        for s in range(0, n, BATCH):
            mb = torch.from_numpy(idx[s:s + BATCH])
            prob, _ = net(Xt[mb])
            loss = nn.functional.binary_cross_entropy(prob.clamp(1e-6, 1 - 1e-6), Yt[mb])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(mb)
            correct += ((prob > 0.5).float() == Yt[mb]).sum().item()
        print(f"  epoch {ep+1:2d}/{EPOCHS}  loss {tot/n:.4f}  train-acc {100*correct/n:.1f}%")
    torch.save({"model": net.state_dict()}, SAVE)
    print(f"saved {SAVE}")
    validate()


if __name__ == "__main__":
    main()
