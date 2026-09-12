"""arena_grid8.py -- watch 8 live tournaments at once.

A single pygame window showing a 4x2 grid of independent games: YOUR champion
(green, right paddle) vs bf (orange, left paddle), each game to 21. When a game
ends it instantly restarts; per-panel we tally games won, and the header shows
the aggregate win rate across all 8.

READ-ONLY: it only *plays* the frozen weights. No training, nothing changes.

Controls:  Up/Down = speed,  Esc / window-close = quit.
Run:  python arena_grid8.py
"""
import os
import sys
import numpy as np
import torch
import pygame

from arena import (PongSym, TrackerAgent, UP, DOWN,
                   SIZE, PADDLE_H, PADDLE_X_L, PADDLE_X_R)
from newfolder import Net, features

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "newfolder_trained_best.pt")
N = 8
COLS, ROWS = 4, 2

# ── colors (match arena.py) ───────────────────────────────────────────────────
BG      = (12, 12, 20)
FIELD   = (20, 24, 36)
BORDER  = (50, 55, 75)
GREEN   = (80, 200, 90)     # your agent (right)
ORANGE  = (220, 120, 50)    # bf (left)
YELLOW  = (255, 230, 80)    # ball
GREY    = (120, 120, 140)

# ── layout ─────────────────────────────────────────────────────────────────────
SC   = 3                    # pixels per game-pixel
FW   = SIZE * SC            # field side = 240
LBL  = 24                   # label strip above each field
PAD  = 20                   # gap between panels
MX   = 24                   # side margin
TOP  = 64                   # top header height
CELL_H = LBL + FW
W = MX * 2 + COLS * FW + (COLS - 1) * PAD
H = TOP + ROWS * CELL_H + (ROWS - 1) * PAD + 30


def load_net():
    net = Net()
    ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
    net.eval()
    return net


def main():
    net = load_net()
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("8 live tournaments  —  your agent (green) vs bf (orange)")
    clock = pygame.time.Clock()
    big   = pygame.font.SysFont("Courier New", 22, bold=True)
    lblf  = pygame.font.SysFont("Courier New", 16, bold=True)
    small = pygame.font.SysFont("Courier New", 14)
    fps = int(sys.argv[1]) if len(sys.argv) > 1 else 30   # 1x watchable; Up/Down to change

    envs = [PongSym(seed=i, points=21) for i in range(N)]
    obs  = [envs[i].reset(seed=i) for i in range(N)]
    bfs  = [TrackerAgent() for _ in range(N)]
    for b in bfs:
        b.reset()
    prev = [None] * N
    wins_a = [0] * N           # games your agent has won, per panel
    wins_b = [0] * N           # games bf has won, per panel
    seedctr = [1000 + i for i in range(N)]

    running = True
    while running:
        # ── input ──
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE: running = False
                if e.key == pygame.K_UP:     fps = min(fps + 30, 480)
                if e.key == pygame.K_DOWN:   fps = max(fps - 30, 15)

        # ── step all 8 games (batched agent inference) ──
        xs = []
        for i in range(N):
            cur = obs[i]["right"].astype(np.float32).ravel()
            xs.append(features(cur, prev[i]))
            prev[i] = cur
        with torch.no_grad():
            probs, _ = net(torch.from_numpy(np.stack(xs)))
        probs = probs.numpy().reshape(-1)
        for i in range(N):
            a_r = UP if probs[i] > 0.5 else DOWN
            a_l = bfs[i].act(obs[i]["left"])
            o, _, done, _ = envs[i].step(a_r, a_l)
            obs[i] = o
            if done:
                if envs[i].score_r > envs[i].score_l: wins_a[i] += 1
                else:                                  wins_b[i] += 1
                seedctr[i] += N
                obs[i] = envs[i].reset(seed=seedctr[i])
                prev[i] = None
                bfs[i].reset()

        # ── draw ──
        screen.fill(BG)
        tot_a, tot_b = sum(wins_a), sum(wins_b)
        tot = tot_a + tot_b
        wr = (100.0 * tot_a / tot) if tot else 0.0
        conceded = sum(e.score_l for e in envs)   # points bf has scored in the live games
        hdr = (f"8 LIVE TOURNAMENTS   agent(green) vs bf(orange)   "
               f"games {tot}   agent {tot_a}-{tot_b} bf   win {wr:5.1f}%")
        screen.blit(big.render(hdr, True, GREEN if wr >= 50 else ORANGE), (MX, 14))
        screen.blit(small.render(f"speed {fps}fps   Up/Down = faster/slower   Esc = quit   "
                                 f"(read-only: weights never change)", True, GREY), (MX, 42))

        for i in range(N):
            col, row = i % COLS, i // COLS
            px = MX + col * (FW + PAD)
            py = TOP + row * (CELL_H + PAD)
            fx, fy = px, py + LBL
            e = envs[i]
            # field
            pygame.draw.rect(screen, FIELD, (fx, fy, FW, FW))
            pygame.draw.rect(screen, BORDER, (fx, fy, FW, FW), 2)
            # paddles + ball
            pygame.draw.rect(screen, GREEN,  (fx + PADDLE_X_R * SC, fy + int(e.pad_r) * SC, SC, PADDLE_H * SC))
            pygame.draw.rect(screen, ORANGE, (fx + PADDLE_X_L * SC, fy + int(e.pad_l) * SC, SC, PADDLE_H * SC))
            pygame.draw.rect(screen, YELLOW, (fx + int(np.clip(e.bx, 0, SIZE - 1)) * SC,
                                              fy + int(np.clip(e.by, 0, SIZE - 1)) * SC, SC, SC))
            # label: T#  live score   sets won
            lbl = lblf.render(f"T{i+1}", True, (200, 200, 220))
            screen.blit(lbl, (px, py + 3))
            sc_txt = lblf.render(f"{e.score_r:2d}-{e.score_l:2d}", True, YELLOW)
            screen.blit(sc_txt, (px + 40, py + 3))
            sets = small.render(f"won {wins_a[i]}-{wins_b[i]}", True, GREY)
            screen.blit(sets, (px + FW - sets.get_width(), py + 5))

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()


if __name__ == "__main__":
    main()
