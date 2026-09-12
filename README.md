# realpong 🏓

Two Pong arenas for reinforcement-learning agents, and the agents that play in them.

Both halves answer the same question — *which policy is actually better?* — and both go
to some trouble to answer it **fairly**, because Pong is unusually good at producing
results that look like skill and aren't.

| | [Real Pong](realpong-game/) | [Atari Arena](docs/ATARI_ARENA.md) |
|---|---|---|
| Environment | `PongSym` — written from scratch, symmetric by construction | Atari 2600 Pong via ALE + PettingZoo (`pong_v3`) |
| Observation | 80×80 binary grid, canonical (you always see yourself on the right) | 210×160 RGB frames, preprocessed to 80×80 |
| Runs on | anything with Python + torch | Docker (the two-player ALE has no Windows wheel) |
| Format | round-robin, best-of-N sets to 21 | head-to-head, sides alternate every game |
| Agents bring | their own `.py` **and** `.pt` | a `.pt` for the shared `PolicyNet` |

---

## Quick start

**Real Pong** — no Docker, no ROMs, runs anywhere:

```bash
pip install -r requirements.txt
cd realpong-game
python arena.py realpong.py:realpong.pt bf --headless      # vs the scripted tracker
python arena.py realpong.py:realpong.pt random --best-of 5 # longer set
```

A window opens by default (green = right paddle, orange = left, yellow = ball);
`--headless` runs text-only, and it falls back to text automatically with no display.

**Atari Arena** — needs Docker:

```bash
docker build -t realpong-arena .
docker run --rm realpong-arena python arena_run.py --games 50
```

---

## Why "fair" is the hard part

Each arena had one bug that silently invalidated every result, and each fix is the
reason the numbers here mean anything.

**Atari: the serve.** Atari Pong needs a `FIRE` action to put the ball in play after a
point. A runner that only sends UP/DOWN/NOOP never serves, and the ball settles into a
deterministic state where **the left paddle wins 21–1 regardless of skill** — a paddle
that never moves beats a trained net. This arena serves by default. Reproduce the broken
version with `--no-serve` if you want to see it.

**Real Pong: the sides.** Two paddles in the same environment are not interchangeable
unless you make them so. `PongSym` is symmetric by construction and the observation is
*canonical* — every agent sees its own paddle on the right — so swapping sides is a
no-op and side assignment cannot flatter anyone.

The Atari arena also alternates sides every game, for the same reason.

---

## Repository layout

```
realpong-arena/
├── arena_run.py            Atari arena — live per-game stats, win rate, rolling accuracy
├── run_tournament.py       Atari — simpler runner, writes JSON to results/
├── agent_ale.py            Atari — shared PolicyNet, preprocessing, ball_follower
├── train.py                Atari — trainer with the serve fix + points curriculum
├── realpong.py             Atari — original policy-gradient trainer
├── karpathy_pong.py        Atari — second opponent
├── Dockerfile              the reliable way to run the ALE half
│
├── realpong-game/          THE REAL PONG — self-contained, no ALE, no ROMs
│   ├── arena.py            environment + tournament + agent contract, one file
│   ├── realpong.py         the realpong model (Net + Agent) and its trainer
│   ├── submission_template.py   copy-paste starting point for an entry
│   ├── train_ppo.py        PPO variant
│   ├── bc_pretrain.py      behaviour cloning warm-start
│   ├── offense_finetune.py fine-tune for aggressive play
│   ├── arena_grid8.py      8-way grid variant
│   └── README.md           full environment spec and tournament rules
│
└── docs/
    ├── ARCHITECTURE.md     how the two halves relate, and why there are two
    ├── AGENT_CONTRACT.md   the interface your agent must implement
    ├── TRAINING.md         every trainer in the repo and when to use it
    └── ATARI_ARENA.md      the Atari half in full (Docker, serve fix, training)
```

---

## Documentation

- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — why two environments, and what each is for
- **[docs/AGENT_CONTRACT.md](docs/AGENT_CONTRACT.md)** — write an agent that competes
- **[docs/TRAINING.md](docs/TRAINING.md)** — the trainers, their curricula, and their knobs
- **[docs/ATARI_ARENA.md](docs/ATARI_ARENA.md)** — the Atari half: Docker, the serve fix, training
- **[realpong-game/README.md](realpong-game/README.md)** — the `PongSym` spec and tournament format

## Licence

No licence file yet — all rights reserved by default until one is added.
