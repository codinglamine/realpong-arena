# Training

Every trainer in the repo, what problem it was written to solve, and when to reach for it.

## Which one do I want?

| I want to… | use |
|---|---|
| train quickly, iterate on an idea | `realpong-game/realpong.py` |
| get past the MLP plateau | `realpong-game/train_newfolder.py` (CNN) |
| stop the policy regressing after its peak | `realpong-game/train_ppo.py` (PPO) |
| never miss a ball again | `realpong-game/bc_pretrain.py` (behaviour cloning) |
| actually score on a perfect defender | `realpong-game/offense_finetune.py` |
| retrain for the accelerating-ball physics | `realpong-game/train_v2.py` |
| train on real Atari Pong | `train.py` (root, Docker) |

---

## Real Pong

### `realpong.py` — the baseline

Karpathy's "Pong from pixels": a policy gradient over the difference of two frames.
Model and trainer live in one file; importing gives you `Agent`, running trains.

```bash
python realpong.py --fresh          # from scratch (recommended)
python realpong.py                  # resume realpong.pt
python realpong.py --episodes 500   # stop after N
```

Two curricula run together:

- **Opponent:** `random` → scripted tracker, promoted at an **80% win rate** vs random.
- **Match length:** episodes `<1000` are 5-point games, `1000–4999` are 10-point,
  `≥5000` are full 21-point matches. Short games early make warmup much faster.

**It plateaus.** A fully connected net has to learn each pixel position independently,
and the ball is one pixel. That is what the CNN below fixes.

### `train_newfolder.py` — the CNN

Trains `newfolder.py`: a CNN over **2 channels of 80×80** — the current frame (position)
and current − previous (motion). Shared spatial filters localise the ball anywhere on the
board, which the MLP could not do. Acts every frame.

### `train_ppo.py` — stop the regression

Vanilla REINFORCE peaks and then walks back off its best, because high-variance updates
move the policy too far in one step. PPO's **clipped objective** bounds each update, so
gains stick.

Collects `GAMES_PER_UPDATE` games, then runs `EPOCHS` passes of clipped minibatch updates.
Same env, agent, serve, points curriculum and opponent curriculum as the baseline.

### `bc_pretrain.py` — a perfect-defence floor

A paddle that tracks the ball perfectly never misses. That means it **draws** the
unbeatable scripted tracker 0–0 and beats every agent that does miss.

So: clone it. Behaviour-cloning the "move toward the ball" rule into the CNN gives that
floor directly, without waiting for RL to rediscover it. Data is collected under an
**ε-greedy** tracker rather than a perfect one, so the net sees badly-tracked positions
too and learns to recover from them — a net trained only on well-played frames has never
seen the states it will actually need to fix.

```bash
python bc_pretrain.py     # -> newfolder_bc.pt, then validates vs bf
```

### `offense_finetune.py` — learn to score

Perfect defence draws; it does not win. This fine-tunes offence **on top of** the BC
checkpoint, PPO-training for steep returns aimed away from the opponent.

The important part is the anchor: it is **KL-anchored to the frozen BC clone**, so the
policy cannot drift away from perfect defence while chasing points. Trains against a mix
of beatable opponents, and evaluates both halves separately — defence as goals conceded
vs the real `bf`, offence as points scored.

### `train_v2.py` — the new physics

Retrains for the accelerating ball and paddle-kick, where `bf` has an 8-step lag and is
therefore *beatable*. Fine-tunes the current agent, KL-anchored to it, and **only promotes
to the submission if it beats the current net's score vs `bf`** — so a regression cannot
quietly ship.

---

## Atari

### `train.py` — the serve fix

The bundled `realpong.pt` is undertrained and loses to `ball_follower`. `train.py` is the
trainer that actually improves it, and it fixes five things:

1. **It serves.** `FIRE` when the ball is out of play. Without this the right paddle can
   never win, and training collapses to an "always UP" policy. This is the key fix.
2. **Points curriculum 5 → 10 → 21** (`TO5_EPS`, `TO10_EPS`). A 5-point game is ~4×
   shorter than a 21-point one.
3. **Frame-skip 4** (`FRAMESKIP`) — act once per 4 frames, ~4× fewer forward passes.
4. **Higher learning rate** (`LR=5e-3`, was `1e-3`).
5. **Episode cap** (`MAX_EPISODES`) so it stops and saves on its own.

```bash
# Docker (recommended)
docker run --rm -it -e MAX_EPISODES=200 -v "${PWD}:/work" -w /work realpong-arena python train.py

# native
MAX_EPISODES=200 python train.py
```

Knobs are all env vars: `LR`, `FRAMESKIP`, `TO5_EPS`, `TO10_EPS`, `MAX_EPISODES`, `SAVE`,
`RESUME`. It resumes from `realpong.pt` and saves to `realpong_trained.pt`, leaving the
original intact.

> Beating `ball_follower` takes **many** episodes — hours on CPU. A GPU helps a lot.
>
> Run one training or arena container at a time. Several at once share the CPU and each
> crawls; if a run looks stuck, check `docker ps` for leftovers.

---

## Watching it play

```bash
cd realpong-game
python arena_grid8.py     # 8 live games at once, 4x2 grid, aggregate win rate
```

Read-only — it plays frozen weights and trains nothing.
