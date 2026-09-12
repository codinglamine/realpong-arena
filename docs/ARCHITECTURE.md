# Architecture

## Why there are two arenas

They test different things, and neither one subsumes the other.

**The Atari arena** plays real Atari 2600 Pong through the ALE. It is the honest
benchmark: the same environment the literature uses, with all of its awkwardness —
RGB frames, a serve action, sticky-action quirks, and an emulator that only runs
two-player through a fork with no Windows wheel. If an agent works here, it works on
the real problem.

**Real Pong** (`realpong-game/`) is a Pong written from scratch. It exists because the
Atari half is expensive to iterate on: Docker, ROMs, ~4× the frames per decision, and a
2-hour experiment before you know whether an idea was any good. `PongSym` runs anywhere
Python and torch do, and is fast enough to train against in minutes.

It is not a toy stand-in, though. It fixes something the Atari version cannot: **the two
paddles are genuinely interchangeable.**

## Symmetry, and why it matters

In Atari Pong the left and right paddles have different starting conditions, so the side
an agent plays changes its score independently of skill. The Atari arena works around
this by alternating sides every game and summing points.

`PongSym` removes the problem instead. The field is symmetric by construction, and the
observation is **canonical**: every agent is shown the board as if its own paddle were on
the right. Swapping sides is a no-op. An agent cannot be flattered or punished by the
side it draws, and there is no side-alternation bookkeeping to get wrong.

| | Atari `pong_v3` | `PongSym` |
|---|---|---|
| Symmetric | no — mitigated by alternating sides | yes, by construction |
| Observation | 210×160 RGB → preprocessed 80×80 | 80×80 binary, canonical |
| Actions | `1` FIRE (serve), `2` UP, `3` DOWN | `2` UP, `3` DOWN, `0` NOOP |
| Serve | explicit `FIRE` required, or the game degenerates | automatic, seeded |
| Speed | slow (emulator) | fast (numpy) |
| Setup | Docker + ROMs | `pip install` |

## The agent contract, and why it differs

The two halves make opposite choices about who owns the network.

The **Atari arena** ships one `PolicyNet` in `agent_ale.py`, and an entry is just a `.pt`
of weights. Simple, but it means every competitor must use the same architecture.

**Real Pong is architecture-agnostic.** `arena.py` never imports a network. An entry is
*two* files — `yourmodel.py:yourweights.pt` — and the `.py` brings its own class. An MLP,
a CNN, or something with no learned parameters at all can enter on equal terms. A bare
`.pt` is rejected, because weights without their architecture are meaningless.

See [AGENT_CONTRACT.md](AGENT_CONTRACT.md) for the interface.

## How a frame becomes an action

```
PongSym.step()
   └─ 80×80 binary frame, canonical (your paddle on the right)
        └─ Agent.act(frame) -> 2 (UP) | 3 (DOWN)
             └─ your code: features/preprocessing, forward pass, sampling or argmax
```

`Agent.reset()` is called at the start of every game, which is where recurrent state or
frame history must be cleared. The arena calls nothing else, so an agent is free to be
stateful between steps within a game.

## What the models learned, in order

The checkpoint history is a record of four things that did not work and why:

1. **MLP over frame differences** (Karpathy's "Pong from pixels"). Plateaued. A fully
   connected net has to learn every pixel position independently, and a 1-pixel ball is
   hard to localise that way.
2. **CNN over 2 channels** — `[current frame, current − previous]`, i.e. position and
   motion (`newfolder.py`). Shared spatial filters find the ball anywhere on the board.
   This is what got past the plateau.
3. **REINFORCE → PPO.** Vanilla policy gradient peaked and then *regressed*: high-variance
   updates walked the policy back off its best. PPO's clipped objective bounds how far one
   update can move the policy, so gains stick (`train_ppo.py`).
4. **Defence first, then offence.** Behaviour-cloning the ideal ball-tracker gives a
   perfect-defence floor that draws the unbeatable scripted opponent 0–0 and beats anything
   that misses (`bc_pretrain.py`). Offence is then fine-tuned on top, KL-anchored to that
   frozen clone so it cannot forget how to defend (`offense_finetune.py`).

See [TRAINING.md](TRAINING.md) for how to run each.
