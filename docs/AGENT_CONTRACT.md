# The agent contract

How to write something that competes in the arena.

## Real Pong (`realpong-game/arena.py`)

An entry is **two files**: a `.py` with your `Agent` class, and a `.pt` with your weights.
You pass them together, joined by a colon:

```bash
python arena.py realpong.py:realpong.pt yourmodel.py:yourweights.pt
```

A bare `.pt` is rejected on purpose. Weights carry no architecture, so the arena would
have to guess what network to load them into — which is exactly the assumption this arena
refuses to make.

### The interface

```python
class Agent:
    def __init__(self, weights_path=None):
        """Build YOUR network and load the weights. Called once, before any game."""

    def reset(self):
        """Called at the start of every game. Clear frame history, recurrent state,
        anything that must not leak between games."""

    def act(self, frame) -> int:
        """frame: 80x80 float array, canonical — YOUR paddle is always on the right.
        Return 2 (UP) or 3 (DOWN). 0 (NOOP) is legal but rarely what you want."""
```

That is the whole contract. The arena calls nothing else, so within a game you may keep
whatever state you like.

### Three things that catch people out

**The frame is canonical.** You always see yourself on the right, whichever side you are
physically playing. Do not add your own side-flipping — it will double up with the
arena's and invert your policy on half the games.

**`reset()` really is per game, not per set.** A best-of-5 calls it five times. If you
stack frames for motion, clear the stack here or your first decision of each game is made
from the previous game's final position.

**Motion needs two frames.** A single 80×80 binary frame contains no velocity — the ball
is one pixel and it could be going anywhere. Every agent that works here either differences
consecutive frames or feeds both as separate channels.

### Starting points

- `submission_template.py` — a minimal working `Agent`, copy and fill in.
- `realpong.py` — the complete worked example (MLP over frame differences).
- `newfolder.py` — the CNN entry: 2 channels of 80×80, `[position, motion]`.

### Built-in opponents

No files needed; pass the name directly.

| name | what it is |
|---|---|
| `bf` | scripted ball-follower. Tracks the ball perfectly, so it never misses. |
| `random` | uniform random action. The floor. |

`bf` is the meaningful benchmark. A perfect tracker cannot be scored on by defence alone,
so beating it requires shots it cannot reach — which is why offence is trained separately
(see [TRAINING.md](TRAINING.md)).

## Atari arena (`arena_run.py`)

The Atari half makes the opposite choice: the network lives in `agent_ale.py` (`PolicyNet`),
and an entry is just a `.pt` of weights for it.

```bash
python arena_run.py --games 50                             # default: realpong.pt
python arena_run.py --opponent karpathy_pong --games 50
```

Simpler, at the cost of everyone sharing one architecture. If you want to bring your own,
that is what Real Pong is for.
