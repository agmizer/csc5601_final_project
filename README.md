# Tabular Q-Learning on FrozenLake-v1

**CSC 5601: Theory of Machine Learning Final Project** \
**Group members:** Autumn Mizer and Josh Myers

We studied tabular Q-learning, trained it on the **FrozenLake-v1** environment from `Gymnasium`, tuned the learning rate $\alpha$, and compared the results against two baselines on a held-out set of test episodes.

- **Random policy**: the floor that Q-learning has to beat.
- **Value iteration**: uses the true transition model which shows roughly the best result.

---

## Data access

This project has no dataset file to download. Reinforcement learning data are transitions the agent generates during interactions.

- **Environment:** `FrozenLake-v1` from the Gymnasium Toy Text suite, it comes with the `gymnasium` Python package. (Farama Foundation) <https://gymnasium.farama.org/environments/toy_text/frozen_lake/>
- **Configuration used:** `gym.make("FrozenLake-v1", map_name="8x8", is_slippery=True)`
  - 8x8 grid, so 64 states
  - 4 actions (0 Left, 1 Down, 2 Right, 3 Up)
  - 1 start tile, 52 frozen tiles, 10 hole tiles, and 1 goal tile
  - Reward +1 for reaching the goal and 0 otherwise with a max of 100 steps
  - `is_slippery=true` makes the agent have 1/3 chance to move in the intended direction and 1/3 chance to move in each perpendicular direction.

---

## Setup

### Requirements

- Python 3.12
- uv or pip

### Option A: uv (recommended)

- Install uv if not installed
- From the project root:

```bash
uv sync
```

### Option B: pip

- From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install gymnasium==1.4.0 numpy==2.5.5 matplotlib==3.11.2 pygame==2.6.1 ipykernel==7.4.0 ipython==9.18.1 jupyter
```

---

## How to run

Open `implementation.ipynb` and then run all cells in order. The notebook builds the environment, trains, tunes, evaluates, and saves `fig_alpha.png` and `fig_outcomes.png` into the project folder.

---

## Reproducibility

### Random seeds

| What | Seed(s) |
|---|---|
| Final training runs | Run seeds 0–4. |
| $\alpha$ sweep | Run seeds 10-12 |
| Validation episodes | Episode seeds 500,000,000-500,000,999 |
| Test episodes | Episode seeds 900,000,000-900,001,999 |
| Random-policy sparsity check | Episode seeds 123-10,122 |

### Fixed hyperparameters

| Hyperparameter | Value |
|---|---|
| Learning rate $\alpha$ | 0.1 |
| Discount factor $\gamma$ | 0.99 |
| $\epsilon$ schedule | $0.01 \le \epsilon \le 1$ (linear decay) |
| Training episodes per run | 30,000 |

---

## Adapted code

- The training loop in `implementation.ipynb` is adapted from the starter notebook we found online `FrozenLake_v1.ipynb`. We changed it to use the slippery map, add greedy exploration with linear decay, break ties randomly, handle terminated and truncated separately in the target, seed everything, and split episodes into train / validation / test.
- The value-iteration baseline and the exact success-probability calculation were written by our group, using the transition table that Gymnasium exposes as `env.unwrapped.P`.

---

## Contributions

This list provides a summary of the pieces that we both worked on, points 1, 2, and 6 are not relevant to actual work being completed and therefore aren't on here.

- **Autumn Mizer:**
  - 3: did expected work on slideshow.
  - 4: C, D, E
  - 5: C, D, E
- **Josh Myers:**
  - 3: did expected work on slideshow.
  - 4: A, B
  - 5: A, B, E