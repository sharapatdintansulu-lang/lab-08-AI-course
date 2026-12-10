# shoplearn

A command-line reinforcement learning package for the shop inventory MDP (`lab08_core.py`), supporting tabular Q-learning with bit-exact checkpoint resumption, policy evaluation against exact Value Iteration, and multi-seed strategy comparison.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## CLI Usage

### 1. Train a Q-learning agent and save a checkpoint
```bash
python -m shoplearn train --fee 0 --days 50000 --seed 0 --out ckpt.json
```
Optional hyperparameters: `--alpha` (default `0.5`), `--half-life` (default `50.0`, or `inf`), `--epsilon` (default `0.2`).

### 2. Resume training bit-exactly from a checkpoint
```bash
python -m shoplearn train --fee 0 --days 25000 --seed 0 --out part1.json
python -m shoplearn train --fee 0 --days 25000 --seed 0 --resume part1.json --out part2.json
```

### 3. Evaluate a saved checkpoint
```bash
python -m shoplearn evaluate ckpt.json
```
Prints a single JSON line with `days_trained`, `fee`, `seed`, `score`, `optimum`, `regret`, `policy`, and `q_sha256`.

### 4. Compare learning routes across multiple seeds
```bash
python -m shoplearn compare --fee 200 --days 20000 --n-seeds 5
```

## Running Tests

```bash
pytest -v
``` 