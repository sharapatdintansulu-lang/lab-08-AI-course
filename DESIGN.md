# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Q-table (`q_hex`) | Saved in checkpoint | Represents all learned action-value estimates across training steps; cannot be reconstructed without re-running training. |
| State-action visit counts (`visits_hex`) | Saved in checkpoint | Required to continue the exact decaying learning-rate schedule $\alpha / (1 + N(s,a)/\text{half\_life})$ on `--resume`. |
| Current MDP state (`state`) & `env_state` | Saved in checkpoint | Preserves the exact inventory level and internal NumPy RNG bit-generator state of `InventoryEnv` so future demand transitions match an uninterrupted run. |
| Agent exploration RNG (`agent_rng_state`) | Saved in checkpoint | Preserves the exact `PCG64` bit-generator state for `epsilon_greedy` action selection. |
| Hyperparameters (`fee`, `seed`, `alpha`, `half_life`, `epsilon`, `days_trained`) | Saved in checkpoint | Identifies the experiment configuration, validates compatibility on `--resume`, and tracks cumulative training days. |
| Legal action mask (`legal_mask`) | Recomputed | Deterministic boolean matrix derived directly from `ShopParams(order_fixed_cost=fee)` in $O(|S||A|)$ time. |
| Greedy policy, exact policy score, Value Iteration optimum, regret, and `q_sha256` | Recomputed during `evaluate` | Fast exact dynamic programming calculations (~1 ms) from `ShopParams` and `q`; storing them would duplicate derived outputs. |

**Why not replay from `(fee, seed, days)` instead of saving state?**
Replaying from scratch turns every incremental `--resume` step into $O(\text{total\_days})$ work instead of $O(\text{new\_days})$ work—if a user resumes 100 times in 1,000-day increments, replay performs $50\times$ redundant simulation steps. Replay also silently breaks if the Python/NumPy RNG stream implementation changes across library versions or if `evaluate` is run on a machine where only the checkpoint artifact is shipped.

## 2. Tools and storage

- **Checkpoint format:** Chose **UTF-8 JSON with little-endian IEEE-754 hex-encoded arrays (`<f8`) and atomic `.tmp` + `os.replace` writes**, rather than `pickle`. JSON is human-inspectable, safe against arbitrary code execution on untrusted files, and hex-encoding `<f8` bytes guarantees bit-exact round-trips (including `-inf` for illegal actions and exact `q_sha256` hashes) without floating-point text rounding.
- **Command line library:** Chose **`argparse` (standard library) subclassed to raise `CLIError`**, rather than `click` or `typer`. Zero external runtime dependencies beyond `numpy`, full control over exit codes (`!= 0`), and clean single-line error messages on `stderr` with no tracebacks.
- **Test tool:** Chose **`pytest`**, rather than `unittest`. Concise assertions, `tmp_path` fixtures for isolated checkpoint I/O tests, and `@pytest.mark.parametrize` for testing invalid CLI flags cleanly.
- **Dependency pinning:** Chose **`requirements.txt` with exact `==` pins** (`numpy==2.5.5`, `pytest==9.2.0`), rather than unpinned package names or `pyproject.toml` ranges. Ensures local runs and GitHub Actions CI execute against identical versions.
- **CI:** Chose **GitHub Actions (`.github/workflows/ci.yml`) on `push` and `pull_request`**, rather than manual pre-push checks alone. Automatically verifies on a clean Linux container (`ubuntu-latest`, Python 3.12) that dependencies install and all `pytest` tests pass.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Negative `--fee`, non-positive `--days`, `--alpha` outside `(0, 1]`, `--epsilon` outside `[0, 1]`, or `--n-seeds < 2` | Rejects input during argument validation, prints `Error: ...` to `stderr` without a traceback, and exits with code `1`. | `test_cli_invalid_inputs_exit_nonzero_cleanly` |
| Missing checkpoint file passed to `evaluate` or `--resume` | Checks `Path.is_file()`, prints `Error: Checkpoint file not found: ...` to `stderr`, and exits with code `1`. | `test_cli_invalid_inputs_exit_nonzero_cleanly` |
| Malformed JSON or corrupted checkpoint fields/shapes | Catches `JSONDecodeError` and schema/range validation errors, prints `Error: ...` to `stderr`, and exits with code `1`. | `test_corrupted_checkpoint_and_mismatched_resume` |
| Mismatched `--fee`, `--seed`, or hyperparameters on `--resume` | Compares CLI flags against checkpoint metadata, prints `Error: ... does not match checkpoint ...` to `stderr`, and exits with code `1`. | `test_corrupted_checkpoint_and_mismatched_resume` |

**One failure not handled:** The program does not acquire an advisory file lock (`fcntl.flock` / `msvcrt.locking`) when two concurrent `train` processes write to the same `--out` path simultaneously. While atomic rename prevents half-written JSON files, the later process will silently overwrite the earlier process's checkpoint; handling this would require a cross-platform lockfile (`filelock`) around the read-train-write cycle.

## 4. AI-use declaration

I used an AI assistant  during this lab for refactoring my Lab 07 tabular RL functions (`bellman_backup`, `epsilon_greedy`, `q_update`) into the `shoplearn` CLI package structure, designing the JSON checkpoint serialization (`shoplearn/cli.py`), writing the `pytest` regression suite (`tests/test_shoplearn.py`) and GitHub Actions workflow (`.github/workflows/ci.yml`), and drafting `README.md` and `DESIGN.md`. All code and tests were executed, debugged (including fixing legal-action `argmax` masking and `compare_strategies` keyword arguments), and verified locally against `lab08_core.py` (producing e.g. `score = 8316.01`, `optimum = 8460.22`, `regret = 144.21` at `fee=0, days=50000, seed=0`).