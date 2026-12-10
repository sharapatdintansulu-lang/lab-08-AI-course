from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
CHECKPOINT_VERSION = 1


class CLIError(Exception):
    """Domain or input error reported cleanly without a traceback."""


class SilentArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that raises CLIError instead of printing usage/tracebacks directly."""

    def error(self, message: str) -> None:
        raise CLIError(message)


def _encode_array(arr: np.ndarray) -> str:
    return np.ascontiguousarray(arr, dtype="<f8").tobytes().hex()


def _decode_array(hex_str: Any, shape: tuple[int, int]) -> np.ndarray:
    if not isinstance(hex_str, str):
        raise CLIError("Checkpoint array data is corrupted.")
    try:
        raw = bytes.fromhex(hex_str)
    except ValueError as exc:
        raise CLIError("Checkpoint array hex encoding is corrupted.") from exc
    expected_bytes = shape[0] * shape[1] * 8
    if len(raw) != expected_bytes:
        raise CLIError("Checkpoint array has unexpected size.")
    return np.frombuffer(raw, dtype="<f8").reshape(shape).copy()


def _parse_non_neg_int(value: str, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise CLIError(f"{name} must be an integer, got {value!r}.") from exc
    if parsed < 0:
        raise CLIError(f"{name} must be >= 0, got {parsed}.")
    return parsed


def _parse_pos_int(value: str, name: str) -> int:
    parsed = _parse_non_neg_int(value, name)
    if parsed < 1:
        raise CLIError(f"{name} must be >= 1, got {parsed}.")
    return parsed


def _parse_alpha(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise CLIError(f"--alpha must be a float, got {value!r}.") from exc
    if math.isnan(parsed) or not (0.0 < parsed <= 1.0):
        raise CLIError(f"--alpha must be in (0, 1], got {value!r}.")
    return parsed


def _parse_half_life(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise CLIError(f"--half-life must be a number or 'inf', got {value!r}.") from exc
    if math.isnan(parsed) or parsed <= 0.0:
        raise CLIError(f"--half-life must be > 0 (or inf), got {value!r}.")
    return parsed


def _parse_epsilon(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise CLIError(f"--epsilon must be a float, got {value!r}.") from exc
    if math.isnan(parsed) or not (0.0 <= parsed <= 1.0):
        raise CLIError(f"--epsilon must be in [0, 1], got {value!r}.")
    return parsed


def _serialize_float(val: float) -> float | str:
    return "inf" if math.isinf(val) else val


def _deserialize_float(val: Any, name: str) -> float:
    if val == "inf":
        return float("inf")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and not math.isnan(float(val)):
        return float(val)
    raise CLIError(f"Invalid {name} in checkpoint.")


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise CLIError(f"Checkpoint file not found: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CLIError(f"Failed to read or parse checkpoint '{path}': {exc}") from exc

    if not isinstance(data, dict):
        raise CLIError("Checkpoint root must be a JSON object.")
    if data.get("version") != CHECKPOINT_VERSION:
        raise CLIError(f"Unsupported checkpoint version: {data.get('version')!r}")

    required_keys = {
        "version",
        "fee",
        "seed",
        "alpha",
        "half_life",
        "epsilon",
        "days_trained",
        "state",
        "env_state",
        "agent_rng_state",
        "q_hex",
        "visits_hex",
    }
    missing = required_keys - data.keys()
    if missing:
        raise CLIError(f"Checkpoint missing required fields: {sorted(missing)}")

    fee = data["fee"]
    seed = data["seed"]
    days_trained = data["days_trained"]
    state = data["state"]
    if (
        type(fee) is not int
        or fee < 0
        or type(seed) is not int
        or seed < 0
        or type(days_trained) is not int
        or days_trained < 1
        or type(state) is not int
    ):
        raise CLIError("Corrupted metadata types or ranges in checkpoint.")

    alpha = _deserialize_float(data["alpha"], "alpha")
    half_life = _deserialize_float(data["half_life"], "half_life")
    epsilon = _deserialize_float(data["epsilon"], "epsilon")
    if not (0.0 < alpha <= 1.0) or half_life <= 0.0 or not (0.0 <= epsilon <= 1.0):
        raise CLIError("Corrupted hyperparameter values in checkpoint.")

    params = core.ShopParams(order_fixed_cost=fee)
    shape = (params.n_states, params.n_actions)
    if not (0 <= state < params.n_states):
        raise CLIError("Corrupted state value in checkpoint.")

    q = _decode_array(data["q_hex"], shape)
    visits = _decode_array(data["visits_hex"], shape)
    mask = core.legal_mask(params)

    if not np.all(np.isneginf(q[~mask])) or not np.all(np.isfinite(q[mask])):
        raise CLIError("Corrupted Q-table values in checkpoint.")
    if not np.all(np.isfinite(visits)) or np.any(visits < 0):
        raise CLIError("Corrupted visit counts in checkpoint.")

    env = core.InventoryEnv(params)
    try:
        env.set_state(data["env_state"])
    except ValueError as exc:
        raise CLIError(f"Corrupted environment state in checkpoint: {exc}") from exc

    agent_rng = np.random.default_rng(0)
    try:
        agent_rng.bit_generator.state = data["agent_rng_state"]
    except (TypeError, ValueError, KeyError) as exc:
        raise CLIError("Corrupted agent RNG state in checkpoint.") from exc

    return {
        "fee": fee,
        "seed": seed,
        "alpha": alpha,
        "half_life": half_life,
        "epsilon": epsilon,
        "days_trained": days_trained,
        "state": state,
        "env": env,
        "agent_rng": agent_rng,
        "q": q,
        "visits": visits,
        "params": params,
        "mask": mask,
    }


def _save_checkpoint(
    out_path: Path,
    *,
    fee: int,
    seed: int,
    alpha: float,
    half_life: float,
    epsilon: float,
    days_trained: int,
    state: int,
    env: core.InventoryEnv,
    agent_rng: np.random.Generator,
    q: np.ndarray,
    visits: np.ndarray,
) -> None:
    payload = {
        "version": CHECKPOINT_VERSION,
        "fee": fee,
        "seed": seed,
        "alpha": _serialize_float(alpha),
        "half_life": _serialize_float(half_life),
        "epsilon": _serialize_float(epsilon),
        "days_trained": days_trained,
        "state": int(state),
        "env_state": env.get_state(),
        "agent_rng_state": agent_rng.bit_generator.state,
        "q_hex": _encode_array(q),
        "visits_hex": _encode_array(visits),
    }
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(out_path)
    except OSError as exc:
        raise CLIError(f"Failed to write checkpoint to '{out_path}': {exc}") from exc


def cmd_train(args: argparse.Namespace) -> None:
    fee = _parse_non_neg_int(args.fee, "--fee")
    days = _parse_pos_int(args.days, "--days")
    seed = _parse_non_neg_int(args.seed, "--seed")
    out_path = Path(args.out)

    alpha_arg = _parse_alpha(args.alpha) if args.alpha is not None else None
    half_life_arg = _parse_half_life(args.half_life) if args.half_life is not None else None
    epsilon_arg = _parse_epsilon(args.epsilon) if args.epsilon is not None else None

    if args.resume is not None:
        ckpt = _load_checkpoint(Path(args.resume))
        if ckpt["fee"] != fee:
            raise CLIError(f"--fee ({fee}) does not match checkpoint ({ckpt['fee']}).")
        if ckpt["seed"] != seed:
            raise CLIError(f"--seed ({seed}) does not match checkpoint ({ckpt['seed']}).")
        if alpha_arg is not None and not math.isclose(alpha_arg, ckpt["alpha"], rel_tol=0.0, abs_tol=1e-12):
            raise CLIError(f"--alpha ({alpha_arg}) does not match checkpoint ({ckpt['alpha']}).")
        if half_life_arg is not None:
            both_inf = math.isinf(half_life_arg) and math.isinf(ckpt["half_life"])
            if not both_inf and not math.isclose(
                half_life_arg, ckpt["half_life"], rel_tol=0.0, abs_tol=1e-12
            ):
                raise CLIError(
                    f"--half-life ({half_life_arg}) does not match checkpoint ({ckpt['half_life']})."
                )
        if epsilon_arg is not None and not math.isclose(
            epsilon_arg, ckpt["epsilon"], rel_tol=0.0, abs_tol=1e-12
        ):
            raise CLIError(f"--epsilon ({epsilon_arg}) does not match checkpoint ({ckpt['epsilon']}).")

        alpha = ckpt["alpha"]
        half_life = ckpt["half_life"]
        epsilon = ckpt["epsilon"]
        days_trained = ckpt["days_trained"]
        state = ckpt["state"]
        env = ckpt["env"]
        agent_rng = ckpt["agent_rng"]
        q = ckpt["q"]
        visits = ckpt["visits"]
        mask = ckpt["mask"]
    else:
        alpha = alpha_arg if alpha_arg is not None else 0.5
        half_life = half_life_arg if half_life_arg is not None else 50.0
        epsilon = epsilon_arg if epsilon_arg is not None else 0.2
        days_trained = 0

        params = core.ShopParams(order_fixed_cost=fee)
        env_seed, agent_seed = np.random.SeedSequence(seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = core.InventoryEnv(params)
        mask = core.legal_mask(params)
        q = np.zeros(mask.shape, dtype=np.float64)
        q[~mask] = -np.inf
        visits = np.zeros(mask.shape, dtype=np.float64)
        state, _ = env.reset(seed=env_seed)

    for _ in range(days):
        action = int(epsilon_greedy(q, state, epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step_size = alpha / (1.0 + visits[state, action] / half_life)
        visits[state, action] += 1.0
        q_update(q, state, action, reward, next_state, step_size, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()

    days_trained += days
    _save_checkpoint(
        out_path,
        fee=fee,
        seed=seed,
        alpha=alpha,
        half_life=half_life,
        epsilon=epsilon,
        days_trained=days_trained,
        state=state,
        env=env,
        agent_rng=agent_rng,
        q=q,
        visits=visits,
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    ckpt = _load_checkpoint(Path(args.file))
    params = ckpt["params"]
    mask = ckpt["mask"]
    q = ckpt["q"]

    policy = core.greedy_policy(q, mask, "Q-learning")
    score = core.score_policy(params, policy, GAMMA)
    vi_res = core.run_value_iteration(params, GAMMA, bellman_backup)
    optimum = vi_res.score
    regret = optimum - score
    policy_orders = [int(x) for x in policy.probs.argmax(axis=1)]
    q_sha256 = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()

    output = {
        "days_trained": ckpt["days_trained"],
        "fee": ckpt["fee"],
        "seed": ckpt["seed"],
        "score": float(score),
        "optimum": float(optimum),
        "regret": float(regret),
        "policy": policy_orders,
        "q_sha256": q_sha256,
    }
    print(json.dumps(output))


def cmd_compare(args: argparse.Namespace) -> None:
    fee = _parse_non_neg_int(args.fee, "--fee")
    days = _parse_pos_int(args.days, "--days")
    n_seeds = _parse_pos_int(args.n_seeds, "--n-seeds")
    if n_seeds < 2:
        raise CLIError(f"--n-seeds must be >= 2, got {n_seeds}.")

    params = core.ShopParams(order_fixed_cost=fee)
    seeds = tuple(range(n_seeds))
    cmp = core.compare_strategies(
        params,
        GAMMA,
        backup=bellman_backup,
        choose_action=epsilon_greedy,
        update=q_update,
        q_steps=days,
        seeds=seeds,
    )

    routes = []
    for row in cmp.rows():
        routes.append(
            {
                "route": row["route"],
                "runs": int(row["runs"]),
                "regret_mean": float(cmp.optimum - float(row["score_mean"])),
                "score_sd": float(row["score_sd"]),
            }
        )

    output = {
        "fee": fee,
        "days": days,
        "n_seeds": n_seeds,
        "optimum": float(cmp.optimum),
        "routes": routes,
    }
    print(json.dumps(output))


def build_parser() -> SilentArgumentParser:
    parser = SilentArgumentParser(prog="python -m shoplearn")
    sub = parser.add_subparsers(dest="command")

    p_train = sub.add_parser("train")
    p_train.add_argument("--fee", required=True)
    p_train.add_argument("--days", required=True)
    p_train.add_argument("--seed", required=True)
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--resume", default=None)
    p_train.add_argument("--alpha", default=None)
    p_train.add_argument("--half-life", dest="half_life", default=None)
    p_train.add_argument("--epsilon", default=None)

    p_eval = sub.add_parser("evaluate")
    p_eval.add_argument("file")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--fee", required=True)
    p_cmp.add_argument("--days", required=True)
    p_cmp.add_argument("--n-seeds", dest="n_seeds", required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "train":
            cmd_train(args)
        elif args.command == "evaluate":
            cmd_evaluate(args)
        elif args.command == "compare":
            cmd_compare(args)
        else:
            raise CLIError("Expected subcommand: train, evaluate, or compare.")
    except CLIError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0