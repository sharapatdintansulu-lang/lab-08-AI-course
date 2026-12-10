from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *args],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_core_learner_checks() -> None:
    core.check_bellman_backup(bellman_backup)
    core.check_q_learning(epsilon_greedy, q_update)


def test_epsilon_greedy_respects_legal_mask() -> None:
    q = np.array([[100.0, 1.0, 2.0]], dtype=np.float64)
    mask = np.array([[False, True, True]], dtype=bool)
    rng = np.random.default_rng(42)
    for eps in (0.0, 0.5, 1.0):
        for _ in range(30):
            act = epsilon_greedy(q, 0, eps, mask, rng)
            assert act in (1, 2)


def test_train_evaluate_and_resume_equivalence(tmp_path: Path) -> None:
    full_ckpt = tmp_path / "full.json"
    part_ckpt = tmp_path / "part.json"

    res_full = run_cli(
        "train", "--fee", "0", "--days", "1000", "--seed", "7", "--out", str(full_ckpt)
    )
    assert res_full.returncode == 0, res_full.stderr

    res_p1 = run_cli(
        "train", "--fee", "0", "--days", "400", "--seed", "7", "--out", str(part_ckpt)
    )
    assert res_p1.returncode == 0, res_p1.stderr

    res_p2 = run_cli(
        "train",
        "--fee",
        "0",
        "--days",
        "600",
        "--seed",
        "7",
        "--resume",
        str(part_ckpt),
        "--out",
        str(part_ckpt),
    )
    assert res_p2.returncode == 0, res_p2.stderr

    eval_full = run_cli("evaluate", str(full_ckpt))
    eval_part = run_cli("evaluate", str(part_ckpt))
    assert eval_full.returncode == 0, eval_full.stderr
    assert eval_part.returncode == 0, eval_part.stderr

    data_full = json.loads(eval_full.stdout)
    data_part = json.loads(eval_part.stdout)
    assert data_full["days_trained"] == 1000
    assert data_part["days_trained"] == 1000
    assert data_full["q_sha256"] == data_part["q_sha256"]
    assert data_full["score"] == pytest.approx(data_part["score"])


def test_compare_output_schema() -> None:
    res = run_cli("compare", "--fee", "200", "--days", "500", "--n-seeds", "2")
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["fee"] == 200
    assert payload["days"] == 500
    assert payload["n_seeds"] == 2
    assert len(payload["routes"]) == 3


@pytest.mark.parametrize(
    "bad_args",
    [
        ["train", "--fee", "-1", "--days", "10", "--seed", "0", "--out", "x.json"],
        ["train", "--fee", "0", "--days", "0", "--seed", "0", "--out", "x.json"],
        ["train", "--fee", "0", "--days", "10", "--seed", "0", "--alpha", "0", "--out", "x.json"],
        ["train", "--fee", "0", "--days", "10", "--seed", "0", "--epsilon", "1.5", "--out", "x.json"],
        ["evaluate", "nonexistent_checkpoint.json"],
        ["compare", "--fee", "0", "--days", "100", "--n-seeds", "1"],
    ],
)
def test_cli_invalid_inputs_exit_nonzero_cleanly(bad_args: list[str]) -> None:
    res = run_cli(*bad_args)
    assert res.returncode != 0
    assert "Traceback" not in res.stderr
    assert res.stderr.strip() != ""


def test_corrupted_checkpoint_and_mismatched_resume(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    res_bad = run_cli("evaluate", str(bad_file))
    assert res_bad.returncode != 0
    assert "Traceback" not in res_bad.stderr

    ckpt = tmp_path / "valid.json"
    assert run_cli("train", "--fee", "0", "--days", "50", "--seed", "1", "--out", str(ckpt)).returncode == 0
    res_mismatch = run_cli(
        "train",
        "--fee",
        "200",
        "--days",
        "50",
        "--seed",
        "1",
        "--resume",
        str(ckpt),
        "--out",
        str(ckpt),
    )
    assert res_mismatch.returncode != 0
    assert "Traceback" not in res_mismatch.stderr