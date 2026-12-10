from __future__ import annotations

import numpy as np


def bellman_backup(
    p_next: np.ndarray,
    reward: np.ndarray,
    mask: np.ndarray,
    v: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2] (shape: states x actions)."""
    return reward + gamma * (p_next @ v).T


def epsilon_greedy(
    q: np.ndarray,
    state: int,
    epsilon: float,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Choose a legal action using epsilon-greedy."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(
    q: np.ndarray,
    state: int,
    action: int,
    reward: float,
    next_state: int,
    alpha: float,
    gamma: float,
    mask: np.ndarray,
) -> None:
    """In-place tabular Q-learning update."""
    target = reward + gamma * np.max(q[next_state, mask[next_state]])
    q[state, action] += alpha * (target - q[state, action])