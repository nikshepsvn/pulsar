"""Shared helpers for the LGM experiments: paths, seeded splits, ridge fits, result files."""
import json
import os
from pathlib import Path

import numpy as np

# Data lives outside the repo; set LGM_DATA, or put it in experiments/lgm/data/.
DATA = Path(os.environ.get("LGM_DATA", Path(__file__).parent / "data"))
RESULTS = Path(__file__).parent / "results"


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def split_people(ids: np.ndarray, test_share: float, seed: int) -> tuple[set, set]:
    """Unseen-person split: test people contribute nothing to the shared model."""
    shuffled = rng(seed).permutation(np.unique(ids))
    cut = int(len(shuffled) * (1 - test_share))
    return set(shuffled[:cut]), set(shuffled[cut:])


def ridge(x: np.ndarray, y: np.ndarray, lam: float, prior: np.ndarray | None = None) -> np.ndarray:
    """Least squares shrunk toward `prior` (zero by default); the personal-vector fit."""
    d = x.shape[1]
    p = np.zeros(d) if prior is None else prior
    return p + np.linalg.solve(x.T @ x + lam * np.eye(d), x.T @ (y - x @ p))


def save(name: str, payload: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path
