"""Result type shared by every metaheuristic (SR-BPSO, ablation variants, B2-B5)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OptResult:
    mask: np.ndarray                 # best gene mask found (bool, length N)
    fitness: float                   # F(mask), Eq. (3)
    error: float                     # E_CV(mask), Eq. (4)
    curve: list[float]               # best-so-far F after initialisation and after every iteration (T + 1 values)
    size_curve: list[int]            # ||gbest||_0 at the same points
    mean_size_curve: list[float] = field(default_factory=list)  # mean swarm subset size at the same points
    n_evals: int = 0
    extra: dict = field(default_factory=dict)


def budget(cfg: dict) -> int:
    """Maximum SR-BPSO budget P + T*P + floor(T/Delta) (Table 3)."""
    s = cfg["swarm"]
    return s["P"] + s["T"] * s["P"] + s["T"] // cfg["srbpso"]["Delta"]
