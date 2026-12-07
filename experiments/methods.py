"""Registry of every compared method.

kind "selector":      fn(X_tr, y_tr, X_te, y_te, inner_folds, n_classes, seed, cfg) -> fold record
kind "metaheuristic": fn(fitness, ctx, rng, cfg, **kwargs) -> common.optim.OptResult
                      The runner builds the shared WrapperFitness, times the search, then trains
                      3-NN on D_tr restricted to the returned genes and tests once on D_te.

Targets are "module:function" strings resolved lazily, so a method that is not yet implemented
does not break the others. Ablation variants are the same engine with one operator switched off
through ``kwargs``.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Method:
    name: str
    kind: str                  # "selector" | "metaheuristic"
    target: str                # "module:function"
    label: str                 # name used in tables and figures
    kwargs: dict = field(default_factory=dict)
    group: str = "main"        # "main" | "ablation"

    def resolve(self):
        module, func = self.target.split(":")
        return getattr(importlib.import_module(module), func)


METHODS: dict[str, Method] = {}


def register(method: Method) -> None:
    METHODS[method.name] = method


# ---- baselines ------------------------------------------------------------------------------
register(Method("lasso", "selector", "baselines.lasso:run_lasso_fold", "Lasso"))
register(Method("random_search", "metaheuristic", "baselines.random_search:random_search", "Random Search"))
# Step 2 (registered once implemented): B3 bpso, B4 bgwo, B5 f500_bpso
# ---- proposed method and ablation variants (step 2) ----------------------------------------
# register(Method("srbpso", "metaheuristic", "srbpso.engine:sr_bpso", "SR-BPSO"))
# register(Method("srbpso_V1", ..., kwargs={"seeding": False}, group="ablation")) ... V5


def get(name: str) -> Method:
    try:
        return METHODS[name]
    except KeyError:
        raise KeyError(f"unknown method {name!r}; registered: {sorted(METHODS)}") from None
