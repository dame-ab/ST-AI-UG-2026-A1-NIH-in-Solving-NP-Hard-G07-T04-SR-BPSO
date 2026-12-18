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
    group: str = "main"        # "main" | "ablation" | "sparsity" (4-row sparsity ablation, D11)
    fitness: dict = field(default_factory=dict)   # overrides of cfg["fitness"] for this method only

    def resolve(self):
        """Import and return the function named by ``target``."""
        module, func = self.target.split(":")
        return getattr(importlib.import_module(module), func)


METHODS: dict[str, Method] = {}


def register(method: Method) -> None:
    """Add a method to the registry (a later registration with the same name replaces it)."""
    METHODS[method.name] = method


# ---- proposed method ------------------------------------------------------------------------
register(Method("srbpso", "metaheuristic", "srbpso.engine:sr_bpso", "SR-BPSO"))
# ---- baselines (B1-B5) ----------------------------------------------------------------------
register(Method("lasso", "selector", "baselines.lasso:run_lasso_fold", "Lasso"))
register(Method("random_search", "metaheuristic", "baselines.random_search:random_search", "Random Search"))
register(Method("bpso", "metaheuristic", "baselines.bpso:bpso", "BPSO"))
register(Method("bgwo", "metaheuristic", "baselines.bgwo:bgwo", "BGWO"))
register(Method("f500_bpso", "metaheuristic", "baselines.bpso:f500_bpso", "F-500+BPSO"))
# ---- Phase 2 baselines (revision R4), all under the K_max cap (D8) ------------------------------
register(Method("elastic_net", "selector", "baselines.elastic_net:run_elastic_net_fold", "Elastic Net"))
register(Method("mrmr", "selector", "baselines.mrmr:run_mrmr_fold", "mRMR + 3-NN"))
register(Method("sahu2026", "metaheuristic", "baselines.sahu2026:sahu2026", "mRMR-BLO (Sahu 2026)"))
# ---- 4-row sparsity ablation (D11): BPSO with no size pressure at all (alpha = 1) --------------
register(Method("bpso_unrepaired", "metaheuristic", "baselines.bpso:bpso", "Unrepaired BPSO",
                group="sparsity", fitness={"alpha": 1.0}))
# ---- ablation variants (RQ3): exactly one operator switched off ----------------------------
for _vid, _kw, _lab in [
    ("V1", {"seeding": False}, "V1: w/o relevance seeding"),
    ("V2", {"time_varying": False}, "V2: w/o time-varying transfer"),
    ("V3", {"repair": False}, "V3: w/o sparsity repair"),
    ("V4", {"redundancy": False}, "V4: w/o redundancy phase"),
    ("V5", {"mutation": False}, "V5: w/o stagnation mutation"),
    # Phase 2 (campaign v2): flip-bias ablation and the two optional nature-inspired hybrids
    ("V6", {"biased_flip": False}, "V6: w/o relevance-biased flips"),
    ("H1", {"hybrid": "ga"}, "H1: + GA uniform crossover"),
    ("H2", {"hybrid": "ssa"}, "H2: + SSA leader chain"),
]:
    register(Method(f"srbpso_{_vid}", "metaheuristic", "srbpso.engine:sr_bpso", _lab, kwargs=_kw, group="ablation"))


def get(name: str) -> Method:
    """Look up a registered method by name; raises KeyError listing the valid names."""
    try:
        return METHODS[name]
    except KeyError:
        raise KeyError(f"unknown method {name!r}; registered: {sorted(METHODS)}") from None
