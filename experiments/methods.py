"""Registry of every compared method.

kind "selector":      fn(X_tr, y_tr, X_te, y_te, inner_folds, n_classes, seed, cfg) -> fold record
kind "metaheuristic": fn(fitness, ctx, rng, cfg, **kwargs) -> common.optim.OptResult
                      The runner builds the shared WrapperFitness, times the search, then trains
                      3-NN on D_tr restricted to the returned genes and tests once on D_te.

Targets are "module:function" strings resolved lazily, so a method that is not yet implemented
does not break the others. Ablation variants are the same engine with one operator switched off
through ``kwargs``.

Campaign v3 (PREREGISTRATION_v3.md)
-----------------------------------
A method may override the ``fitness``, ``srbpso`` and ``cv`` sections of the config file. The merged
dictionary (``effective_config``) is the ``cfg`` every method receives, and it is logged in every run.
New methods have group "exp"; group "main" is the frozen v2 row set and never grows.

Interface of the plug-in modules (PLUGINS below). A module baselines/<name>.py is registered as
soon as the file exists; nothing else has to be edited. It must define

    SETTINGS: dict     JSON-serialisable settings of the method; they reach the function as
                       cfg["<name>"] and are logged in ``effective_config``
    run_<name>_fold    for svm_rfe, stability_selection, rf_importance (kind "selector"), or
    <name>             for masa_pso, en_nsga2 (kind "metaheuristic")

selector:      run_<name>_fold(X_tr, y_tr, X_te, y_te, inner_folds, n_classes, seed, cfg) -> dict
    ``inner_folds``: list of (train_idx, val_idx) relative to X_tr (repeat 1, seed q);
    ``seed`` = 100 q + f. Return the same keys as baselines/mrmr.py:run_mrmr_fold: test_acc,
    test_bacc, n_selected, selected (sorted ints), y_test, y_pred, inner_cv_bacc, K_grid.
metaheuristic: <name>(fitness, ctx, rng, cfg) -> common.optim.OptResult
    ``ctx``: X_tr, y_tr, n_classes, q, f, seed, inner (repeat-1 folds, as above), dataset (name).
    ``rng`` = numpy default_rng(seed). The test fold is not reachable. ``mask`` is a bool array of
    length ctx.X_tr.shape[1]; the runner trains the final 3-NN on it and scores the test fold.
    ``fitness.fold_errors(mask)`` gives the balanced 3-NN error of each inner fold and does not count
    as an evaluation: put the number of evaluations of the method in OptResult.n_evals.
On the RNA-seq cohorts X_tr holds only the genes that pass the filter of the fold; the runner maps
``selected`` back to the full gene list, so do not log other gene indices.
"""
from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Method:
    name: str
    kind: str                  # "selector" | "metaheuristic"
    target: str                # "module:function"
    label: str                 # name used in tables and figures
    kwargs: dict = field(default_factory=dict)
    group: str = "main"        # "main" | "ablation" | "sparsity" (4-row sparsity ablation, D11) | "exp" (v3)
    fitness: dict = field(default_factory=dict)   # overrides of cfg["fitness"] for this method only
    srbpso: dict = field(default_factory=dict)    # overrides of cfg["srbpso"]
    cv: dict = field(default_factory=dict)        # overrides of cfg["cv"]
    has_settings: bool = False                    # the module's SETTINGS become cfg[name]

    def resolve(self):
        """Import and return the function named by ``target``."""
        module, func = self.target.split(":")
        return getattr(importlib.import_module(module), func)

    def effective_config(self, cfg: dict) -> dict:
        """The config file merged with the overrides of this method; ``cfg`` is not modified."""
        merged = {k: {**cfg.get(k, {}), **getattr(self, k)} for k in ("fitness", "srbpso", "cv")}
        if self.has_settings:
            merged[self.name] = dict(importlib.import_module(self.target.split(":")[0]).SETTINGS)
        return {**cfg, **merged}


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

# ---- campaign v3: revised objective (Sections 1, 2 and 8) ---------------------------------------
_V3_FITNESS = {"alpha": 0.9, "loss": "brier", "size_norm": "K_max"}
_V3_CV = {"K_in_repeats": 3}
_V3A = {"final": "consensus", "prior_scope": "inner_folds"}
_V3B = {**_V3A, "search_pool": {"by": "relieff_inner", "M": 500}}


def _v3(name: str, target: str, label: str, srbpso: dict | None = None) -> None:
    register(Method(name, "metaheuristic", target, label, group="exp", fitness=_V3_FITNESS,
                    srbpso=srbpso or {}, cv=_V3_CV))


_v3("srbpso_v3a", "srbpso.engine:sr_bpso", "SR-BPSO v3-A", _V3A)
_v3("srbpso_v3b", "srbpso.engine:sr_bpso", "SR-BPSO v3-B", _V3B)
_v3("random_search_v3", "baselines.random_search:random_search", "Random Search (v3 objective)")
_v3("f500_bpso_v3", "baselines.bpso:f500_bpso", "F-500+BPSO (v3 objective)")
_v3("sahu2026_v3", "baselines.sahu2026:sahu2026", "mRMR-BLO (v3 objective)")
# ---- Study 2: where the prior is computed (Section 3), v2 objective -----------------------------
for _name, _sp, _lab in [
    ("srbpso_ipk", {"prior_scope": "per_fold_swarms"}, "SR-BPSO, one sub-swarm per inner fold"),
    ("srbpso_ip", {"prior_scope": "inner_folds"}, "SR-BPSO, mean inner-fold prior"),
    ("srbpso_ipx", {"prior_scope": "holdout", "prior_holdout_frac": 0.2}, "SR-BPSO, hold-out prior"),
    ("srbpso_ipx_ctl", {"prior_scope": "holdout_ctl", "prior_holdout_frac": 0.2}, "SR-BPSO, hold-out control"),
]:
    register(Method(_name, "metaheuristic", "srbpso.engine:sr_bpso", _lab, group="exp", srbpso=_sp))
# ---- Study 4: tight gene budget (Section 8), five arms per base and K ---------------------------
STUDY4_K = (10, 20)
_STUDY4_ARMS = [           # suffix, engine switches, srbpso overrides, fitness overrides, label
    ("", {}, {}, {}, "full repair"),
    ("_V4", {"redundancy": False}, {}, {}, "relevance only"),
    ("_rt", {}, {"repair": "random_truncation"}, {}, "random truncation"),
    ("_soft", {"repair": False}, {}, {"budget_penalty": 1.0}, "soft penalty"),
    ("_V5", {"mutation": False}, {}, {}, "no mutation"),
]


def study4_arms(base: str) -> list[str]:
    """Names of the ten Study 4 arms of a base method."""
    return [f"{base}_K{K}u{arm[0]}" for K in STUDY4_K for arm in _STUDY4_ARMS]


for _base in ("srbpso_v3a", "srbpso_v3b", "srbpso_ipk"):
    _b = METHODS[_base]
    for _K in STUDY4_K:
        for _suffix, _kw, _sp, _fit, _lab in _STUDY4_ARMS:
            register(Method(f"{_base}_K{_K}u{_suffix}", _b.kind, _b.target, f"{_b.label}, K={_K}, {_lab}",
                            kwargs={"seeding": False, **_kw}, group="exp", fitness={**_b.fitness, **_fit},
                            srbpso={**_b.srbpso, "K_max": _K, "init_p": 0.5, **_sp}, cv=_b.cv))
# ---- Studies 3b and 5: plug-in modules (interface in the module docstring) ----------------------
PLUGINS = [("svm_rfe", "selector", "SVM-RFE + 3-NN"),
           ("stability_selection", "selector", "Stability selection + 3-NN"),
           ("rf_importance", "selector", "RF importance + 3-NN"),
           ("masa_pso", "metaheuristic", "MASA-PSO"),
           ("en_nsga2", "metaheuristic", "EN-NSGA-II")]
for _name, _kind, _lab in PLUGINS:
    if (Path(__file__).resolve().parent.parent / "baselines" / f"{_name}.py").exists():
        _func = f"run_{_name}_fold" if _kind == "selector" else _name
        register(Method(_name, _kind, f"baselines.{_name}:{_func}", _lab, group="exp", has_settings=True))


# ---- what runs where: one word per campaign step ------------------------------------------------
V2_DATASETS = ("colon", "ALLAML", "GLIOMA", "lung", "Prostate_GE", "GLI_85", "CLL_SUB_111")
RNASEQ = ("TCGA_STAD", "TCGA_UCEC")
_V2_ON_NEW_DATA = ("srbpso", "random_search", "f500_bpso", "mrmr", "sahu2026", "lasso")
_STUDY2 = ("srbpso_ipk", "srbpso_ip", "srbpso_ipx", "srbpso_ipx_ctl")
_V3_BASELINES = ("random_search_v3", "f500_bpso_v3", "sahu2026_v3")
_REF = {"go_a": "srbpso_v3a", "go_b": "srbpso_v3b", "nogo": "srbpso_ipk"}
# campaign group -> defaults of the command line; explicit options win
CAMPAIGN_GROUPS = {
    "pilot": {"config": "configs/v3.json", "datasets": ["colon", "GLI_85"], "runs": "31-35",
              "log_dir": "results/logs_v3_pilot/v3"},
    "pilot_v2ref": {"config": "configs/default.json", "datasets": ["colon", "GLI_85"], "runs": "31-35",
                    "log_dir": "results/logs_v3_pilot/v2ref"},
    **{g: {"config": "configs/v3.json"} for g in ("always", "go_a", "go_b", "nogo")},
}


def group_key(word: str) -> str:
    """Spelling of a group on the command line: GO-A, go-a and go_a are the same; NO-GO is nogo."""
    key = word.lower().replace("-", "_")
    return "nogo" if key == "no_go" else key


def campaign_methods(group: str, dataset: str) -> list[str]:
    """Methods that a campaign group runs on one dataset (PREREGISTRATION_v3.md, Sections 5, 6, 8, 10).

    "always" is everything that runs whatever the pilot shows, so it can start before the pilot ends.
    "go_a", "go_b" and "nogo" are "always" plus what that decision adds. The v2 methods run only on
    the new datasets, because their v2 logs are reused on the seven old ones; Study 4 runs only on the
    microarray datasets. The list also names methods whose module is still missing (they are not in
    METHODS), so that the runner and analysis/progress.py can report them; nothing is dropped here.
    """
    if group == "pilot":
        names = ["srbpso_v3a", "srbpso_v3b", "mrmr"]
    elif group == "pilot_v2ref":
        names = ["srbpso", "mrmr"]
    else:
        names = [] if dataset in V2_DATASETS else list(_V2_ON_NEW_DATA)
        names += [*_STUDY2, *(p[0] for p in PLUGINS)]
        if group != "always":
            ref = _REF[group]
            names += [] if ref in names else [ref, *_V3_BASELINES]
            names += [] if dataset in RNASEQ else study4_arms(ref)
    return names


def get(name: str) -> Method:
    """Look up a registered method by name; raises KeyError listing the valid names."""
    try:
        return METHODS[name]
    except KeyError:
        raise KeyError(f"unknown method {name!r}; registered: {sorted(METHODS)}") from None


def _differences(a, b, path: str = "") -> list[str]:
    """Dotted names of the entries that differ between two nested dictionaries."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [x for k in sorted({*a, *b}) for x in _differences(a.get(k), b.get(k), f"{path}.{k}".lstrip("."))]
    return [] if a == b else [path]


def config_problem(log: dict, cfg: dict) -> str | None:
    """None if a run log was made with the settings that ``cfg`` and the registry give its method now.

    Compared are ``effective_config``, except for the comment, and the engine switches ``kwargs``.
    """
    name = log.get("method")
    if name not in METHODS:
        return f"method {name!r} is not registered in experiments/methods.py"
    if not isinstance(log.get("effective_config"), dict):
        return "effective_config is missing"
    method = METHODS[name]
    now = json.loads(json.dumps({"effective_config": method.effective_config(cfg), "kwargs": method.kwargs}))
    then = {"effective_config": log["effective_config"], "kwargs": log.get("kwargs")}
    for side in (now, then):
        side["effective_config"] = {k: v for k, v in side["effective_config"].items() if k != "_comment"}
    found = [d.removeprefix("effective_config.") for d in _differences(now, then)]
    return f"the settings differ from the current ones in {', '.join(found[:5])}" if found else None
