"""Named IMN→OSM mapping strategies for diagnostics / optional pipeline flags.

Default remains ``legacy`` (production ``map_imn_to_osm_core``).

``samp_all_k90`` is production code in ``src.spatial.map_imn_strategies`` and does
not depend on ``diagnose_scripts``.

Other non-legacy strategy names still dispatch to the diagnostic experimental
mapper under ``diagnose_scripts/`` and must be selected explicitly.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

# Strategies used in the sampling / adaptive diagnostic loops.
MAPPING_STRATEGY_CHOICES = (
    "legacy",
    "adapt_bad_err_0.5",
    "adapt_hf_or_uncertain",
    "samp_act_k90",
    "samp_all_k90",
    "spatially_balanced_k90",
)

# Production strategies implemented under src/spatial/map_imn_strategies.py.
PRODUCTION_STRATEGIES = frozenset({"samp_all_k90"})

_EXPERIMENTAL_KWARGS: Dict[str, Dict[str, Any]] = {
    "adapt_bad_err_0.5": {
        "variant_mode": "uc_custom",
        "decision_policy": "geometry",
        "hw_mode": "legacy",
        "hw_policy": "legacy",
        "adaptive_widen": "bad_error",
        "adaptive_base_keep": 30,
        "adaptive_wide_keep": 90,
        "adaptive_error_threshold": 0.5,
    },
    "adapt_hf_or_uncertain": {
        "variant_mode": "uc_custom",
        "decision_policy": "geometry",
        "hw_mode": "legacy",
        "hw_policy": "legacy",
        "adaptive_widen": "importance_or_uncertain",
        "adaptive_base_keep": 30,
        "adaptive_wide_keep": 90,
        "adaptive_error_threshold": 0.5,
        "adaptive_tie_rel": 0.05,
    },
    "samp_act_k90": {
        "variant_mode": "uc_custom",
        "decision_policy": "geometry",
        "hw_mode": "legacy",
        "hw_policy": "legacy",
        "remaining_keep_n": 90,
        "remaining_sample_n": 270,
        "wide_scope": "activity",
    },
    # Activity-compatible PPS with target-grid spatial balancing; geometry-only final pick.
    # No center weighting, fingerprints, hard bins, or UC reranking.
    "spatially_balanced_k90": {
        "variant_mode": "uc_custom",
        "decision_policy": "geometry",
        "hw_mode": "legacy",
        "hw_policy": "legacy",
        "remaining_keep_n": 90,
        "remaining_sample_n": 270,
        "wide_scope": "all",
        "context_sampling_mode": "prob_spatially_balanced_random",
    },
}

PathLike = Union[str, Path]


def strategy_needs_context_sampling(mapping_strategy: Optional[str]) -> bool:
    """True when the named strategy requires a target context sampling index."""
    name = normalize_mapping_strategy(mapping_strategy)
    kwargs = _EXPERIMENTAL_KWARGS.get(name) or {}
    return bool(kwargs.get("context_sampling_mode"))


def normalize_mapping_strategy(name: Optional[str]) -> str:
    s = str(name or "legacy").strip()
    if not s:
        return "legacy"
    if s not in MAPPING_STRATEGY_CHOICES:
        raise ValueError(
            f"Unknown mapping_strategy={s!r}; allowed={list(MAPPING_STRATEGY_CHOICES)}"
        )
    return s


def _load_diagnose_module(module_filename: str, module_name: str):
    import sys

    repo = Path(__file__).resolve().parents[2]
    path = repo / "diagnose_scripts" / module_filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Required diagnose module missing at {path}; needed for mapping_strategy"
        )
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load diagnose module from {path}")
    mod = importlib.util.module_from_spec(spec)
    # Register before exec so dataclasses / annotations can resolve the module.
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_experimental_mapper():
    try:
        import diagnose_scripts._ablation_mapper_experimental as mod

        return mod
    except ImportError:
        return _load_diagnose_module(
            "_ablation_mapper_experimental.py",
            "diagnose_scripts._ablation_mapper_experimental",
        )


def prepare_context_sampling_for_strategy(
    *,
    mapping_strategy: str,
    G,
    activity_pools,
    mapping_context,
    data_dir: PathLike,
    source_city: str,
    target_city: str,
    population_mix: float = 0.5,
) -> None:
    """Attach target context index + source helper onto ``mapping_context`` if needed.

    Built once per (source, target) mapping_context. Urban-context pair is used only
    to obtain city centers for the spatial grid / source helper — not for fingerprint
    reranking. Final node selection remains geometry-only.
    """
    strategy = normalize_mapping_strategy(mapping_strategy)
    if not strategy_needs_context_sampling(strategy):
        return
    if mapping_context is None:
        raise RuntimeError(
            f"mapping_strategy={strategy!r} requires mapping_context for context sampling"
        )
    if G is None:
        raise RuntimeError(f"mapping_strategy={strategy!r} requires target graph G")
    if not activity_pools:
        raise RuntimeError(
            f"mapping_strategy={strategy!r} requires activity_pools for context sampling"
        )
    if not getattr(mapping_context, "node_to_density", None):
        raise RuntimeError(
            f"mapping_strategy={strategy!r} requires mapping_context.node_to_density"
        )

    existing_index = getattr(mapping_context, "context_sampling_index", None)
    existing_helper = getattr(mapping_context, "source_context_helper", None)
    if existing_index is not None and existing_helper is not None:
        return

    from src.population.utils import generate_cumulative_map
    from src.spatial.mapping_context import build_mapping_context
    from src.spatial.resources import ensure_spatial_resources
    from src.spatial.urban_context import UrbanContextConfig, ensure_urban_context_pair

    # Prefer package import so pickle cache classes match diagnose scripts.
    try:
        from diagnose_scripts._context_sampling_index import (
            build_context_sampling_index,
            build_source_context_helper,
        )
    except ImportError:
        ctx_mod = _load_diagnose_module(
            "_context_sampling_index.py",
            "diagnose_scripts._context_sampling_index",
        )
        build_context_sampling_index = ctx_mod.build_context_sampling_index
        build_source_context_helper = ctx_mod.build_source_context_helper

    data_root = Path(data_dir)
    source_area = str(source_city)
    target_area = str(target_city)
    same_city = source_area.lower() == target_area.lower()

    cfg = UrbanContextConfig(enabled=True)
    cfg.validate()
    uc_pair = ensure_urban_context_pair(
        data_root,
        source_city=source_area,
        target_city=target_area,
        config=cfg,
        target_G=G,
    )

    if same_city:
        source_G = G
        source_mapping_context = mapping_context
        source_density = mapping_context.node_to_density
    else:
        source_G, src_gdf, src_pools, src_poi = ensure_spatial_resources(
            str(data_root),
            generate_cumulative_map,
            target_city=source_area,
        )
        if source_G is None or src_gdf is None:
            raise RuntimeError(
                f"Cross-city context sampling requires source spatial resources "
                f"for {source_area!r}"
            )
        source_mapping_context = build_mapping_context(
            source_G,
            src_gdf,
            src_pools,
            float(population_mix),
            poi_proximity_nodes=src_poi,
        )
        if not source_mapping_context.node_to_density:
            raise RuntimeError(
                f"Source node_to_density empty for {source_area!r} — required"
            )
        source_density = source_mapping_context.node_to_density

    source_helper = build_source_context_helper(
        city=source_area,
        G=source_G,
        node_to_density=source_density,
        urban_source=uc_pair.source,
        mapping_context=source_mapping_context,
    )
    cache_path = (
        data_root / "activity_pool_cache" / target_area / "context_sampling_index_v3.pkl"
    )
    ctx_index = build_context_sampling_index(
        city=target_area,
        G=G,
        activity_pools=activity_pools,
        node_to_density=mapping_context.node_to_density,
        urban_context_pair=uc_pair,
        cache_path=cache_path,
    )
    mapping_context.context_sampling_index = ctx_index
    mapping_context.source_context_helper = source_helper


def map_imn_to_osm_with_strategy(
    imn,
    target_osm,
    *,
    mapping_strategy: str = "legacy",
    n_trials: int = 10,
    gdf_cumulative_p=None,
    activity_pools=None,
    random_seed=None,
    population_mix: float = 0.5,
    mapping_context=None,
    timing=None,
    trace=None,
    stop_before_loc_id=None,
    urban_context_pair=None,
    urban_context_log=None,
    user_id=None,
    source_city=None,
    target_city=None,
) -> Tuple[Dict[Any, int], float]:
    """Dispatch IMN→OSM mapping by named strategy (default = production legacy)."""
    strategy = normalize_mapping_strategy(mapping_strategy)
    common = dict(
        n_trials=n_trials,
        gdf_cumulative_p=gdf_cumulative_p,
        activity_pools=activity_pools,
        random_seed=random_seed,
        population_mix=population_mix,
        mapping_context=mapping_context,
        timing=timing,
        trace=trace,
        stop_before_loc_id=stop_before_loc_id,
        urban_context_pair=urban_context_pair,
        urban_context_log=urban_context_log,
        user_id=user_id,
        source_city=source_city,
        target_city=target_city,
    )
    if strategy == "legacy":
        from .map_imn_core import map_imn_to_osm_core

        return map_imn_to_osm_core(imn, target_osm, **common)

    if strategy in PRODUCTION_STRATEGIES:
        if strategy == "samp_all_k90":
            from .map_imn_strategies import map_imn_to_osm_samp_all_k90

            # Geometry-only: ignore any UC pair passed by callers.
            common["urban_context_pair"] = None
            common["urban_context_log"] = None
            return map_imn_to_osm_samp_all_k90(imn, target_osm, **common)
        raise RuntimeError(f"Unimplemented production mapping_strategy={strategy!r}")

    # Remaining names stay on the diagnostic experimental mapper.
    if urban_context_pair is not None and getattr(
        getattr(urban_context_pair, "config", None), "enabled", False
    ):
        # Keep behavior explicit: named sampling strategies ignore UC scoring.
        common["urban_context_pair"] = None
        common["urban_context_log"] = None

    mod = _load_experimental_mapper()
    kwargs = dict(_EXPERIMENTAL_KWARGS[strategy])
    if strategy_needs_context_sampling(strategy):
        ctx_index = getattr(mapping_context, "context_sampling_index", None)
        source_helper = getattr(mapping_context, "source_context_helper", None)
        if ctx_index is None or source_helper is None:
            raise RuntimeError(
                f"mapping_strategy={strategy!r} requires prepare_context_sampling_for_strategy "
                "before mapping (context_sampling_index / source_context_helper missing on "
                "mapping_context). Call it once after build_mapping_context."
            )
        kwargs["context_sampling_index"] = ctx_index
        kwargs["source_context_helper"] = source_helper
    return mod.map_imn_to_osm_core_experimental(
        imn, target_osm, **common, **kwargs
    )
