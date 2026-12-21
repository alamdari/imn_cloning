"""CLI/config knobs for production urban-context reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


FINGERPRINT_RADIUS_M = 250.0
CENTER_GRID_M = 1000.0  # commercial+transit density peak (production / experiment)
DEFAULT_TOP_K = 40
DEFAULT_GEOMETRY_WEIGHT = 0.8
DEFAULT_CONTEXT_WEIGHT = 0.2
PERCENTILE_SAMPLE_SIZE = 2000
# v3: fingerprint dims drop subcenter_access (center_ring only for urban position).
URBAN_CONTEXT_CACHE_VERSION = 3


@dataclass
class UrbanContextConfig:
    """Ablation-controlled urban-context reranker settings."""

    enabled: bool = False
    top_k: int = DEFAULT_TOP_K
    geometry_weight: float = DEFAULT_GEOMETRY_WEIGHT
    context_weight: float = DEFAULT_CONTEXT_WEIGHT
    radius_m: float = FINGERPRINT_RADIUS_M
    log_dir: Optional[str] = None

    def validate(self) -> None:
        if self.top_k < 1:
            raise ValueError(f"urban_context_top_k must be >= 1, got {self.top_k}")
        if self.radius_m <= 0:
            raise ValueError(f"urban_context_radius_m must be > 0, got {self.radius_m}")
        if abs(float(self.radius_m) - FINGERPRINT_RADIUS_M) > 1e-6:
            raise ValueError(
                f"Production fingerprint radius is fixed at {FINGERPRINT_RADIUS_M:g} m; "
                f"got {self.radius_m}"
            )
        gw = float(self.geometry_weight)
        cw = float(self.context_weight)
        if gw < 0 or cw < 0:
            raise ValueError(
                f"urban-context weights must be >= 0; got geometry={gw}, context={cw}"
            )
        s = gw + cw
        if s <= 0:
            raise ValueError("urban-context geometry_weight + context_weight must be > 0")
        # Normalize so weights are comparable proportions.
        self.geometry_weight = gw / s
        self.context_weight = cw / s
