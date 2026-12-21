"""Production urban-context fingerprint + geometry reranker for IMN→OSM mapping.

Ported from the tested diagnose_scripts urban-context fingerprint (250 m radius,
city-relative percentiles, rare-weighted fine POI, commercial+transit center ring).
Enabled only when ``urban_context_rerank`` is True; OFF preserves legacy mapping.

When ``--urban-context-log-dir`` is set, logs include heavy full-candidate JSONL
tables (all sampled location/HW candidates). Prefer ``--only-user-id`` for those runs.
"""

from .bundle import CityUrbanContext, UrbanContextPair, ensure_urban_context_pair
from .config import UrbanContextConfig
from .errors import UrbanContextError
from .logging import UrbanContextRunLog
from .rerank import HomeWorkRerankResult, rerank_candidates, rerank_home_work_pairs

__all__ = [
    "CityUrbanContext",
    "HomeWorkRerankResult",
    "UrbanContextConfig",
    "UrbanContextError",
    "UrbanContextPair",
    "UrbanContextRunLog",
    "ensure_urban_context_pair",
    "rerank_candidates",
    "rerank_home_work_pairs",
]
