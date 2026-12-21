"""Optional fixed real-reference cohorts for evaluation.

The paper default is unchanged: same-city cells use the generated user ids,
and cross-city cells sample a matched-size target cohort from the run seed.
When a fixed reference is configured, cross-city scoring reuses that real
cohort for every generated set that names the same target city.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

from src.config.evaluation_calendars import canonical_evaluation_city

_FIXED_REAL_UIDS: Dict[str, Tuple[str, ...]] = {}


def clear_fixed_real_reference() -> None:
    _FIXED_REAL_UIDS.clear()


def set_fixed_real_reference(mapping: Dict[str, Iterable[str]]) -> None:
    clear_fixed_real_reference()
    for city, uids in mapping.items():
        key = canonical_evaluation_city(city)
        ordered = tuple(str(uid) for uid in uids)
        if not ordered:
            raise ValueError(f"fixed real reference for {key} is empty")
        _FIXED_REAL_UIDS[key] = ordered


def load_fixed_real_reference(path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"fixed reference file must be a mapping: {path}")
    set_fixed_real_reference(payload)


def fixed_real_uids(target_city: str) -> Optional[Tuple[str, ...]]:
    return _FIXED_REAL_UIDS.get(canonical_evaluation_city(target_city))
