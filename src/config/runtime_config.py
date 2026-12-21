"""Apply city, calendar, and mix settings from an experiment YAML.

Built-in Milan, Zurich, and Shenzhen definitions stay in ``CITY_CONFIGS`` and
``INTENDED_EVALUATION_PERIODS``. A config may add cities or override those
entries. Algorithm modules keep reading the same dictionaries.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml

from src.config.cities import CITY_CONFIGS
from src.config.evaluation_calendars import INTENDED_EVALUATION_PERIODS

TIMESTAMP_EPOCH_CONVENTIONS: Dict[str, str] = {}


def load_yaml(path: Path) -> Dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return payload


def _parse_date(value: Any, *, field: str) -> date:
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{field} must be YYYY-MM-DD, got {value!r}") from exc


def apply_runtime_config(config: Mapping[str, Any]) -> None:
    """Install optional ``cities`` and ``evaluation_calendars`` from *config*."""
    cities = config.get("cities") or {}
    if cities and not isinstance(cities, dict):
        raise ValueError("cities must be a mapping of city key to settings")
    for key, spec in cities.items():
        if not isinstance(spec, dict):
            raise ValueError(f"cities.{key} must be a mapping")
        city_key = str(key).strip()
        current = dict(CITY_CONFIGS.get(city_key) or {})
        if "bbox" in spec:
            bbox = tuple(float(x) for x in spec["bbox"])
            if len(bbox) != 4:
                raise ValueError(f"cities.{city_key}.bbox must have 4 numbers")
            current["bbox"] = bbox
        if "timezone" in spec:
            current["timezone"] = str(spec["timezone"])
        if "display_name" in spec:
            current["display_name"] = str(spec["display_name"])
        if "short_code" in spec:
            current["short_code"] = str(spec["short_code"])
        if "bbox" not in current or "timezone" not in current:
            raise ValueError(
                f"cities.{city_key} needs bbox and timezone "
                "(or an existing built-in city entry)"
            )
        CITY_CONFIGS[city_key] = current

    calendars = config.get("evaluation_calendars") or {}
    if calendars and not isinstance(calendars, dict):
        raise ValueError("evaluation_calendars must be a mapping")
    for key, spec in calendars.items():
        if not isinstance(spec, dict):
            raise ValueError(f"evaluation_calendars.{key} must be a mapping")
        start = _parse_date(spec.get("start"), field=f"evaluation_calendars.{key}.start")
        end = _parse_date(spec.get("end"), field=f"evaluation_calendars.{key}.end")
        if end < start:
            raise ValueError(f"evaluation_calendars.{key}: end precedes start")
        INTENDED_EVALUATION_PERIODS[str(key).strip()] = (start, end)

    _refresh_exp3_calendar_views()
    _register_configured_mixes(config)
    _register_timestamp_conventions(config)


def apply_runtime_config_file(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    config = load_yaml(path)
    apply_runtime_config(config)
    return config


def apply_run_runtime_config(run_root: Path) -> Optional[Dict[str, Any]]:
    """Apply cities/calendars from a generation run's resolved config, if present."""
    for name in ("resolved_config.yaml", "source_config.yaml"):
        path = Path(run_root) / name
        if path.is_file():
            return apply_runtime_config_file(path)
    return None


def configured_evaluation_cities() -> tuple[str, ...]:
    return tuple(sorted(INTENDED_EVALUATION_PERIODS))


def _refresh_exp3_calendar_views() -> None:
    from src.config.evaluation_calendars import plan_intended_evaluation_windows
    from src.synthetic import exp3_relative_calendar as exp3

    exp3.SOURCE_PERIODS = INTENDED_EVALUATION_PERIODS
    exp3.REAL_WEEKLY_IMN_COUNTS = {
        city: len(plan_intended_evaluation_windows(city))
        for city in INTENDED_EVALUATION_PERIODS
    }


def _register_timestamp_conventions(config: Mapping[str, Any]) -> None:
    conventions = dict(config.get("timestamp_epoch_conventions") or {})
    cities = config.get("cities") or {}
    if isinstance(cities, dict):
        for key, spec in cities.items():
            if isinstance(spec, dict) and spec.get("timestamp_epoch_convention"):
                conventions.setdefault(str(key), spec["timestamp_epoch_convention"])
    if not conventions:
        return
    if not isinstance(conventions, dict):
        raise ValueError("timestamp_epoch_conventions must be a mapping")
    for key, value in conventions.items():
        text = str(value).strip()
        if text not in {"utc_instant", "naive_wall_as_epoch"}:
            raise ValueError(
                f"timestamp_epoch_conventions.{key} must be utc_instant "
                "or naive_wall_as_epoch"
            )
        TIMESTAMP_EPOCH_CONVENTIONS[str(key).strip()] = text
    import sys

    adapter = sys.modules.get("smolak_imn_adapter")
    if adapter is not None:
        adapter.TIMESTAMP_EPOCH_CONVENTION.update(TIMESTAMP_EPOCH_CONVENTIONS)


def _register_configured_mixes(config: Mapping[str, Any]) -> None:
    mixes = ((config.get("experiment_3_multi_source") or {}).get("mixes")) or []
    if not mixes:
        return
    from src.synthetic.exp3_relative_calendar import MIX_POLICIES, RelMixPolicy

    for mix in mixes:
        if not isinstance(mix, dict) or not mix.get("id"):
            raise ValueError("each Exp3 mix needs an id")
        mix_id = str(mix["id"])
        target = str(mix.get("target_city") or "")
        sources = tuple(
            str(item.get("dataset_key"))
            for item in (mix.get("sources") or [])
            if isinstance(item, dict)
        )
        if mix_id in MIX_POLICIES:
            policy = MIX_POLICIES[mix_id]
            if target and target != policy.target_city:
                raise ValueError(
                    f"mix {mix_id} target_city {target!r} does not match "
                    f"validated policy target {policy.target_city!r}"
                )
            if sources and sources != policy.source_keys:
                raise ValueError(
                    f"mix {mix_id} sources {sources} do not match "
                    f"validated policy sources {policy.source_keys}"
                )
            continue
        if not mix_id.startswith("relcal_"):
            # Leave legacy ids for the generation runner's existing rejection.
            continue
        required = (
            "horizon_days",
            "n_generated_weeks",
            "n_real_weeks",
            "one_week_sources",
            "retain_partial_final_generated_week",
        )
        missing = [name for name in required if name not in mix]
        if missing:
            raise ValueError(
                f"new mix {mix_id} must declare {missing}; "
                "the three paper mix ids keep their validated policies"
            )
        if len(sources) != 2 or not target:
            raise ValueError(f"mix {mix_id} needs target_city and two sources")
        MIX_POLICIES[mix_id] = RelMixPolicy(
            mix_id=mix_id,
            target_city=target,
            source_keys=(sources[0], sources[1]),
            horizon_days=int(mix["horizon_days"]),
            n_generated_weeks=int(mix["n_generated_weeks"]),
            n_real_weeks=int(mix["n_real_weeks"]),
            one_week_sources=tuple(str(x) for x in mix["one_week_sources"]),
            retain_partial_final_generated_week=bool(
                mix["retain_partial_final_generated_week"]
            ),
            notes=str(mix.get("notes") or f"Configured relative-calendar mix {mix_id}"),
        )
