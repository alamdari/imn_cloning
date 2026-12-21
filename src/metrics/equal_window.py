"""Equal-length observation-window helpers for trajectory quality measures."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from src.config.evaluation_calendars import (
    canonical_evaluation_city,
    dates_in_span,
    generated_calendar_city,
    has_intended_evaluation_period,
    intended_window_date_lists,
)
from src.io.imn_loading import read_imn
from src.metrics.imn_cloning_cohort import (
    filter_imn_dict_to_cohort,
    normalize_uid,
)
from src.metrics.stay_comparison import (
    discover_imn_trajectory_files,
    imn_sorted_legs_from_df,
    legs_from_imn_trips,
)
from src.spatial.resources import resolve_city_timezone

if TYPE_CHECKING:
    from scripts.compute_mobility_quality_measures import MethodData, RunConfig

TRAJ_COLS = ("trajectory_id", "lat", "lon", "time", "day_date")
_READ_IMN_CACHE: dict[str, dict] = {}
_CSV_FRAME_CACHE: dict[tuple[str, str], pd.DataFrame] = {}


def date_str(x: Any) -> str:
    return str(pd.Timestamp(x).date())


def sliding_windows(
    dates: List[str],
    k: int,
    *,
    stride: int = 1,
) -> List[List[str]]:
    """Return consecutive observation-date windows of length ``k``.

    ``stride`` advances the window start over the sorted unique observation dates
    (default 1 = legacy dense sliding). This occupancy helper drops a leftover
    shorter than ``k``; equal-week-fixed does **not** use it. Intended city
    calendars keep Shenzhen's six-day final window without creating extra
    Milan/Zurich windows from extra observed dates.
    """
    dates = sorted(set(dates))
    if k <= 0 or stride <= 0 or len(dates) < k:
        return []
    return [dates[i : i + k] for i in range(0, len(dates) - k + 1, stride)]


def _is_relcal_source(source_city: str) -> bool:
    return str(source_city or "").strip().startswith("relcal")


def _relcal_generated_date_windows(mix_id: str) -> List[List[str]]:
    from src.synthetic.exp3_relative_calendar import intended_generated_windows

    return [
        dates_in_span(start, end)
        for start, end, _span, _short in intended_generated_windows(mix_id)
    ]


def _date_window_bounds(
    windows: Sequence[Sequence[str]],
    *,
    requested_days: int,
) -> List[Dict[str, Any]]:
    return [
        {
            "start": w[0],
            "end": w[-1],
            "n_dates": len(w),
            "is_short_final": len(w) < requested_days,
        }
        for w in windows
        if w
    ]


def fixed_equal_week_date_windows(
    source_city: str,
    target_city: str,
    *,
    window_days: int = 7,
    stride_days: int = 7,
) -> Tuple[List[List[str]], List[List[str]]]:
    """Generated on target calendar (source week-count); real on target calendar.

    Online ``day_date`` values sit on the target evaluation calendar. Relative-
    calendar Exp3 mixes (``relcal_*``) keep the mix output-horizon plan.
    """
    from src.config.evaluation_calendars import (
        dates_in_span,
        plan_generated_windows_on_target_calendar,
    )

    if not has_intended_evaluation_period(target_city):
        raise KeyError(
            f"No intended evaluation calendar for target_city={target_city!r}"
        )
    real_city = canonical_evaluation_city(target_city)
    real = intended_window_date_lists(
        real_city, window_days=window_days, stride_days=stride_days
    )
    if _is_relcal_source(source_city):
        return _relcal_generated_date_windows(str(source_city).strip()), real
    gen = [
        dates_in_span(start, end)
        for start, end, _span, _short in plan_generated_windows_on_target_calendar(
            source_city,
            target_city,
            window_days=window_days,
            stride_days=stride_days,
        )
    ]
    return gen, real


def resolve_window_strategy(mode: str, generated_n_dates: int, real_n_dates: int) -> str:
    if mode == "raw":
        return "raw"
    if mode == "equal":
        return "equal"
    if mode == "auto-equal":
        return "raw" if generated_n_dates == real_n_dates else "equal"
    if mode == "equal-week-fixed":
        return "fixed_equal_week"
    raise ValueError(
        f"Unknown window_mode: {mode!r} "
        "(expected raw, auto-equal, equal, or equal-week-fixed)"
    )


def dates_imn_generated(traj_dir: Any, max_users: Optional[int]) -> List[str]:
    del max_users  # IMN-cloning cohort is defined by all generated users in the run.
    files = sorted(discover_imn_trajectory_files(traj_dir), key=lambda x: str(x[0]))
    dates: set[str] = set()
    for _uid, path in files:
        df = pd.read_csv(path, usecols=["day_date"], engine="c")
        dates.update(df["day_date"].dropna().astype(str).unique().tolist())
    return sorted(dates)


def dates_real(
    imn_file: Any,
    city: str,
    max_users: Optional[int],
    *,
    cohort_user_ids: Optional[Sequence[str]] = None,
) -> List[str]:
    del max_users
    tz = resolve_city_timezone(city)
    key = str(imn_file.resolve())
    if key not in _READ_IMN_CACHE:
        _READ_IMN_CACHE[key] = read_imn(imn_file)
    if cohort_user_ids is None:
        raise ValueError("dates_real requires cohort_user_ids for IMN-cloning real reference")
    filtered, _ = filter_imn_dict_to_cohort(
        _READ_IMN_CACHE[key],
        cohort_user_ids,
        real_imn_file=Path(imn_file),
        label="real",
    )
    dates: set[str] = set()
    for _uid, imn in filtered.items():
        for leg in legs_from_imn_trips(imn, local_tz=tz):
            dates.add(date_str(leg["t_start"]))
    return sorted(dates)


def count_observation_dates(config: "RunConfig") -> Tuple[List[str], List[str]]:
    if config.cohort is None:
        raise ValueError("count_observation_dates requires resolved IMN-cloning cohort on config")
    gen_dates = dates_imn_generated(config.generated_trajectories_dir, config.max_users)
    real_city = _real_timezone_city(config)
    real_dates = dates_real(
        config.real_imn_file,
        real_city,
        config.max_users,
        cohort_user_ids=config.cohort.real_cohort_user_ids,
    )
    return gen_dates, real_dates


def _real_timezone_city(config: "RunConfig") -> str:
    return config.target_city.strip()


def build_window_metadata(
    *,
    window_mode: str,
    window_strategy_used: str,
    generated_n_dates: int,
    real_n_dates: int,
    generated_n_windows: int,
    real_n_windows: int,
    equal_window_applied: bool,
    method_n_profiles: Optional[Dict[str, int]] = None,
    window_days_k: Optional[int] = None,
    window_days_requested: Optional[int] = None,
    window_stride_days: Optional[int] = None,
    competitor_n_windows: Optional[int] = None,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "window_mode": window_mode,
        "window_strategy_used": window_strategy_used,
        "window_days_k": (
            int(window_days_k)
            if window_days_k is not None
            else min(generated_n_dates, real_n_dates)
        ),
        "generated_n_dates": generated_n_dates,
        "real_n_dates": real_n_dates,
        "generated_n_windows": generated_n_windows,
        "real_n_windows": real_n_windows,
        "equal_window_applied": equal_window_applied,
    }
    if window_days_requested is not None:
        meta["window_days_requested"] = int(window_days_requested)
    if window_stride_days is not None:
        meta["window_stride_days"] = int(window_stride_days)
    if competitor_n_windows is not None:
        meta["competitor_n_windows"] = int(competitor_n_windows)
    if method_n_profiles is not None:
        meta["method_n_profiles"] = method_n_profiles
    return meta


def _window_user_id(uid: Any, window_start: str, window_end: str) -> str:
    return f"{uid}__{window_start}__{window_end}"


def _legs_to_window_profiles(
    user_id: Any,
    legs: List[Dict[str, Any]],
    windows: List[List[str]],
    *,
    round_decimals: int,
) -> Tuple[Dict[Any, Any], Dict[Any, List[Dict[str, Any]]]]:
    from scripts.compute_mobility_quality_measures import (
        UserProfile,
        jl_distances_m_from_legs,
        stay_events_from_imn_legs,
    )

    users: Dict[Any, Any] = {}
    legs_by_user: Dict[Any, List[Dict[str, Any]]] = {}
    if not legs:
        return users, legs_by_user
    for w in windows:
        wset = set(w)
        sub = [leg for leg in legs if date_str(leg["t_start"]) in wset]
        if not sub:
            continue
        wid = _window_user_id(user_id, w[0], w[-1])
        users[wid] = UserProfile(
            user_id=wid,
            movement_segments_m=jl_distances_m_from_legs(sub),
            stay_events=stay_events_from_imn_legs(sub, round_decimals),
        )
        legs_by_user[wid] = sub
    return users, legs_by_user


def _movement_segments_from_time_series(frame: pd.DataFrame, keys: List[Any]) -> List[float]:
    from src.metrics.trajectory_stats import haversine_distance

    if len(frame) < 2:
        return []
    d = frame.sort_values(["day_date", "time"])
    lat = d["lat"].to_numpy(dtype=float)
    lon = d["lon"].to_numpy(dtype=float)
    out: List[float] = []
    for i in range(len(d) - 1):
        if keys[i] != keys[i + 1]:
            out.append(float(haversine_distance(lat[i], lon[i], lat[i + 1], lon[i + 1])))
    return out


def _users_from_generated_windows(
    traj_dir: Any,
    windows: List[List[str]],
    *,
    round_decimals: int,
    max_users: Optional[int],
    cohort_user_ids: Optional[Sequence[str]] = None,
) -> Tuple[Dict[Any, Any], Dict[Any, List[Dict[str, Any]]]]:
    del max_users
    files = sorted(discover_imn_trajectory_files(traj_dir), key=lambda x: str(x[0]))
    if cohort_user_ids is not None:
        cohort_set = {normalize_uid(x) for x in cohort_user_ids}
        files = [(uid, path) for uid, path in files if normalize_uid(uid) in cohort_set]
    users: Dict[Any, Any] = {}
    legs_by_user: Dict[Any, List[Dict[str, Any]]] = {}
    for uid, path in files:
        df = pd.read_csv(path, usecols=list(TRAJ_COLS), engine="c")
        legs = imn_sorted_legs_from_df(df)
        u, l = _legs_to_window_profiles(uid, legs, windows, round_decimals=round_decimals)
        users.update(u)
        legs_by_user.update(l)
    return users, legs_by_user


def _users_from_real_windows(
    imn_file: Any,
    target_city: str,
    windows: List[List[str]],
    *,
    round_decimals: int,
    max_users: Optional[int],
    cohort_user_ids: Optional[Sequence[str]] = None,
) -> Tuple[Dict[Any, Any], Dict[Any, List[Dict[str, Any]]]]:
    del max_users
    local_tz = resolve_city_timezone(target_city)
    key = str(imn_file.resolve())
    if key not in _READ_IMN_CACHE:
        _READ_IMN_CACHE[key] = read_imn(imn_file)
    if cohort_user_ids is None:
        raise ValueError("_users_from_real_windows requires cohort_user_ids")
    filtered, _ = filter_imn_dict_to_cohort(
        _READ_IMN_CACHE[key],
        cohort_user_ids,
        real_imn_file=Path(imn_file),
        label="real",
    )
    users: Dict[Any, Any] = {}
    legs_by_user: Dict[Any, List[Dict[str, Any]]] = {}
    for uid, imn in filtered.items():
        legs = legs_from_imn_trips(imn, local_tz=local_tz)
        u, l = _legs_to_window_profiles(uid, legs, windows, round_decimals=round_decimals)
        users.update(u)
        legs_by_user.update(l)
    return users, legs_by_user


def _users_from_time_sampled_windows(
    csv_path: Any,
    method: str,
    windows: List[List[str]],
    *,
    round_decimals: int,
    step_minutes: int,
    max_users: Optional[int],
) -> Tuple[Dict[Any, Any], Dict[Any, pd.DataFrame]]:
    from scripts.compute_mobility_quality_measures import (
        UserProfile,
        _location_keys_smolak,
        _location_keys_urban_epr,
        _read_smolak_frame,
        _read_urban_epr_frame,
        stay_events_from_time_series,
    )

    cache_key = (method, str(csv_path.resolve()))
    if cache_key in _CSV_FRAME_CACHE:
        df = _CSV_FRAME_CACHE[cache_key]
    elif method == "urban_epr":
        df = _read_urban_epr_frame(csv_path)
        _CSV_FRAME_CACHE[cache_key] = df
    elif method == "smolak":
        df = _read_smolak_frame(csv_path)
        _CSV_FRAME_CACHE[cache_key] = df
    else:
        raise ValueError(method)

    if method == "urban_epr":
        key_fn = _location_keys_urban_epr
    else:
        key_fn = _location_keys_smolak

    user_ids = sorted(df["trajectory_id"].dropna().unique().tolist(), key=str)
    if max_users is not None:
        user_ids = user_ids[:max_users]

    users: Dict[Any, Any] = {}
    frames: Dict[Any, pd.DataFrame] = {}
    for uid in user_ids:
        frame = df[df["trajectory_id"] == uid].sort_values(["day_date", "time"])
        for w in windows:
            sub = frame[frame["day_date"].astype(str).isin(set(w))]
            if len(sub) == 0:
                continue
            keys = key_fn(sub, round_decimals)
            wid = _window_user_id(uid, w[0], w[-1])
            users[wid] = UserProfile(
                user_id=wid,
                movement_segments_m=_movement_segments_from_time_series(sub, keys),
                stay_events=stay_events_from_time_series(sub, keys, step_minutes),
            )
            frames[wid] = sub
    return users, frames


def load_equal_window_methods(
    config: "RunConfig",
    gen_dates: Optional[List[str]] = None,
    real_dates: Optional[List[str]] = None,
    *,
    phase_times: Optional[Dict[str, float]] = None,
    fixed_window_days: Optional[int] = None,
    fixed_window_stride_days: Optional[int] = None,
) -> Tuple[Dict[str, "MethodData"], Dict[str, Any]]:
    """Load trajectory methods with equal-length observation-date windows.

    Legacy ``equal`` / ``auto-equal`` behavior (when ``fixed_window_days`` is None):
    ``k = min(generated_n_dates, real_n_dates)`` with stride 1.

    Fixed equal-week behavior (``fixed_window_days`` set, typically 7 with stride 7):
    windows come from the intended source/target evaluation calendars, not from
    occupancy min/max. Shenzhen keeps the six-day May 22–27 fourth window.
    Never silently falls back to ``k=min(...)``.
    """
    from scripts.compute_mobility_quality_measures import MethodData, _stay_notes_imn, _stay_notes_time_sampled

    if config.cohort is None:
        raise ValueError("load_equal_window_methods requires resolved IMN-cloning cohort on config")

    if gen_dates is None or real_dates is None:
        gen_dates, real_dates = count_observation_dates(config)

    if fixed_window_days is not None:
        k = int(fixed_window_days)
        stride = int(
            fixed_window_stride_days
            if fixed_window_stride_days is not None
            else getattr(config, "equal_window_stride_days", 7)
        )
        if k <= 0 or stride <= 0:
            raise RuntimeError(
                f"Fixed equal-week requires positive window days/stride; got k={k} stride={stride}"
            )
        strategy_used = "fixed_equal_week"
        window_days_requested = k
        window_stride_days = stride
        source_city = str(getattr(config, "source_city", "") or "").strip()
        target_city = str(getattr(config, "target_city", "") or "").strip()
        try:
            gen_windows, real_windows = fixed_equal_week_date_windows(
                source_city,
                target_city,
                window_days=k,
                stride_days=stride,
            )
        except KeyError as exc:
            raise RuntimeError(
                f"Cannot apply fixed {k}-day equal-week windows: {exc}. "
                "Refusing to fall back to occupancy min/max or k=min(generated, real)."
            ) from exc
        real_calendar_city = canonical_evaluation_city(target_city)
        if _is_relcal_source(source_city):
            gen_calendar_city = None
            calendar_plan = "relcal_target_output_horizon"
        else:
            gen_calendar_city = generated_calendar_city(source_city, target_city)
            calendar_plan = "intended_evaluation_period"
    else:
        k = min(len(gen_dates), len(real_dates))
        stride = 1
        if k <= 0:
            raise RuntimeError(
                f"No observation dates: generated={len(gen_dates)} real={len(real_dates)}"
            )
        strategy_used = "equal"
        window_days_requested = None
        window_stride_days = None
        gen_windows = sliding_windows(gen_dates, k, stride=stride)
        real_windows = sliding_windows(real_dates, k, stride=stride)
        gen_calendar_city = None
        real_calendar_city = None
        calendar_plan = None

    competitor_windows = real_windows
    if not gen_windows:
        raise RuntimeError(
            f"No generated windows for k={k} stride={stride} "
            f"(generated_n_dates={len(gen_dates)})"
        )
    if not real_windows:
        raise RuntimeError(
            f"No real windows for k={k} stride={stride} "
            f"(real_n_dates={len(real_dates)})"
        )

    imn_stay = _stay_notes_imn(config.round_decimals)
    smolak_round = 2
    has_cells = False
    if config.smolak_csv is not None:
        has_cells = {"cell_x", "cell_y"}.issubset(
            pd.read_csv(config.smolak_csv, nrows=0, engine="c").columns
        )

    t0 = time.perf_counter()
    imn_users, imn_legs = _users_from_generated_windows(
        config.generated_trajectories_dir,
        gen_windows,
        round_decimals=config.round_decimals,
        max_users=config.max_users,
        cohort_user_ids=config.cohort.generated_user_ids if config.cohort else None,
    )
    if phase_times is not None:
        phase_times["loading_generated_trajectories"] = phase_times.get(
            "loading_generated_trajectories", 0.0
        ) + (time.perf_counter() - t0)
    t0 = time.perf_counter()
    epr_users, epr_frames = _users_from_time_sampled_windows(
        config.urban_epr_csv,
        "urban_epr",
        competitor_windows,
        round_decimals=config.round_decimals,
        step_minutes=config.epr_step_minutes,
        max_users=config.max_users,
    )
    if phase_times is not None:
        phase_times["loading_competitor_cohort"] = phase_times.get(
            "loading_competitor_cohort", 0.0
        ) + (time.perf_counter() - t0)
    t0 = time.perf_counter()
    real_users, real_legs = _users_from_real_windows(
        config.real_imn_file,
        _real_timezone_city(config),
        real_windows,
        round_decimals=config.round_decimals,
        max_users=config.max_users,
        cohort_user_ids=config.cohort.real_cohort_user_ids if config.cohort else None,
    )
    if phase_times is not None:
        phase_times["loading_real_imn_cohort"] = phase_times.get(
            "loading_real_imn_cohort", 0.0
        ) + (time.perf_counter() - t0)

    methods: Dict[str, "MethodData"] = {
        "imn": MethodData(
            "imn",
            imn_users,
            notes={
                "movement": "One JL segment per routed trip leg (O→D), per k-day window.",
                "equal_window": (
                    f"Intended {k}-day windows (stride={stride}) on generated "
                    f"calendar city {gen_calendar_city}; {len(gen_windows)} windows."
                    if strategy_used == "fixed_equal_week"
                    else (
                        f"Sliding k={k}-day windows (stride={stride}) over generated output dates; "
                        f"{len(gen_windows)} windows."
                    )
                ),
                **imn_stay,
            },
            legs_by_user=imn_legs,
        ),
        "urban_epr": MethodData(
            "urban_epr",
            epr_users,
            notes={
                **_stay_notes_time_sampled(
                    "UrbanEPR",
                    config.epr_step_minutes,
                    "cell_id from CSV (fallback: rounded lat/lon if column missing)",
                ),
                "equal_window": (
                    f"Intended {k}-day windows (stride={stride}) on target calendar "
                    f"{real_calendar_city}; {len(competitor_windows)} windows."
                    if strategy_used == "fixed_equal_week"
                    else (
                        f"Sliding k={k}-day windows (stride={stride}) aligned to target-real dates; "
                        f"{len(competitor_windows)} windows."
                    )
                ),
            },
            timeseries_by_user=epr_frames,
        ),
        "real": MethodData(
            "real",
            real_users,
            notes={
                "movement": "One JL segment per IMN trip leg (O→D), per k-day window.",
                "timezone": str(resolve_city_timezone(_real_timezone_city(config))),
                "equal_window": (
                    f"Intended {k}-day windows (stride={stride}) on target calendar "
                    f"{real_calendar_city}; {len(real_windows)} windows."
                    if strategy_used == "fixed_equal_week"
                    else (
                        f"Sliding k={k}-day windows (stride={stride}) over target-real dates; "
                        f"{len(real_windows)} windows."
                    )
                ),
                **imn_stay,
            },
            legs_by_user=real_legs,
        ),
    }

    if config.smolak_csv is not None:
        key_desc = (
            "(cell_x, cell_y) from CSV"
            if has_cells
            else f"rounded lat/lon ({smolak_round} decimals)"
        )
        t0 = time.perf_counter()
        smolak_users, smolak_frames = _users_from_time_sampled_windows(
            config.smolak_csv,
            "smolak",
            competitor_windows,
            round_decimals=smolak_round if not has_cells else config.round_decimals,
            step_minutes=config.epr_step_minutes,
            max_users=config.max_users,
        )
        if phase_times is not None:
            phase_times["loading_competitor_cohort"] = phase_times.get(
                "loading_competitor_cohort", 0.0
            ) + (time.perf_counter() - t0)
        methods["smolak"] = MethodData(
            "smolak",
            smolak_users,
            notes={
                **_stay_notes_time_sampled("Smolak", config.epr_step_minutes, key_desc),
                "equal_window": (
                    f"Intended {k}-day windows (stride={stride}) on target calendar "
                    f"{real_calendar_city}; {len(competitor_windows)} windows."
                    if strategy_used == "fixed_equal_week"
                    else (
                        f"Sliding k={k}-day windows (stride={stride}) aligned to target-real dates; "
                        f"{len(competitor_windows)} windows."
                    )
                ),
            },
            timeseries_by_user=smolak_frames,
        )

    meta = build_window_metadata(
        window_mode=config.window_mode,
        window_strategy_used=strategy_used,
        generated_n_dates=len(gen_dates),
        real_n_dates=len(real_dates),
        generated_n_windows=len(gen_windows),
        real_n_windows=len(real_windows),
        equal_window_applied=True,
        method_n_profiles={key: len(data.users) for key, data in methods.items()},
        window_days_k=k,
        window_days_requested=window_days_requested,
        window_stride_days=window_stride_days,
        competitor_n_windows=len(competitor_windows),
    )
    # Bounds needed for paired-window scoring (equal-week-fixed).
    if strategy_used == "fixed_equal_week":
        meta["generated_window_bounds"] = _date_window_bounds(
            gen_windows, requested_days=k
        )
        meta["real_window_bounds"] = _date_window_bounds(
            real_windows, requested_days=k
        )
        meta["calendar_plan"] = calendar_plan
        meta["generated_calendar_city"] = gen_calendar_city
        meta["real_calendar_city"] = real_calendar_city
        # Scoring uses every generated window × every real window (Cartesian).
        # Competitors are sliced to the real window of each pair.
        meta["window_pairing"] = "cartesian_product"
        meta["window_score_policy"] = "paired_window_mean"
        meta["n_window_pairs"] = int(len(gen_windows) * len(real_windows))
    else:
        meta["generated_window_bounds"] = [
            {"start": w[0], "end": w[-1], "n_dates": len(w)} for w in gen_windows
        ]
        meta["real_window_bounds"] = [
            {"start": w[0], "end": w[-1], "n_dates": len(w)} for w in real_windows
        ]
    return methods, meta


def load_trajectory_method_data(
    config: "RunConfig",
    *,
    phase_times: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, "MethodData"], Dict[str, Any]]:
    """Load trajectory methods using raw or equal-window strategy from config.window_mode."""
    from scripts.compute_mobility_quality_measures import load_all_methods

    gen_dates, real_dates = count_observation_dates(config)
    strategy = resolve_window_strategy(config.window_mode, len(gen_dates), len(real_dates))
    if strategy == "equal":
        return load_equal_window_methods(
            config,
            gen_dates,
            real_dates,
            phase_times=phase_times,
        )
    if strategy == "fixed_equal_week":
        days = int(getattr(config, "equal_window_days", 7))
        stride = int(getattr(config, "equal_window_stride_days", 7))
        return load_equal_window_methods(
            config,
            gen_dates,
            real_dates,
            phase_times=phase_times,
            fixed_window_days=days,
            fixed_window_stride_days=stride,
        )

    methods = load_all_methods(config, phase_times=phase_times)
    meta = build_window_metadata(
        window_mode=config.window_mode,
        window_strategy_used="raw",
        generated_n_dates=len(gen_dates),
        real_n_dates=len(real_dates),
        generated_n_windows=1 if len(gen_dates) > 0 else 0,
        real_n_windows=1 if len(real_dates) > 0 else 0,
        equal_window_applied=False,
        method_n_profiles={key: len(data.users) for key, data in methods.items()},
    )
    return methods, meta
