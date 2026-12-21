"""IMN-cloning trajectory real-reference resolution and cohort filtering.

Trajectory-side measures (JL, TL, SD, RG, VL, FL, HP, OD, PE, RE) use:

- Exp1 same-city: exact same user IDs as the generated IMN-cloning run.
- Exp2 cross-city: target-city real IMN, matched-size cohort of N target users
  (N = generated user count), sampled deterministically from the run seed.

UrbanEPR and Smolak loaders are intentionally unchanged.
"""

from __future__ import annotations

import json
import random
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import yaml

from src.io.imn_loading import read_imn
from src.metrics.fixed_reference import fixed_real_uids
from src.metrics.stay_comparison import discover_imn_trajectory_files

SAME_CITY_SAME_USER_COHORT = "same_city_same_user_cohort"
CROSS_CITY_TARGET_MATCHED_SIZE_COHORT = "cross_city_target_matched_size_cohort"
CROSS_CITY_FIXED_REAL_COHORT = "cross_city_fixed_real_cohort"


class CohortResolutionError(RuntimeError):
    """Raised when the IMN-cloning cohort cannot be resolved or matched."""


def normalize_uid(uid: Any) -> str:
    return str(uid)


def uid_variants(uid: Any) -> Tuple[Any, ...]:
    """Return uid representations to try when matching IMN dict keys."""
    out: List[Any] = [uid]
    s = normalize_uid(uid)
    if s not in out:
        out.append(s)
    try:
        n = int(s)
        if n not in out:
            out.append(n)
    except ValueError:
        pass
    return tuple(out)


def base_uid_from_value(uid: Any) -> str:
    """Strip window suffix ``__wYYYYMMDD_YYYYMMDD`` when present."""
    s = normalize_uid(uid)
    if "__w" in s:
        return s.split("__w", 1)[0]
    return s


def base_uid_from_imn_object(obj: Mapping[str, Any]) -> str:
    if "window_original_uid" in obj and obj["window_original_uid"] is not None:
        return normalize_uid(obj["window_original_uid"])
    return base_uid_from_value(obj.get("uid"))


def iter_imn_objects(path: Path):
    """Yield JSON objects from a JSONL.gz IMN file."""
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def discover_cohort_from_trajectory_dir(traj_dir: Path) -> Tuple[str, ...]:
    files = discover_imn_trajectory_files(traj_dir)
    if not files:
        raise CohortResolutionError(
            f"No generated trajectory files under {traj_dir} "
            "(expected user_*_*_trajectory.csv)."
        )
    ids = sorted({normalize_uid(uid) for uid, _ in files}, key=str)
    return tuple(ids)


def discover_cohort_from_imn_file(imn_file: Path) -> Tuple[str, ...]:
    if not imn_file.is_file():
        raise CohortResolutionError(f"Generated IMN file not found: {imn_file}")
    ids: Set[str] = set()
    for obj in iter_imn_objects(imn_file):
        ids.add(base_uid_from_imn_object(obj))
    if not ids:
        raise CohortResolutionError(f"No users found in generated IMN file: {imn_file}")
    return tuple(sorted(ids, key=str))


def load_cohort_user_ids_file(path: Path) -> Tuple[str, ...]:
    if not path.is_file():
        raise CohortResolutionError(f"Cohort user-id file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "selected_user_ids" in raw:
        raw = raw["selected_user_ids"]
    if not isinstance(raw, list) or not raw:
        raise CohortResolutionError(
            f"Cohort user-id file must be a JSON list or metadata with "
            f"selected_user_ids: {path}"
        )
    return tuple(sorted({normalize_uid(x) for x in raw}, key=str))


def load_run_config(run_root: Path) -> Tuple[Dict[str, Any], Path]:
    """Load experiment config; prefer resolved_config.yaml (includes CLI overrides)."""
    for name in ("resolved_config.yaml", "source_config.yaml"):
        cfg_path = run_root / name
        if cfg_path.is_file():
            with cfg_path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            return raw, cfg_path
    raise CohortResolutionError(
        f"No resolved_config.yaml or source_config.yaml under {run_root}"
    )


def run_seed_from_config(raw: Mapping[str, Any]) -> int:
    defaults = raw.get("defaults") or {}
    seed = defaults.get("seed")
    if seed is None:
        raise CohortResolutionError(
            "Run config is missing defaults.seed; required for cross-city real cohort sampling."
        )
    return int(seed)


def derive_cell_sample_seed(run_seed: int, source_city: str, target_city: str) -> int:
    key = f"{run_seed}:{source_city}:{target_city}".encode("utf-8")
    return int(zlib.crc32(key) & 0xFFFFFFFF)


def sorted_imn_user_ids(imns: Mapping[Any, Any]) -> Tuple[str, ...]:
    return tuple(sorted({normalize_uid(uid) for uid in imns}, key=str))


def apply_max_users_limit(
    user_ids: Sequence[str],
    max_users: Optional[int],
) -> Tuple[Tuple[str, ...], int, int]:
    """Return (limited_ids, count_before, count_after). IDs must already be sorted."""
    before = len(user_ids)
    if max_users is None:
        return tuple(user_ids), before, before
    if max_users <= 0:
        raise CohortResolutionError(f"--max-users must be positive, got {max_users}")
    limited = tuple(user_ids[: int(max_users)])
    return limited, before, len(limited)


def sample_target_real_cohort_user_ids(
    imns: Mapping[Any, Any],
    *,
    n_users: int,
    seed: int,
    real_imn_file: Path,
) -> Tuple[str, ...]:
    pool = sorted_imn_user_ids(imns)
    if n_users <= 0:
        raise CohortResolutionError(
            f"Generated user count must be positive for cross-city sampling (got {n_users})."
        )
    if n_users > len(pool):
        raise CohortResolutionError(
            f"Cannot sample {n_users} target real users from {real_imn_file}: "
            f"only {len(pool)} users available."
        )
    rng = random.Random(int(seed))
    return tuple(rng.sample(pool, n_users))


def resolve_cross_city_real_ids(
    imns: Mapping[Any, Any],
    *,
    target_city: str,
    n_users: int,
    seed: int,
    real_imn_file: Path,
) -> Tuple[Tuple[str, ...], str, Optional[int]]:
    """Default paper sampling, unless a fixed real cohort is configured."""
    fixed = fixed_real_uids(target_city)
    if fixed is None:
        real_ids = sample_target_real_cohort_user_ids(
            imns,
            n_users=n_users,
            seed=seed,
            real_imn_file=real_imn_file,
        )
        return real_ids, CROSS_CITY_TARGET_MATCHED_SIZE_COHORT, seed
    present = {base_uid_from_value(uid) for uid in imns}
    missing = [uid for uid in fixed if base_uid_from_value(uid) not in present]
    if missing:
        raise CohortResolutionError(
            f"Fixed real reference for {target_city} is missing "
            f"{len(missing)} user id(s) in {real_imn_file}: {missing[:20]}"
            + (f" (+{len(missing) - 20} more)" if len(missing) > 20 else "")
        )
    return tuple(fixed), CROSS_CITY_FIXED_REAL_COHORT, None


@dataclass(frozen=True)
class CohortResolution:
    """Resolved trajectory real-reference cohort for one source→target cell."""

    source_city: str
    target_city: str
    evaluation_mode: str
    generated_user_ids: Tuple[str, ...]
    real_reference_city: str
    real_cohort_user_ids: Tuple[str, ...]
    generated_user_count_before_max_users: int
    generated_user_count_after_max_users: int
    selected_real_user_count: int
    missing_same_city_user_ids: Tuple[str, ...]
    cross_city_sample_seed: Optional[int]
    source: str
    max_users_limit: Optional[int] = None
    generated_trajectories_dir: Optional[Path] = None
    generated_imn_file: Optional[Path] = None
    cohort_user_ids_file: Optional[Path] = None
    generated_trajectory_user_count: Optional[int] = None
    generated_imn_user_count: Optional[int] = None

    @property
    def generated_user_count(self) -> int:
        """Users in the generated IMN-cloning cohort after any --max-users limit."""
        return self.generated_user_count_after_max_users

    @property
    def cohort_user_ids(self) -> Tuple[str, ...]:
        """Backward-compatible alias: real cohort IDs used for filtering."""
        return self.real_cohort_user_ids

    @property
    def cohort_set(self) -> FrozenSet[str]:
        return frozenset(self.real_cohort_user_ids    )


def count_trajectory_users(generated_trajectories_dir: Optional[Path]) -> Optional[int]:
    """Return trajectory-file user count when the directory exists; else None."""
    if generated_trajectories_dir is None or not generated_trajectories_dir.is_dir():
        return None
    try:
        return len(discover_cohort_from_trajectory_dir(generated_trajectories_dir))
    except CohortResolutionError:
        return None


def resolve_graph_imn_real_reference(
    *,
    source_city: str,
    target_city: str,
    generated_imn_file: Path,
    real_imn_file: Path,
    run_seed: int,
    generated_trajectories_dir: Optional[Path] = None,
    cohort_user_ids_file: Optional[Path] = None,
    max_users: Optional[int] = None,
    real_imns: Optional[Mapping[Any, Any]] = None,
) -> CohortResolution:
    """Resolve graph/IMN real-reference cohort from the generated IMN file.

    Unlike trajectory measures, graph measures evaluate only users that have a
    successfully reconstructed generated IMN. Trajectory user counts are recorded
    for audit when available but do not define the cohort.
    """
    if not generated_imn_file.is_file():
        raise CohortResolutionError(f"Missing generated IMN file: {generated_imn_file}")
    if not real_imn_file.is_file():
        raise CohortResolutionError(f"Missing real IMN file: {real_imn_file}")

    trajectory_user_count = count_trajectory_users(generated_trajectories_dir)

    if cohort_user_ids_file is not None:
        generated_ids_full = load_cohort_user_ids_file(cohort_user_ids_file)
        gen_source = f"cohort_user_ids_file:{cohort_user_ids_file}"
    else:
        generated_ids_full = discover_cohort_from_imn_file(generated_imn_file)
        gen_source = f"generated_imn_file:{generated_imn_file}"

    generated_imn_user_count = len(generated_ids_full)
    generated_ids, n_before, n_after = apply_max_users_limit(generated_ids_full, max_users)
    if n_after == 0:
        raise CohortResolutionError(
            f"No generated IMN users found in {generated_imn_file}"
        )

    imns = dict(real_imns) if real_imns is not None else read_imn(real_imn_file)
    same_city = source_city.strip().lower() == target_city.strip().lower()

    if same_city:
        # Windowed IMN dicts are keyed by ``<uid>__wYYYYMMDD_YYYYMMDD``. Cohort IDs
        # are base UIDs, so exact-key lookup fails even when the user is present.
        sample_key = next(iter(imns), None)
        windowed_real = sample_key is not None and "__w" in normalize_uid(sample_key)
        if windowed_real:
            present_bases = {base_uid_from_value(k) for k in imns}
            missing = [uid for uid in generated_ids if uid not in present_bases]
            matched_ids = tuple(uid for uid in generated_ids if uid in present_bases)
            if not matched_ids:
                raise CohortResolutionError(
                    f"Same-city real cohort mismatch for {real_imn_file}: "
                    f"generated_imn_user_count={generated_imn_user_count}, "
                    f"generated_user_count_after_max_users={n_after}, "
                    f"matched_real_user_count=0, "
                    f"missing_user_ids={missing[:20]}"
                    + (f" (+{len(missing) - 20} more)" if len(missing) > 20 else "")
                )
            # Drop generated users with no real window IMN (sparse real weeks).
            generated_ids = matched_ids
            n_after = len(matched_ids)
            real_ids = matched_ids
            return CohortResolution(
                source_city=source_city,
                target_city=target_city,
                evaluation_mode=SAME_CITY_SAME_USER_COHORT,
                generated_user_ids=generated_ids,
                real_reference_city=target_city,
                real_cohort_user_ids=real_ids,
                generated_user_count_before_max_users=n_before,
                generated_user_count_after_max_users=n_after,
                selected_real_user_count=len(real_ids),
                missing_same_city_user_ids=tuple(missing),
                cross_city_sample_seed=None,
                source=gen_source,
                max_users_limit=max_users,
                generated_trajectories_dir=generated_trajectories_dir,
                generated_imn_file=generated_imn_file,
                cohort_user_ids_file=cohort_user_ids_file,
                generated_trajectory_user_count=trajectory_user_count,
                generated_imn_user_count=generated_imn_user_count,
            )

        missing = [uid for uid in generated_ids if find_imn_entry(imns, uid)[1] is None]
        if missing:
            raise CohortResolutionError(
                f"Same-city real cohort mismatch for {real_imn_file}: "
                f"generated_imn_user_count={generated_imn_user_count}, "
                f"generated_user_count_after_max_users={n_after}, "
                f"matched_real_user_count={n_after - len(missing)}, "
                f"missing_user_ids={missing[:20]}"
                + (f" (+{len(missing) - 20} more)" if len(missing) > 20 else "")
            )
        real_ids = generated_ids
        return CohortResolution(
            source_city=source_city,
            target_city=target_city,
            evaluation_mode=SAME_CITY_SAME_USER_COHORT,
            generated_user_ids=generated_ids,
            real_reference_city=target_city,
            real_cohort_user_ids=real_ids,
            generated_user_count_before_max_users=n_before,
            generated_user_count_after_max_users=n_after,
            selected_real_user_count=len(real_ids),
            missing_same_city_user_ids=tuple(),
            cross_city_sample_seed=None,
            source=gen_source,
            max_users_limit=max_users,
            generated_trajectories_dir=generated_trajectories_dir,
            generated_imn_file=generated_imn_file,
            cohort_user_ids_file=cohort_user_ids_file,
            generated_trajectory_user_count=trajectory_user_count,
            generated_imn_user_count=generated_imn_user_count,
        )

    sample_seed = derive_cell_sample_seed(run_seed, source_city, target_city)
    real_ids, evaluation_mode, used_seed = resolve_cross_city_real_ids(
        imns,
        target_city=target_city,
        n_users=n_after,
        seed=sample_seed,
        real_imn_file=real_imn_file,
    )
    return CohortResolution(
        source_city=source_city,
        target_city=target_city,
        evaluation_mode=evaluation_mode,
        generated_user_ids=generated_ids,
        real_reference_city=target_city,
        real_cohort_user_ids=real_ids,
        generated_user_count_before_max_users=n_before,
        generated_user_count_after_max_users=n_after,
        selected_real_user_count=len(real_ids),
        missing_same_city_user_ids=tuple(),
        cross_city_sample_seed=used_seed,
        source=gen_source,
        max_users_limit=max_users,
        generated_trajectories_dir=generated_trajectories_dir,
        generated_imn_file=generated_imn_file,
        cohort_user_ids_file=cohort_user_ids_file,
        generated_trajectory_user_count=trajectory_user_count,
        generated_imn_user_count=generated_imn_user_count,
    )


def resolve_trajectory_real_reference(
    *,
    source_city: str,
    target_city: str,
    generated_trajectories_dir: Path,
    real_imn_file: Path,
    run_seed: int,
    cohort_user_ids_file: Optional[Path] = None,
    max_users: Optional[int] = None,
    real_imns: Optional[Mapping[Any, Any]] = None,
) -> CohortResolution:
    """Resolve trajectory real-reference cohort for one IMN-cloning cell."""
    if not generated_trajectories_dir.is_dir():
        raise CohortResolutionError(
            f"Missing generated trajectories directory: {generated_trajectories_dir}"
        )
    if not real_imn_file.is_file():
        raise CohortResolutionError(f"Missing real IMN file: {real_imn_file}")

    if cohort_user_ids_file is not None:
        generated_ids_full = load_cohort_user_ids_file(cohort_user_ids_file)
        gen_source = f"cohort_user_ids_file:{cohort_user_ids_file}"
    else:
        generated_ids_full = discover_cohort_from_trajectory_dir(generated_trajectories_dir)
        gen_source = f"generated_trajectories_dir:{generated_trajectories_dir}"

    generated_ids, n_before, n_after = apply_max_users_limit(generated_ids_full, max_users)
    if n_after == 0:
        raise CohortResolutionError(
            f"No generated users found under {generated_trajectories_dir}"
        )

    imns = dict(real_imns) if real_imns is not None else read_imn(real_imn_file)
    same_city = source_city.strip().lower() == target_city.strip().lower()

    if same_city:
        missing = [uid for uid in generated_ids if find_imn_entry(imns, uid)[1] is None]
        if missing:
            raise CohortResolutionError(
                f"Same-city real cohort mismatch for {real_imn_file}: "
                f"generated_user_count_after_max_users={n_after}, "
                f"matched_real_user_count={n_after - len(missing)}, "
                f"missing_user_ids={missing[:20]}"
                + (f" (+{len(missing) - 20} more)" if len(missing) > 20 else "")
            )
        real_ids = generated_ids
        return CohortResolution(
            source_city=source_city,
            target_city=target_city,
            evaluation_mode=SAME_CITY_SAME_USER_COHORT,
            generated_user_ids=generated_ids,
            real_reference_city=target_city,
            real_cohort_user_ids=real_ids,
            generated_user_count_before_max_users=n_before,
            generated_user_count_after_max_users=n_after,
            selected_real_user_count=len(real_ids),
            missing_same_city_user_ids=tuple(),
            cross_city_sample_seed=None,
            source=gen_source,
            max_users_limit=max_users,
            generated_trajectories_dir=generated_trajectories_dir,
            cohort_user_ids_file=cohort_user_ids_file,
        )

    sample_seed = derive_cell_sample_seed(run_seed, source_city, target_city)
    real_ids, evaluation_mode, used_seed = resolve_cross_city_real_ids(
        imns,
        target_city=target_city,
        n_users=n_after,
        seed=sample_seed,
        real_imn_file=real_imn_file,
    )
    return CohortResolution(
        source_city=source_city,
        target_city=target_city,
        evaluation_mode=evaluation_mode,
        generated_user_ids=generated_ids,
        real_reference_city=target_city,
        real_cohort_user_ids=real_ids,
        generated_user_count_before_max_users=n_before,
        generated_user_count_after_max_users=n_after,
        selected_real_user_count=len(real_ids),
        missing_same_city_user_ids=tuple(),
        cross_city_sample_seed=used_seed,
        source=gen_source,
        max_users_limit=max_users,
        generated_trajectories_dir=generated_trajectories_dir,
        cohort_user_ids_file=cohort_user_ids_file,
    )


def resolve_imn_cloning_cohort(
    *,
    generated_trajectories_dir: Optional[Path],
    generated_imn_file: Optional[Path],
    cohort_user_ids_file: Optional[Path],
    source_city: str = "",
    target_city: str = "",
    real_imn_file: Optional[Path] = None,
    run_seed: Optional[int] = None,
    max_users: Optional[int] = None,
) -> CohortResolution:
    """Resolve cohort for CLI / single-cell runs."""
    if (
        generated_trajectories_dir is not None
        and source_city
        and target_city
        and real_imn_file is not None
        and run_seed is not None
    ):
        return resolve_trajectory_real_reference(
            source_city=source_city,
            target_city=target_city,
            generated_trajectories_dir=generated_trajectories_dir,
            real_imn_file=real_imn_file,
            run_seed=run_seed,
            cohort_user_ids_file=cohort_user_ids_file,
            max_users=max_users,
        )

    if cohort_user_ids_file is not None:
        ids_full = load_cohort_user_ids_file(cohort_user_ids_file)
        ids, n_before, n_after = apply_max_users_limit(ids_full, max_users)
        return CohortResolution(
            source_city=source_city,
            target_city=target_city,
            evaluation_mode=SAME_CITY_SAME_USER_COHORT,
            generated_user_ids=ids,
            real_reference_city=target_city or source_city,
            real_cohort_user_ids=ids,
            generated_user_count_before_max_users=n_before,
            generated_user_count_after_max_users=n_after,
            selected_real_user_count=len(ids),
            missing_same_city_user_ids=tuple(),
            cross_city_sample_seed=None,
            source=f"cohort_user_ids_file:{cohort_user_ids_file}",
            max_users_limit=max_users,
            generated_trajectories_dir=generated_trajectories_dir,
            generated_imn_file=generated_imn_file,
            cohort_user_ids_file=cohort_user_ids_file,
        )

    if generated_trajectories_dir is not None:
        ids_full = discover_cohort_from_trajectory_dir(generated_trajectories_dir)
        ids, n_before, n_after = apply_max_users_limit(ids_full, max_users)
        return CohortResolution(
            source_city=source_city,
            target_city=target_city,
            evaluation_mode=SAME_CITY_SAME_USER_COHORT,
            generated_user_ids=ids,
            real_reference_city=target_city or source_city,
            real_cohort_user_ids=ids,
            generated_user_count_before_max_users=n_before,
            generated_user_count_after_max_users=n_after,
            selected_real_user_count=len(ids),
            missing_same_city_user_ids=tuple(),
            cross_city_sample_seed=None,
            source=f"generated_trajectories_dir:{generated_trajectories_dir}",
            max_users_limit=max_users,
            generated_trajectories_dir=generated_trajectories_dir,
            generated_imn_file=generated_imn_file,
        )

    if generated_imn_file is not None:
        ids_full = discover_cohort_from_imn_file(generated_imn_file)
        ids, n_before, n_after = apply_max_users_limit(ids_full, max_users)
        return CohortResolution(
            source_city=source_city,
            target_city=target_city,
            evaluation_mode=SAME_CITY_SAME_USER_COHORT,
            generated_user_ids=ids,
            real_reference_city=target_city or source_city,
            real_cohort_user_ids=ids,
            generated_user_count_before_max_users=n_before,
            generated_user_count_after_max_users=n_after,
            selected_real_user_count=len(ids),
            missing_same_city_user_ids=tuple(),
            cross_city_sample_seed=None,
            source=f"generated_imn_file:{generated_imn_file}",
            max_users_limit=max_users,
            generated_imn_file=generated_imn_file,
        )

    raise CohortResolutionError(
        "Cannot resolve IMN-cloning cohort: provide generated trajectories/IMN paths "
        "and source/target/real_imn_file/run_seed for trajectory real-reference policy."
    )


def find_imn_entry(
    imns: Mapping[Any, Any], cohort_id: str
) -> Tuple[Optional[Any], Optional[Any]]:
    for variant in uid_variants(cohort_id):
        if variant in imns:
            return variant, imns[variant]
    return None, None


def filter_imn_dict_to_cohort(
    imns: Mapping[Any, Any],
    cohort_user_ids: Sequence[str],
    *,
    real_imn_file: Path,
    label: str = "real",
) -> Tuple[Dict[Any, Any], List[str]]:
    """Return IMN entries for exactly ``cohort_user_ids``; list any missing IDs."""
    matched: Dict[Any, Any] = {}
    missing: List[str] = []
    for cohort_id in cohort_user_ids:
        key, value = find_imn_entry(imns, cohort_id)
        if value is None:
            missing.append(cohort_id)
        else:
            matched[key] = value
    if missing:
        raise CohortResolutionError(
            f"{label} IMN cohort mismatch for {real_imn_file}: "
            f"generated_user_count={len(cohort_user_ids)}, "
            f"matched_{label}_user_count={len(matched)}, "
            f"missing_user_ids={missing[:20]}"
            + (f" (+{len(missing) - 20} more)" if len(missing) > 20 else "")
        )
    return matched, missing


def verify_cohort_coverage(
    loaded_users: Mapping[Any, Any],
    cohort_user_ids: Sequence[str],
    *,
    real_imn_file: Path,
    label: str = "real",
    base_uid_fn=None,
) -> None:
    if base_uid_fn is None:
        base_uid_fn = base_uid_from_value
    present = {base_uid_fn(uid) for uid in loaded_users}
    missing = [cid for cid in cohort_user_ids if cid not in present]
    if missing:
        raise CohortResolutionError(
            f"{label} cohort coverage failed for {real_imn_file}: "
            f"expected_user_count={len(cohort_user_ids)}, "
            f"matched_{label}_user_count={len(present)}, "
            f"missing_user_ids={missing[:20]}"
            + (f" (+{len(missing) - 20} more)" if len(missing) > 20 else "")
        )


def imn_object_in_cohort(obj: Mapping[str, Any], cohort_user_ids: FrozenSet[str]) -> bool:
    uid = normalize_uid(obj.get("uid"))
    if uid in cohort_user_ids:
        return True
    return base_uid_from_imn_object(obj) in cohort_user_ids


def _cohort_ids_satisfied_by_objects(
    cohort_user_ids: FrozenSet[str],
    objects: Sequence[Mapping[str, Any]],
) -> Set[str]:
    satisfied: Set[str] = set()
    for obj in objects:
        uid = normalize_uid(obj.get("uid"))
        base = base_uid_from_imn_object(obj)
        for cohort_id in cohort_user_ids:
            if cohort_id == uid or cohort_id == base:
                satisfied.add(cohort_id)
    return satisfied


def build_cohort_audit(
    *,
    resolution: CohortResolution,
    real_imn_file: Path,
    matched_real_user_count: int,
    real_graph_imn_file: Optional[Path] = None,
    matched_real_graph_user_count: Optional[int] = None,
    matched_competitor_user_count: Optional[int] = None,
) -> Dict[str, Any]:
    competitor_behavior = (
        f"first {resolution.max_users_limit} users by sorted trajectory_id "
        "(UrbanEPR/Smolak definitions unchanged)"
        if resolution.max_users_limit is not None
        else "all users (no --max-users limit; UrbanEPR/Smolak definitions unchanged)"
    )
    configured_real_imn_file = real_imn_file.resolve()
    effective_graph_real_imn_file = (
        real_graph_imn_file.resolve() if real_graph_imn_file is not None else configured_real_imn_file
    )
    return {
        "source_city": resolution.source_city,
        "target_city": resolution.target_city,
        "evaluation_mode": resolution.evaluation_mode,
        "generated_user_count_before_max_users": resolution.generated_user_count_before_max_users,
        "generated_user_count_after_max_users": resolution.generated_user_count_after_max_users,
        "generated_user_count": resolution.generated_user_count_after_max_users,
        "generated_trajectory_user_count": resolution.generated_trajectory_user_count,
        "generated_imn_user_count": resolution.generated_imn_user_count,
        "generated_user_ids": list(resolution.generated_user_ids),
        "max_users_limit": resolution.max_users_limit,
        "real_reference_city": resolution.real_reference_city,
        "configured_real_imn_file": str(configured_real_imn_file),
        "effective_graph_real_imn_file": str(effective_graph_real_imn_file),
        "real_imn_file": str(configured_real_imn_file),
        "selected_real_user_count": resolution.selected_real_user_count,
        "selected_real_user_ids": list(resolution.real_cohort_user_ids),
        "matched_real_user_count": matched_real_user_count,
        "matched_competitor_user_count": matched_competitor_user_count,
        "competitor_max_users_behavior": competitor_behavior,
        "missing_same_city_user_ids": list(resolution.missing_same_city_user_ids),
        "cross_city_sample_seed": resolution.cross_city_sample_seed,
        "cohort_source": resolution.source,
        "real_graph_imn_file": (
            str(real_graph_imn_file.resolve()) if real_graph_imn_file is not None else None
        ),
        "matched_real_graph_user_count": matched_real_graph_user_count,
        "generated_trajectories_dir": (
            str(resolution.generated_trajectories_dir.resolve())
            if resolution.generated_trajectories_dir is not None
            else None
        ),
        "generated_imn_file": (
            str(resolution.generated_imn_file.resolve())
            if resolution.generated_imn_file is not None
            else None
        ),
        "cohort_user_ids_file": (
            str(resolution.cohort_user_ids_file.resolve())
            if resolution.cohort_user_ids_file is not None
            else None
        ),
    }


def write_cohort_audit(path: Path, audit: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(audit), indent=2) + "\n", encoding="utf-8")


# Process-local cache: pattern measures (ST×N, ETR, FA, SA_HWO) repeatedly load the
# same cohort-filtered JSONL within a cell. Values are identical lists of dicts.
_FILTERED_IMN_OBJECT_CACHE: Dict[
    Tuple[str, int, int, str, Optional[FrozenSet[str]], Optional[int]], List[dict]
] = {}


def clear_filtered_imn_object_cache() -> None:
    """Drop cached IMN object lists (call between cells to bound memory)."""
    _FILTERED_IMN_OBJECT_CACHE.clear()


def load_filtered_imn_objects(
    path: Path,
    *,
    role: str,
    cohort_user_ids: Optional[FrozenSet[str]] = None,
    max_users: Optional[int] = None,
) -> List[dict]:
    """Load IMN JSONL objects with role-specific cohort / max_users rules (graph measures)."""
    resolved = path.resolve()
    try:
        st = resolved.stat()
        cache_key = (
            str(resolved),
            int(st.st_mtime_ns),
            int(st.st_size),
            str(role),
            cohort_user_ids,
            int(max_users) if max_users is not None else None,
        )
    except OSError:
        cache_key = None

    if cache_key is not None and cache_key in _FILTERED_IMN_OBJECT_CACHE:
        return _FILTERED_IMN_OBJECT_CACHE[cache_key]

    objects = list(iter_imn_objects(path))
    if role in ("imn", "real"):
        if cohort_user_ids is None:
            raise CohortResolutionError(
                f"IMN-cloning role {role!r} requires a resolved cohort "
                f"(file={path})."
            )
        filtered = [obj for obj in objects if imn_object_in_cohort(obj, cohort_user_ids)]
        satisfied = _cohort_ids_satisfied_by_objects(cohort_user_ids, filtered)
        missing = sorted(cohort_user_ids - satisfied, key=str)
        if missing:
            raise CohortResolutionError(
                f"{role} IMN cohort mismatch for {path}: "
                f"generated_user_count={len(cohort_user_ids)}, "
                f"matched_{role}_user_count={len(satisfied)}, "
                f"missing_user_ids={missing[:20]}"
                + (f" (+{len(missing) - 20} more)" if len(missing) > 20 else "")
            )
        if cache_key is not None:
            _FILTERED_IMN_OBJECT_CACHE[cache_key] = filtered
        return filtered

    objects.sort(key=lambda obj: str(obj.get("uid")))
    if max_users is not None:
        objects = objects[:max_users]
    if cache_key is not None:
        _FILTERED_IMN_OBJECT_CACHE[cache_key] = objects
    return objects
