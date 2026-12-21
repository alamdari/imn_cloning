"""Explicit generated-cell selection for IMN builders.

Cell IDs match the builder job labels:

  exp1/<city>
  exp2/<source>__<target>
  exp3/<mix_id>

Paper cell sets (use these with ``--generated-cells``):

  Full-period: exp1/milan, exp1/zurich, exp1/shenzhen,
               exp2/zurich__shenzhen, exp2/shenzhen__zurich
  Windowed:    exp2/milan__zurich, exp2/milan__shenzhen,
               exp2/zurich__milan, exp2/shenzhen__milan,
               exp2/zurich__shenzhen, exp2/shenzhen__zurich,
               exp3/relcal_milan_shenzhen_to_zurich,
               exp3/relcal_milan_zurich_to_shenzhen,
               exp3/relcal_zurich_shenzhen_to_milan

The literal token ``all`` discovers every generated cell that already has a
``synthetic_trajectories`` directory. It is an explicit opt-in, not a default.
Missing or invalid IDs fail the run; unselected cells are not created.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

GeneratedImnJob = Tuple[str, Path, Path]
DiscoverGeneratedJobs = Callable[[], Iterable[GeneratedImnJob]]

ALL_GENERATED_CELLS_TOKEN = "all"
VALID_EXPERIMENT_PREFIXES = ("exp1", "exp2", "exp3")

PAPER_FULL_PERIOD_GENERATED_CELLS: tuple[str, ...] = (
    "exp1/milan",
    "exp1/zurich",
    "exp1/shenzhen",
    "exp2/zurich__shenzhen",
    "exp2/shenzhen__zurich",
)

PAPER_WINDOWED_GENERATED_CELLS: tuple[str, ...] = (
    "exp2/milan__zurich",
    "exp2/milan__shenzhen",
    "exp2/zurich__milan",
    "exp2/shenzhen__milan",
    "exp2/zurich__shenzhen",
    "exp2/shenzhen__zurich",
    "exp3/relcal_milan_shenzhen_to_zurich",
    "exp3/relcal_milan_zurich_to_shenzhen",
    "exp3/relcal_zurich_shenzhen_to_milan",
)

GENERATED_CELLS_HELP = (
    "Generated cell IDs to build. Required when --only is all or imn_cloning. "
    "Repeatable; comma-separated values are accepted. "
    "IDs: exp1/<city>, exp2/<source>__<target>, exp3/<mix_id>. "
    "Use the literal token 'all' to process every generated cell that already "
    "has a synthetic_trajectories directory. Missing or unknown IDs fail the "
    "run; unselected cells are left untouched."
)

DRY_RUN_HELP = (
    "Validate generated-cell selection and print the jobs that would run. "
    "Does not build IMNs or create cell output directories."
)


class GeneratedCellSelectionError(ValueError):
    """Invalid, missing, or incomplete generated-cell selection."""


def add_generated_cells_argument(parser) -> None:
    parser.add_argument(
        "--generated-cells",
        action="append",
        default=None,
        metavar="ID",
        help=GENERATED_CELLS_HELP,
    )
    parser.add_argument("--dry-run", action="store_true", help=DRY_RUN_HELP)


def parse_generated_cell_args(raw: Optional[Sequence[str]]) -> Optional[List[str]]:
    """Flatten repeatable/comma-separated --generated-cells values, preserving order."""
    if raw is None:
        return None
    items: List[str] = []
    seen: set[str] = set()
    for chunk in raw:
        for part in str(chunk).split(","):
            part = part.strip()
            if not part or part in seen:
                continue
            seen.add(part)
            items.append(part)
    return items


def normalize_generated_cell_id(raw: str) -> str:
    text = str(raw).strip()
    if text == ALL_GENERATED_CELLS_TOKEN:
        return ALL_GENERATED_CELLS_TOKEN
    if "/" not in text:
        raise GeneratedCellSelectionError(
            f"invalid generated cell id {raw!r}; expected exp1/<city>, "
            "exp2/<source>__<target>, or exp3/<mix_id>"
        )
    kind, name = text.split("/", 1)
    kind = kind.strip()
    name = name.strip()
    if kind not in VALID_EXPERIMENT_PREFIXES or not name or "/" in name:
        raise GeneratedCellSelectionError(
            f"invalid generated cell id {raw!r}; expected exp1/<city>, "
            "exp2/<source>__<target>, or exp3/<mix_id>"
        )
    if kind == "exp2":
        parts = name.split("__")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise GeneratedCellSelectionError(
                f"invalid generated cell id {raw!r}; exp2 ids are <source>__<target>"
            )
    return f"{kind}/{name}"


def generated_cell_paths(
    run_root: Path, cell_id: str, output_root_name: str
) -> tuple[Path, Path]:
    """Return (traj_dir, out_dir) for a normalized generated cell id."""
    kind, name = cell_id.split("/", 1)
    if kind == "exp1":
        traj_dir = run_root / "exp1_local_mobility" / name / "synthetic_trajectories"
        out_dir = (
            run_root / output_root_name / "imn_cloning" / "exp1_local_mobility" / name
        )
    elif kind == "exp2":
        traj_dir = run_root / "exp2_remote_mobility" / name / "synthetic_trajectories"
        out_dir = (
            run_root / output_root_name / "imn_cloning" / "exp2_remote_mobility" / name
        )
    elif kind == "exp3":
        traj_dir = (
            run_root
            / "exp3_multi_source"
            / name
            / "generation"
            / "synthetic_trajectories"
        )
        out_dir = (
            run_root / output_root_name / "imn_cloning" / "exp3_multi_source" / name
        )
    else:
        raise GeneratedCellSelectionError(
            f"invalid generated cell id {cell_id!r}; expected exp1/<city>, "
            "exp2/<source>__<target>, or exp3/<mix_id>"
        )
    return traj_dir, out_dir


def resolve_generated_imn_jobs(
    run_root: Path,
    requested_raw: Optional[Sequence[str]],
    *,
    output_root_name: str,
    building_generated: bool,
    discover_jobs: DiscoverGeneratedJobs,
) -> tuple[List[str], List[GeneratedImnJob]]:
    """Resolve requested generated cells to (label, traj_dir, out_dir) jobs.

    When ``building_generated`` is true, ``--generated-cells`` is required.
    Requested IDs whose trajectory directory is missing are reported and fail
    the run; they are never silently omitted.
    """
    requested = parse_generated_cell_args(requested_raw)
    if not building_generated:
        if requested:
            raise GeneratedCellSelectionError(
                "--generated-cells is only valid when building generated IMNs "
                "(--only all or --only imn_cloning)"
            )
        return [], []
    if not requested:
        raise GeneratedCellSelectionError(
            "building generated IMNs requires --generated-cells "
            "(cell ids such as exp1/milan, or the literal token 'all')"
        )

    if ALL_GENERATED_CELLS_TOKEN in requested:
        if requested != [ALL_GENERATED_CELLS_TOKEN]:
            raise GeneratedCellSelectionError(
                "'all' cannot be combined with other --generated-cells ids"
            )
        jobs = list(discover_jobs())
        if not jobs:
            raise GeneratedCellSelectionError(
                "no generated cells with a synthetic_trajectories directory "
                f"under {run_root}"
            )
        selected = [label for label, _, _ in jobs]
        return [ALL_GENERATED_CELLS_TOKEN], jobs

    invalid: List[str] = []
    missing: List[str] = []
    jobs: List[GeneratedImnJob] = []
    normalized: List[str] = []
    for raw in requested:
        try:
            cell_id = normalize_generated_cell_id(raw)
        except GeneratedCellSelectionError as exc:
            invalid.append(str(exc))
            continue
        normalized.append(cell_id)
        traj_dir, out_dir = generated_cell_paths(run_root, cell_id, output_root_name)
        if not traj_dir.is_dir():
            missing.append(f"{cell_id} (missing trajectory directory: {traj_dir})")
            continue
        jobs.append((cell_id, traj_dir, out_dir))

    if invalid or missing:
        parts: List[str] = []
        if invalid:
            parts.append("invalid generated cell id(s):\n  " + "\n  ".join(invalid))
        if missing:
            parts.append(
                "requested generated cell(s) have no trajectory directory:\n  "
                + "\n  ".join(missing)
            )
        raise GeneratedCellSelectionError("\n".join(parts))
    return normalized, jobs
