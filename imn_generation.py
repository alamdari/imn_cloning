import pandas as pd
import numpy as np
import json
import gzip
import datetime
import networkx as nx
from networkx.readwrite import json_graph
import argparse
import sys
import os
sys.path.append('libs')

from trajectory import Trajectory
import trajectory_segmenter as trajectory_segmenter
from individual_mobility_network import build_imn

TRIP_TABLE_COLS = (
    "StartTime",
    "StopTime",
    "StartLon",
    "StartLat",
    "StopLon",
    "StopLat",
)

POINT_TABLE_COLS = (
    "id",
    "longitude",
    "latitude",
    "timestamp",
)


def trajectories_from_presegmented_points(user_df, vehicle_uid, trajectory_id_column):
    """
    Build trajectories directly from pre-segmented point rows.

    Expected columns in user_df:
      - trajectory_id_column: identifier of each trip/trajectory
      - longitude, latitude, timestamp

    Each unique trajectory_id becomes one Trajectory object (no segmentation).
    """
    user_df = user_df.copy()
    trajs_dict = {}
    traj_id = 0

    for _, g in user_df.groupby(trajectory_id_column, sort=False):
        if "point_seq" in g.columns:
            g = g.sort_values(["timestamp", "point_seq"])
        else:
            g = g.sort_values("timestamp")
        points = g[["longitude", "latitude", "timestamp"]].values.tolist()
        if len(points) < 2:
            continue

        start_time = float(points[0][2])
        end_time = float(points[-1][2])
        if end_time < start_time:
            start_time, end_time = end_time, start_time
        duration = float(max(1.0, end_time - start_time))

        trajs_dict[traj_id] = Trajectory(
            id=traj_id,
            object=[[float(p[0]), float(p[1]), float(p[2])] for p in points],
            vehicle=int(vehicle_uid),
            length=None,
            duration=duration,
            start_time=start_time,
            end_time=end_time,
        )
        traj_id += 1

    return trajs_dict


def _trip_times_to_utc(series, input_timezone):
    """Localize naive trip times to ``input_timezone``, then convert to UTC."""
    if series.dt.tz is None:
        series = series.dt.tz_localize(input_timezone)
    return series.dt.tz_convert("UTC")


def trajectories_from_trip_rows(user_df, vehicle_uid, input_timezone=None):
    """
    One CSV row = one trip = one Trajectory with two points [lon, lat, unix_seconds].

    Trajectory ids (keys in the returned dict) are sequential per user: 0, 1, 2, ...
    This is the trip/trajectory identifier within that user; it is not the user id.

    Skips rows with unparseable times. Ensures end time > start time.

    If ``input_timezone`` is None, naive timestamps keep the historical encoding:
    ``Timestamp.value // 10**9`` (wall digits stored as epoch). If a timezone is
    given, naive ``StartTime`` / ``StopTime`` values are localized to that zone
    and then stored as UTC Unix seconds.
    """
    user_df = user_df.copy()
    st = pd.to_datetime(user_df["StartTime"], errors="coerce", format="mixed")
    et = pd.to_datetime(user_df["StopTime"], errors="coerce", format="mixed")
    if input_timezone is not None:
        st = _trip_times_to_utc(st, input_timezone)
        et = _trip_times_to_utc(et, input_timezone)
    user_df["_st"] = st
    user_df["_et"] = et
    user_df = user_df.dropna(subset=["_st", "_et"])
    user_df = user_df.sort_values("_st")

    trajs_dict = {}
    traj_id = 0  # sequential trip/trajectory id for this user (not the user id)
    for _, row in user_df.iterrows():
        t0 = int(row["_st"].value // 10**9)
        t1 = int(row["_et"].value // 10**9)
        lon_s, lat_s = float(row["StartLon"]), float(row["StartLat"])
        lon_e, lat_e = float(row["StopLon"]), float(row["StopLat"])
        if t1 < t0:
            t0, t1 = t1, t0
            (lon_s, lat_s), (lon_e, lat_e) = (lon_e, lat_e), (lon_s, lat_s)
        if t1 == t0:
            t1 += 1
        obj = [
            [lon_s, lat_s, float(t0)],
            [lon_e, lat_e, float(t1)],
        ]
        trajs_dict[traj_id] = Trajectory(
            id=traj_id,
            object=obj,
            vehicle=int(vehicle_uid),
            length=None,
            duration=float(t1 - t0),
            start_time=float(t0),
            end_time=float(t1),
        )
        traj_id += 1
    return trajs_dict

def key2str(k):
    if isinstance(k, tuple):
        return str(k)
    elif isinstance(k, datetime.time):
        return str(k)
    elif isinstance(k, np.int64):
        return str(k)
    elif isinstance(k, np.float64):
        return str(k)
    return k


def clear_tuples4json(o):
    if isinstance(o, dict):
        return {key2str(k): clear_tuples4json(o[k]) for k in o}
    return o


def agenda_converter(o):
    if isinstance(o, datetime.datetime):
        return o.__str__()
    elif isinstance(o, datetime.timedelta):
        return o.__str__()
    elif isinstance(o, Trajectory):
        return o.to_json()
    elif isinstance(o, nx.DiGraph):
        # return json_graph.node_link_data(o, {'link': 'edges', 'source': 'from', 'target': 'to'})
        return json_graph.node_link_data(o, 
                                         source="from",
                                         target="to",
                                         edges="edges")
    else:
        return o.__str__()


def _cli_error(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def _format_invalid_row(df: pd.DataFrame, pos: int, field: str, user_col: str) -> str:
    row = df.iloc[pos]
    uid = row[user_col] if user_col in df.columns else "<unknown>"
    return (
        f"row_index={df.index[pos]} user={uid!r} field={field!r} value={row[field]!r}"
    )


def _validate_finite_numeric_column(
    df: pd.DataFrame, field: str, user_col: str, *, label: str
) -> None:
    nums = pd.to_numeric(df[field], errors="coerce")
    bad = ~np.isfinite(nums.to_numpy(dtype=float, copy=False))
    if not bad.any():
        return
    pos = int(np.flatnonzero(bad)[0])
    _cli_error(
        f"invalid {label}: {_format_invalid_row(df, pos, field, user_col)} "
        f"(require finite numeric values; refusing silent coerce)"
    )


def _validate_coordinate_ranges(
    df: pd.DataFrame, lon_fields, lat_fields, user_col: str
) -> None:
    for field in lon_fields:
        nums = pd.to_numeric(df[field], errors="coerce")
        bad = (nums < -180) | (nums > 180)
        if bad.any():
            pos = int(np.flatnonzero(bad.to_numpy())[0])
            _cli_error(
                f"invalid longitude range: {_format_invalid_row(df, pos, field, user_col)} "
                f"(require longitude in [-180, 180])"
            )
    for field in lat_fields:
        nums = pd.to_numeric(df[field], errors="coerce")
        bad = (nums < -90) | (nums > 90)
        if bad.any():
            pos = int(np.flatnonzero(bad.to_numpy())[0])
            _cli_error(
                f"invalid latitude range: {_format_invalid_row(df, pos, field, user_col)} "
                f"(require latitude in [-90, 90])"
            )


def _validate_integer_user_ids(df: pd.DataFrame, user_col: str) -> None:
    series = df[user_col]
    missing = series.isna() | series.astype(str).str.strip().isin(["", "nan", "None", "<NA>"])
    if missing.any():
        pos = int(np.flatnonzero(missing.to_numpy())[0])
        _cli_error(
            f"missing user id: {_format_invalid_row(df, pos, user_col, user_col)} "
            f"(require non-missing integer user ids)"
        )

    for pos, val in enumerate(series.tolist()):
        if isinstance(val, bool):
            _cli_error(
                f"invalid user id: {_format_invalid_row(df, pos, user_col, user_col)} "
                f"(require integer user ids; refusing silent coerce)"
            )
        try:
            as_float = float(val)
            if not np.isfinite(as_float) or float(int(as_float)) != as_float:
                raise ValueError
            int(as_float)
        except (TypeError, ValueError, OverflowError):
            _cli_error(
                f"invalid user id: {_format_invalid_row(df, pos, user_col, user_col)} "
                f"(require integer user ids; refusing silent coerce)"
            )


def _validate_trajectory_ids(df: pd.DataFrame, traj_col: str, user_col: str) -> None:
    series = df[traj_col]
    missing = series.isna() | series.astype(str).str.strip().isin(["", "nan", "None", "<NA>"])
    if not missing.any():
        return
    pos = int(np.flatnonzero(missing.to_numpy())[0])
    _cli_error(
        f"missing trajectory id: {_format_invalid_row(df, pos, traj_col, user_col)} "
        f"(require non-missing --trajectory_id_column values in --presegmented mode)"
    )


def _validate_datetime_column(
    df: pd.DataFrame, field: str, user_col: str
) -> None:
    parsed = pd.to_datetime(df[field], errors="coerce", format="mixed")
    bad = parsed.isna().to_numpy()
    if not bad.any():
        return
    pos = int(np.flatnonzero(bad)[0])
    _cli_error(
        f"invalid timestamp: {_format_invalid_row(df, pos, field, user_col)} "
        f"(require parseable datetimes; refusing silent coerce)"
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate Individual Mobility Network (IMN) records from a CSV. "
            "Each normal run writes a fresh gzip JSONL file (does not append to "
            "an existing output)."
        )
    )
    parser.add_argument("input_filename", type=str, help="Path to the input CSV file")
    parser.add_argument(
        "output_filename",
        type=str,
        help=(
            "Path to the output json.gz file. Always created/truncated for this "
            "run after input validation (not appended)."
        ),
    )
    
    # Segmentation parameters (ignored when --trip_endpoints is set)
    parser.add_argument("--temporal_thr", type=int, default=20, help="Temporal threshold in minutes")
    parser.add_argument("--spatial_thr", type=int, default=50, help="Spatial threshold in meters")

    parser.add_argument(
        "--trip_endpoints",
        action="store_true",
        help=(
            "Input rows are trips with start/stop times and coordinates (e.g. Shenzhen export); "
            "skip trajectory_segmenter and use one Trajectory per row (two points each). "
            f"Required columns include {TRIP_TABLE_COLS}. "
            "Group rows by --user_id_column (person/vehicle); each row is one trip. "
            "Trajectory ids inside each user are sequential 0,1,2,... "
            "Incompatible with --presegmented."
        ),
    )
    parser.add_argument(
        "--user_id_column",
        type=str,
        default="ObjectID",
        help="Column with the user/person/vehicle id when --trip_endpoints is set (default: ObjectID). Not the trip id.",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help=(
            "Optional label for outputs: if set and --save_trajectories is omitted, "
            "trajectories are written under data/<dataset>_trajectories/ (one JSON per user)."
        ),
    )
    parser.add_argument(
        "--presegmented",
        action="store_true",
        help=(
            "Treat input as already segmented trajectories (non-trip-endpoint mode). "
            "Skips trajectory_segmenter and builds one Trajectory per --trajectory_id_column within each user. "
            "Incompatible with --trip_endpoints."
        ),
    )
    parser.add_argument(
        "--trajectory_id_column",
        type=str,
        default="trajectory_id",
        help="Trip/trajectory id column used with --presegmented (default: trajectory_id).",
    )

    # Optional trajectory saving
    parser.add_argument("--save_trajectories", type=str, default=None, 
                       help="Directory to save trajectories (one JSON per user). If omitted but --dataset is set, uses data/<dataset>_trajectories/")
    
    args = parser.parse_args()

    if args.trip_endpoints and args.presegmented:
        _cli_error(
            "--trip_endpoints and --presegmented cannot be used together; "
            "choose one input mode."
        )

    input_filename = args.input_filename
    output_filename = args.output_filename
    save_trajectories = args.save_trajectories
    if save_trajectories is None and args.dataset:
        save_trajectories = os.path.join("data", f"{args.dataset}_trajectories")
    temporal_thr = args.temporal_thr * 60
    spatial_thr = args.spatial_thr
    
    # min number of trajectories after segmentation for a user to be considered as
    # a user with enough mobility
    min_trajs_no = 2 

    points_df = pd.read_csv(input_filename)

    if args.trip_endpoints:
        missing = [c for c in TRIP_TABLE_COLS if c not in points_df.columns]
        if missing:
            _cli_error(
                f"--trip_endpoints missing columns {missing}; required: {TRIP_TABLE_COLS}"
            )
        if args.user_id_column not in points_df.columns:
            _cli_error(f"--user_id_column {args.user_id_column!r} not in CSV")
        group_col = args.user_id_column
        _validate_integer_user_ids(points_df, group_col)
        for field in ("StartLon", "StartLat", "StopLon", "StopLat"):
            _validate_finite_numeric_column(
                points_df, field, group_col, label="coordinate"
            )
        _validate_coordinate_ranges(
            points_df,
            lon_fields=("StartLon", "StopLon"),
            lat_fields=("StartLat", "StopLat"),
            user_col=group_col,
        )
        _validate_datetime_column(points_df, "StartTime", group_col)
        _validate_datetime_column(points_df, "StopTime", group_col)
        n_users = points_df[group_col].nunique()
        print(points_df.head())
        print(f"\nTrip-endpoint mode: grouping by {group_col!r}, segmentation skipped.")
        print(f"Processing {n_users} users...")
    else:
        missing = [c for c in POINT_TABLE_COLS if c not in points_df.columns]
        if missing:
            _cli_error(
                f"input dataframe missing columns {missing}; required: {POINT_TABLE_COLS}"
            )
        if args.presegmented and args.trajectory_id_column not in points_df.columns:
            _cli_error(
                f"--presegmented requires --trajectory_id_column "
                f"{args.trajectory_id_column!r} in CSV"
            )
        group_col = "id"
        _validate_integer_user_ids(points_df, group_col)
        if args.presegmented:
            _validate_trajectory_ids(
                points_df, args.trajectory_id_column, group_col
            )
        _validate_finite_numeric_column(
            points_df, "longitude", group_col, label="coordinate"
        )
        _validate_finite_numeric_column(
            points_df, "latitude", group_col, label="coordinate"
        )
        _validate_coordinate_ranges(
            points_df,
            lon_fields=("longitude",),
            lat_fields=("latitude",),
            user_col=group_col,
        )
        _validate_finite_numeric_column(
            points_df, "timestamp", group_col, label="timestamp"
        )
        print(points_df.head())
        if args.presegmented:
            print(
                f"\nPre-segmented mode: grouping by 'id', trajectories by "
                f"{args.trajectory_id_column!r}, segmentation skipped."
            )
        print(f"\nProcessing {len(points_df.groupby('id'))} users...")
    if save_trajectories:
        os.makedirs(save_trajectories, exist_ok=True)
        print(f"  → Will save trajectories to: {save_trajectories}/")
    print()

    # Open only after validation so a failed run does not truncate a good output.
    with gzip.GzipFile(output_filename, "w") as fout:
        user_count = 0
        for uid, user_data in points_df.groupby(group_col):
            user_count += 1
            try:
                uid_int = int(uid)
            except (TypeError, ValueError):
                print(f"[{user_count}] Skip user key {uid!r}: cannot convert to int")
                continue

            if args.trip_endpoints:
                trajs_dict = trajectories_from_trip_rows(user_data, uid_int)
            else:
                points = user_data.sort_values(by=['timestamp'])[
                    ['longitude','latitude','timestamp']].values.tolist()
                if args.presegmented:
                    trajs_dict = trajectories_from_presegmented_points(
                        user_data, uid_int, args.trajectory_id_column
                    )
                else:
                    trajs_dict = trajectory_segmenter.segment_trajectories(
                        points, uid_int, temporal_thr=temporal_thr, spatial_thr=spatial_thr)

            # Save trajectories if requested (one file per user)
            if save_trajectories and len(trajs_dict) > min_trajs_no:
                traj_record = {
                    'uid': int(uid_int),
                    'num_trajectories': len(trajs_dict),
                    'trajectories': trajs_dict
                }
                traj_filename = os.path.join(save_trajectories, f"user_{uid}_trajectories.json")
                with open(traj_filename, 'w') as traj_fout:
                    json.dump(clear_tuples4json(traj_record), traj_fout, default=agenda_converter)

            imh = {'uid': int(uid_int), 'trajectories': trajs_dict}

            if len(trajs_dict) <= min_trajs_no:
                if user_count % 10 == 0:
                    print(f"[{user_count}] User {uid}: {len(trajs_dict)} trajectories (skipped - too few)")
                continue

            imn = build_imn(imh)
            if imn is not None:
                imn["uid"] = uid
                json_str = '%s\n' % json.dumps(clear_tuples4json(imn), default=agenda_converter)
                fout.write(json_str.encode('utf-8'))

                print(f"[{user_count}] User {uid}: {len(trajs_dict)} trajectories → IMN created")
            else:
                print(f"[{user_count}] User {uid}: {len(trajs_dict)} trajectories → IMN failed")

if __name__ == '__main__':
    main()
