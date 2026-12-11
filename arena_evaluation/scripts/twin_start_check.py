"""Twin-pair start check (B3-T6): do the seeing-crowd and blind-crowd runs of one stage and seed start every pedestrian at
the same position?

Reads ``dim_episodes.parquet`` and ``dim_pedestrians.parquet`` of benchmark roots. ``spawn_x`` and ``spawn_y`` there
are each pedestrian's first recorded engine state. A root passed with ``--seeing`` or ``--blind`` is that arm, which is
how runs launched with ``human.robots.visible:=true`` and ``:=false`` are told apart (the switch leaves the robots out of
the crowd's world state and does not set ``robot_blind``). For a root passed bare, an episode's arm is ``blind`` when
every pedestrian has ``robot_blind`` set and ``seeing`` when none has, and any other episode is skipped. Twins share
stage (the world when no stage was recorded), scenario and seed; their pedestrians are matched by name.

    python3 twin_start_check.py --seeing <root> --blind <root> [--csv out.csv] [--tolerance 0.005]

Prints one row per stage with the median and maximum start difference, then the overall median and maximum, and
exits 1 when the overall median rounds above the tolerance (the done-criterion is a median of 0.00 m).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import polars as pl

EPISODES = "dim_episodes.parquet"
PEDESTRIANS = "dim_pedestrians.parquet"
TWIN_KEY = ("stage_key", "scenario_key", "seed")
DEFAULT_TOLERANCE_M = 0.005


def _read(roots: dict[pathlib.Path, str | None], name: str) -> pl.DataFrame:
    """The table of every root, with the root and the arm it was passed as (null for a bare root)."""
    frames = []
    for root, arm in roots.items():
        path = root / name
        if not path.is_file():
            raise SystemExit(
                f"{path} is missing, run the benchmark's dimension step first"
            )
        frames.append(
            pl.read_parquet(path).with_columns(
                root=pl.lit(str(root)), root_arm=pl.lit(arm, dtype=pl.String)
            )
        )
    return pl.concat(frames, how="diagonal_relaxed")


def episode_arms(episodes: pl.DataFrame, pedestrians: pl.DataFrame) -> pl.DataFrame:
    """One row per episode with its twin key and its arm, seeing or blind: the arm its root was passed as, else its
    crowd condition; mixed or unrecorded crowds of a bare root are dropped."""
    ep = (
        episodes.with_columns(
            stage_key=pl.coalesce(pl.col("stage"), pl.col("world"), pl.lit("")),
            scenario_key=pl.coalesce(pl.col("scenario"), pl.lit(""))
            if "scenario" in episodes.columns
            else pl.lit(""),
        )
        .group_by("root", "run_id", "episode_id")
        .agg(
            pl.col("stage_key").first(),
            pl.col("scenario_key").first(),
            pl.col("seed").first(),
            pl.col("root_arm").first(),
        )
    )
    arms = pedestrians.group_by("root", "run_id", "episode_id").agg(
        blind=pl.col("robot_blind").fill_null(False).all()
        & pl.col("robot_blind").is_not_null().all(),
        seeing=(~pl.col("robot_blind").fill_null(True)).all(),
    )
    out = ep.join(arms, on=["root", "run_id", "episode_id"], how="inner").with_columns(
        arm=pl.coalesce(
            pl.col("root_arm"),
            pl.when(pl.col("blind"))
            .then(pl.lit("blind"))
            .when(pl.col("seeing"))
            .then(pl.lit("seeing"))
            .otherwise(None),
        )
    )
    return out.filter(pl.col("arm").is_not_null() & pl.col("seed").is_not_null()).drop(
        "blind", "seeing", "root_arm"
    )


def twin_differences(episodes: pl.DataFrame, pedestrians: pl.DataFrame) -> pl.DataFrame:
    """Start difference in metres of every pedestrian present in both twins, one row per pedestrian and twin pair.

    A stage and seed run more than once in an arm is paired on its first run in each arm, by run id and episode id.
    """
    arms = episode_arms(episodes, pedestrians).sort("run_id", "episode_id")
    first = arms.group_by(*TWIN_KEY, "arm", maintain_order=True).first()
    peds = pedestrians.with_columns(
        ped_key=pl.coalesce(pl.col("ped_name"), pl.col("ped_id"))
    ).select("root", "run_id", "episode_id", "ped_key", "spawn_x", "spawn_y")

    def side(arm: str) -> pl.DataFrame:
        eps = first.filter(pl.col("arm") == arm).select(
            "root", "run_id", "episode_id", *TWIN_KEY
        )
        return (
            eps.join(peds, on=["root", "run_id", "episode_id"])
            .rename(
                {
                    "run_id": f"run_{arm}",
                    "episode_id": f"episode_{arm}",
                    "spawn_x": f"x_{arm}",
                    "spawn_y": f"y_{arm}",
                }
            )
            .drop("root")
        )

    pairs = side("seeing").join(
        side("blind"), on=[*TWIN_KEY, "ped_key"], how="full", coalesce=True
    )
    return pairs.with_columns(
        diff_m=(
            (pl.col("x_seeing") - pl.col("x_blind")) ** 2
            + (pl.col("y_seeing") - pl.col("y_blind")) ** 2
        ).sqrt()
    )


def stage_table(diffs: pl.DataFrame) -> pl.DataFrame:
    """Per stage: twin pairs, matched and unmatched pedestrians, median and maximum start difference."""
    return (
        diffs.group_by("stage_key")
        .agg(
            pairs=pl.struct("scenario_key", "seed")
            .filter(pl.col("diff_m").is_not_null())
            .n_unique(),
            peds=pl.col("diff_m").is_not_null().sum(),
            unmatched=pl.col("diff_m").is_null().sum(),
            median_m=pl.col("diff_m").median(),
            max_m=pl.col("diff_m").max(),
        )
        .sort("stage_key")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "roots",
        nargs="*",
        type=pathlib.Path,
        help="benchmark roots whose arms come from robot_blind",
    )
    parser.add_argument(
        "--seeing",
        nargs="+",
        type=pathlib.Path,
        default=[],
        help="benchmark roots of the seeing-crowd arm",
    )
    parser.add_argument(
        "--blind",
        nargs="+",
        type=pathlib.Path,
        default=[],
        help="benchmark roots of the blind-crowd arm",
    )
    parser.add_argument(
        "--csv",
        type=pathlib.Path,
        help="write every pedestrian's start difference here",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE_M,
        help="largest overall median in metres that passes (default 0.005, i.e. 0.00 m at two decimals)",
    )
    args = parser.parse_args(argv)
    roots: dict[pathlib.Path, str | None] = (
        {root: None for root in args.roots}
        | dict.fromkeys(args.seeing, "seeing")
        | dict.fromkeys(args.blind, "blind")
    )
    if not roots:
        parser.error("pass --seeing and --blind roots, or bare roots")

    diffs = twin_differences(_read(roots, EPISODES), _read(roots, PEDESTRIANS))
    matched = diffs.filter(pl.col("diff_m").is_not_null())
    if matched.is_empty():
        print(
            "no twin pair found: need episodes of the same stage, scenario and seed in both a seeing and a blind arm",
            file=sys.stderr,
        )
        return 2
    if args.csv is not None:
        diffs.write_csv(args.csv)

    table = stage_table(diffs)
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_hide_dataframe_shape=True
    ):
        print(table)
    median = float(matched["diff_m"].median())  # pyright: ignore[reportArgumentType]
    peak = float(matched["diff_m"].max())  # pyright: ignore[reportArgumentType]
    unmatched = int(diffs["diff_m"].is_null().sum())
    print(
        f"stages: {table.height}  twin pairs: {int(table['pairs'].sum())}  pedestrians: {matched.height}  unmatched: {unmatched}"
    )
    print(f"median start difference: {median:.2f} m  max: {peak:.2f} m")
    return 0 if median <= args.tolerance else 1


if __name__ == "__main__":
    sys.exit(main())
