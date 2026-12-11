"""The twin-pair start check pairs seeing and blind runs by stage and seed and measures each pedestrian's start difference."""

from __future__ import annotations

import importlib.util
import pathlib

import polars as pl

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2] / "scripts" / "twin_start_check.py"
)
_spec = importlib.util.spec_from_file_location("twin_start_check", _SCRIPT)
assert _spec is not None and _spec.loader is not None
twin_start_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(twin_start_check)


def _bench(root: pathlib.Path, run_id: str, shift_m: float) -> pathlib.Path:
    root.mkdir()
    stages = range(3)
    pl.DataFrame(
        {
            "run_id": [run_id] * 3,
            "episode_id": list(stages),
            "robot_id": ["r"] * 3,
            "stage": [f"s{i}" for i in stages],
            "world": ["w"] * 3,
            "seed": [33 + i for i in stages],
        }
    ).write_parquet(root / "dim_episodes.parquet")
    rows = [
        {
            "run_id": run_id,
            "episode_id": i,
            "ped_id": str(p),
            "ped_name": f"ped_{p}",
            "spawn_x": float(p) + shift_m,
            "spawn_y": float(i),
            "robot_blind": False,
        }
        for i in stages
        for p in range(4)
    ]
    pl.DataFrame(rows).write_parquet(root / "dim_pedestrians.parquet")
    return root


def test_identical_twins_pass_with_a_zero_median(tmp_path: pathlib.Path) -> None:
    seeing = _bench(tmp_path / "seeing", "a", 0.0)
    blind = _bench(tmp_path / "blind", "b", 0.0)
    assert twin_start_check.main(["--seeing", str(seeing), "--blind", str(blind)]) == 0


def test_shifted_twins_fail_and_report_the_shift(tmp_path: pathlib.Path) -> None:
    seeing = _bench(tmp_path / "seeing", "a", 0.0)
    blind = _bench(tmp_path / "blind", "b", 0.53)
    episodes = twin_start_check._read(
        {seeing: "seeing", blind: "blind"}, twin_start_check.EPISODES
    )
    pedestrians = twin_start_check._read(
        {seeing: "seeing", blind: "blind"}, twin_start_check.PEDESTRIANS
    )
    diffs = twin_start_check.twin_differences(episodes, pedestrians)
    assert diffs.height == 12
    assert abs(diffs["diff_m"].median() - 0.53) < 1e-9
    assert twin_start_check.main(["--seeing", str(seeing), "--blind", str(blind)]) == 1
