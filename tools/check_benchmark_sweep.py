"""Compare two installed EvEMTBench readers against published partitions."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from gridwaveforms.contract_check import sidecars_for


FOLDERS = {
    "double_line": "DoubleLine",
    "cigre_mv": "CigreMVGrid",
    "testgrid_110kv": "TestGrid110kV",
    "ieee39": "IEEE39BusSystem",
}
READERS = ("pinned", "main")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def select_episodes(labels, splits, grid):
    prefix = f"adapt_grid:{grid}:"
    ids = set.intersection(*[
        {int(line.removeprefix(prefix)) for line in split.read_text().splitlines()
         if line.startswith(prefix)}
        for split in splits
    ])
    eligible = labels[labels.sample_id.isin(ids)].sort_values(["sample_id", "window_idx"])
    episodes = eligible.drop_duplicates("sample_id").set_index("sample_id")
    if episodes.empty:
        raise ValueError(f"{grid}: no episode in both training splits and the partition")
    onset = eligible[eligible.status.eq("fault_start")]
    first = onset.sample_id.iloc[0] if not onset.empty else episodes.index[0]
    chosen = [first]
    for column in ("event_family", "event_type"):
        remaining = episodes.drop(index=chosen)
        if remaining.empty:
            break
        different = remaining[remaining[column].ne(episodes.loc[first, column])]
        chosen.append((different if not different.empty else remaining).index[0])
    return [{
        "id": int(sid),
        "event_family": episodes.loc[sid, "event_family"],
        "event_type": episodes.loc[sid, "event_type"],
        "statuses": sorted(eligible.loc[eligible.sample_id.eq(sid), "status"].unique()),
    } for sid in chosen]


def run_reader(args, reader, command, log):
    env = dict(os.environ, PYTHONPATH=str(args.readers / reader),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with log.open("w") as stream:
        result = subprocess.run([sys.executable, *map(str, command)], env=env,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{reader} exited {result.returncode}; see {log}")


def check_partition(args, grid, family, directory, source, pin):
    expected = dict(pin["file_sha256"], manifest=pin["manifest_sha256"])
    expected.pop("x", None)
    paths = sidecars_for(source / pin["x_file"])
    for label, digest in expected.items():
        if sha256(paths[label]) != digest:
            raise ValueError(f"{paths[label]}: published digest mismatch")
    probe = (
        "import json, sys; from evemtbench.data.windows import load_windows; "
        "p = load_windows(sys.argv[1], sys.argv[2], directory=sys.argv[3]); "
        "p.y.to_parquet(sys.argv[4]); print(json.dumps([p.X.shape, list(p.feature_names)]))"
    )
    shapes = []
    frames = []
    for reader in READERS:
        stem = directory / reader
        labels = stem.with_suffix(".parquet")
        log = stem.with_suffix(".log")
        run_reader(args, reader, ["-c", probe, grid, family, source, labels], log)
        shapes.append(json.loads(log.read_text().splitlines()[-1]))
        frames.append(pd.read_parquet(labels))
    shape, names = shapes[0]
    if shapes[0] != shapes[1] or shape != [pin["shape"][axis] for axis in ("n", "l", "f")]:
        raise ValueError(f"{grid}/{family}: reader shape or channel order mismatch")
    if names != json.loads(paths["meta"].read_text())["feature_names"]:
        raise ValueError(f"{grid}/{family}: channel order differs from metadata")
    pd.testing.assert_frame_equal(*frames, check_exact=True)
    pd.testing.assert_frame_equal(frames[0], pd.read_parquet(paths["y"]), check_exact=True)
    return {"shape": shape, "sidecars_verified": sorted(expected)}, frames[0]


def check_episode(args, grid, source, splits, directory, sid):
    outputs = []
    timing = []
    for reader, split in zip(READERS, splits):
        output = directory / f"{sid}-{reader}"
        log = output.with_suffix(".log")
        settings = args.settings / "adapt_grid" / FOLDERS[grid] / "settings_clean.csv"
        script = Path(__file__).with_name("check_benchmark_episode.py")
        run_reader(args, reader, [script, source, settings, split, output,
                                  "--episode", sid, "--grid", grid], log)
        partition = output / "windows" / FOLDERS[grid]
        paths = sidecars_for(next(partition.glob("X_*.raw")))
        outputs.append({key: sha256(paths[key]) for key in ("x", "y")})
        line = next(line for line in log.read_text().splitlines()
                    if line.startswith("Maximum timing differences: "))
        timing.append(json.loads(line.removeprefix("Maximum timing differences: ")))
    if outputs[0] != outputs[1] or timing[0] != timing[1]:
        raise ValueError(f"{grid}/{sid}: round-trip files or timing differ between readers")
    return timing[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "settings", "readers", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    metadata = [args.readers / reader / "evemtbench" for reader in READERS]
    pins = [json.loads((root / "data/input_digests.json").read_text())["entries"]
            for root in metadata]
    failed = False
    grids = ("double_line", "cigre_mv") if args.pilot else FOLDERS
    for grid in grids:
        families = ("adapt_grid",) if args.pilot else ("adapt_grid", "benchmark")
        for family in families:
            key = f"{grid}/{family}"
            directory = args.output / f"{grid}-{family}"
            directory.mkdir()
            source = args.data / family / "windows" / FOLDERS[grid]
            row = {"partition": key}
            try:
                if pins[0][key] != pins[1][key]:
                    raise ValueError("published input pins differ between revisions")
                info, labels = check_partition(args, grid, family, directory, source, pins[0][key])
                row.update(info)
                if family == "adapt_grid":
                    splits = [root / "splits/v1.0/held_out" / grid / "train.txt"
                              for root in metadata]
                    episodes = select_episodes(labels, splits, grid)
                    if args.pilot:
                        episodes = [{"id": 0}] if grid == "double_line" else episodes[:1]
                    row["episodes"] = episodes
                    print(json.dumps({"partition": key, "selected": episodes}), flush=True)
                    for episode in episodes:
                        try:
                            episode["timing"] = check_episode(
                                args, grid, source, splits, directory, episode["id"]
                            )
                        except (OSError, ValueError, AssertionError, RuntimeError) as exc:
                            episode["error"] = str(exc)
                            failed = True
            except (OSError, ValueError, AssertionError, RuntimeError, KeyError) as exc:
                row["error"] = str(exc)
                failed = True
            print(json.dumps(row), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
