"""Stage the raw waveform stream directly and checkpoint its committed prefix."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from gridwaveforms.config import MainConfig
from gridwaveforms.windows_helper import get_window_file_paths


def _sync(handle: BinaryIO) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def _write_waveforms(handle: BinaryIO, payload: memoryview) -> None:
    if handle.write(payload) != len(payload):
        raise OSError("Short write while staging waveforms.")


class DirectWaveforms:
    def __init__(self, path: Path, config: MainConfig, run_key: str) -> None:
        self.stage = path.with_name(f"{path.name}.{run_key}.part")
        self.checkpoint = self.stage.with_suffix(".json")
        self.config = config
        self.run_key = run_key
        self.rows: list[dict[str, Any]] = []
        self.end = 0

    def _label_path(self, batch_id: int) -> Path:
        directory, _, filename = get_window_file_paths(
            self.config, batch_id, run_key=self.run_key
        )
        return Path(directory) / filename

    def resume_rows(self) -> list[dict[str, Any]]:
        """Drop uncommitted bytes and recover batch metadata in waveform order."""
        try:
            rows = json.loads(self.checkpoint.read_text(encoding="utf-8"))
            end, previous, geometry = 0, -1, None
            for row in rows:
                batch_id = row["batch_id"]
                count, width, channels = (
                    row["num_windows"], row["window_length"], row["num_features"]
                )
                if (
                    batch_id <= previous or min(count, width, channels) <= 0
                    or row["byte_start"] != end or not row["valid"]
                    or row["X_path"] != str(self.stage)
                    or (geometry is not None and geometry != (width, channels))
                ):
                    raise ValueError("Invalid waveform checkpoint geometry or order.")
                previous, geometry = batch_id, (width, channels)
                end += count * width * channels * np.dtype(np.float32).itemsize
                labels = self._label_path(batch_id)
                with pq.ParquetFile(labels) as file:
                    if (
                        row["byte_end"] != end or Path(row["y_path"]) != labels
                        or file.metadata.num_rows != count
                    ):
                        raise ValueError("Waveform checkpoint disagrees with batch labels.")
            with self.stage.open("r+b") as output:
                size = os.fstat(output.fileno()).st_size
                if size < end:
                    raise ValueError("Waveform staging file is shorter than its checkpoint.")
                if size > end:
                    output.truncate(end)
            self.rows, self.end = rows, end
        except (OSError, ValueError, KeyError, TypeError):
            # Also covers a process exiting after promotion, when the stage no longer exists.
            self.stage.unlink(missing_ok=True)
            self.clear_checkpoint()
        return [
            {key: value for key, value in row.items() if key not in {"byte_start", "byte_end"}}
            for row in self.rows
        ]

    def append(self, data: np.ndarray, labels: pd.DataFrame, row: dict[str, Any]) -> None:
        data = np.ascontiguousarray(data, dtype=np.float32)
        payload = memoryview(data).cast("B")
        label_path = self._label_path(row["batch_id"])
        temporary_labels = label_path.with_suffix(".parquet.part")
        labels.to_parquet(temporary_labels, index=False)
        with temporary_labels.open("r+b") as file:
            _sync(file)
        os.replace(temporary_labels, label_path)
        with self.stage.open("ab") as output:
            if output.tell() != self.end:
                raise OSError("Waveform staging length changed unexpectedly.")
            _write_waveforms(output, payload)
            _sync(output)

        end = self.end + len(payload)
        checkpoint_row = dict(row, byte_start=self.end, byte_end=end)
        temporary_checkpoint = self.checkpoint.with_suffix(".json.part")
        with temporary_checkpoint.open("wb") as file:
            file.write(json.dumps([*self.rows, checkpoint_row]).encode("utf-8"))
            _sync(file)
        os.replace(temporary_checkpoint, self.checkpoint)
        self.rows.append(checkpoint_row)
        self.end = end

    def clear_checkpoint(self) -> None:
        self.checkpoint.unlink(missing_ok=True)
        self.checkpoint.with_suffix(".json.part").unlink(missing_ok=True)
