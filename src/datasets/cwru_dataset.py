from pathlib import Path

import numpy as np
import pandas as pd

from src.loaders.cwru import load_cwru_file
from src.preprocessing.signal_quality import signal_quality_summary
from src.preprocessing.windowing import window_signal


def build_cwru_window_dataset(
    manifest_path: str | Path, data_dir: str | Path, window_size: int, stride: int
) -> tuple[np.ndarray, pd.DataFrame]:
    manifest_file = Path(manifest_path)
    raw_data_dir = Path(data_dir)

    if not manifest_file.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_file}")

    if not raw_data_dir.is_dir():
        raise NotADirectoryError(f"Raw data directory not found: {raw_data_dir}")

    manifest = pd.read_csv(manifest_file)
    required_columns = {
        "file_name",
        "official_name",
        "label",
        "load_hp",
        "nominal_rpm",
        "sampling_rate_hz",
        "fault_size_in",
        "outer_race_position",
    }

    missing_columns = required_columns - set(manifest.columns)

    if missing_columns:
        raise ValueError(
            f"Manifest is missing required columns: {sorted(missing_columns)}"
        )

    if manifest.empty:
        raise ValueError("Manifest must not be empty")

    if manifest["file_name"].isna().any():
        raise ValueError("Manifest contains missing file names")

    if manifest["file_name"].duplicated().any():
        duplicate_files = manifest.loc[
            manifest["file_name"].duplicated(), "file_name"
        ].tolist()

        raise ValueError(f"Manifest contains duplicate files: {duplicate_files}")

    window_batches = []
    metadata_rows = []

    for row in manifest.itertuples(index=False):
        file_path = raw_data_dir / row.file_name

        record = load_cwru_file(file_path)

        quality = signal_quality_summary(record["signal"])

        if not quality["is_valid"]:
            raise ValueError(
                f"Signal quality check failed for {row.file_name}: {quality}"
            )

        file_windows, start_indices = window_signal(
            record["signal"], window_size, stride
        )

        window_batches.append(file_windows)

        for window_index, start_sample in enumerate(start_indices):
            end_sample = int(start_sample + window_size)

            window_id = f"{Path(row.file_name).stem}_{window_index:04d}"

            metadata_rows.append(
                {
                    "window_id": window_id,
                    "source_file": row.file_name,
                    "group_id": row.file_name,
                    "official_name": row.official_name,
                    "label": row.label,
                    "load_hp": row.load_hp,
                    "nominal_rpm": row.nominal_rpm,
                    "measured_rpm": record["rpm"],
                    "sampling_rate_hz": row.sampling_rate_hz,
                    "fault_size_in": row.fault_size_in,
                    "outer_race_position": row.outer_race_position,
                    "window_index": window_index,
                    "start_sample": int(start_sample),
                    "end_sample": end_sample,
                }
            )

    all_windows = np.concatenate(window_batches, axis=0)

    window_metadata = pd.DataFrame(metadata_rows)

    if all_windows.shape[0] != len(window_metadata):
        raise RuntimeError(
            f"Window and metadata counts do not match: "
            f"{all_windows.shape[0]} != {len(window_metadata)}"
        )

    return all_windows, window_metadata
