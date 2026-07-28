from pathlib import Path

from scipy.io import loadmat


def load_cwru_file(file_path: str | Path) -> dict:
    """
    Load one CWRU MAT file and return its drive-end signal and RPM when available
    """

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != ".mat":
        raise ValueError(f"Expected a MAT file: {path}")

    mat_data = loadmat(path)

    file_id = path.stem.zfill(3)

    signal_key = f"X{file_id}_DE_time"
    rpm_key = f"X{file_id}RPM"

    if signal_key not in mat_data:
        raise ValueError(f"Drive-end signal not found: {signal_key}")

    signal = mat_data[signal_key].squeeze()

    if rpm_key in mat_data:
        rpm = mat_data[rpm_key].squeeze().item()
    else:
        rpm = None

    if signal.ndim != 1:
        raise ValueError(f"Expected a one-dimensional signal, got: {signal.shape}")

    return {
        "signal": signal,
        "rpm": rpm,
        "source_file": path.name,
    }


if __name__ == "__main__":
    data_dir = Path("data/raw/cwru")

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for mat_file in sorted(data_dir.glob("*.mat"), key=lambda path: int(path.stem)):
        record = load_cwru_file(mat_file)

        print(record["source_file"], record["signal"].shape, record["rpm"])
