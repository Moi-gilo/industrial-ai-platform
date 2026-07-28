import pandas as pd
import pytest

from src.datasets.splitting import assign_load_based_splits

LOAD_TO_SPLIT = {
    0: "train",
    2: "validation",
    3: "test",
}

LABELS = [
    "normal",
    "inner_race",
    "ball",
    "outer_race",
]


def make_valid_metadata():
    rows = []

    for load_hp in (0, 2, 3):
        for label in LABELS:
            identifier = f"{label}_{load_hp}"

            rows.append(
                {
                    "window_id": identifier,
                    "group_id": f"{identifier}.mat",
                    "label": label,
                    "load_hp": load_hp,
                }
            )

    return pd.DataFrame(rows)


def test_assign_load_based_splits_maps_loads():
    metadata = make_valid_metadata()

    result = assign_load_based_splits(
        metadata,
        LOAD_TO_SPLIT,
    )

    assert set(result["split"]) == {
        "train",
        "validation",
        "test",
    }

    assert "split" not in metadata.columns


def test_assign_load_based_splits_rejects_leakage():
    metadata = make_valid_metadata()

    metadata.loc[0, "group_id"] = "shared.mat"
    metadata.loc[8, "group_id"] = "shared.mat"

    with pytest.raises(
        ValueError,
        match="multiple splits",
    ):
        assign_load_based_splits(
            metadata,
            LOAD_TO_SPLIT,
        )


def test_assign_load_based_splits_rejects_unmapped_load():
    metadata = make_valid_metadata()
    metadata.loc[0, "load_hp"] = 4

    with pytest.raises(
        ValueError,
        match="missing split assignments",
    ):
        assign_load_based_splits(
            metadata,
            LOAD_TO_SPLIT,
        )
