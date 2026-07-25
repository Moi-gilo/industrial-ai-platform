import pandas as pd
def dataset_overview(df, target_column):
    """
    Generate a basic overview of the dataset.

    Parameters:
    df = df(DataFrame): input dataset.

    Returns:
    dict: Dataset overview information.
    """
    memory_bytes = df.memory_usage(deep = True).sum()
    overview = {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "memory_bytes": int(memory_bytes),
        "memory_mb": float(round(memory_bytes / (1024 ** 2), 2)),
        "numeric_features": len(df.select_dtypes(include = "number").columns),
        "categorical_features": len(df.select_dtypes(exclude = "number").columns),
        "target": target_column
    }
    return overview


if __name__ == "__main__":
    df = pd.read_csv("data/ai4i2020.csv")
    overview = dataset_overview(df, "Machine failure")
    print(overview)