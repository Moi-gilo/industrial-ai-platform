
from src.analysis.correlation import select_correlation
from src.analysis.statistics import calculate_statistics
from src.preprocessing.quality import quality_summary
from src.preprocessing.filter import machine_failure_data
from src.visualization.charts import plot_bar
from src.preprocessing.summary import print_summary
from src.load_data import load_data
from src.analysis.overview import dataset_overview

def main():
    df = load_data("data/ai4i2020.csv")
    machine_failure_data_df = machine_failure_data(df)

    quality_result = quality_summary(df)
    statistics_result = calculate_statistics(machine_failure_data_df)
    overview_result = dataset_overview(df, "Machine failure")
    selected_features = select_correlation(
        df,
        "Machine failure",
        [
            "Machine failure",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF",
            "UDI"
        ],
        5
    )

    plot_bar(selected_features, "Top Correlation Features", "Features", "Correlation", "correlation.png")

    print_summary(
        quality_result,
        overview_result,
        statistics_result,
        selected_features
    )

if __name__ == "__main__":
    main()