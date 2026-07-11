import pandas as pd 

df = pd.read_csv("data/ai4i2020.csv")


'''
failure_rate = df["Machine failure"].mean()


print(f"Failure Rate: {failure_rate:.2%}")



print(
    df.groupby("Machine failure")
    [
        "Tool wear [min]"
    ].mean()
)


print(
    df.groupby("Machine failure")
    [
        "Rotational speed [rpm]"
    ].mean()
)
'''

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for feature in features:
    print("=" * 50)
    print(feature)
    print(df.groupby("Machine failure")[feature].mean())