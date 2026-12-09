import pandas as pd
import glob

files = glob.glob("*.csv")

merged = (
    pd.concat(
        [pd.read_csv(f, usecols=["feature", "importance"]) for f in files],
        ignore_index=True,
    )
    .assign(importance=lambda d: pd.to_numeric(d["importance"], errors="coerce"))
    .dropna(subset=["feature", "importance"])
    .groupby("feature", as_index=False)["importance"].mean()
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)

print(merged)
merged.to_csv("merged_features.csv", index=False)