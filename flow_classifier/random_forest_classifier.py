import pandas as pd
import numpy as np
import glob
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

# ---------- 0. Configure paths ----------
BOT_DIR    = "deepseek/tls/"      # folder containing bot CSVs
NORMAL_DIR = "normal/tls/"    # folder containing normal CSVs
BOT_GLOB    = "*.csv"
NORMAL_GLOB = "*.csv"
target = "deepseek(tls)"

def load_folder(folder, pattern, label):
    """Load every CSV in folder matching pattern, tag label + source_file."""
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    if not files:
        raise FileNotFoundError(f"No files matched {folder}{pattern}")
    dfs = []
    for f in files:
        d = pd.read_csv(f)
        d["label"] = label
        d["source_file"] = os.path.basename(f)
        dfs.append(d)
        print(f"  loaded {f}  -> {len(d)} rows, {d.shape[1]-2} features")
    return pd.concat(dfs, ignore_index=True, sort=False)

print("Loading bot CSVs:")
bot = load_folder(BOT_DIR, BOT_GLOB, label=1)

print("Loading normal CSVs:")
normal = load_folder(NORMAL_DIR, NORMAL_GLOB, label=0)

# ---------- 1. Align columns across all files ----------
common_cols = [c for c in bot.columns if c in normal.columns]
df = pd.concat([bot[common_cols], normal[common_cols]],
               ignore_index=True, sort=False)

# Drop non-feature identifier columns
id_like = {"flow id", "src ip", "dst ip", "timestamp", "source ip",
           "destination ip", "src port", "dst port"}
drop_cols = [c for c in df.columns if c.lower() in id_like]
df = df.drop(columns=drop_cols, errors="ignore")

# ---------- 2. Clean ----------
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["label"])

source = df["source_file"].copy()   # keep for group-aware split

X = df.drop(columns=["label", "source_file"]).select_dtypes(include=[np.number])
y = df["label"].astype(int)
X = X.loc[:, X.nunique() > 1]

print(f"\nMerged: {X.shape[0]} rows, {X.shape[1]} features, "
      f"bot={y.sum()}, normal={(1-y).sum()}, files={source.nunique()}")

# ---------- 3. Train / test split ----------
# Simple random split:
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.3, stratify=y, random_state=42
# )

# Group-aware split (recommended when CSVs are per-session):
gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=source))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# ---------- 4. Random Forest ----------
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,           # forest tolerates deep trees; bagging controls variance
    min_samples_leaf=2,
    max_features="sqrt",      # default for classification
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)
rf.fit(X_train, y_train)

# ---------- 5. Evaluate ----------
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]
print(classification_report(y_test, y_pred, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# ---------- 6. Feature importance ----------
importances = pd.DataFrame({
    "feature": X.columns,
    "importance": rf.feature_importances_,
}).sort_values("importance", ascending=False).reset_index(drop=True)
importances["cum_importance"] = importances["importance"].cumsum()

print("\nTop 20 features:")
print(importances.head(20).to_string(index=False))
importances.to_csv(f"rf_feature_importance_{target}.csv", index=False)

n_95 = (importances["cum_importance"] < 0.95).sum() + 1
top_features = importances.head(n_95)["feature"].tolist()
print(f"\n{n_95} features cover 95% of importance")

# ---------- 7. Plot ----------
plt.figure(figsize=(8, 6))
plt.barh(importances.head(20)["feature"][::-1],
         importances.head(20)["importance"][::-1])
plt.xlabel("Gini importance")
plt.title(f"Top 20 Random Forest features ({target})")
plt.tight_layout()
plt.savefig(f"rf_importance_{target}.png", dpi=150)

# ---------- 8. Optional: retrain on top-K features and re-evaluate ----------
rf_top = RandomForestClassifier(
    n_estimators=500, min_samples_leaf=2, max_features="sqrt",
    class_weight="balanced", n_jobs=-1, random_state=42,
)
rf_top.fit(X_train[top_features], y_train)
y_prob_top = rf_top.predict_proba(X_test[top_features])[:, 1]
print(f"Reduced model ROC-AUC on {len(top_features)} features: "
      f"{roc_auc_score(y_test, y_prob_top):.4f}")