
BOT_DIR = "deepseek/tls/*.csv"
NORMAL_DIR = "normal/tls/*.csv"
target = "Deepseek(TLS)"

from pathlib import Path
import pandas as pd
import numpy as np
import glob
import os
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import sys
if len(sys.argv) < 3:
    print("Usage:python decision_tree.py LLM http/tls")
    sys.exit()
# ---------- 0. Configure paths ----------
BOT_DIR    = f"{sys.argv[1]}/{sys.argv[2]}/"      # folder containing bot CSVs
NORMAL_DIR = f"normal/{sys.argv[2]}/"    # folder containing normal CSVs
BOT_GLOB    = "*.csv"
NORMAL_GLOB = "*.csv"
target = f"{sys.argv[1]}({sys.argv[2]})"
folder_name = "decision_tree"
Path(f"{folder_name}/{target}").mkdir(parents=True, exist_ok=True)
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
# Union of columns; missing columns become NaN and get dropped in cleaning
common_cols = [c for c in bot.columns if c in normal.columns]
df = pd.concat([bot[common_cols], normal[common_cols]],
               ignore_index=True, sort=False)

# Drop non-feature identifier columns (keep label / source_file for bookkeeping)
id_like = {"flow id", "src ip", "dst ip", "timestamp", "source ip",
           "destination ip", "src port", "dst port"}
drop_cols = [c for c in df.columns if c.lower() in id_like]
df = df.drop(columns=drop_cols, errors="ignore")

# ---------- 2. Clean ----------
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["label"])

# Keep source_file aside so we can do group-aware splits later
source = df["source_file"].copy()

X = df.drop(columns=["label", "source_file"]).select_dtypes(include=[np.number])
y = df["label"].astype(int)
X = X.loc[:, X.nunique() > 1]

print(f"\nMerged: {X.shape[0]} rows, {X.shape[1]} features, "f"bot={y.sum()}, normal={(1-y).sum()}, files={source.nunique()}")


# ---------- 3. Train / test split ----------
# Random split (simple). See note below on group-aware split.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# ---------- 4. Decision Tree ----------
dt = DecisionTreeClassifier(
    criterion="gini",
    max_depth=8,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
)
dt.fit(X_train, y_train)

# ---------- 5. Evaluate ----------
y_pred = dt.predict(X_test)
y_prob = dt.predict_proba(X_test)[:, 1]
with open(f"{folder_name}/{target}/accuracy.txt", "w", encoding="utf-8") as file:
    file.write(classification_report(y_test, y_pred, digits=4))
print(classification_report(y_test, y_pred, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
print(f"Tree depth: {dt.get_depth()}, leaves: {dt.get_n_leaves()}")
# ---------- 5b. Confusion matrix ----------
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=["actual_normal", "actual_bot"],
    columns=["pred_normal", "pred_bot"],
)
print("\nConfusion matrix:")

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["normal", "bot"])
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
ax.set_title(f"Confusion matrix — {target}")
plt.tight_layout()
plt.savefig(f"{folder_name}/{target}/rf_confusion_matrix_{target}.png", dpi=150)
plt.close(fig)
# ---------- 6. Feature importance ----------
importances = pd.DataFrame({
    "feature": X.columns,
    "importance": dt.feature_importances_,
}).sort_values("importance", ascending=False).reset_index(drop=True)
importances["cum_importance"] = importances["importance"].cumsum()

print("\nTop 20 features:")
print(importances.head(20).to_string(index=False))
importances.to_csv(f"{folder_name}/{target}/dt_feature_importance_{target}.csv", index=False)

n_95 = (importances["cum_importance"] < 0.95).sum() + 1
top_features = importances.head(n_95)["feature"].tolist()
print(f"\n{n_95} features cover 95% of importance")

# ---------- 7. Plot ----------
plt.figure(figsize=(8, 6))
plt.barh(importances.head(20)["feature"][::-1],
         importances.head(20)["importance"][::-1])
plt.xlabel("Gini importance")
plt.title("Top 20 Decision Tree features (multi-file)")
plt.tight_layout()
plt.savefig(f"{folder_name}/{target}/dt_importance_{target}.png", dpi=150)

# ---------- 8. Tree rules ----------
print("\nTop of the decision tree:")
print(export_text(dt, feature_names=list(X.columns), max_depth=3))

plt.figure(figsize=(20, 10))
plot_tree(dt, feature_names=list(X.columns), class_names=["normal", "bot"],
          filled=True, rounded=True, fontsize=8, max_depth=4)
plt.savefig(f"{folder_name}/{target}/dt_tree_{target}.png", dpi=150, bbox_inches="tight")