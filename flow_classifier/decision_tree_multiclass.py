import pandas as pd
import numpy as np
import glob
import os
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import sys
from pathlib import Path
# ---------- 0. Configure classes ----------
# Map: folder name -> class name. Add/remove entries freely.
target = sys.argv[1]

if len(sys.argv) < 2:
    print("Usage:python decision_tree_multiclass.py  http/tls")
    sys.exit()
save_folder = f"decision_tree/multiclass/{target}"
Path(save_folder).mkdir(parents=True, exist_ok=True)
CLASS_DIRS = {
    "deepseek":      f"deepseek/{target}/",       # class 0
    "gpt":           f"gpt/{target}/",      # class 1
    "claude":        f"claude/{target}/",       # class 2
    "grok":          f"grok/{target}/",
    "normal":        f"normal/{target}/",      # class 3
}
'''CLASS_DIRS = {
    "target1":      f"target1/{target}/",       # class 0
    "target2":      f"target2/{target}/",       # class 0
}'''
CSV_PATTERN = "*.csv"

# Class names in the order they become labels 0..N-1
CLASS_NAMES = list(CLASS_DIRS.keys())
print(f"Classes ({len(CLASS_NAMES)}): {CLASS_NAMES}")

# ---------- 1. Load all classes ----------
def load_class(class_name, folder):
    files = sorted(glob.glob(os.path.join(folder, CSV_PATTERN)))
    if not files:
        raise FileNotFoundError(f"No CSVs found for class '{class_name}' in {folder}")
    dfs = []
    for f in files:
        d = pd.read_csv(f)
        d["class_name"] = class_name
        d["source_file"] = os.path.basename(f)
        dfs.append(d)
        print(f"  [{class_name}] {f} -> {len(d)} rows")
    return pd.concat(dfs, ignore_index=True, sort=False)

frames = []
for cls, folder in CLASS_DIRS.items():
    frames.append(load_class(cls, folder))

df = pd.concat(frames, ignore_index=True, sort=False)

# Integer labels from CLASS_NAMES order
name_to_id = {name: i for i, name in enumerate(CLASS_NAMES)}
df["label"] = df["class_name"].map(name_to_id)

# ---------- 2. Drop identifiers ----------
id_like = {"flow id", "src ip", "dst ip", "timestamp", "source ip",
           "destination ip", "src port", "dst port"}
drop_cols = [c for c in df.columns if c.lower() in id_like]
df = df.drop(columns=drop_cols, errors="ignore")

# ---------- 3. Clean ----------
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["label"])

source = df["source_file"].copy()

X = df.drop(columns=["label", "class_name", "source_file"]).select_dtypes(include=[np.number])
y = df["label"].astype(int)

# Drop constant columns
X = X.loc[:, X.nunique() > 1]

print(f"\nMerged: {X.shape[0]} rows, {X.shape[1]} features")
print(y.value_counts().rename(index=name_to_id and {v: k for k, v in name_to_id.items()}))

# ---------- 4. Train / test split ----------
# Group-aware split keeps whole sessions in train or test.
# For multi-class, GroupShuffleSplit may not stratify perfectly; inspect class counts.
gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=source))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("\nTrain class counts:", y_train.value_counts().sort_index().to_dict())
print("Test  class counts:", y_test.value_counts().sort_index().to_dict())

# Alternative simple stratified split (use if class coverage is critical):
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.3, stratify=y, random_state=42
# )

# ---------- 5. Decision Tree (multi-class) ----------
dt = DecisionTreeClassifier(
    criterion="gini",
    max_depth=12,               # deeper than binary; more classes need more splits
    min_samples_leaf=5,
    class_weight="balanced",    # handles uneven class sizes
    random_state=42,
)
dt.fit(X_train, y_train)

# ---------- 6. Evaluate ----------
y_pred = dt.predict(X_test)
print("\nClassification report:")
print(classification_report(y_test, y_pred,
                            target_names=CLASS_NAMES, digits=4))
print(f"Tree depth: {dt.get_depth()}, leaves: {dt.get_n_leaves()}")

cm = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=range(len(CLASS_NAMES))),
                  index=CLASS_NAMES, columns=CLASS_NAMES)
print("\nConfusion matrix (rows=true, cols=pred):")
print(cm)

# --- Confusion matrix: raw counts ---
cm_raw = confusion_matrix(y_test, y_pred, labels=range(len(CLASS_NAMES)))
cm_raw_df = pd.DataFrame(cm_raw, index=CLASS_NAMES, columns=CLASS_NAMES)
print("\nConfusion matrix — raw counts (rows=true, cols=pred):")
print(cm_raw_df)

# --- Confusion matrix: row-normalized (recall per class on diagonal) ---
cm_norm = confusion_matrix(y_test, y_pred,
                           labels=range(len(CLASS_NAMES)),
                           normalize="true")
cm_norm_df = pd.DataFrame(np.round(cm_norm, 3),
                          index=CLASS_NAMES, columns=CLASS_NAMES)
print("\nConfusion matrix — row-normalized (diagonal = recall):")
print(cm_norm_df)

# --- Save both as CSVs ---
#cm_raw_df.to_csv("cm_raw_counts.csv")
#cm_norm_df.to_csv("cm_row_normalized.csv")

# --- Heatmap of raw counts ---
fig, ax = plt.subplots(figsize=(8, 6))
ConfusionMatrixDisplay(cm_raw, display_labels=CLASS_NAMES).plot(
    ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45
)
ax.set_title(f"Confusion Matrix — raw counts ({len(CLASS_NAMES)} classes)")
plt.tight_layout()
plt.savefig(f"{save_folder}/cm_raw.png", dpi=150)

# --- Heatmap of row-normalized ---
fig, ax = plt.subplots(figsize=(8, 6))
ConfusionMatrixDisplay(cm_norm, display_labels=CLASS_NAMES).plot(
    ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45, values_format=".3f"
)
ax.set_title(f"Confusion Matrix — row-normalized ({len(CLASS_NAMES)} classes)")
plt.tight_layout()
plt.savefig(f"{save_folder}/cm_normalized.png", dpi=150)

# ---------- 7. Feature importance ----------
importances = pd.DataFrame({
    "feature": X.columns,
    "importance": dt.feature_importances_,
}).sort_values("importance", ascending=False).reset_index(drop=True)
importances["cum_importance"] = importances["importance"].cumsum()

print("\nTop 20 features:")
print(importances.head(20).to_string(index=False))
importances.to_csv(f"{save_folder}/dt_multiclass_feature_importance.csv", index=False)

n_95 = (importances["cum_importance"] < 0.95).sum() + 1
top_features = importances.head(n_95)["feature"].tolist()
print(f"\n{n_95} features cover 95% of importance")

# ---------- 8. Plot ----------
plt.figure(figsize=(8, 6))
plt.barh(importances.head(20)["feature"][::-1],
         importances.head(20)["importance"][::-1])
plt.xlabel("Gini importance")
plt.title(f"Top 20 Decision Tree features ({len(CLASS_NAMES)} classes)")
plt.tight_layout()
plt.savefig(f"{save_folder}/dt_multiclass_importance.png", dpi=150)

# ---------- 9. Tree rules (works for multi-class) ----------
print("\nTop of the decision tree:")
print(export_text(dt, feature_names=list(X.columns), max_depth=3))

plt.figure(figsize=(22, 12))
plot_tree(dt, feature_names=list(X.columns),
          class_names=CLASS_NAMES, filled=True, rounded=True,
          fontsize=8, max_depth=4)
plt.savefig(f"{save_folder}/dt_multiclass_tree.png", dpi=150, bbox_inches="tight")