import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

# ---------- 1. Load and label ----------
bot = pd.read_csv("../results/deepseek/deeptls1118.csv")
normal = pd.read_csv("../results/normal/normal_tls_1202.csv")
target = "GPT"
bot["label"] = 1
normal["label"] = 0

common_cols = [c for c in bot.columns if c in normal.columns]
df = pd.concat([bot[common_cols], normal[common_cols]], ignore_index=True)

# Drop non-feature columns if present (IPs, timestamps, flow IDs, etc.)
drop_cols = [c for c in df.columns
             if c.lower() in ("flow id", "src ip", "dst ip", "timestamp",
                              "source ip", "destination ip", "src port", "dst port")]
df = df.drop(columns=[c for c in drop_cols if c != "label"], errors="ignore")

# ---------- 2. Clean ----------
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["label"])
X = df.drop(columns=["label"]).select_dtypes(include=[np.number])
y = df["label"].astype(int)

# Optional: drop constant columns
X = X.loc[:, X.nunique() > 1]

print(f"Features: {X.shape[1]}, Samples: {X.shape[0]}, "
      f"Bot: {y.sum()}, Normal: {(1-y).sum()}")

# ---------- 3. Train / test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# ---------- 4. Random Forest ----------
rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",   # useful if bot/normal counts are skewed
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

# Save full ranking
importances.to_csv(f"rf_feature_importance_{target}.csv", index=False)

# Features covering 95% of total importance
n_95 = (importances["cum_importance"] < 0.95).sum() + 1
top_features = importances.head(n_95)["feature"].tolist()
print(f"\n{n_95} features cover 95% of importance")

# ---------- 7. Quick plot ----------
plt.figure(figsize=(8, 6))
plt.barh(importances.head(20)["feature"][::-1],
         importances.head(20)["importance"][::-1])
plt.xlabel("Gini importance")
plt.title(f"Top 20 Random Forest features ({target})")
plt.tight_layout()
plt.savefig(f"rf_importance_{target}.png", dpi=150)