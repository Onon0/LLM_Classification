import os
import glob
import numpy as np
import pandas as pd
from scapy.all import rdpcap, IP, TCP, UDP
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_auc_score, roc_curve
)
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns


# ---------------------------------------------------------------
# 1. FEATURE EXTRACTION FROM PCAP
# ---------------------------------------------------------------
def extract_session_features(pcap_file, session_timeout=30.0):
    """
    Parse a PCAP file and extract per-session (5-tuple) features.
    A session = bidirectional flow grouped by (src, sport, dst, dport, proto).
    """
    try:
        packets = rdpcap(pcap_file)
    except Exception as e:
        print(f"[!] Could not read {pcap_file}: {e}")
        return []

    sessions = {}  # key: normalized 5-tuple -> list of packet records

    for pkt in packets:
        if IP not in pkt:
            continue

        ip = pkt[IP]
        proto = ip.proto
        sport = dport = 0
        tcp_flags = 0
        payload_len = 0

        if TCP in pkt:
            sport, dport = pkt[TCP].sport, pkt[TCP].dport
            tcp_flags = int(pkt[TCP].flags)
        elif UDP in pkt:
            sport, dport = pkt[UDP].sport, pkt[UDP].dport

        # Normalize direction so both directions map to one session
        key = tuple(sorted([(ip.src, sport), (ip.dst, dport)])) + (proto,)

        payload_len = len(pkt.payload) if pkt.payload else 0

        sessions.setdefault(key, []).append({
            "time": float(pkt.time),
            "size": len(pkt),
            "payload_len": payload_len,
            "is_outgoing": ip.src == key[0][0],
            "tcp_flags": tcp_flags,
        })

    features = []
    for key, pkts in sessions.items():
        if len(pkts) < 2:   # skip trivial sessions
            continue

        times = np.array([p["time"] for p in pkts])
        sizes = np.array([p["size"] for p in pkts])
        payloads = np.array([p["payload_len"] for p in pkts])
        flags = np.array([p["tcp_flags"] for p in pkts])
        directions = np.array([p["is_outgoing"] for p in pkts])

        iats = np.diff(times)
        duration = times[-1] - times[0]

        features.append({
            "pkt_count": len(pkts),
            "duration": duration,
            "bytes_total": sizes.sum(),
            "bytes_mean": sizes.mean(),
            "bytes_std": sizes.std() if len(sizes) > 1 else 0,
            "bytes_min": sizes.min(),
            "bytes_max": sizes.max(),
            "payload_mean": payloads.mean(),
            "payload_std": payloads.std() if len(payloads) > 1 else 0,
            "iat_mean": iats.mean() if len(iats) else 0,
            "iat_std": iats.std() if len(iats) > 1 else 0,
            "iat_min": iats.min() if len(iats) else 0,
            "iat_max": iats.max() if len(iats) else 0,
            "pkt_rate": len(pkts) / duration if duration > 0 else 0,
            "byte_rate": sizes.sum() / duration if duration > 0 else 0,
            "out_ratio": directions.mean(),
            "syn_count": int(np.sum((flags & 0x02) != 0)),
            "fin_count": int(np.sum((flags & 0x01) != 0)),
            "rst_count": int(np.sum((flags & 0x04) != 0)),
            "psh_count": int(np.sum((flags & 0x08) != 0)),
            "ack_count": int(np.sum((flags & 0x10) != 0)),
            "proto": int(key[-1]),
        })

    return features


# ---------------------------------------------------------------
# 2. BUILD DATASET
# ---------------------------------------------------------------
def build_dataset(human_pcap_paths, bot_pcap_paths):
    """
    human_pcap_paths / bot_pcap_paths: list of file paths OR a directory.
    """
    def _expand(p):
        if isinstance(p, str) and os.path.isdir(p):
            return glob.glob(os.path.join(p, "*.pcap")) + \
                   glob.glob(os.path.join(p, "*.pcapng"))
        return p if isinstance(p, list) else [p]

    human_files = _expand(human_pcap_paths)
    bot_files = _expand(bot_pcap_paths)

    rows = []
    for label, files in [(0, human_files), (1, bot_files)]:
        for f in files:
            print(f"[+] Extracting: {f}  (label={'bot' if label else 'human'})")
            for feat in extract_session_features(f):
                feat["label"] = label
                rows.append(feat)

    if not rows:
        raise RuntimeError("No sessions extracted. Check your PCAP files.")

    df = pd.DataFrame(rows)
    print(f"\n Dataset shape: {df.shape}")
    print(f"    Human sessions: {(df.label==0).sum()}")
    print(f"    Bot sessions:   {(df.label==1).sum()}")
    return df


# ---------------------------------------------------------------
# 3. TRAIN & EVALUATE
# ---------------------------------------------------------------
def train_and_evaluate(df):
    feature_cols = [c for c in df.columns if c != "label"]
    X = df[feature_cols].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    y_proba = clf.predict_proba(X_test_s)[:, 1]

    print("\n===== RESULTS =====")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC : {roc_auc_score(y_test, y_proba):.4f}\n")
    print(classification_report(y_test, y_pred,
                                target_names=["human", "bot"]))

    # Cross-validation
    cv_scores = cross_val_score(clf, scaler.transform(X), y, cv=5, scoring="f1")
    print(f"5-fold CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["human", "bot"],
                yticklabels=["human", "bot"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=120)
    plt.show()

    # Feature importance
    imp = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nTop-10 features:")
    print(imp.head(10).to_string())

    plt.figure(figsize=(8, 6))
    imp.head(15)[::-1].plot(kind="barh", color="steelblue")
    plt.xlabel("Importance")
    plt.title("Random Forest – Top Features")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=120)
    plt.show()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test, y_proba):.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title("ROC Curve"); plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=120)
    plt.show()

    return clf, scaler, feature_cols


# ---------------------------------------------------------------
# 4. MAIN
# ---------------------------------------------------------------
if __name__ == "__main__":
    HUMAN_PCAPS = "human_http/"       # folder or list of .pcap files
    BOT_PCAPS   = "claude_http/"         # folder or list of .pcap files

    df = build_dataset(HUMAN_PCAPS, BOT_PCAPS)
    df.to_csv("session_features.csv", index=False)

    model, scaler, features = train_and_evaluate(df)

    # Save model for later use (optional)
    import joblib
    joblib.dump({"model": model, "scaler": scaler, "features": features},
                "bot_rf_model.pkl")
    print("\n Saved bot_rf_model.pkl and session_features.csv")