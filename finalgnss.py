# Cell 1
import os
import numpy as np
import pandas as pd

from tsfresh import extract_features
from tsfresh.feature_extraction import EfficientFCParameters
from tsfresh.utilities.dataframe_functions import impute

from sklearn.preprocessing import RobustScaler

# Cell 2
STATE_CODE_LOCK = 1 << 0
STATE_TOW_DECODED = 1 << 3

COLUMNS = [
    "RecordType", "utcTimeMillis", "TimeNanos", "LeapSecond",
    "TimeUncertaintyNanos", "FullBiasNanos", "BiasNanos",
    "BiasUncertaintyNanos", "DriftNanosPerSecond",
    "DriftUncertaintyNanosPerSecond", "HardwareClockDiscontinuityCount",
    "Svid", "TimeOffsetNanos", "State", "ReceivedSvTimeNanos",
    "ReceivedSvTimeUncertaintyNanos", "Cn0DbHz",
    "PseudorangeRateMetersPerSecond",
    "PseudorangeRateUncertaintyMetersPerSecond",
    "AccumulatedDeltaRangeState", "AccumulatedDeltaRangeMeters",
    "AccumulatedDeltaRangeUncertaintyMeters",
    "CarrierFrequencyHz", "CarrierCycles", "CarrierPhase",
    "CarrierPhaseUncertainty", "MultipathIndicator",
    "SnrInDb", "ConstellationType", "AgcDb",
    "BasebandCn0DbHz",
    "FullInterSignalBiasNanos",
    "FullInterSignalBiasUncertaintyNanos",
    "SatelliteInterSignalBiasNanos",
    "SatelliteInterSignalBiasUncertaintyNanos",
    "CodeType", "ChipsetElapsedRealtimeNanos"
]

USE_COLS = [
    "TimeNanos", "utcTimeMillis", "Svid", "ConstellationType",
    "Cn0DbHz", "BasebandCn0DbHz", "SnrInDb", "AgcDb",
    "MultipathIndicator",
    "PseudorangeRateMetersPerSecond",
    "PseudorangeRateUncertaintyMetersPerSecond",
    "AccumulatedDeltaRangeUncertaintyMeters",
    "State"
]

SIGNAL_COLS = [
    "Cn0DbHz", "BasebandCn0DbHz", "SnrInDb", "AgcDb",
    "MultipathIndicator",
    "PseudorangeRateMetersPerSecond",
    "PseudorangeRateUncertaintyMetersPerSecond",
    "AccumulatedDeltaRangeUncertaintyMeters"
]

VALUE_COLS = [
    "Cn0DbHz",
    "BasebandCn0DbHz",
    "SnrInDb",
    "AgcDb",
    "MultipathIndicator",
    "PseudorangeRateMetersPerSecond"
]

# Cell 3
def extract_satellite_trust(gnss_path):
    # --- Parse gnss_log.txt ---
    rows = []
    with open(gnss_path, "r") as f:
        for line in f:
            if line.startswith("Raw"):
                rows.append(line.strip().split(","))

    if len(rows) == 0:
        return None

    raw_df = pd.DataFrame(rows, columns=COLUMNS)
    df = raw_df[USE_COLS].copy()

    # --- Numeric conversion ---
    for col in SIGNAL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Svid"] = df["Svid"].astype(int)
    df["ConstellationType"] = df["ConstellationType"].astype(int)
    df["State"] = df["State"].astype(int)

    # --- Valid GNSS states ---
    valid_mask = (
        (df["State"] & STATE_CODE_LOCK != 0) &
        (df["State"] & STATE_TOW_DECODED != 0)
    )
    df = df[valid_mask]

    if df.empty:
        return None

    # --- Time normalization ---
    df["time_sec"] = df["TimeNanos"].astype(float) * 1e-9

    # --- Long format for tsfresh ---
    ts_long = df.melt(
        id_vars=["Svid", "time_sec"],
        value_vars=VALUE_COLS,
        var_name="kind",
        value_name="value"
    ).dropna(subset=["value"])

    # --- Feature extraction ---
    features = extract_features(
        ts_long,
        column_id="Svid",
        column_sort="time_sec",
        column_kind="kind",
        column_value="value",
        default_fc_parameters=EfficientFCParameters(),
        n_jobs=0
    )

    impute(features)

    # --- Feature reduction ---
    valid_features = features.loc[:, features.var() > 0]

    corr = valid_features.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > 0.95)]

    reduced_features = valid_features.drop(columns=to_drop)

    keywords = [
        "variance", "entropy", "autocorrelation",
        "mean_change", "mean_abs_change",
        "fourier_entropy", "permutation_entropy",
        "standard_deviation"
    ]

    trust_features = reduced_features[
        [c for c in reduced_features.columns if any(k in c for k in keywords)]
    ]

    # --- Trust score ---
    scaler = RobustScaler()
    X = scaler.fit_transform(trust_features)

    instability = np.linalg.norm(X, axis=1)
    trust_score = 1 / (1 + instability)
    trust_score = (trust_score - trust_score.min()) / (trust_score.max() - trust_score.min())

    trust_df = trust_features.copy()
    trust_df["trust_score"] = trust_score
    trust_df["Svid"] = trust_df.index

    return trust_df.reset_index(drop=True)

# Cell 4
ROOT = "/kaggle/input/smartphone-decimeter-2023/sdc2023/train"

gnss_paths = []

for session in os.listdir(ROOT):
    session_path = os.path.join(ROOT, session)
    if not os.path.isdir(session_path):
        continue

    for phone in os.listdir(session_path):
        gnss_file = os.path.join(
            session_path, phone, "supplemental", "gnss_log.txt"
        )
        if os.path.exists(gnss_file):
            gnss_paths.append({
                "session": session,
                "phone": phone,
                "path": gnss_file
            })

print("Total GNSS files found:", len(gnss_paths))

# Cell 5
all_trust_tables = []

for item in gnss_paths:
    try:
        trust_df = extract_satellite_trust(item["path"])
        if trust_df is None:
            continue

        trust_df["phone"] = item["phone"]
        trust_df["session"] = item["session"]

        all_trust_tables.append(trust_df)

    except Exception as e:
        print("Failed:", item["path"], e)

global_trust_df = pd.concat(all_trust_tables, ignore_index=True)

# Cell 6
print("Final trust table shape:", global_trust_df.shape)
global_trust_df.head()

# Cell 7
# Final feature-level imputation
trust_feature_cols = trust_df.columns.drop(["trust_score", "Svid", "phone", "session"], errors="ignore")

trust_df[trust_feature_cols] = trust_df[trust_feature_cols].fillna(0)

# Cell 8
trust_df.isna().sum().sort_values(ascending=False).head(10)

# Cell 9
output_path = "/kaggle/working/global_gnss_trust_final.parquet"
global_trust_df.to_parquet(output_path, index=False)

print("Saved to:", output_path)

# Cell 10
output_path = "/kaggle/working/global_gnss_trust1.csv"
global_trust_df.to_csv(output_path, index=False)

print("Saved to:", output_path)

# Cell 11
import pandas as pd

global_trust_df = pd.read_csv("/kaggle/input/datasets/purandeswarreddy/trustcsv/global_gnss_trust1.csv")

global_trust_df.head()

# Cell 12
import matplotlib.pyplot as plt

plt.figure(figsize=(6,4))
plt.hist(global_trust_df["trust_score"], bins=20)
plt.xlabel("Trust Score")
plt.ylabel("Satellite Count")
plt.title("Global GNSS Satellite Trust Distribution")
plt.show()

# Cell 13
plt.figure(figsize=(8,4))

global_trust_df.boxplot(
    column="trust_score",
    by="phone",
    grid=False,
    rot=45
)

plt.title("Trust Score Distribution Across Phones")
plt.suptitle("")
plt.xlabel("Phone")
plt.ylabel("Trust Score")
plt.show()

# Cell 14
plt.figure(figsize=(10,4))

global_trust_df.boxplot(
    column="trust_score",
    by="session",
    grid=False,
    rot=90
)

plt.title("Trust Score Distribution Across Sessions")
plt.suptitle("")
plt.xlabel("Session")
plt.ylabel("Trust Score")
plt.tight_layout()
plt.show()

# Cell 15
# =========================================
# GRU FOR TEMPORAL GNSS TRUST (UPDATED)
# =========================================

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import pandas as pd

# Load data
df = pd.read_parquet("/kaggle/input/datasets/purandeswarreddy/parqute/global_gnss_trust.parquet")

meta_cols = ["trust_score", "Svid", "phone", "session"]
feature_cols = [c for c in df.columns if c not in meta_cols]

X = df[feature_cols].fillna(0).values
y = df["trust_score"].values
svids = df["Svid"].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

SEQ_LEN = 5

def build_sequences(X, y, svids, seq_len):
    X_seq, y_seq, svid_seq = [], [], []

    for svid in np.unique(svids):
        idx = np.where(svids == svid)[0]
        for i in range(len(idx) - seq_len):
            X_seq.append(X[idx[i:i+seq_len]])
            y_seq.append(y[idx[i+seq_len]])
            svid_seq.append(svid)

    return np.array(X_seq), np.array(y_seq), np.array(svid_seq)

X_seq, y_seq, svid_seq = build_sequences(X, y, svids, SEQ_LEN)

class TrustDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = TrustDataset(X_seq, y_seq)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

class TrustGRU(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        _, h = self.gru(x)
        out = self.fc(h[-1])
        out = torch.clamp(out, 0.0, 1.0)  # <-- bounded trust
        return out.squeeze()

model = TrustGRU(input_dim=X_seq.shape[2])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# Train
for epoch in range(20):
    total_loss = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/20 - Loss: {total_loss/len(loader):.4f}")

# Predict with SVID mapping
model.eval()
with torch.no_grad():
    preds = model(torch.tensor(X_seq, dtype=torch.float32)).numpy()

print("\nPredicted future trust (mapped to satellites):")
for svid, pred in zip(svid_seq[:10], preds[:10]):
    print(f"SVID {svid} → predicted future trust = {pred:.3f}")

# Cell 16
import matplotlib.pyplot as plt

model.eval()
with torch.no_grad():
    preds = model(torch.tensor(X_seq, dtype=torch.float32)).numpy()

plt.scatter(y_seq, preds, alpha=0.3)
plt.xlabel("True Trust")
plt.ylabel("Predicted Trust")
plt.title("GRU Trust Prediction")
plt.show()

# Cell 17
import pandas as pd
import numpy as np

# ===============================
# 1. Build prediction DataFrame
# ===============================
pred_df = pd.DataFrame({
    "Svid": svid_seq,
    "predicted_trust": preds
})

print("Sample prediction table:")
print(pred_df.head())

# ===============================
# 2. Per-satellite temporal view
# ===============================
print("\n--- Per-satellite trust evolution (first 10 per satellite) ---")
for svid in pred_df["Svid"].unique():
    values = pred_df[pred_df["Svid"] == svid]["predicted_trust"].values[:10]
    print(f"SVID {svid}: {np.round(values, 3)}")

# ===============================
# 3. Summarized trust per satellite
# ===============================
satellite_summary = (
    pred_df
    .groupby("Svid")["predicted_trust"]
    .agg(
        mean_predicted_trust="mean",
        min_predicted_trust="min",
        max_predicted_trust="max"
    )
    .reset_index()
)

# ===============================
# 4. Semantic trust labeling
# ===============================
def label_trust(score):
    if score >= 0.85:
        return "HIGH_TRUST"
    elif score >= 0.65:
        return "GOOD_TRUST"
    elif score >= 0.45:
        return "MODERATE_TRUST"
    elif score >= 0.30:
        return "LOW_TRUST"
    else:
        return "UNTRUSTED"

satellite_summary["trust_label"] = satellite_summary["mean_predicted_trust"].apply(label_trust)

# ===============================
# 5. Final result
# ===============================
print("\n--- Final summarized trust per satellite ---")
print(satellite_summary.sort_values("mean_predicted_trust", ascending=False))

# Cell 18
# =========================================
# EARLY WARNING SYSTEM FOR GNSS TRUST
# =========================================

import numpy as np
import torch

# -----------------------------
# Parameters
# -----------------------------
WARNING_THRESHOLD = 0.30   # unsafe trust
DROP_THRESHOLD = 0.15      # rapid degradation

model.eval()

with torch.no_grad():
    preds = model(torch.tensor(X_seq, dtype=torch.float32))
    preds = torch.clamp(preds, 0.0, 1.0).numpy()

true_trust = y_seq

# -----------------------------
# Early warning detection
# -----------------------------
warnings = []

for i in range(len(preds)):
    current_t = true_trust[i]
    future_t = preds[i]
    drop = current_t - future_t

    if (future_t < WARNING_THRESHOLD) or (drop > DROP_THRESHOLD):
        warnings.append(1)   # WARNING
    else:
        warnings.append(0)   # SAFE

warnings = np.array(warnings)

print("Total warnings detected:", warnings.sum())
print("Warning rate:", warnings.mean())

# Cell 19
import matplotlib.pyplot as plt

plt.figure(figsize=(6,4))
plt.scatter(true_trust, preds, c=warnings, cmap="coolwarm", alpha=0.4)
plt.xlabel("Current Trust")
plt.ylabel("Predicted Trust")
plt.title("Early Warning Detection (Red = Warning)")
plt.colorbar(label="Warning")
plt.show()