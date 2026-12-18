import time
import joblib
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

start_time = time.time()
np.random.seed(42)
torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device} | PyTorch: {torch.__version__}")

# 1. Load dataset & detect target column
print("Loading bank_transactions.csv...")
df = pd.read_csv("bank_transactions.csv").dropna(axis=1, how="all")

target_col = next(
    (c for c in ["is_fraud", "Is Fraud?", "Class", "isFraud", "Fraud"] if c in df.columns),
    None,
)
if target_col is None:
    raise ValueError(f"Target column not found. Available columns: {list(df.columns)}")

df = df.dropna(subset=[target_col])
X = df.drop(columns=[target_col]).copy()
y = df[target_col].astype(int)
print(f"Loaded {len(df):,} rows | Fraud cases: {int(y.sum()):,} ({100 * y.mean():.4f}%)")

# 2. Engineer 1-bit merchant flag & drop high-cardinality raw account IDs
if "nameDest" in X.columns:
    X["dest_is_merchant"] = X["nameDest"].astype(str).str.startswith("M").astype(np.float32)

id_cols = [c for c in ["nameOrig", "nameDest", "name_orig", "name_dest"] if c in X.columns]
if id_cols:
    print(f"Dropping high-cardinality ID columns: {id_cols}")
    X = X.drop(columns=id_cols)

binary_cols = ["dest_is_merchant"] if "dest_is_merchant" in X.columns else []
cat_cols = X.select_dtypes(include=["object", "str", "category"]).columns.tolist()
num_cols = [
    c for c in X.select_dtypes(include=["number"]).columns.tolist()
    if c not in binary_cols and c not in cat_cols
]

# 3. Stratified split FIRST: 70% train / 15% val (early stop + threshold) / 15% untouched test
X_train_df, X_temp_df, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)
X_val_df, X_test_df, y_val, y_test = train_test_split(
    X_temp_df, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)
X_train_df = X_train_df.copy()
X_val_df = X_val_df.copy()
X_test_df = X_test_df.copy()

print(
    f"Split -> Train: {len(X_train_df):,} ({int(y_train.sum()):,} fraud) | "
    f"Val: {len(X_val_df):,} ({int(y_val.sum()):,} fraud) | "
    f"Test: {len(X_test_df):,} ({int(y_test.sum()):,} fraud)"
)

# 4. Fit ALL preprocessors strictly on X_train_df (zero leakage)
cat_imputer = None
cat_maps = {}
if cat_cols:
    cat_imputer = SimpleImputer(strategy="constant", fill_value="Unknown")
    X_train_df[cat_cols] = cat_imputer.fit_transform(X_train_df[cat_cols])
    X_val_df[cat_cols] = cat_imputer.transform(X_val_df[cat_cols])
    X_test_df[cat_cols] = cat_imputer.transform(X_test_df[cat_cols])

    for col in cat_cols:
        le = LabelEncoder()
        train_vals = X_train_df[col].astype(str)
        le.fit(train_vals)
        mapping = {cls: idx for idx, cls in enumerate(le.classes_)}
        unknown_idx = len(le.classes_)  # Dedicated slot prevents Embedding crashes on unseen labels

        X_train_df[col] = train_vals.map(mapping).fillna(unknown_idx).astype(np.int64)
        X_val_df[col] = X_val_df[col].astype(str).map(mapping).fillna(unknown_idx).astype(np.int64)
        X_test_df[col] = X_test_df[col].astype(str).map(mapping).fillna(unknown_idx).astype(np.int64)

        cat_maps[col] = {
            "mapping": mapping,
            "unknown_idx": unknown_idx,
            "dim": unknown_idx + 1,
        }

num_imputer = None
scaler = None
cols_to_drop = []
if num_cols:
    num_imputer = SimpleImputer(strategy="median")
    X_train_df[num_cols] = num_imputer.fit_transform(X_train_df[num_cols])
    X_val_df[num_cols] = num_imputer.transform(X_val_df[num_cols])
    X_test_df[num_cols] = num_imputer.transform(X_test_df[num_cols])

    variances = X_train_df[num_cols].var().fillna(0)
    cols_to_drop = variances[variances == 0].index.tolist()
    if cols_to_drop:
        print(f"Dropping zero-variance columns: {cols_to_drop}")
        X_train_df = X_train_df.drop(columns=cols_to_drop)
        X_val_df = X_val_df.drop(columns=cols_to_drop)
        X_test_df = X_test_df.drop(columns=cols_to_drop)
        num_cols = [c for c in num_cols if c not in cols_to_drop]

    scaler = StandardScaler()
    X_train_df[num_cols] = scaler.fit_transform(X_train_df[num_cols])
    X_val_df[num_cols] = scaler.transform(X_val_df[num_cols])
    X_test_df[num_cols] = scaler.transform(X_test_df[num_cols])

feature_names = X_train_df.columns.tolist()
cat_idxs = [feature_names.index(c) for c in cat_cols]
cat_dims = [cat_maps[c]["dim"] for c in cat_cols]

print(f"Final features ({len(feature_names)}): {feature_names}")
print(f"Categorical embedding config -> idxs: {cat_idxs}, dims: {cat_dims}")

# Compact float32 arrays for fast CPU/GPU throughput
X_train_arr = X_train_df.values.astype(np.float32)
X_val_arr = X_val_df.values.astype(np.float32)
X_test_arr = X_test_df.values.astype(np.float32)
y_train_arr = y_train.values.astype(np.int64)
y_val_arr = y_val.values.astype(np.int64)
y_test_arr = y_test.values.astype(np.int64)

assert np.isfinite(X_train_arr).all(), "Non-finite values found in X_train_arr"
assert np.isfinite(X_val_arr).all(), "Non-finite values found in X_val_arr"
assert np.isfinite(X_test_arr).all(), "Non-finite values found in X_test_arr"

# 5. Initialize & Train TabNet (fast weighted sampling — no slow SMOTE/SMOTENC)
clf = TabNetClassifier(
    n_d=8,
    n_a=8,
    n_steps=3,
    gamma=1.3,
    lambda_sparse=1e-3,
    cat_idxs=cat_idxs,
    cat_dims=cat_dims,
    cat_emb_dim=2 if cat_idxs else 1,
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    scheduler_params={"step_size": 5, "gamma": 0.9},
    scheduler_fn=torch.optim.lr_scheduler.StepLR,
    mask_type="entmax",
    seed=42,
    device_name=device,
    verbose=1,
)

print("\nTraining TabNet (weighted fraud sampling: 1:50, ~5% fraud/batch)...")
clf.fit(
    X_train=X_train_arr,
    y_train=y_train_arr,
    eval_set=[(X_val_arr, y_val_arr)],  # Val only (skips redundant train pass)
    eval_name=["valid"],
    eval_metric=["auc"],
    max_epochs=25,
    patience=6,
    batch_size=4096,
    virtual_batch_size=256,
    num_workers=0,
    drop_last=True,
    weights={0: 1, 1: 50},
)

# 6. Tune classification threshold on VALIDATION split (never test)
val_probs = clf.predict_proba(X_val_arr)[:, 1]
prec, rec, thresholds = precision_recall_curve(y_val_arr, val_probs)
f1_scores = (2 * prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
best_idx = int(np.argmax(f1_scores))
best_threshold = float(thresholds[best_idx])

print(f"\nBest validation threshold (max F1): {best_threshold:.4f} | Val F1: {f1_scores[best_idx]:.4f}")

# 7. Honest final evaluation on UNTOUCHED TEST split
test_probs = clf.predict_proba(X_test_arr)[:, 1]
test_roc_auc = float(roc_auc_score(y_test_arr, test_probs))
test_pr_auc = float(average_precision_score(y_test_arr, test_probs))

print("\n--- UNTOUCHED TEST SET RESULTS ---")
print(f"ROC-AUC: {test_roc_auc:.4f}")
print(f"PR-AUC:  {test_pr_auc:.4f}")

print("\n[Default threshold = 0.50]")
print(confusion_matrix(y_test_arr, (test_probs >= 0.50).astype(int)))

print(f"\n[Tuned threshold = {best_threshold:.4f}]")
tuned_preds = (test_probs >= best_threshold).astype(int)
print(classification_report(y_test_arr, tuned_preds, digits=4, zero_division=0))
print(confusion_matrix(y_test_arr, tuned_preds))

# 8. Feature importances
print("\n--- FEATURE IMPORTANCES ---")
for feat, imp in sorted(zip(feature_names, clf.feature_importances_), key=lambda x: x[1], reverse=True):
    print(f"{feat}: {imp:.4f}")

# 9. Save model + complete preprocessor bundle for app.py
saved_path = clf.save_model("tabnet_fraud_model")
joblib.dump(
    {
        "feature_names": feature_names,
        "cat_cols": cat_cols,
        "binary_cols": binary_cols,
        "num_cols": num_cols,
        "cat_imputer": cat_imputer,
        "num_imputer": num_imputer,
        "cat_maps": cat_maps,
        "scaler": scaler,
        "cols_to_drop": cols_to_drop,
        "threshold": best_threshold,
        "test_roc_auc": test_roc_auc,
        "test_pr_auc": test_pr_auc,
    },
    "preprocessors.joblib",
)

elapsed = (time.time() - start_time) / 60.0
print(f"\nDone in {elapsed:.2f} minutes!")
print(f"Saved model: {saved_path}")
print("Saved preprocessors: preprocessors.joblib")