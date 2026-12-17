"""
06b_stacking_scaffold_cv.py
Stacking ensemble (RF + XGBoost + SVM + KNN, meta-learner = Logistic Regression)
under Murcko scaffold-grouped 5-fold cross-validation.

Key points:
  - Scaffold-grouped split: no Murcko scaffold is shared between train and validation.
  - Standardization is fitted on the training fold only.
  - Stacking uses StratifiedKFold inside each training fold for OOF generation.
  - Naive Bayes is excluded (as in the original analysis).
  - Outputs are written with a `scaffold` suffix to avoid overwriting the original results.
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem.AllChem import GetMorganGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    balanced_accuracy_score, matthews_corrcoef,
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

print("=" * 70)
print("Stacking ensemble: Murcko scaffold-grouped 5-fold CV")
print("=" * 70)

# ==================== Load data ====================
df = pd.read_csv(config.CSV_PATH)
print(f"Dataset loaded: {len(df)} compounds")

# ==================== Scaffold assignment ====================
def get_scaffold(smiles):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)

df["scaffold"] = df["smiles"].apply(get_scaffold)
df = df.dropna(subset=["scaffold"]).reset_index(drop=True)
print(f"Valid scaffolds: {len(df)} compounds, {df['scaffold'].nunique()} unique scaffolds")

# ==================== Feature calculation ====================
_morgan_gen = GetMorganGenerator(radius=config.MORGAN_RADIUS, fpSize=config.MORGAN_NBITS)

def calc_features(smiles):
    """Morgan fingerprint (2048 bits) + 10 physicochemical descriptors."""
    try:
        mol = Chem.MolFromSmiles(str(smiles).strip())
        if mol is None:
            return None
        fp = _morgan_gen.GetFingerprint(mol)
        fp_array = np.array(fp)
        descriptors = np.array([
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumAromaticRings(mol),
            Descriptors.NumAliphaticRings(mol),
            Descriptors.HeavyAtomCount(mol),
            Descriptors.FractionCSP3(mol),
        ])
        return np.concatenate([fp_array, descriptors])
    except Exception:
        return None

print("\nComputing molecular features...")
X_list, y_list, keep_idx = [], [], []
for idx, row in df.iterrows():
    feat = calc_features(row['smiles'])
    if feat is not None:
        X_list.append(feat)
        y_list.append(int(row['label']))
        keep_idx.append(idx)
    if (idx + 1) % 1000 == 0:
        print(f"  Progress: {idx + 1}/{len(df)}")

X = np.array(X_list)
y = np.array(y_list)
df_valid = df.loc[keep_idx].reset_index(drop=True)
scaffolds = df_valid["scaffold"].values
print(f"Features computed: {len(X)} compounds, {X.shape[1]} dimensions")

assert len(X) == len(df_valid) == len(scaffolds), "Index misalignment detected."

# ==================== Base learners ====================
def build_base_learners(scale_pos_weight=1.0):
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=10, min_samples_leaf=5,
        class_weight='balanced', random_state=config.RANDOM_STATE, n_jobs=-1
    )
    xgb_m = xgb.XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric='logloss', random_state=config.RANDOM_STATE, n_jobs=-1
    )
    svm = SVC(probability=True, class_weight='balanced', kernel='rbf',
              C=1.0, random_state=config.RANDOM_STATE)
    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    return [('rf', rf), ('xgb', xgb_m), ('svm', svm), ('knn', knn)]

def compute_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        'AUC': roc_auc_score(y_true, y_prob),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'ACC': accuracy_score(y_true, y_pred),
        'BA': balanced_accuracy_score(y_true, y_pred),
        'MCC': matthews_corrcoef(y_true, y_pred),
    }

# ==================== Scaffold-grouped 5-fold CV ====================
print("\n" + "=" * 70)
print("Scaffold-grouped 5-fold CV (in-fold standardization, OOF collected)")
print("=" * 70)

sgkf = StratifiedGroupKFold(
    n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
)

model_names = ['KNN', 'Random Forest', 'XGBoost', 'SVM', 'Stacking']
oof_probs = {name: np.zeros(len(y)) for name in model_names}
oof_labels = np.zeros(len(y))
cv_metrics = {name: [] for name in model_names}

for fold, (train_idx, val_idx) in enumerate(
    sgkf.split(X, y, groups=scaffolds)
):
    assert set(scaffolds[train_idx]).isdisjoint(set(scaffolds[val_idx])), \
        f"Scaffold leakage in fold {fold}"

    print(f"\n--- Fold {fold + 1}/{config.N_FOLDS} ---")
    print(f"  Train: {len(train_idx)} | Val: {len(val_idx)} | "
          f"Scaffolds: {len(set(scaffolds[train_idx]))} train / {len(set(scaffolds[val_idx]))} val")

    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    scaler_cv = StandardScaler()
    X_tr_s = X_tr.copy()
    X_val_s = X_val.copy()
    X_tr_s[:, config.MORGAN_NBITS:] = scaler_cv.fit_transform(X_tr[:, config.MORGAN_NBITS:])
    X_val_s[:, config.MORGAN_NBITS:] = scaler_cv.transform(X_val[:, config.MORGAN_NBITS:])

    n_neg, n_pos = (y_tr == 0).sum(), (y_tr == 1).sum()
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

    estimators = build_base_learners(scale_pos_weight)
    meta = LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)

    stacking = StackingClassifier(
        estimators=estimators,
        final_estimator=meta,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
        stack_method='predict_proba',
        passthrough=False,
        n_jobs=-1
    )

    models = {
        'KNN': estimators[3][1],
        'Random Forest': estimators[0][1],
        'XGBoost': estimators[1][1],
        'SVM': estimators[2][1],
        'Stacking': stacking,
    }

    for name, model in models.items():
        model.fit(X_tr_s, y_tr)
        prob = model.predict_proba(X_val_s)[:, 1]
        oof_probs[name][val_idx] = prob
        m = compute_metrics(y_val, prob)
        cv_metrics[name].append(m)
        print(f"  {name:<16} AUC: {m['AUC']:.4f} | F1: {m['F1']:.3f} | MCC: {m['MCC']:.3f}")

    oof_labels[val_idx] = y_val

# ==================== Summary ====================
print("\n" + "=" * 70)
print("Scaffold-grouped 5-fold CV summary (mean +/- SD)")
print("=" * 70)
summary_rows = []
for name in model_names:
    row = {'Model': name}
    for metric in ['AUC', 'F1', 'ACC', 'BA', 'MCC']:
        vals = [m[metric] for m in cv_metrics[name]]
        row[metric] = f"{np.mean(vals):.4f} +/- {np.std(vals):.4f}"
    summary_rows.append(row)
    print(f"{name:<16} AUC: {row['AUC']} | F1: {row['F1']} | MCC: {row['MCC']}")

summary_df = pd.DataFrame(summary_rows)
summary_path = os.path.join(config.RESULTS_DIR, 'scaffold_cv_stacking_summary.csv')
summary_df.to_csv(summary_path, index=False)
print(f"\nSummary saved: {summary_path}")

# ==================== Save OOF ====================
for name, probs in oof_probs.items():
    key = name.lower().replace(' ', '_')
    np.save(os.path.join(config.RESULTS_DIR, f'scaffold_cv_stacking_prob_{key}_oof.npy'), probs)
np.save(os.path.join(config.RESULTS_DIR, 'scaffold_cv_stacking_label_oof.npy'), oof_labels)
print(f"OOF probabilities saved to: {config.RESULTS_DIR}")

from sklearn.model_selection import train_test_split

print("\n" + "=" * 70)
print("Final Stacking model on fixed stratified split (unchanged)")
print("=" * 70)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=config.VAL_SIZE, random_state=config.RANDOM_STATE, stratify=y_temp
)
print(f"Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")

scaler = StandardScaler()
X_train_s = X_train.copy()
X_val_s = X_val.copy()
X_test_s = X_test.copy()
X_train_s[:, config.MORGAN_NBITS:] = scaler.fit_transform(X_train[:, config.MORGAN_NBITS:])
X_val_s[:, config.MORGAN_NBITS:] = scaler.transform(X_val[:, config.MORGAN_NBITS:])
X_test_s[:, config.MORGAN_NBITS:] = scaler.transform(X_test[:, config.MORGAN_NBITS:])

scale_pos_weight_fix = (y_train == 0).sum() / (y_train == 1).sum()
estimators_f = build_base_learners(scale_pos_weight_fix)
meta_f = LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE)

stacking_f = StackingClassifier(
    estimators=estimators_f,
    final_estimator=meta_f,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE),
    stack_method='predict_proba',
    passthrough=False,
    n_jobs=-1
)
stacking_f.fit(X_train_s, y_train)

val_auc = roc_auc_score(y_val, stacking_f.predict_proba(X_val_s)[:, 1])
test_auc = roc_auc_score(y_test, stacking_f.predict_proba(X_test_s)[:, 1])
print(f"Stacking validation AUC: {val_auc:.4f}")
print(f"Stacking test AUC: {test_auc:.4f}")

with open(config.MODEL_STACKING, 'wb') as f:
    pickle.dump({'model': stacking_f, 'scaler': scaler}, f)

np.save(os.path.join(config.RESULTS_DIR, 'stacking_prob_test.npy'),
        stacking_f.predict_proba(X_test_s)[:, 1])
np.save(os.path.join(config.RESULTS_DIR, 'stacking_label_test.npy'), y_test)

print("\nStacking model and test predictions saved.")