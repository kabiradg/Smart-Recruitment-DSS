"""
Smart Recruitment DSS - Model Training
Random Forest untuk prediksi Employee Attrition
Dataset: IBM HR Analytics (Kaggle)
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt
import pickle, json, warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("SMART RECRUITMENT DSS - MODEL TRAINING")
print("=" * 60)

# ── 1. Load data ──────────────────────────────────────────────
df = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')
print(f"\n[1] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} cols")

# ── 2. Preprocessing ──────────────────────────────────────────
drop_cols = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
df = df.drop(columns=drop_cols)

cat_cols = df.select_dtypes(include='object').columns.tolist()
cat_cols.remove('Attrition')

le_dict = {}
df_enc = df.copy()
for col in cat_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df[col])
    le_dict[col] = list(le.classes_)

df_enc['Attrition_bin'] = (df_enc['Attrition'] == 'Yes').astype(int)

dist = df_enc['Attrition_bin'].value_counts()
print(f"\n[2] Attrition distribution:")
print(f"    No  (0): {dist[0]} ({dist[0]/len(df_enc)*100:.1f}%)")
print(f"    Yes (1): {dist[1]} ({dist[1]/len(df_enc)*100:.1f}%)")
print(f"    Imbalance ratio: {dist[0]/dist[1]:.1f}:1")

X = df_enc.drop(columns=['Attrition', 'Attrition_bin'])
y = df_enc['Attrition_bin']
feature_names = X.columns.tolist()

# ── 3. Train/Test Split ───────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\n[3] Train: {len(X_train)} | Test: {len(X_test)}")

# ── 4. Model Training ─────────────────────────────────────────
print("\n[4] Training Random Forest (class_weight=balanced)...")
rf = RandomForestClassifier(
    n_estimators=200, max_depth=10,
    random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)

# ── 5. Evaluation ─────────────────────────────────────────────
y_pred = rf.predict(X_test)
y_prob = rf.predict_proba(X_test)[:, 1]
report = classification_report(y_test, y_pred, output_dict=True)
auc = roc_auc_score(y_test, y_prob)

print(f"\n[5] Model Performance:")
print(f"    Accuracy  : {report['accuracy']:.4f}")
print(f"    Precision : {report['1']['precision']:.4f}")
print(f"    Recall    : {report['1']['recall']:.4f}")
print(f"    F1-Score  : {report['1']['f1-score']:.4f}")
print(f"    ROC-AUC   : {auc:.4f}")

# ── 6. Feature Importance ─────────────────────────────────────
fi = pd.Series(rf.feature_importances_,
               index=feature_names).sort_values(ascending=False)
print(f"\n[6] Top 10 Feature Importance:")
for feat, val in fi.head(10).items():
    print(f"    {feat:<30} {val:.4f}")

# ── 7. Save artifacts ─────────────────────────────────────────
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(rf, f)
with open('feature_names.json', 'w') as f:
    json.dump(feature_names, f)
with open('le_dict.json', 'w') as f:
    json.dump(le_dict, f)

metrics = {
    'accuracy': round(report['accuracy'], 4),
    'precision': round(report['1']['precision'], 4),
    'recall': round(report['1']['recall'], 4),
    'f1': round(report['1']['f1-score'], 4),
    'roc_auc': round(auc, 4),
    'feature_importance': fi.head(10).round(4).to_dict(),
    'cat_cols': cat_cols
}
with open('metrics.json', 'w') as f:
    json.dump(metrics, f)

print("\n[7] Artifacts saved: rf_model.pkl, feature_names.json, le_dict.json, metrics.json")
print("\n" + "=" * 60)
print("Training selesai. Jalankan: streamlit run app.py")
print("=" * 60)
