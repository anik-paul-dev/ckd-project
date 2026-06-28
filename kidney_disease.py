
# ==============================================================
# CELL 1 — Install Dependencies (run once)
# ==============================================================
!pip install xgboost catboost lightgbm tensorflow scikit-learn pandas numpy matplotlib seaborn plotly joblib -q

# ==============================================================
# CELL 2 — Imports
# ==============================================================
import os, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              classification_report, roc_auc_score,
                              roc_curve, ConfusionMatrixDisplay)

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
pd.set_option('display.max_columns', 30)

SEED = 42
np.random.seed(SEED)

# ==============================================================
# CELL 3 — Load & Inspect Dataset
# ==============================================================
# ── Mount Google Drive (uncomment when running on Colab) ──────
from google.colab import drive
drive.mount('/content/drive')

DATASET_PATH = '/content/drive/MyDrive/kidney/kidney-disease-Dataset.csv'  # ← update path

df_raw = pd.read_csv(DATASET_PATH)

# Standardise column names (handles both old raw dataset and already-renamed one)
expected_cols = ['age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar',
                 'red_blood_cells', 'pus_cell', 'pus_cell_clumps', 'bacteria',
                 'blood_glucose_random', 'blood_urea', 'serum_creatinine', 'sodium',
                 'potassium', 'haemoglobin', 'packed_cell_volume',
                 'white_blood_cell_count', 'red_blood_cell_count',
                 'hypertension', 'diabetes_mellitus', 'coronary_artery_disease',
                 'appetite', 'peda_edema', 'aanemia', 'class']

if len(df_raw.columns) == 25:
    df_raw.columns = expected_cols

print("Shape:", df_raw.shape)
print("\nFirst 5 rows:")
df_raw.head()

# ==============================================================
# CELL 4 — Data Cleaning & Type Fixing
# ==============================================================
df = df_raw.copy()

# Convert any object-type numeric columns
for col in ['packed_cell_volume', 'white_blood_cell_count', 'red_blood_cell_count']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Normalise all string columns: strip whitespace/tabs, lowercase
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].astype(str).str.strip().str.lower()
    df[col] = df[col].replace('nan', np.nan)   # put real NaN back

# Fix known dirty values
df['diabetes_mellitus']        = df['diabetes_mellitus'].replace({'\tno':'no', '\tyes':'yes', ' yes':'yes'})
df['coronary_artery_disease']  = df['coronary_artery_disease'].replace({'\tno':'no'})

# Normalise all ckd variants → '1', all notckd variants → '0'
# covers: 'ckd', 'ckd\t', 'notckd', 'not ckd', and already-integer 0/1
if df['class'].dtype == object:
    df['class'] = (df['class']
                   .str.replace(r'\s+', '', regex=True)   # remove all whitespace
                   .map(lambda v: 1 if 'notckd' not in str(v) and 'ckd' in str(v)
                                  else (0 if 'notckd' in str(v) or v == 'notckd' else np.nan)))
else:
    # already numeric — keep as-is (1=CKD, 0=No CKD)
    pass

df['class'] = pd.to_numeric(df['class'], errors='coerce')

print("class unique values:", df['class'].unique())
print("\nNull counts after cleaning:")
print(df.isnull().sum())

# ==============================================================
# CELL 5 — Missing Value Imputation
# ==============================================================
num_cols = [c for c in df.columns if df[c].dtype != 'object' and c != 'class']
cat_cols = [c for c in df.columns if df[c].dtype == 'object']

# Numerical → median (robust to outliers)
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

# Categorical → mode
for col in cat_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)

# class column: if any NaN remain (unrecognised raw values), fill with mode
if df['class'].isnull().sum() > 0:
    print(f"Warning: {df['class'].isnull().sum()} unrecognised class values — filling with mode.")
    df['class'].fillna(df['class'].mode()[0], inplace=True)

df['class'] = df['class'].astype(int)

assert df.isnull().sum().sum() == 0, "Still has nulls!"
print("All nulls handled. Shape:", df.shape)
print("Class distribution:\n", df['class'].value_counts())

# ==============================================================
# CELL 6 — Feature Encoding
# ==============================================================
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

print("Encoded columns:", cat_cols)
print(df.dtypes)

# ==============================================================
# CELL 7 — Exploratory Data Analysis (EDA)
# ==============================================================

# 7a. Class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df['class'].value_counts().plot.bar(ax=axes[0], color=['steelblue','tomato'], edgecolor='black')
axes[0].set_xticklabels(['Not CKD (0)', 'CKD (1)'], rotation=0)
axes[0].set_title('Class Distribution')
axes[0].set_ylabel('Count')

df['class'].value_counts().plot.pie(ax=axes[1], labels=['Not CKD','CKD'],
                                    autopct='%1.1f%%', colors=['steelblue','tomato'],
                                    startangle=90)
axes[1].set_title('Class Proportion')
axes[1].set_ylabel('')
plt.tight_layout()
plt.savefig('eda_class_dist.png', dpi=150, bbox_inches='tight')
plt.show()

# 7b. Numerical feature distributions
ncols_grid = 4
nrows_grid = int(np.ceil(len(num_cols) / ncols_grid))
fig, axes = plt.subplots(nrows_grid, ncols_grid, figsize=(22, nrows_grid * 3.5))
axes = axes.flatten()
for i, col in enumerate(num_cols):
    sns.histplot(data=df, x=col, hue='class', kde=True, ax=axes[i],
                 palette={0:'steelblue', 1:'tomato'}, bins=20)
    axes[i].set_title(col)
    axes[i].set_xlabel('')
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
plt.suptitle('Numerical Feature Distributions by Class', y=1.01, fontsize=14)
plt.tight_layout()
plt.savefig('eda_num_dist.png', dpi=150, bbox_inches='tight')
plt.show()

# 7c. Correlation heatmap
plt.figure(figsize=(16, 10))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, annot_kws={'size':7})
plt.title('Feature Correlation Heatmap', fontsize=14)
plt.tight_layout()
plt.savefig('eda_corr.png', dpi=150, bbox_inches='tight')
plt.show()

# 7d. Boxplots — key clinical features vs class
key_feats = ['haemoglobin', 'packed_cell_volume', 'serum_creatinine',
             'blood_urea', 'albumin', 'specific_gravity']
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
axes = axes.flatten()
for i, col in enumerate(key_feats):
    sns.boxplot(data=df, x='class', y=col, ax=axes[i],
                palette=['steelblue', 'tomato'])
    axes[i].set_xticks([0, 1])
    axes[i].set_xticklabels(['Not CKD', 'CKD'])
    axes[i].set_title(col)
plt.suptitle('Key Feature Boxplots by Class', fontsize=14)
plt.tight_layout()
plt.savefig('eda_boxplots.png', dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================
# CELL 8 — Train / Test Split & Scaling
# ==============================================================
FEATURE_COLS = [c for c in df.columns if c != 'class']
X = df[FEATURE_COLS].values
y = df['class'].values.astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"Train: {X_train_sc.shape}  |  Test: {X_test_sc.shape}")
print(f"Train class dist: {dict(zip(*np.unique(y_train, return_counts=True)))}")
print(f"Test  class dist: {dict(zip(*np.unique(y_test,  return_counts=True)))}")

# ==============================================================
# CELL 9 — Helper: Evaluate Any Model
# ==============================================================
def evaluate_model(name, model, Xtr, ytr, Xte, yte, is_keras=False):
    if is_keras:
        y_pred = (model.predict(Xte, verbose=0) > 0.5).astype(int).flatten()
        tr_acc = model.evaluate(Xtr, ytr, verbose=0)[1]
    else:
        y_pred = model.predict(Xte)
        tr_acc = accuracy_score(ytr, model.predict(Xtr))

    te_acc = accuracy_score(yte, y_pred)
    cm     = confusion_matrix(yte, y_pred)

    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"  Train Acc : {tr_acc:.4f}  |  Test Acc : {te_acc:.4f}")
    print(f"  Overfitting gap : {tr_acc - te_acc:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n{classification_report(yte, y_pred)}")

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(4, 3))
    ConfusionMatrixDisplay(cm, display_labels=['Not CKD','CKD']).plot(ax=ax, colorbar=False)
    ax.set_title(f'{name}\nTest Acc={te_acc:.4f}')
    plt.tight_layout()
    plt.savefig(f'cm_{name.replace(" ","_")}.png', dpi=120, bbox_inches='tight')
    plt.show()

    return te_acc

# ==============================================================
# CELL 10 — ML MODEL TRAINING
# ==============================================================

# ── KNN ──────────────────────────────────────────────────────
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=7, weights='distance', metric='manhattan')
knn.fit(X_train_sc, y_train)
knn_acc = evaluate_model('KNN', knn, X_train_sc, y_train, X_test_sc, y_test)

# ── Decision Tree ────────────────────────────────────────────
from sklearn.tree import DecisionTreeClassifier
dtc = DecisionTreeClassifier(criterion='entropy', max_depth=5,
                              min_samples_split=10, min_samples_leaf=5,
                              class_weight='balanced', random_state=SEED)
dtc.fit(X_train_sc, y_train)
dtc_acc = evaluate_model('Decision Tree', dtc, X_train_sc, y_train, X_test_sc, y_test)

# ── Random Forest ─────────────────────────────────────────────
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=10,
                             min_samples_leaf=4, max_features='sqrt',
                             class_weight='balanced', random_state=SEED)
rf.fit(X_train_sc, y_train)
rf_acc = evaluate_model('Random Forest', rf, X_train_sc, y_train, X_test_sc, y_test)

# ── AdaBoost ──────────────────────────────────────────────────
from sklearn.ensemble import AdaBoostClassifier
ada = AdaBoostClassifier(n_estimators=100, learning_rate=0.1, random_state=SEED)
ada.fit(X_train_sc, y_train)
ada_acc = evaluate_model('AdaBoost', ada, X_train_sc, y_train, X_test_sc, y_test)

# ── Gradient Boosting ─────────────────────────────────────────
from sklearn.ensemble import GradientBoostingClassifier
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                                 max_depth=3, subsample=0.8, random_state=SEED)
gb.fit(X_train_sc, y_train)
gb_acc = evaluate_model('Gradient Boosting', gb, X_train_sc, y_train, X_test_sc, y_test)

# ── Stochastic Gradient Boosting ──────────────────────────────
sgb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                                  max_depth=3, subsample=0.7,
                                  max_features=0.7, random_state=SEED)
sgb.fit(X_train_sc, y_train)
sgb_acc = evaluate_model('Stochastic GB', sgb, X_train_sc, y_train, X_test_sc, y_test)

# ── XGBoost ───────────────────────────────────────────────────
from xgboost import XGBClassifier
xgb = XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=4,
                     subsample=0.8, colsample_bytree=0.8,
                     reg_alpha=0.1, reg_lambda=1.0,
                     eval_metric='logloss', use_label_encoder=False,
                     random_state=SEED, verbosity=0)
xgb.fit(X_train_sc, y_train)
xgb_acc = evaluate_model('XGBoost', xgb, X_train_sc, y_train, X_test_sc, y_test)

# ── CatBoost ──────────────────────────────────────────────────
from catboost import CatBoostClassifier
cat = CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05,
                          verbose=0, random_seed=SEED)
cat.fit(X_train_sc, y_train)
cat_acc = evaluate_model('CatBoost', cat, X_train_sc, y_train, X_test_sc, y_test)

# ── Extra Trees ───────────────────────────────────────────────
from sklearn.ensemble import ExtraTreesClassifier
etc = ExtraTreesClassifier(n_estimators=200, max_depth=8, min_samples_split=15,
                            min_samples_leaf=6, max_features='sqrt',
                            class_weight='balanced', random_state=SEED)
etc.fit(X_train_sc, y_train)
etc_acc = evaluate_model('Extra Trees', etc, X_train_sc, y_train, X_test_sc, y_test)

# ── LightGBM ──────────────────────────────────────────────────
from lightgbm import LGBMClassifier
lgbm = LGBMClassifier(n_estimators=150, learning_rate=0.05, max_depth=5,
                       num_leaves=25, subsample=0.8, colsample_bytree=0.8,
                       reg_alpha=0.1, reg_lambda=0.1, random_state=SEED, verbose=-1)
lgbm.fit(X_train_sc, y_train)
lgbm_acc = evaluate_model('LightGBM', lgbm, X_train_sc, y_train, X_test_sc, y_test)

# ==============================================================
# CELL 11 — ML Model Comparison Table & Chart
# ==============================================================
ml_results = pd.DataFrame({
    'Model': ['KNN','Decision Tree','Random Forest','AdaBoost',
              'Gradient Boosting','Stochastic GB','XGBoost',
              'CatBoost','Extra Trees','LightGBM'],
    'Test Accuracy': [knn_acc, dtc_acc, rf_acc, ada_acc,
                      gb_acc, sgb_acc, xgb_acc,
                      cat_acc, etc_acc, lgbm_acc]
}).sort_values('Test Accuracy', ascending=False).reset_index(drop=True)

print(ml_results.to_string(index=False))

plt.figure(figsize=(12, 6))
colors = ['gold' if i == 0 else 'steelblue' for i in range(len(ml_results))]
bars = plt.barh(ml_results['Model'], ml_results['Test Accuracy'], color=colors, edgecolor='black')
plt.xlabel('Test Accuracy')
plt.title('ML Models Comparison')
plt.xlim(0, 1.05)
for bar, v in zip(bars, ml_results['Test Accuracy']):
    plt.text(v + 0.005, bar.get_y() + bar.get_height()/2,
             f'{v:.4f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('ml_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================
# CELL 12 — Feature Importance (Random Forest)
# ==============================================================
importances = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
plt.figure(figsize=(10, 6))
importances.plot.bar(color='steelblue', edgecolor='black')
plt.title('Feature Importances — Random Forest')
plt.ylabel('Importance')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print(importances)

# ==============================================================
# CELL 13 — ROC Curves (all ML models)
# ==============================================================
ml_models = {'KNN': knn, 'Decision Tree': dtc, 'Random Forest': rf,
             'AdaBoost': ada, 'Gradient Boosting': gb, 'Stochastic GB': sgb,
             'XGBoost': xgb, 'CatBoost': cat, 'Extra Trees': etc, 'LightGBM': lgbm}

plt.figure(figsize=(10, 7))
for name, mdl in ml_models.items():
    if hasattr(mdl, 'predict_proba'):
        prob = mdl.predict_proba(X_test_sc)[:, 1]
    else:
        prob = mdl.decision_function(X_test_sc)
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})')

plt.plot([0,1],[0,1],'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves — All ML Models')
plt.legend(fontsize=8, loc='lower right')
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================
# CELL 14 — Cross-Validation (5-Fold) for All ML Models
# ==============================================================
cv_results = {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

for name, mdl in ml_models.items():
    scores = cross_val_score(mdl, np.vstack([X_train_sc, X_test_sc]),
                             np.hstack([y_train, y_test]),
                             cv=skf, scoring='accuracy', n_jobs=-1)
    cv_results[name] = scores
    print(f"{name:25s} CV Mean={scores.mean():.4f}  Std={scores.std():.4f}")

cv_df = pd.DataFrame(cv_results)
plt.figure(figsize=(12, 5))
cv_df.boxplot(rot=30)
plt.title('5-Fold Cross-Validation Accuracy')
plt.ylabel('Accuracy')
plt.tight_layout()
plt.savefig('cv_boxplot.png', dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================
# CELL 15 — NEURAL NETWORK
# ==============================================================
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import regularizers

tf.random.set_seed(SEED)

def build_nn(input_dim):
    model = Sequential([
        Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001),
              input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(0.4),
        Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model

nn_model = build_nn(X_train_sc.shape[1])
nn_model.summary()

callbacks = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6)
]

history = nn_model.fit(
    X_train_sc, y_train,
    validation_data=(X_test_sc, y_test),
    epochs=150, batch_size=32,
    callbacks=callbacks, verbose=1
)

_, nn_acc = nn_model.evaluate(X_test_sc, y_test, verbose=0)
print(f"\nNeural Network Test Accuracy: {nn_acc:.4f}")
nn_acc_val = evaluate_model('Neural Network', nn_model,
                             X_train_sc, y_train, X_test_sc, y_test, is_keras=True)

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history['accuracy'], label='Train')
axes[0].plot(history.history['val_accuracy'], label='Validation')
axes[0].set_title('Neural Network — Accuracy')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(history.history['loss'], label='Train')
axes[1].plot(history.history['val_loss'], label='Validation')
axes[1].set_title('Neural Network — Loss')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
axes[1].legend()
plt.tight_layout()
plt.savefig('nn_training.png', dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================
# CELL 16 — FEDERATED LEARNING
# ==============================================================
# Split dataset into 3 non-overlapping client partitions
def split_into_clients(X, y, n_clients=3, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    folds = np.array_split(idx, n_clients)
    clients = []
    for fold in folds:
        Xc, yc = X[fold], y[fold]
        Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
            Xc, yc, test_size=0.2, random_state=seed)
        sc = StandardScaler()
        Xc_tr = sc.fit_transform(Xc_tr)
        Xc_te = sc.transform(Xc_te)
        clients.append((Xc_tr, Xc_te, yc_tr, yc_te, sc))
    return clients

# Use original (unscaled) features for FL so each client scales independently
X_all = df[FEATURE_COLS].values
y_all = df['class'].values.astype(int)

clients = split_into_clients(X_all, y_all, n_clients=3)
print(f"Clients: {len(clients)}")
for i, (Xtr,Xte,ytr,yte,_) in enumerate(clients):
    print(f"  Client {i+1}: train={Xtr.shape}, test={Xte.shape}")

# Federated averaging
def federated_average(weights_list):
    return [np.mean(np.stack(w_layer), axis=0) for w_layer in zip(*weights_list)]

# Federated training
FL_ROUNDS  = 10
FL_EPOCHS  = 3
INPUT_DIM  = X_all.shape[1]

global_model_fl = build_nn(INPUT_DIM)
global_weights  = global_model_fl.get_weights()

fl_round_accs = []

for rnd in range(FL_ROUNDS):
    local_weights = []
    for cid, (Xtr, Xte, ytr, yte, _) in enumerate(clients):
        local = build_nn(INPUT_DIM)
        local.set_weights(global_weights)
        local.fit(Xtr, ytr, epochs=FL_EPOCHS, batch_size=16, verbose=0)
        local_weights.append(local.get_weights())

    global_weights = federated_average(local_weights)
    global_model_fl.set_weights(global_weights)

    # Evaluate on combined test data
    X_te_all = np.vstack([c[1] for c in clients])
    y_te_all = np.hstack([c[3] for c in clients])
    _, acc_rnd = global_model_fl.evaluate(X_te_all, y_te_all, verbose=0)
    fl_round_accs.append(acc_rnd)
    print(f"FL Round {rnd+1:2d}  Global Acc: {acc_rnd:.4f}")

# FL evaluation
X_fl_test = np.vstack([c[1] for c in clients])
y_fl_test = np.hstack([c[3] for c in clients])

_, fl_acc = global_model_fl.evaluate(X_fl_test, y_fl_test, verbose=0)
print(f"\nFederated Learning Final Accuracy: {fl_acc:.4f}")

fl_acc_val = evaluate_model('Federated Learning (Global NN)',
                             global_model_fl,
                             np.vstack([c[0] for c in clients]),
                             np.hstack([c[2] for c in clients]),
                             X_fl_test, y_fl_test, is_keras=True)

# Centralised NN for comparison
central_nn = build_nn(INPUT_DIM)
central_nn.fit(np.vstack([c[0] for c in clients]),
               np.hstack([c[2] for c in clients]),
               validation_data=(X_fl_test, y_fl_test),
               epochs=60, batch_size=32,
               callbacks=[EarlyStopping(patience=10, restore_best_weights=True)],
               verbose=0)
_, central_acc = central_nn.evaluate(X_fl_test, y_fl_test, verbose=0)
print(f"Centralised NN Accuracy (comparison): {central_acc:.4f}")

# FL convergence plot
plt.figure(figsize=(8, 4))
plt.plot(range(1, FL_ROUNDS+1), fl_round_accs, marker='o', color='teal')
plt.title('Federated Learning — Accuracy per Round')
plt.xlabel('Round'); plt.ylabel('Global Accuracy')
plt.xticks(range(1, FL_ROUNDS+1))
plt.tight_layout()
plt.savefig('fl_convergence.png', dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================
# CELL 17 — Full Model Comparison (ML + NN + FL)
# ==============================================================
all_results = pd.DataFrame({
    'Model': ['KNN','Decision Tree','Random Forest','AdaBoost',
              'Gradient Boosting','Stochastic GB','XGBoost',
              'CatBoost','Extra Trees','LightGBM',
              'Neural Network','Federated Learning (Global NN)','Centralised NN'],
    'Test Accuracy': [knn_acc, dtc_acc, rf_acc, ada_acc,
                      gb_acc, sgb_acc, xgb_acc,
                      cat_acc, etc_acc, lgbm_acc,
                      nn_acc_val, fl_acc_val, central_acc]
}).sort_values('Test Accuracy', ascending=False).reset_index(drop=True)

print("\n" + "="*50)
print("FULL MODEL COMPARISON")
print("="*50)
print(all_results.to_string(index=False))

colors = []
for i, row in all_results.iterrows():
    if 'Neural' in row['Model'] or 'Federated' in row['Model'] or 'Centralised' in row['Model']:
        colors.append('tomato')
    else:
        colors.append('steelblue')

plt.figure(figsize=(14, 7))
bars = plt.barh(all_results['Model'], all_results['Test Accuracy'],
                color=colors, edgecolor='black')
plt.xlabel('Test Accuracy')
plt.title('All Models Comparison (ML + Neural Network + Federated Learning)')
plt.xlim(0, 1.1)
for bar, v in zip(bars, all_results['Test Accuracy']):
    plt.text(v + 0.005, bar.get_y() + bar.get_height()/2,
             f'{v:.4f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('all_models_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================
# CELL 18 — Save All Models (One-Time Training, Drive Cache)
# ==============================================================
SAVE_DIR = '/content/drive/MyDrive/CKD_Models/'
os.makedirs(SAVE_DIR, exist_ok=True)

# Save ML models
ml_save = {
    'knn': knn, 'dtc': dtc, 'rf': rf, 'ada': ada,
    'gb': gb, 'sgb': sgb, 'xgb': xgb,
    'cat': cat, 'etc': etc, 'lgbm': lgbm
}
for name, mdl in ml_save.items():
    joblib.dump(mdl, os.path.join(SAVE_DIR, f'{name}.pkl'))

# Save scaler
joblib.dump(scaler, os.path.join(SAVE_DIR, 'scaler.pkl'))

# Save neural network & federated model
nn_model.save(os.path.join(SAVE_DIR, 'nn_model.keras'))
global_model_fl.save(os.path.join(SAVE_DIR, 'fl_global_model.keras'))

print("All models saved to:", SAVE_DIR)

# ==============================================================
# CELL 19 — Load Models (Skip Training on Subsequent Runs)
# ==============================================================
SAVE_DIR = '/content/drive/MyDrive/CKD_Models/'

scaler = joblib.load(os.path.join(SAVE_DIR, 'scaler.pkl'))
knn   = joblib.load(os.path.join(SAVE_DIR, 'knn.pkl'))
dtc   = joblib.load(os.path.join(SAVE_DIR, 'dtc.pkl'))
rf    = joblib.load(os.path.join(SAVE_DIR, 'rf.pkl'))
ada   = joblib.load(os.path.join(SAVE_DIR, 'ada.pkl'))
gb    = joblib.load(os.path.join(SAVE_DIR, 'gb.pkl'))
sgb   = joblib.load(os.path.join(SAVE_DIR, 'sgb.pkl'))
xgb   = joblib.load(os.path.join(SAVE_DIR, 'xgb.pkl'))
cat   = joblib.load(os.path.join(SAVE_DIR, 'cat.pkl'))
etc   = joblib.load(os.path.join(SAVE_DIR, 'etc.pkl'))
lgbm  = joblib.load(os.path.join(SAVE_DIR, 'lgbm.pkl'))

nn_model       = tf.keras.models.load_model(os.path.join(SAVE_DIR, 'nn_model.keras'))
global_model_fl = tf.keras.models.load_model(os.path.join(SAVE_DIR, 'fl_global_model.keras'))

print("All models loaded from cache. Ready for prediction.")

# ==============================================================
# CELL 20 — Single Patient Prediction (Input → All Models)
# ==============================================================
# All binary categorical inputs use encoding: 1=yes/normal, 0=no/abnormal
# Categorical encoding reference:
#   red_blood_cells   : 1=normal, 0=abnormal
#   pus_cell          : 1=normal, 0=abnormal
#   pus_cell_clumps   : 1=present, 0=notpresent
#   bacteria          : 1=present, 0=notpresent
#   hypertension      : 1=yes, 0=no
#   diabetes_mellitus : 1=yes, 0=no
#   coronary_artery_disease: 1=yes, 0=no
#   appetite          : 1=good, 0=poor
#   peda_edema        : 1=yes, 0=no
#   aanemia           : 1=yes, 0=no

patient = {
    'age':                     79.60,
    'blood_pressure':          80.03,
    'specific_gravity':         1.025,
    'albumin':                  0,
    'sugar':                    0,
    'red_blood_cells':          1,      # 0=abnormal
    'pus_cell':                 1,      # 1=normal
    'pus_cell_clumps':          0,      # 0=notpresent
    'bacteria':                 0,
    'blood_glucose_random':   118.959,
    'blood_urea':              46.36,
    'serum_creatinine':         0.77,
    'sodium':                 140.98,
    'potassium':                4.96,
    'haemoglobin':             13.94,
    'packed_cell_volume':      48.73,
    'white_blood_cell_count':5041.68,
    'red_blood_cell_count':     4.98,
    'hypertension':             0,
    'diabetes_mellitus':        0,
    'coronary_artery_disease':  0,
    'appetite':                 0,      # 1=good
    'peda_edema':               0,
    'aanemia':                  0,
}

# Build input array in the correct column order
x_input = np.array([[patient[col] for col in FEATURE_COLS]], dtype=float)
x_scaled = scaler.transform(x_input)

all_predictors = {
    'KNN':                knn,
    'Decision Tree':      dtc,
    'Random Forest':      rf,
    'AdaBoost':           ada,
    'Gradient Boosting':  gb,
    'Stochastic GB':      sgb,
    'XGBoost':            xgb,
    'CatBoost':           cat,
    'Extra Trees':        etc,
    'LightGBM':           lgbm,
    'Neural Network':     nn_model,
    'Federated Learning': global_model_fl,
}

print("\n" + "="*60)
print("CHRONIC KIDNEY DISEASE PREDICTION — PATIENT REPORT")
print("="*60)

pred_rows = []
for name, mdl in all_predictors.items():
    is_keras = isinstance(mdl, tf.keras.Model)
    if is_keras:
        prob_ckd = float(mdl.predict(x_scaled, verbose=0)[0][0])
        pred_label = 1 if prob_ckd >= 0.5 else 0
    else:
        prob_ckd = mdl.predict_proba(x_scaled)[0][1] if hasattr(mdl, 'predict_proba') else None
        pred_label = int(mdl.predict(x_scaled)[0])
        if prob_ckd is None:
            prob_ckd = float(pred_label)

    result   = "✅ CKD Detected"   if pred_label == 1 else "🟢 No CKD"
    risk_pct = prob_ckd * 100

    print(f"  {name:30s}  →  {result:20s}  Risk: {risk_pct:6.2f}%")
    pred_rows.append({'Model': name, 'Prediction': result, 'CKD Risk (%)': round(risk_pct, 2)})

pred_df = pd.DataFrame(pred_rows)
print("\n")
print(pred_df.to_string(index=False))

# Visualise predictions
plt.figure(figsize=(12, 6))
colors_bar = ['tomato' if p == 1 else 'steelblue'
              for p in [1 if r >= 50 else 0 for r in pred_df['CKD Risk (%)']]]
plt.barh(pred_df['Model'], pred_df['CKD Risk (%)'], color=colors_bar, edgecolor='black')
plt.axvline(50, color='black', linestyle='--', linewidth=1.5, label='50% threshold')
plt.xlabel('CKD Risk (%)')
plt.title('CKD Risk Prediction per Model')
plt.xlim(0, 110)
plt.legend()
plt.tight_layout()
plt.savefig('patient_prediction.png', dpi=150, bbox_inches='tight')
plt.show()

# Majority vote
votes = pred_df['CKD Risk (%)'].apply(lambda x: 1 if x >= 50 else 0)
majority = 'CKD' if votes.sum() > len(votes) / 2 else 'No CKD'
avg_risk = pred_df['CKD Risk (%)'].mean()
print(f"\n{'='*60}")
print(f"  ENSEMBLE MAJORITY VOTE  →  {majority}")
print(f"  Average Risk Score      →  {avg_risk:.2f}%")
print(f"{'='*60}")

