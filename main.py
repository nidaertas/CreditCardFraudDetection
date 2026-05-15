import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE
import xgboost as xgb

# 1. Veri setini yükle
df = pd.read_csv("creditcard.csv")

# 2. Ölçeklendirme
df['Amount'] = StandardScaler().fit_transform(df[['Amount']])
df['Time'] = StandardScaler().fit_transform(df[['Time']])

X = df.drop('Class', axis=1)
y = df['Class']

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 4. SMOTE (ağaç ve mesafe tabanlı modeller için)
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

# 5. Sonuçları tutacak tablo
results = []

def evaluate_model(name, model, Xtr, ytr):
    model.fit(Xtr, ytr)
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_test, y_prob)
    else:
        roc = np.nan

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc
    })

# 6. Modeller

# Logistic Regression (SMOTE YOK)
evaluate_model(
    "Logistic Regression",
    LogisticRegression(class_weight='balanced', max_iter=300, random_state=42),
    X_train,
    y_train
)

# Random Forest
evaluate_model(
    "Random Forest",
    RandomForestClassifier(n_estimators=100, random_state=42),
    X_train_sm,
    y_train_sm
)

# XGBoost
evaluate_model(
    "XGBoost",
    xgb.XGBClassifier(eval_metric='logloss', random_state=42),
    X_train_sm,
    y_train_sm
)

# KNN
evaluate_model(
    "KNN",
    KNeighborsClassifier(n_neighbors=5),
    X_train_sm,
    y_train_sm
)

# SVM
evaluate_model(
    "SVM",
    SVC(kernel='rbf', probability=True, random_state=42),
    X_train_sm,
    y_train_sm
)

# MLP
evaluate_model(
    "MLP",
    MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42),
    X_train_sm,
    y_train_sm
)

# 7. Deneysel Sonuçlar Tablosu
results_df = pd.DataFrame(results)
print("\nDENYSEL SONUÇLAR TABLOSU\n")
print(results_df)

# İstersen CSV olarak kaydet
results_df.to_csv("deneysel_sonuclar.csv", index=False)

