"""
Train SVM and Naive Bayes models for Mental Health Detection.
Datasets:
  1. Depression Student Dataset
  2. Stress_Dataset
  3. StressLevelDataset

Each dataset produces:
  - SVM model (.pkl)
  - Naive Bayes model (.pkl)
  - Scaler (.pkl)
  - Label encoders if needed (.pkl)
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# Create models directory
os.makedirs('models', exist_ok=True)

# ============================================================
# 1. DEPRESSION STUDENT DATASET
# ============================================================
print("=" * 60)
print("TRAINING: Depression Student Dataset")
print("=" * 60)

df_dep = pd.read_csv('Depression Student Dataset.csv')
df_dep = df_dep.dropna()

# Encode categorical columns
label_encoders_dep = {}
categorical_cols_dep = ['Gender', 'Sleep Duration', 'Dietary Habits',
                        'Have you ever had suicidal thoughts ?',
                        'Family History of Mental Illness', 'Depression']

for col in categorical_cols_dep:
    le = LabelEncoder()
    df_dep[col] = le.fit_transform(df_dep[col])
    label_encoders_dep[col] = le

X_dep = df_dep.drop('Depression', axis=1)
y_dep = df_dep['Depression']

# Save feature names
feature_names_dep = list(X_dep.columns)
joblib.dump(feature_names_dep, 'models/depression_features.pkl')

# Scale
scaler_dep = StandardScaler()
X_dep_scaled = scaler_dep.fit_transform(X_dep)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_dep_scaled, y_dep, test_size=0.2, random_state=42
)

# SVM
svm_dep = SVC(kernel='rbf', probability=True, random_state=42)
svm_dep.fit(X_train, y_train)
y_pred_svm = svm_dep.predict(X_test)
print(f"\nSVM Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
print(classification_report(y_test, y_pred_svm))

# Naive Bayes
nb_dep = GaussianNB()
nb_dep.fit(X_train, y_train)
y_pred_nb = nb_dep.predict(X_test)
print(f"Naive Bayes Accuracy: {accuracy_score(y_test, y_pred_nb):.4f}")
print(classification_report(y_test, y_pred_nb))

# Save
joblib.dump(svm_dep, 'models/depression_svm.pkl')
joblib.dump(nb_dep, 'models/depression_nb.pkl')
joblib.dump(scaler_dep, 'models/depression_scaler.pkl')
joblib.dump(label_encoders_dep, 'models/depression_encoders.pkl')


# ============================================================
# 2. STRESS DATASET (Stress Type)
# ============================================================
print("\n" + "=" * 60)
print("TRAINING: Stress Dataset (Type)")
print("=" * 60)

df_stress = pd.read_csv('Stress_Dataset.csv')
df_stress = df_stress.dropna()

# Target column
target_col_stress = df_stress.columns[-1]  # Last column is the stress type

# Encode target
le_stress_target = LabelEncoder()
df_stress[target_col_stress] = le_stress_target.fit_transform(df_stress[target_col_stress])

X_stress = df_stress.drop(target_col_stress, axis=1)
y_stress = df_stress[target_col_stress]

# Save feature names
feature_names_stress = list(X_stress.columns)
joblib.dump(feature_names_stress, 'models/stress_features.pkl')

# Scale
scaler_stress = StandardScaler()
X_stress_scaled = scaler_stress.fit_transform(X_stress)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_stress_scaled, y_stress, test_size=0.2, random_state=42
)

# SVM
svm_stress = SVC(kernel='rbf', probability=True, random_state=42)
svm_stress.fit(X_train, y_train)
y_pred_svm = svm_stress.predict(X_test)
print(f"\nSVM Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
print(classification_report(y_test, y_pred_svm))

# Naive Bayes
nb_stress = GaussianNB()
nb_stress.fit(X_train, y_train)
y_pred_nb = nb_stress.predict(X_test)
print(f"Naive Bayes Accuracy: {accuracy_score(y_test, y_pred_nb):.4f}")
print(classification_report(y_test, y_pred_nb))

# Save
joblib.dump(svm_stress, 'models/stress_svm.pkl')
joblib.dump(nb_stress, 'models/stress_nb.pkl')
joblib.dump(scaler_stress, 'models/stress_scaler.pkl')
joblib.dump(le_stress_target, 'models/stress_label_encoder.pkl')


# ============================================================
# 3. STRESS LEVEL DATASET
# ============================================================
print("\n" + "=" * 60)
print("TRAINING: Stress Level Dataset")
print("=" * 60)

df_level = pd.read_csv('StressLevelDataset.csv')
df_level = df_level.dropna()

X_level = df_level.drop('stress_level', axis=1)
y_level = df_level['stress_level']

# Save feature names
feature_names_level = list(X_level.columns)
joblib.dump(feature_names_level, 'models/stress_level_features.pkl')

# Scale
scaler_level = StandardScaler()
X_level_scaled = scaler_level.fit_transform(X_level)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_level_scaled, y_level, test_size=0.2, random_state=42
)

# SVM
svm_level = SVC(kernel='rbf', probability=True, random_state=42)
svm_level.fit(X_train, y_train)
y_pred_svm = svm_level.predict(X_test)
print(f"\nSVM Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
print(classification_report(y_test, y_pred_svm))

# Naive Bayes
nb_level = GaussianNB()
nb_level.fit(X_train, y_train)
y_pred_nb = nb_level.predict(X_test)
print(f"Naive Bayes Accuracy: {accuracy_score(y_test, y_pred_nb):.4f}")
print(classification_report(y_test, y_pred_nb))

# Save
joblib.dump(svm_level, 'models/stress_level_svm.pkl')
joblib.dump(nb_level, 'models/stress_level_nb.pkl')
joblib.dump(scaler_level, 'models/stress_level_scaler.pkl')

# Mapping for stress level
stress_level_map = {0: 'Rendah (Low)', 1: 'Sedang (Medium)', 2: 'Tinggi (High)'}
joblib.dump(stress_level_map, 'models/stress_level_map.pkl')

print("\n" + "=" * 60)
print("ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
print("=" * 60)
print("\nModel files saved in 'models/' directory:")
for f in sorted(os.listdir('models')):
    print(f"  - {f}")
