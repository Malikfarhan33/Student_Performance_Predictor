# =========================================
# Student Performance Predictor
# Complete Machine Learning Project
# =========================================

# -----------------------------
# Import Libraries
# -----------------------------
import pandas as pd
import numpy as np
import pickle

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("dataset/student-mat.csv", sep=";")

print("Dataset Loaded Successfully!")
print(df.head())

# -----------------------------
# Data Preprocessing
# -----------------------------

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Create Target Variable
# 0 = Low Performer
# 1 = Medium Performer
# 2 = High Performer

df["Performance"] = df["G3"].apply(
    lambda x: 2 if x >= 16 else (1 if x >= 10 else 0)
)

# Select Important Features
features = [
    "G1",
    "G2",
    "studytime",
    "failures",
    "absences",
    "goout"
]

# Final Dataset
df = df[features + ["Performance"]]

print("\nDataset Shape:", df.shape)

# -----------------------------
# Features and Labels
# -----------------------------
X = df.drop("Performance", axis=1)
y = df["Performance"]

# -----------------------------
# Feature Scaling
# -----------------------------
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Model Training
# -----------------------------
model = RandomForestClassifier(
    n_estimators=400,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# -----------------------------
# Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Model Evaluation
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy:.2f}")
print(f"Precision : {precision:.2f}")
print(f"Recall    : {recall:.2f}")
print(f"F1 Score  : {f1:.2f}")

# -----------------------------
# Classification Report
# -----------------------------
print("\nClassification Report:\n")

print(classification_report(
    y_test,
    y_pred,
    target_names=[
        "Low Performer",
        "Medium Performer",
        "High Performer"
    ]
))

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=[
        "Low",
        "Medium",
        "High"
    ],
    yticklabels=[
        "Low",
        "Medium",
        "High"
    ]
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")

plt.show()

# -----------------------------
# Feature Importance
# -----------------------------
importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:\n")
print(feature_importance)

# Plot Feature Importance
plt.figure(figsize=(8,5))

sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance
)

plt.title("Feature Importance")
plt.show()

# -----------------------------
# Save Model
# -----------------------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(X.columns, open("columns.pkl", "wb"))

print("\nModel Saved Successfully!")

# -----------------------------
# Sample Prediction
# -----------------------------
sample_data = np.array([[15, 14, 3, 0, 4, 3]])

sample_scaled = scaler.transform(sample_data)

prediction = model.predict(sample_scaled)

labels = {
    0: "Low Performer",
    1: "Medium Performer",
    2: "High Performer"
}

print("\nSample Prediction:")
print("Predicted Performance:", labels[prediction[0]])