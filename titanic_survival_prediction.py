"""
CODSOFT Data Science Internship - Task 1
Titanic Survival Prediction

Goal: Build a model that predicts whether a passenger survived the
Titanic disaster, using features like age, sex, passenger class,
fare, and more.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report
)

# ---------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------
df = pd.read_csv("train.csv")

print("Shape of dataset:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values per column:")
print(df.isnull().sum())

# ---------------------------------------------------------
# 2. Quick EDA (saved as images instead of shown interactively)
# ---------------------------------------------------------
sns.set(style="whitegrid")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(x="Survived", data=df, ax=axes[0])
axes[0].set_title("Survival Count (0 = No, 1 = Yes)")

sns.countplot(x="Survived", hue="Sex", data=df, ax=axes[1])
axes[1].set_title("Survival by Sex")

plt.tight_layout()
plt.savefig("eda_survival_overview.png")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(x="Survived", hue="Pclass", data=df, ax=axes[0])
axes[0].set_title("Survival by Passenger Class")

sns.histplot(data=df, x="Age", hue="Survived", bins=30, kde=True, ax=axes[1])
axes[1].set_title("Age Distribution by Survival")

plt.tight_layout()
plt.savefig("eda_class_age.png")
plt.close()

print("\nSaved EDA charts: eda_survival_overview.png, eda_class_age.png")

# ---------------------------------------------------------
# 3. Data cleaning & feature engineering
# ---------------------------------------------------------
data = df.copy()

# Fill missing Age with median age per (Sex, Pclass) group
data["Age"] = data.groupby(["Sex", "Pclass"])["Age"].transform(
    lambda x: x.fillna(x.median())
)

# Fill missing Embarked with the mode
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

# Fill missing Fare (if any) with median
data["Fare"] = data["Fare"].fillna(data["Fare"].median())

# Feature: FamilySize = siblings/spouses + parents/children + self
data["FamilySize"] = data["SibSp"] + data["Parch"] + 1

# Feature: IsAlone
data["IsAlone"] = (data["FamilySize"] == 1).astype(int)

# Feature: Title extracted from Name
data["Title"] = data["Name"].str.extract(r",\s*([^\.]*)\.")
rare_titles = data["Title"].value_counts()[data["Title"].value_counts() < 10].index
data["Title"] = data["Title"].replace(rare_titles, "Rare")

# Drop columns that don't help a simple model
data = data.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

# Encode categorical columns
le_sex = LabelEncoder()
data["Sex"] = le_sex.fit_transform(data["Sex"])  # male=1, female=0 (or vice versa)

le_embarked = LabelEncoder()
data["Embarked"] = le_embarked.fit_transform(data["Embarked"])

le_title = LabelEncoder()
data["Title"] = le_title.fit_transform(data["Title"])

print("\nCleaned dataset preview:")
print(data.head())

# ---------------------------------------------------------
# 4. Train / test split
# ---------------------------------------------------------
X = data.drop(columns=["Survived"])
y = data["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------
# 5. Train models
# ---------------------------------------------------------
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)
log_preds = log_reg.predict(X_test)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

# ---------------------------------------------------------
# 6. Evaluate
# ---------------------------------------------------------
print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, log_preds))
print(classification_report(y_test, log_preds))

print("\n--- Random Forest ---")
print("Accuracy:", accuracy_score(y_test, rf_preds))
print(classification_report(y_test, rf_preds))

# Confusion matrix for the better-performing model (Random Forest)
cm = confusion_matrix(y_test, rf_preds)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Did not survive", "Survived"],
            yticklabels=["Did not survive", "Survived"])
plt.title("Random Forest - Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix_rf.png")
plt.close()

# Feature importance
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()

print("\nSaved: confusion_matrix_rf.png, feature_importance.png")
print("\nDone. Random Forest was used as the final model based on accuracy.")
