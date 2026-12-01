
# SKILLCRAFT TECHNOLOGY - TASK 03
# Bank Marketing Prediction Using Decision Tree Classifier

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tkinter as tk

from tkinter import filedialog
from io import BytesIO
from zipfile import ZipFile, BadZipFile

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# STEP 1: Select Dataset File

print("TASK 03 - BANK MARKETING PREDICTION")
print("-----------------------------------")
print("Please select bank-full.csv or its ZIP file.")

root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Select Bank Marketing Dataset",
    filetypes=[
        ("Dataset files", "*.csv *.zip"),
        ("CSV files", "*.csv"),
        ("ZIP files", "*.zip")
    ]
)

root.destroy()

if not file_path:
    print("No dataset selected. Please run the program again.")
    raise SystemExit

# STEP 2: Load Dataset

print("\nLoading dataset...")

def find_csv_in_zip(zip_data):
    with ZipFile(BytesIO(zip_data)) as archive:
        for name in archive.namelist():
            if name.lower().endswith("bank-full.csv"):
                return archive.read(name)

        for name in archive.namelist():
            if name.lower().endswith(".zip"):
                nested_data = archive.read(name)
                result = find_csv_in_zip(nested_data)
                if result is not None:
                    return result

    return None


try:
    if file_path.lower().endswith(".csv"):
        data = pd.read_csv(file_path, sep=";")

    elif file_path.lower().endswith(".zip"):
        with open(file_path, "rb") as file:
            zip_data = file.read()

        csv_data = find_csv_in_zip(zip_data)

        if csv_data is None:
            raise ValueError(
                "bank-full.csv was not found inside the ZIP file."
            )

        data = pd.read_csv(BytesIO(csv_data), sep=";")

    else:
        raise ValueError("Please select a CSV or ZIP file.")

except (OSError, ValueError, BadZipFile) as error:
    print("Dataset loading error:", error)
    raise SystemExit

# STEP 3: Check Dataset

if "y" not in data.columns:
    print("Error: Target column 'y' is missing.")
    raise SystemExit

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

print("\nFirst five records:")
print(data.head())

# STEP 4: Separate Features and Target

X = data.drop(columns=["y"])
y = data["y"].astype(str).str.strip().str.lower()

# STEP 5: Identify Categorical Features

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# STEP 6: Preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

# STEP 7: Create Decision Tree Classifier

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    ))
])

# STEP 8: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 9: Train Model

print("\nTraining Decision Tree Classifier...")

model.fit(X_train, y_train)

print("Model trained successfully!")

# STEP 10: Make Predictions

y_pred = model.predict(X_test)

# STEP 11: Calculate Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(y_test, y_pred))

# STEP 12: Confusion Matrix

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["no", "yes"]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No", "Yes"],
    yticklabels=["No", "Yes"]
)

plt.title("Bank Marketing - Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")

plt.tight_layout()
plt.show()

# STEP 13: Decision Tree Visualization

feature_names = model.named_steps[
    "preprocessor"
].get_feature_names_out()

plt.figure(figsize=(22, 10))

plot_tree(
    model.named_steps["classifier"],
    feature_names=feature_names,
    class_names=["no", "yes"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=7
)

plt.title("Decision Tree Classifier")
plt.tight_layout()
plt.show()

# STEP 14: Feature Importance

importance = model.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")

print(importance_df.head(10).to_string(index=False))

# STEP 15: Sample Predictions

results = pd.DataFrame({
    "Actual": y_test.iloc[:10].values,
    "Predicted": y_pred[:10]
})

print("\nSample Predictions:")
print(results.to_string(index=False))

print("\n===================================")
print("TASK 03 COMPLETED SUCCESSFULLY!")
print("===================================")
