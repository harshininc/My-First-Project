
# =====================================================
# SKILLCRAFT TECHNOLOGY
# DATA SCIENCE INTERNSHIP - TASK 02
# TITANIC DATA CLEANING AND EDA
# =====================================================

import os
import urllib.request
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# STEP 1: CREATE OUTPUT FOLDER

os.makedirs("outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

# STEP 2: AUTOMATICALLY DOWNLOAD TITANIC DATASET

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

filename = "train.csv"

if not os.path.exists(filename):
    print("Downloading Titanic dataset...")

    try:
        urllib.request.urlretrieve(url, filename)
        print("Dataset downloaded successfully!")

    except Exception as error:
        print("Dataset download failed:", error)
        print("Check your internet connection and try again.")
        raise SystemExit

# STEP 3: LOAD DATASET

df = pd.read_csv(filename)

print("\n========== TITANIC DATASET ==========")
print(df.head())

print("\nDataset Shape:", df.shape)

# STEP 4: DATASET INFORMATION

print("\n========== DATASET INFORMATION ==========")
df.info()

# STEP 5: CHECK MISSING VALUES

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Save missing value report
df.isnull().sum().to_csv(
    "outputs/missing_values_report.csv"
)

# STEP 6: CHECK DUPLICATES

print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate rows:", df.duplicated().sum())

# STEP 7: CLEAN DATASET

clean_df = df.copy()

# Fill missing Age with median
clean_df["Age"] = clean_df["Age"].fillna(
    clean_df["Age"].median()
)

# Fill missing Fare with median
clean_df["Fare"] = clean_df["Fare"].fillna(
    clean_df["Fare"].median()
)

# Fill missing Embarked with mode
clean_df["Embarked"] = clean_df["Embarked"].fillna(
    clean_df["Embarked"].mode()[0]
)

# Fill missing Cabin
clean_df["Cabin"] = clean_df["Cabin"].fillna(
    "Unknown"
)

# Remove exact duplicate rows
clean_df = clean_df.drop_duplicates()

# Save cleaned data
clean_df.to_csv(
    "outputs/cleaned_titanic.csv",
    index=False
)

print("\n========== CLEANING COMPLETED ==========")
print(clean_df.isnull().sum())

# STEP 8: STATISTICAL ANALYSIS

print("\n========== STATISTICAL SUMMARY ==========")
print(clean_df.describe())

print("\n========== SURVIVAL COUNT ==========")
print(clean_df["Survived"].value_counts())

print("\n========== SURVIVAL PERCENTAGE ==========")
print(clean_df["Survived"].value_counts(normalize=True) * 100)

# STEP 9: SURVIVAL COUNT GRAPH

plt.figure(figsize=(8, 5))

sns.countplot(data=clean_df, x="Survived")

plt.title("Titanic Passenger Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig("outputs/01_survival_count.png", dpi=300)
plt.close()

# STEP 10: SURVIVAL BY GENDER

plt.figure(figsize=(8, 5))

sns.barplot(data=clean_df, x="Sex", y="Survived")

plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")

plt.tight_layout()
plt.savefig("outputs/02_survival_by_gender.png", dpi=300)
plt.close()

# STEP 11: SURVIVAL BY CLASS

plt.figure(figsize=(8, 5))

sns.barplot(data=clean_df, x="Pclass", y="Survived")

plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")

plt.tight_layout()
plt.savefig("outputs/03_survival_by_class.png", dpi=300)
plt.close()

# STEP 12: AGE DISTRIBUTION

plt.figure(figsize=(8, 5))

sns.histplot(data=clean_df, x="Age", bins=20, kde=True)

plt.title("Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.tight_layout()
plt.savefig("outputs/04_age_distribution.png", dpi=300)
plt.close()

# STEP 13: AGE VS SURVIVAL

plt.figure(figsize=(8, 5))

sns.boxplot(data=clean_df, x="Survived", y="Age")

plt.title("Age Distribution by Survival")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Age")

plt.tight_layout()
plt.savefig("outputs/05_age_vs_survival.png", dpi=300)
plt.close()

# STEP 14: FARE DISTRIBUTION

plt.figure(figsize=(8, 5))

sns.histplot(data=clean_df, x="Fare", bins=30, kde=True)

plt.title("Passenger Fare Distribution")
plt.xlabel("Ticket Fare")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig("outputs/06_fare_distribution.png", dpi=300)
plt.close()

# STEP 15: CORRELATION HEATMAP

plt.figure(figsize=(10, 6))

numeric_df = clean_df.select_dtypes(include="number")

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Titanic Dataset Correlation Heatmap")

plt.tight_layout()
plt.savefig("outputs/07_correlation_heatmap.png", dpi=300)
plt.close()

# STEP 16: RELATIONSHIP ANALYSIS

print("\n========== SURVIVAL BY GENDER ==========")

print(
    clean_df.groupby("Sex")["Survived"].mean() * 100
)

print("\n========== SURVIVAL BY CLASS ==========")

print(
    clean_df.groupby("Pclass")["Survived"].mean() * 100
)

# STEP 17: FINAL REPORT

print("\n======================================")
print("TASK 02 COMPLETED SUCCESSFULLY!")
print("======================================")

print("Original Records:", len(df))
print("Cleaned Records:", len(clean_df))
print(
    "Remaining Missing Values:",
    clean_df.isnull().sum().sum()
)

print("\nCleaned dataset saved.")
print("Seven graphs saved in outputs folder.")
print("Thank you!")

# STEP 18: DISPLAY GENERATED GRAPHS

for file in sorted(os.listdir("outputs")):
    if file.endswith(".png"):
        img = plt.imread(os.path.join("outputs", file))
        plt.figure(figsize=(9, 5))
        plt.imshow(img)
        plt.axis("off")
        plt.title(file)
        plt.show()
