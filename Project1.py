
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import LabelEncoder

#  Create Sample Dataset

data = {
    "Name": [
        "Rahul", "Amit", "Priya", "Neha", "Ravi",
        "Ankit", "Pooja", "Suresh", "Kiran", "Vikas"
    ],

    "Age": [
        21, 22, np.nan, 24, 25,
        23, np.nan, 27, 28, 26
    ],

    "Gender": [
        "Male", "Male", "Female", "Female", "Male",
        "Male", "Female", "Male", "Female", "Male"
    ],

    "Study_Hours": [
        5, 6, 4, np.nan, 8,
        7, 5, 9, 6, 8
    ],

    "Attendance": [
        80, 85, 75, 90, np.nan,
        88, 78, 95, 82, 91
    ],

    "Previous_Marks": [
        65, 70, 60, 80, 85,
        np.nan, 72, 90, 68, 88
    ],

    "Result": [
        "Pass", "Pass", "Fail", "Pass", "Pass",
        "Pass", "Pass", "Pass", "Fail", "Pass"
    ]
}

df = pd.DataFrame(data)

#  Display Original Dataset


print("\n========== ORIGINAL DATASET ==========")
print(df)

#  Understand Dataset


print("\n========== DATASET INFORMATION ==========")
print(df.info())

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())

#  Check Missing Values

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

#  Handle Missing Numerical Values


numerical_columns = [
    "Age",
    "Study_Hours",
    "Attendance",
    "Previous_Marks"
]

for column in numerical_columns:
    df[column] = df[column].fillna(df[column].mean())


print("\n========== AFTER HANDLING MISSING VALUES ==========")
print(df)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

#  Remove Duplicate Rows

print("\n========== DUPLICATES ==========")

print("Duplicate rows before removing:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicate rows after removing:")
print(df.duplicated().sum())

#  Encode Categorical Variables


# Gender Encoding
df["Gender"] = df["Gender"].map({
    "Male": 0,
    "Female": 1
})


# Result Encoding
df["Result"] = df["Result"].map({
    "Fail": 0,
    "Pass": 1
})


print("\n========== AFTER CATEGORICAL ENCODING ==========")
print(df)

#  Separate Features and Target


X = df[
    [
        "Age",
        "Gender",
        "Study_Hours",
        "Attendance",
        "Previous_Marks"
    ]
]

y = df["Result"]


print("\n========== FEATURES ==========")
print(X)

print("\n========== TARGET ==========")
print(y)

#  Feature Selection

selector = SelectKBest(
    score_func=f_classif,
    k=3
)

X_selected = selector.fit_transform(X, y)

selected_features = X.columns[selector.get_support()]

print("\n========== SELECTED FEATURES ==========")
print(selected_features.tolist())

print("\nSelected Feature Data:")
print(X_selected)

#  Feature Scaling / Normalization

scaler = MinMaxScaler()

X_normalized = scaler.fit_transform(X)


X_normalized_df = pd.DataFrame(
    X_normalized,
    columns=X.columns
)


print("\n========== NORMALIZED DATA ==========")
print(X_normalized_df)

#  Exploratory Data Analysis (EDA)

# ---------- Histogram ----------

plt.figure(figsize=(8, 5))

plt.hist(
    df["Age"],
    bins=5,
    edgecolor="black"
)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Students")

plt.show()

plt.figure(figsize=(8, 5))

plt.hist(
    df["Study_Hours"],
    bins=5,
    edgecolor="black"
)

plt.title("Study Hours Distribution")
plt.xlabel("Study Hours")
plt.ylabel("Number of Students")

plt.show()

#  Correlation Matrix

plt.figure(figsize=(10, 6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")

plt.show()

#  Attendance vs Previous Marks

plt.figure(figsize=(8, 5))

plt.scatter(
    df["Attendance"],
    df["Previous_Marks"]
)

plt.title("Attendance vs Previous Marks")
plt.xlabel("Attendance")
plt.ylabel("Previous Marks")

plt.show()

#  Final Clean Dataset

print("\n========== FINAL CLEAN DATASET ==========")

print(df)

#  Save Clean Dataset

df.to_csv(
    "clean_student_dataset.csv",
    index=False
)

print("\nClean dataset saved as:")
print("clean_student_dataset.csv")

#  Final Dataset Information

print("\n========== FINAL DATASET INFO ==========")

print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\n========== TASK COMPLETED ==========")