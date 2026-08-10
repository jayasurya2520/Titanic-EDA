import pandas as pd
import seaborn as sns
df=sns.load_dataset("titanic")
print(df.head())
print("----- DATASET INFO -----")
print(df.shape)
print(df.isnull().sum())
print(df.dtypes)
print(df.describe())
print(df["survived"].value_counts())
print(pd.crosstab(df["sex"],df["survived"]))
print(pd.crosstab(df["sex"],df["survived"],normalize="index")*100)
print(pd.crosstab(df["pclass"],df["survived"]))
print("\n----- AGE-WISE SURVIVAL -----")
age_survival = df.groupby("survived")["age"].mean()
print(age_survival)
print("\n----- AGE GROUP SURVIVAL -----")
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 18, 35, 60, 100],
    labels=["Child", "Young Adult", "Adult", "Senior"]
)
print(pd.crosstab(df["age_group"], df["survived"]))
print("\n----- SURVIVAL BY EMBARK TOWN -----")

print(pd.crosstab(df["embark_town"], df["survived"]))
print("\n----- SURVIVAL BY PASSENGER CLASS -----")

print(pd.crosstab(df["pclass"], df["survived"]))
print("\n----- SURVIVAL PERCENTAGE BY CLASS -----")

class_survival = pd.crosstab(
    df["pclass"],
    df["survived"],
    normalize="index"
) * 100

print(class_survival)
print("\n----- SURVIVAL BY SEX AND CLASS -----")

print(pd.crosstab(
    [df["pclass"], df["sex"]],
    df["survived"],
    normalize="index"
) * 100)

import matplotlib.pyplot as plt

survival_counts = df["survived"].value_counts()

plt.figure(figsize=(6,4))
plt.bar(["Did Not Survive", "Survived"], survival_counts.values)
plt.title("Titanic Survival Count")
plt.xlabel("Survival Status")
plt.ylabel("Number of Passengers")
plt.show()

print("\n----- GENDER-WISE SURVIVAL CHART -----")

gender_survival = pd.crosstab(df["sex"], df["survived"])

gender_survival.plot(
    kind="bar",
    figsize=(7,5)
)

plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.xticks(rotation=0)
plt.legend(["Did Not Survive", "Survived"])
plt.tight_layout()
plt.show()

print("\n----- CLASS-WISE SURVIVAL CHART -----")

class_survival = pd.crosstab(df["pclass"], df["survived"])

class_survival.plot(
    kind="bar",
    figsize=(7,5)
)

plt.title("Survival by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.xticks(rotation=0)
plt.legend(["Did Not Survive", "Survived"])
plt.tight_layout()
plt.show()

print("\n----- AGE DISTRIBUTION -----")

plt.figure(figsize=(7,5))

plt.hist(df["age"].dropna(), bins=20)

plt.title("Age Distribution of Passengers")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.show()

print("\n----- CORRELATION HEATMAP -----")

plt.figure(figsize=(9,7))

correlation = df.select_dtypes(include="number").corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\n----- SURVIVAL PERCENTAGE -----")

survival_percentage = df["survived"].value_counts(normalize=True) * 100

plt.figure(figsize=(6,4))
plt.bar(["Did Not Survive", "Survived"], survival_percentage.values)

plt.title("Titanic Survival Percentage")
plt.xlabel("Survival Status")
plt.ylabel("Percentage")
plt.tight_layout()
plt.show()

print("\n----- CLASS-WISE SURVIVAL PERCENTAGE -----")

class_percentage = pd.crosstab(
    df["pclass"],
    df["survived"],
    normalize="index"
) * 100

class_percentage[1].plot(
    kind="bar",
    figsize=(7,5)
)

plt.title("Survival Percentage by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Percentage")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

print("\n----- AGE DISTRIBUTION BY SURVIVAL -----")

plt.figure(figsize=(8,5))

plt.hist(
    df[df["survived"] == 0]["age"].dropna(),
    bins=20,
    alpha=0.5,
    label="Did Not Survive"
)

plt.hist(
    df[df["survived"] == 1]["age"].dropna(),
    bins=20,
    alpha=0.5,
    label="Survived"
)

plt.title("Age Distribution by Survival")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.legend()
plt.tight_layout()
plt.show()

print("\n----- SURVIVAL BY GENDER AND CLASS -----")

gender_class = pd.crosstab(
    [df["pclass"], df["sex"]],
    df["survived"],
    normalize="index"
) * 100

gender_class[1].plot(
    kind="bar",
    figsize=(9,5)
)

plt.title("Survival Percentage by Gender and Passenger Class")
plt.xlabel("Passenger Class and Gender")
plt.ylabel("Survival Percentage")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
