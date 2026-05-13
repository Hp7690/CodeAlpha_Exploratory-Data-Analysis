# ─────────────────────────────────────────────────────────
# Author  : Harsh Pandey
# Project : Exploratory Data Analysis — CodeAlpha Task 2
# Dataset : Titanic (Kaggle)
# Goal    : Understand what factors affected survival
# ─────────────────────────────────────────────────────────

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── Load dataset ──────────────────────────────────────────
df = pd.read_csv("titanic.csv")

print("=" * 50)
print("  TITANIC EDA — Harsh Pandey")
print("=" * 50)

# ── Step 1: First look ────────────────────────────────────
print("\n📌 Step 1: Basic Info")
print(f"  Rows     : {df.shape[0]}")
print(f"  Columns  : {df.shape[1]}")
print(f"\n  Column names:\n  {list(df.columns)}")

# ── Step 2: Missing values ────────────────────────────────
print("\n📌 Step 2: Missing Values")
missing = df.isnull().sum()
missing = missing[missing > 0]
for col, count in missing.items():
    pct = (count / len(df)) * 100
    print(f"  {col:<12} : {count} missing ({pct:.1f}%)")

# Fix missing values
df["Age"]      = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df = df.drop(columns=["Cabin"])   # 77% missing — not useful
print("\n  ✓ Missing values handled!")

# ── Step 3: Basic stats ───────────────────────────────────
print("\n📌 Step 3: Key Statistics")
print(f"  Survival Rate     : {df['Survived'].mean()*100:.1f}%")
print(f"  Average Age       : {df['Age'].mean():.1f} years")
print(f"  Average Fare      : £{df['Fare'].mean():.2f}")
print(f"  Male Passengers   : {(df['Sex']=='male').sum()}")
print(f"  Female Passengers : {(df['Sex']=='female').sum()}")

# ── Step 4: 6 charts answering 6 questions ────────────────
print("\n📌 Step 4: Building Charts...")

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Titanic — Exploratory Data Analysis  |  Harsh Pandey",
             fontsize=15, fontweight="bold", y=1.01)

# Q1: Did gender affect survival?
sns.countplot(x="Sex", hue="Survived", data=df,
              palette=["#e74c3c", "#2ecc71"], ax=axes[0, 0])
axes[0, 0].set_title("Q1: Survival by Gender")
axes[0, 0].legend(["Died", "Survived"])
axes[0, 0].set_xlabel("")

# Q2: Did ticket class matter?
sns.countplot(x="Pclass", hue="Survived", data=df,
              palette=["#e74c3c", "#2ecc71"], ax=axes[0, 1])
axes[0, 1].set_title("Q2: Survival by Ticket Class")
axes[0, 1].set_xlabel("Class (1=First, 3=Third)")
axes[0, 1].legend(["Died", "Survived"])

# Q3: What was the age distribution?
axes[0, 2].hist(df[df["Survived"] == 0]["Age"], bins=25,
                alpha=0.6, color="#e74c3c", label="Died")
axes[0, 2].hist(df[df["Survived"] == 1]["Age"], bins=25,
                alpha=0.6, color="#2ecc71", label="Survived")
axes[0, 2].set_title("Q3: Age Distribution")
axes[0, 2].set_xlabel("Age")
axes[0, 2].legend()

# Q4: Did fare paid affect survival?
sns.boxplot(x="Survived", y="Fare", data=df, hue="Survived",
            palette={0: "#e74c3c", 1: "#2ecc71"}, legend=False, ax=axes[1, 0])
axes[1, 0].set_title("Q4: Fare vs Survival")
axes[1, 0].set_xticks([0, 1])
axes[1, 0].set_xticklabels(["Died", "Survived"])
axes[1, 0].set_xlabel("")

# Q5: Which port did passengers board from?
sns.countplot(x="Embarked", hue="Survived", data=df,
              palette=["#e74c3c", "#2ecc71"], ax=axes[1, 1])
axes[1, 1].set_title("Q5: Survival by Embarkation Port")
axes[1, 1].set_xlabel("Port (C=Cherbourg, Q=Queenstown, S=Southampton)")
axes[1, 1].legend(["Died", "Survived"])

# Q6: Feature correlation heatmap
corr = df[["Survived", "Age", "Fare", "Pclass", "SibSp", "Parch"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=axes[1, 2])
axes[1, 2].set_title("Q6: Feature Correlation")

plt.tight_layout()
plt.savefig("titanic_eda.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n✓ Chart saved as titanic_eda.png")

# ── Step 5: Key Findings ──────────────────────────────────
print("\n" + "=" * 50)
print("  KEY FINDINGS")
print("=" * 50)

female_surv = df[df["Sex"] == "female"]["Survived"].mean() * 100
male_surv   = df[df["Sex"] == "male"]["Survived"].mean() * 100
class1_surv = df[df["Pclass"] == 1]["Survived"].mean() * 100
class3_surv = df[df["Pclass"] == 3]["Survived"].mean() * 100

print(f"  ✦ Female survival rate : {female_surv:.1f}%")
print(f"  ✦ Male survival rate   : {male_surv:.1f}%")
print(f"  ✦ 1st class survival   : {class1_surv:.1f}%")
print(f"  ✦ 3rd class survival   : {class3_surv:.1f}%")
print(f"  ✦ Children (age<12)    : {df[df['Age']<12]['Survived'].mean()*100:.1f}% survived")
print("\n  Conclusion: Gender & class were the strongest")
print("  survival factors on the Titanic.")
print("=" * 50)