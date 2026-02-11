import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
images_path = os.path.join(PROJECT_DIR, "images")
os.makedirs(images_path, exist_ok=True)

#=======================================
# 1️⃣ Load Data

df = pd.read_csv(r"C:\Users\DELL\Desktop\py4e\files\csv_file\Customer-Churn-EDA (Data Analysis project 2)\data\WA_Fn-UseC_-Telco-Customer-Churn.csv", encoding="latin1")

# ===============================
# 2️⃣ Initial Exploration

print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ===============================
# 3️⃣ Data Cleaning

# Make a copy of the dataset
df_clean = df.copy()

# Convert TotalCharges to numeric
df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors="coerce")

# Check missing values again
print("\nMissing Values After Conversion:")
print(df_clean.isnull().sum())

# Drop rows with missing values
df_clean = df_clean.dropna()

print("\nDataset shape after cleaning:")
print(df_clean.shape)

# ===============================
# 4️⃣ Univariate Analysis

plt.figure(figsize=(6,4))
sns.countplot(x='Churn', data=df_clean)
plt.title("Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Count")
plt.savefig(os.path.join(images_path, "churn_distribution.png"), bbox_inches="tight")
plt.show()

# Churn rate
churn_rate = df_clean["Churn"].value_counts(normalize=True) * 100
print("\nChurn Rate (%):")
print(churn_rate)

# ===============================
# 5️⃣ Numerical Analysis

# Tenure vs Churn
plt.figure(figsize=(8,5))
sns.boxplot(x="Churn", y="tenure", data=df_clean)
plt.title("Tenure vs Churn")
plt.savefig(os.path.join(images_path, "tenure_vs_churn.png"), bbox_inches="tight")
plt.show()

# Monthly Charges vs Churn
plt.figure(figsize=(8,5))
sns.boxplot(x="Churn", y="MonthlyCharges", data=df_clean)
plt.title("Monthly Charges vs Churn")
plt.savefig(os.path.join(images_path, "monthly_charges_vs_churn.png"), bbox_inches="tight")
plt.show()

# TotalCharges vs Churn
plt.figure(figsize=(8,5))
sns.boxplot(x="Churn", y="TotalCharges", data=df_clean)
plt.title("TotalCharges vs Churn")
plt.savefig(os.path.join(images_path, "total_charges_vs_churn.png"), bbox_inches="tight")
plt.show()

# ===============================
# 6️⃣ Contract Type vs Churn

plt.figure(figsize=(8,5))
sns.countplot(x="Contract", hue="Churn", data=df_clean)
plt.title("Contract Type vs Churn")
plt.xticks(rotation=0)
plt.savefig(os.path.join(images_path, "contract_vs_churn.png"), bbox_inches="tight")
plt.show()

# Churn rate by contract type
contract_churn = (df_clean.groupby("Contract")["Churn"].value_counts(normalize=True).unstack() * 100)
print("\nChurn Rate by Contract Type (%):")
print(contract_churn)

# ===============================
# 7️⃣ Internet Service vs Churn

plt.figure(figsize=(8,5))
sns.countplot(x="InternetService", hue="Churn", data=df_clean)
plt.title("Internet Service vs Churn")
plt.xticks(rotation=0)
plt.savefig(os.path.join(images_path, "internet_vs_churn.png"), bbox_inches="tight")
plt.show()

# Churn rate by Internet Service
internet_churn = (df_clean.groupby("InternetService")["Churn"].value_counts(normalize=True).unstack() * 100)
print("\nChurn Rate by Internet Service (%):")
print(internet_churn)

# ===============================
# 8️⃣ Senior Citizen vs Churn

plt.figure(figsize=(6,4))
sns.countplot(x="SeniorCitizen", hue="Churn", data=df_clean)
plt.title("Senior Citizen vs Churn")
plt.savefig(os.path.join(images_path, "senior_vs_churn.png"), bbox_inches="tight")
plt.show()

# Churn rate by Senior Citizen
senior_churn = (df_clean.groupby("SeniorCitizen")["Churn"].value_counts(normalize=True).unstack() * 100)
print("\nChurn Rate by Senior Citizen (%):")
print(senior_churn)

# ===============================
# 9️⃣ Final Insights

print("\nKey Insights:")
print("1. Month-to-month contracts have the highest churn rate.")
print("2. Customers with shorter tenure are more likely to churn.")
print("3. Higher monthly charges increase churn probability.")
print("4. Fiber optic users show higher churn rate.")
print("5. Senior citizens churn slightly more than others.")

print("\nBusiness Recommendations:")
print("- Encourage long-term contracts.")
print("- Offer loyalty programs for new customers.")
print("- Improve Fiber service quality.")
print("- Provide special retention plans for high monthly charge customers.")

