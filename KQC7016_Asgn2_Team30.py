import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
os.environ["OMP_NUM_THREADS"] = "4"
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score,
    silhouette_score
)

# Dataset Exploration
# Load dataset
df = pd.read_csv('heart_failure_clinical_records_dataset.csv')

# Preview dataset
print(df.head())
#statistical info
print(df.info())
print(df.describe())

# Data Checking and Cleaning
# Check for missing and duplicated records
print("\nMissing values per column:")
print(df.isnull().sum())

print("\nDuplicated rows:", df.duplicated().sum())

duplicate_rows = df[df.duplicated(keep=False)]
print(duplicate_rows.shape)
duplicate_rows.head(20)

df = df.copy()

# Missing values handling
num_cols = ["age", "creatinine_phosphokinase", "ejection_fraction",
            "platelets", "serum_creatinine", "serum_sodium", "time"]

cat_cols = ["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]

# Fill numeric with median
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical with mode
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

# Duplicate handling
df = df.drop_duplicates()
print("\nDuplicate Rows After Cleaning")
print(df.duplicated().sum())

# Outlier detection + capping
cols_to_check = ["creatinine_phosphokinase",
                 "ejection_fraction",
                 "serum_creatinine",
                 "platelets"]

def count_outliers(df, cols):
    counts = {}
    for col in cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        counts[col] = ((df[col] < lower) | (df[col] > upper)).sum()

    return counts

print("\nOutliers Before capping")
outliers_before = count_outliers(df, cols_to_check)
print(outliers_before)

# Apply IQR capping
def cap_outliers_iqr(df, cols):
    df_cap = df.copy()

    for col in cols:
        Q1 = df_cap[col].quantile(0.25)
        Q3 = df_cap[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        df_cap.loc[:, col] = np.where(df_cap[col] < lower, lower, df_cap[col])
        df_cap.loc[:, col] = np.where(df_cap[col] > upper, upper, df_cap[col])

    return df_cap

df = cap_outliers_iqr(df, cols_to_check)

print("\nOutliers after capping")
outliers_after = count_outliers(df, cols_to_check)
print(outliers_after)

# Final summary
print("\nData cleaning completed.")
print("Final dataset shape:", df.shape)

# Feature Selection
# Target variable for mortality risk prediction
target = "DEATH_EVENT"

# Decision Support System Design
# Module 1: Risk Prediction Module
# Purpose:
# Predict mortality risk for heart failure patients
logistic_features = [
    "age",
    "ejection_fraction",
    "serum_creatinine",
    "serum_sodium",
    "time",
    "anaemia",
    "diabetes",
    "high_blood_pressure",
    "sex",
    "smoking",
    "creatinine_phosphokinase",
    "platelets"
]

X_logistic = df[logistic_features]
y = df[target]

# Decision Support System Design
# Module 2: Patient Stratification Module
# Purpose:
# Group patients into different clinical risk profiles
cluster_features = [
    "age",
    "ejection_fraction",
    "serum_creatinine",
    "serum_sodium",
    "platelets"
]

X_cluster = df[cluster_features]

# Feature Scaling
# Data preprocessing for both modules in 
# the AI-based decision support system
# Standardization for clustering
# Important because K-Means depends on Euclidean distance
scaler_cluster = StandardScaler()
X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

# Standardization for logistic regression
# Improves numerical stability and model convergence
scaler_logistic = StandardScaler()
X_logistic_scaled = scaler_logistic.fit_transform(X_logistic)

# Convert scaled arrays back into DataFrame
X_cluster_scaled = pd.DataFrame(X_cluster_scaled, columns=cluster_features)
X_logistic_scaled = pd.DataFrame(X_logistic_scaled, columns=logistic_features)

# Output summary
print("Feature selection completed.")
print("Logistic Regression features:", logistic_features)
print("Clustering features:", cluster_features)

print("\nScaled datasets ready:")
print("X_logistic shape:", X_logistic_scaled.shape)
print("X_cluster shape:", X_cluster_scaled.shape)

# Visualization

# Mortality Risk vs Ejection Fraction KDE Plot
plt.figure(figsize=(7,5))
sns.kdeplot(data=df[df["DEATH_EVENT"]==0]["ejection_fraction"],
            label="Survived", fill=True)

sns.kdeplot(data=df[df["DEATH_EVENT"]==1]["ejection_fraction"],
            label="Died", fill=True)
plt.title("Ejection Fraction Distribution by Mortality Outcome")
plt.xlabel("Ejection Fraction")
plt.legend()
plt.show()

# Serum Creatinine Risk Density
plt.figure(figsize=(7,5))

sns.kdeplot(df[df["DEATH_EVENT"]==0]["serum_creatinine"],
            label="Survived", fill=True)

sns.kdeplot(df[df["DEATH_EVENT"]==1]["serum_creatinine"],
            label="Died", fill=True)

plt.title("Serum Creatinine Distribution by Mortality Outcome")
plt.xlabel("Serum Creatinine")
plt.legend()
plt.show()

# Risk structure / decision boundary signal
plt.figure(figsize=(7,5))

sns.scatterplot(data=df,
                x="ejection_fraction",
                y="serum_creatinine",
                hue="DEATH_EVENT",
                alpha=0.7)

plt.title("Risk Space: Ejection Fraction vs Serum Creatinine")
plt.xlabel("Ejection Fraction")
plt.ylabel("Serum Creatinine")
plt.legend(title="Death Event")
plt.show()

# Clustering (Improved Risk Profiling)

# Find best K
scores = []
for k in range(2, 6):
    kmeans_test = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans_test.fit_predict(X_cluster_scaled)
    score = silhouette_score(X_cluster_scaled, labels)
    scores.append((k, score))

print("Silhouette scores (K=2~5):")
print(scores)

# Select best K
best_k = max(scores, key=lambda x: x[1])[0]
print("\nBest K selected:", best_k)

# Final KMeans
kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_cluster_scaled)

# Cluster centers (original scale)
centers = scaler_cluster.inverse_transform(kmeans.cluster_centers_)
centers_df = pd.DataFrame(centers, columns=cluster_features)

print("\nCluster Centers (Clinical Interpretation):")
print(centers_df)

# Cluster distribution
print("\nCluster Distribution:")
print(df["Cluster"].value_counts().sort_index())

# Final Silhouette Score
final_score = silhouette_score(X_cluster_scaled, df["Cluster"])
print("\nFinal Silhouette Score:", round(final_score, 3))

# Visualization (Risk Space)
plt.figure(figsize=(7,5))

for c in range(best_k):
    cluster_data = df[df["Cluster"] == c]
    plt.scatter(cluster_data["ejection_fraction"],
                cluster_data["serum_creatinine"],
                label=f"Cluster {c}", s=50)

# cluster centers
plt.scatter(centers_df["ejection_fraction"],
            centers_df["serum_creatinine"],
            c="black", s=200, marker="X", label="Centers")

plt.xlabel("Ejection Fraction")
plt.ylabel("Serum Creatinine")
plt.title("Heart Failure Risk Clustering (Optimized KMeans)")
plt.legend()
plt.show()
print("\nFinal Silhouette Score:", round(final_score, 3))

# Mortality rate by cluster
cluster_risk = df.groupby("Cluster")["DEATH_EVENT"].mean() * 100

print("\nMortality Rate by Cluster (%):")
print(cluster_risk.round(2))

# Logistic Regression (Improved for AI4Medicine)

# Add Cluster as new feature
X_final = X_logistic_scaled.copy()

# add patient risk profile from clustering
X_final["Cluster"] = df["Cluster"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_final,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Model (improved)
model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000,
    solver='liblinear',
    random_state=42
)

model.fit(X_train, y_train)

# Prediction (threshold tuning)
y_prob = model.predict_proba(X_test)[:, 1]
threshold = 0.35   # improve recall for death cases
y_pred = (y_prob >= threshold).astype(int)

# Evaluation
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

auc = roc_auc_score(y_test, y_prob)
print("\nAUC:", round(auc, 3))

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend()
plt.show()

# Feature Importance (Heatmap style)
coef_df = pd.DataFrame({
    "Feature": X_final.columns,
    "Coefficient": model.coef_[0]
})

plt.figure(figsize=(8,5))
sns.barplot(data=coef_df.sort_values("Coefficient"), x="Coefficient", y="Feature")
plt.title("Feature Impact on Mortality Risk (Logistic Regression)")
plt.show()

# Correlation Heatmap (clinical insight)
plt.figure(figsize=(8,6))
sns.heatmap(df[logistic_features + ["DEATH_EVENT"]].corr(),
            annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Clinical Feature Correlation Heatmap")
plt.show()