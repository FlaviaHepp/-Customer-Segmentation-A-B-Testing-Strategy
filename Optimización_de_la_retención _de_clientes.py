# =========================
# 1. SETUP & IMPORTS
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.style.use("dark_background")
import seaborn as sns
sns.set_theme(style="darkgrid")
from datetime import datetime

# reproducibilidad
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# config visual
pd.set_option("display.max_columns", None)

print("Setup completo ✅")

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_csv("Bank-Customer-Attrition-Insights-Data.csv")

print("Shape:", df.shape)
print("\nColumnas:")
print(df.columns)

df.head()

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_csv("bank_transactions.csv")

print("Shape:", df.shape)
print("\nColumnas:")
print(df.columns)

df.head()

# =========================
# QUICK DATA CHECKS
# =========================

# duplicados
print("Duplicados:", df.duplicated().sum())

# missing
missing = df.isna().mean().sort_values(ascending=False)
print("\nMissing (%):")
print(missing.head(10))

# =========================
# NUMERIC DISTRIBUTIONS
# =========================
num_cols = df.select_dtypes(include=np.number).columns

plt.rcParams["figure.facecolor"] = "black"
plt.rcParams["axes.facecolor"] = "black"
plt.rcParams["savefig.facecolor"] = "black"
plt.rcParams["text.color"] = "white"
plt.rcParams["axes.labelcolor"] = "white"
plt.rcParams["xtick.color"] = "white"
plt.rcParams["ytick.color"] = "white"
plt.rcParams["axes.edgecolor"] = "white"

df[num_cols].hist(figsize=(12, 8), bins=30)
plt.suptitle("Numeric Features Distribution\n", fontsize=16, fontweight='bold')
plt.show()

# =========================
# 3.1 MISSING VALUES
# =========================
missing_pct = df.isna().mean() * 100
print("Missing (%):\n", missing_pct.sort_values(ascending=False).head(10))

# estrategia: dataset grande → drop seguro
df = df.dropna().copy()

print("New shape:", df.shape)

# =========================
# 3.2 DATE FORMATTING
# =========================
df["CustomerDOB"] = pd.to_datetime(df["CustomerDOB"], errors="coerce")
df["TransactionDate"] = pd.to_datetime(df["TransactionDate"], errors="coerce")

# =========================
# 3.3 REMOVE INVALID DATES
# =========================
df = df[df["CustomerDOB"].notna()]

# eliminar fecha default rara
df = df[df["CustomerDOB"] != pd.Timestamp("1800-01-01")]

# =========================
# 3.4 AGE FEATURE
# =========================
today = pd.to_datetime("today")

df["Age"] = (today - df["CustomerDOB"]).dt.days // 365

# =========================
# 3.5 FILTER UNREALISTIC AGES
# =========================
df = df[(df["Age"] > 18) & (df["Age"] < 100)]

# =========================
# 3.6 REFERENCE DATE
# =========================
snapshot_date = df["TransactionDate"].max() + pd.Timedelta(days=1)

# =========================
# 4.1 RFM BASE
# =========================
rfm = df.groupby("CustomerID").agg({
    "TransactionDate": lambda x: (snapshot_date - x.max()).days,  # Recency
    "TransactionID": "count",                                     # Frequency
    "TransactionAmount (INR)": "sum"                              # Monetary
}).reset_index()

rfm.columns = ["CustomerID", "Recency", "Frequency", "Monetary"]

rfm.head()

# =========================
# 4.2 ADVANCED FEATURES
# =========================

# ticket promedio
rfm["AvgTransactionValue"] = rfm["Monetary"] / rfm["Frequency"]

# cliente activo vs dormido
rfm["IsActive"] = (rfm["Recency"] < 30).astype(int)

# frecuencia mensual (dataset ~3 meses)
rfm["FrequencyPerMonth"] = rfm["Frequency"] / 3

rfm.describe()

# =========================
# 4.3 DISTRIBUTIONS
# =========================
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

sns.histplot(rfm["Recency"], ax=axes[0], bins=30)
axes[0].set_title("Recency (days since last transaction)\n")

sns.histplot(rfm["Frequency"], ax=axes[1], bins=30)
axes[1].set_title("Frequency\n")

sns.histplot(rfm["Monetary"], ax=axes[2], bins=30)
axes[2].set_title("Monetary\n")

plt.tight_layout()
plt.show()

# =========================
# 4.5 LOG TRANSFORM
# =========================
rfm_log = rfm.copy()

rfm_log["Monetary"] = np.log1p(rfm_log["Monetary"])
rfm_log["Frequency"] = np.log1p(rfm_log["Frequency"])
rfm_log["Recency"] = np.log1p(rfm_log["Recency"])

# =========================
# 4.6 SCALING
# =========================
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(
    rfm_log[["Recency", "Frequency", "Monetary", "AvgTransactionValue", "FrequencyPerMonth"]]
)

rfm_scaled = pd.DataFrame(
    rfm_scaled,
    columns=["Recency", "Frequency", "Monetary", "AvgTransactionValue", "FrequencyPerMonth"]
)

rfm_scaled.head()

# =========================
# 5.1 SAMPLING
# =========================
rfm_sample = rfm_scaled.sample(n=20000, random_state=RANDOM_STATE)

# =========================
# 5.2 ELBOW METHOD
# =========================
from sklearn.cluster import KMeans

inertia = []
K_range = range(2, 10)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    kmeans.fit(rfm_sample)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(K_range, inertia, marker="o")
plt.title("Elbow Method\n", fontweight='bold', fontsize=16)
plt.xlabel("Number of Clusters\n", fontweight='bold')
plt.ylabel("Inertia\n", fontweight='bold')
plt.show()

# =========================
# 5.3 SILHOUETTE SCORE
# =========================
from sklearn.metrics import silhouette_score

k_test = [3, 4, 5]
silhouette_scores = []

for k in k_test:
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(rfm_sample)
    score = silhouette_score(rfm_sample, labels)
    silhouette_scores.append(score)
    print(f"K={k} → Silhouette Score: {score:.4f}")
    
# =========================
# 5.4 FINAL MODEL
# =========================
from sklearn.cluster import MiniBatchKMeans

optimal_k = 4  # ajustar según análisis

kmeans = MiniBatchKMeans(
    n_clusters=optimal_k,
    random_state=RANDOM_STATE,
    batch_size=10000
)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

# =========================
# 5.5 CLUSTER DISTRIBUTION
# =========================
sns.countplot(x="Cluster", data=rfm)
plt.title("Cluster Distribution\n", fontweight='bold', fontsize=16)
plt.show()

# =========================
# 5.6 CLUSTER PROFILING
# =========================
features = [
    "Recency", 
    "Frequency", 
    "Monetary",
    "AvgTransactionValue", 
    "FrequencyPerMonth"
]

cluster_profile = rfm.groupby("Cluster")[features].mean().round(2)

print(cluster_profile)

# =========================
# 5.7 VISUAL COMPARISON
# =========================
cluster_profile.T.plot(kind="bar", figsize=(12, 6))
plt.title("Cluster Feature Comparison\n", fontweight='bold', fontsize=16)
plt.xticks(rotation=45)
plt.show()

# =========================
# 6.1 CREATE A/B DATASET
# =========================
np.random.seed(RANDOM_STATE)

ab_test = rfm.copy()

# asignación aleatoria
ab_test["Group"] = np.random.choice(
    ["Control", "Treatment"], 
    size=len(ab_test)
)

ab_test.head()

# =========================
# 6.2 SIMULATE CONVERSION
# =========================
def simulate_conversion(row):
    
    base_prob = 0.05  # base conversion
    
    # clientes de alto valor convierten más
    if row["Cluster"] == 0:
        base_prob += 0.10
        
    # clientes dormidos convierten menos
    elif row["Cluster"] == 1:
        base_prob -= 0.02
        
    # efecto campaña
    if row["Group"] == "Treatment":
        base_prob += 0.03
        
    # límites
    base_prob = max(min(base_prob, 0.9), 0.01)
    
    return np.random.binomial(1, base_prob)

ab_test["Conversion"] = ab_test.apply(simulate_conversion, axis=1)

# =========================
# 6.3 OVERALL RESULTS
# =========================
conversion_rates = ab_test.groupby("Group")["Conversion"].mean()

print(conversion_rates)

# =========================
# 6.4 STATISTICAL TEST
# =========================
from scipy.stats import ttest_ind

control = ab_test[ab_test["Group"] == "Control"]["Conversion"]
treatment = ab_test[ab_test["Group"] == "Treatment"]["Conversion"]

t_stat, p_value = ttest_ind(treatment, control)

print(f"T-stat: {t_stat:.4f}")
print(f"P-value: {p_value:.4f}")

# =========================
# 6.5 SEGMENT ANALYSIS
# =========================
segment_results = ab_test.groupby(
    ["Cluster", "Group"]
)["Conversion"].mean().unstack()

print(segment_results)

# =========================
# 6.6 VISUAL
# =========================
segment_results.plot(kind="bar", figsize=(10, 5))
plt.title("Conversion Rate by Segment and Group\n, fontweight='bold', fontsize=16")
plt.ylabel("Conversion Rate\n, fontweight='bold'")
plt.show()

# =========================
# 6.6 VISUAL
# =========================
segment_results.plot(kind="bar", figsize=(10, 5))
plt.title("Conversion Rate by Segment and Group\n", fontweight='bold', fontsize=16)
plt.ylabel("Conversion Rate\n", fontweight='bold')
plt.show()

y = ab_test["Conversion"]

# =========================
# 7.2 FEATURES
# =========================
X = ab_test.drop(columns=["CustomerID", "Conversion", "Group"])
y = ab_test["Conversion"]

X = pd.get_dummies(X, drop_first=True)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(random_state=RANDOM_STATE)
model.fit(X_train, y_train)

y_proba = model.predict_proba(X_test)[:, 1]

from sklearn.metrics import roc_auc_score

roc_auc = roc_auc_score(y_test, y_proba)
print("ROC AUC:", roc_auc)

# =========================
# 7.9 PROFIT FUNCTION
# =========================
def calculate_profit(y_true, y_pred, threshold=0.5, gain=100, cost=10):

    y_pred_label = (y_pred >= threshold).astype(int)

    tp = ((y_true == 1) & (y_pred_label == 1)).sum()
    fp = ((y_true == 0) & (y_pred_label == 1)).sum()

    profit = tp * gain - (tp + fp) * cost

    return profit

# profit modelo
profit_model = calculate_profit(y_test, y_proba)

# baseline random
random_preds = np.random.rand(len(y_test))
profit_random = calculate_profit(y_test, random_preds)

print("Profit modelo:", profit_model)
print("Profit random:", profit_random)

thresholds = np.linspace(0.1, 0.9, 50)
profits = []

for t in thresholds:
    p = calculate_profit(y_test, y_proba, threshold=t)
    profits.append(p)

best_threshold = thresholds[np.argmax(profits)]
best_profit = max(profits)

print("Best threshold:", best_threshold)
print("Best profit:", best_profit)

importances = model.feature_importances_
feature_names = X_train.columns

feat_imp = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print(feat_imp.head(10))

from sklearn.metrics import roc_curve

fpr, tpr, _ = roc_curve(y_test, y_proba)

plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("ROC Curve\n", fontweight='bold', fontsize=16)
plt.xlabel("False Positive Rate\n", fontweight='bold')
plt.ylabel("True Positive Rate\n", fontweight='bold')
plt.show()



# =========================
# 8.1 IMPORTS
# =========================
import mlflow
import mlflow.sklearn

# =========================
# 8.2 EXPERIMENT SETUP
# =========================
mlflow.set_experiment("Customer_Conversion_Model")

# =========================
# 8.3 MLFLOW RUN
# =========================
with mlflow.start_run():

    # modelo
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)

    # predicciones
    y_proba = model.predict_proba(X_test)[:, 1]

    # métricas
    roc_auc = roc_auc_score(y_test, y_proba)
    profit_model = calculate_profit(y_test, y_proba)

    # baseline
    random_preds = np.random.rand(len(y_test))
    profit_random = calculate_profit(y_test, random_preds)

    # =========================
    # LOGGING
    # =========================

    # parámetros
    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 5)

    # métricas
    mlflow.log_metric("roc_auc", roc_auc)
    mlflow.log_metric("profit_model", profit_model)
    mlflow.log_metric("profit_random", profit_random)

    # modelo
    mlflow.sklearn.log_model(model, "model")

    print("ROC AUC:", roc_auc)
    print("Profit modelo:", profit_model)
    
    print("Profit random:", profit_random)
    
# =========================
# MLFLOW UI
# =========================
# Ejecutar en terminal:
# mlflow ui
#
# Luego abrir en navegador:
# http://localhost:5000


