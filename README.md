# 🏦 Customer Segmentation & A/B Testing Strategy

## 📌 Project Overview

This project focuses on **customer segmentation and marketing optimization** in a banking environment.

Using transactional data, I developed a **data-driven segmentation model (RFM + clustering)** and evaluated the impact of marketing campaigns through **A/B testing**.

👉 The goal is to identify **high-value customer segments** and determine **which groups respond best to marketing strategies**, enabling more efficient resource allocation.

---

## 🎯 Business Problem

Banks often apply **generic marketing campaigns** across all customers, leading to:

* Low conversion rates
* Inefficient marketing spend
* Poor customer targeting

This project answers:

> ❓ *Which customer segments are most valuable, and how do they respond to marketing campaigns?*

---

## 🧠 Methodology

### 1. Data Cleaning & Preparation

* Removed missing and inconsistent values
* Converted date features (`CustomerDOB`, `TransactionDate`)
* Engineered customer age and filtered unrealistic values

---

### 2. Feature Engineering (RFM Model)

Built core behavioral features:

* **Recency** → Days since last transaction
* **Frequency** → Number of transactions
* **Monetary** → Total transaction value

Additional features:

* Average transaction value
* Monthly transaction frequency
* Customer activity flag

---

### 3. Data Transformation

* Log transformation to reduce skewness
* Feature scaling using `StandardScaler`

---

### 4. Customer Segmentation (Clustering)

* Algorithm: **MiniBatchKMeans**
* Cluster selection using:

  * Elbow Method
  * Silhouette Score (optimized via sampling)

---

### 5. Cluster Profiling

Each segment was analyzed based on behavioral patterns:

| Segment      | Description                             |
| ------------ | --------------------------------------- |
| 💎 Premium   | High value, frequent, recent customers  |
| 🔁 Loyal     | Consistent transactions, moderate value |
| 💤 Dormant   | Low activity, high recency              |
| 📉 Low Value | Low engagement and low spend            |

---

### 6. A/B Testing (Marketing Simulation)

Simulated a marketing campaign:

* **Control Group** vs **Treatment Group**
* Measured **conversion rate uplift**

Statistical validation:

* Two-sample t-test
* Significance threshold: p < 0.05

---

## 📊 Key Results

### ✅ Global Impact

* Marketing campaign increased overall conversion rate

### 🎯 Segment-Level Insights

* **Premium customers** showed the highest uplift
* **Dormant customers** showed minimal response
* Campaign effectiveness varies significantly by segment

---

## 💡 Business Recommendations

* 🎯 Target campaigns toward **high-value segments**
* 🚫 Avoid overspending on low-response customers
* 🧩 Personalize marketing strategies per segment
* 🔁 Use A/B testing continuously to optimize campaigns

---

## 🛠️ Tech Stack

* Python (Pandas, NumPy)
* Scikit-learn (KMeans, MiniBatchKMeans)
* Matplotlib / Seaborn
* SciPy (statistical testing)

---

## 📈 Project Value

This project demonstrates:

* End-to-end data workflow (EDA → modeling → insights)
* Strong business understanding
* Ability to connect **data science with decision-making**

---

## 🚀 Future Improvements

* Use real campaign data instead of simulation
* Apply uplift modeling
* Deploy segmentation as a scoring system (real-time)

---

## 📬 Contact

Feel free to connect or reach out for collaboration opportunities.
