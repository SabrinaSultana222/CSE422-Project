# Flat Price Category Prediction: Supervised & Unsupervised ML Pipeline

An end-to-end machine learning and exploratory data analysis project predicting residential flat price categories (`Low`, `Medium`, `High`) from structural, location, and amenity attributes, paired with unsupervised clustering and PCA diagnostics to evaluate feature separability.

---

## Dataset Overview

- **Source:** `flat_price_dataset.csv`
- **Size:** 1,200 records across 12 columns (11 predictors: 6 numerical, 5 categorical; 1 multi-class target `Price_Category`)
- **Target Distribution (Balanced 3-Class Problem):**
  - `Medium`: 413
  - `Low`: 402
  - `High`: 385
- **Data Quality:** 8.42%–11.92% missing values across all 11 input features

---

## Pipeline & Methodology

### 1. Exploratory Data Analysis (EDA)
- Inspected class balance, numerical feature skewness, histograms, and boxplots.
- Computed pairwise correlation heatmaps with Seaborn (`max |r| <= 0.0527` across features and target).

### 2. Data Preprocessing
- **Imputation:** `SimpleImputer` using `median` strategy for numerical columns and `most_frequent` (mode) for categorical columns.
- **Feature Encoding:**
  - One-Hot Encoding: `Location`, `Nearby_Schools`
  - Label Encoding: `Has_Balcony`, `Parking_Available`
  - Ordinal Encoding: `Security_Level`, `Price_Category`
- **Splitting & Scaling:** 70/30 train-test split (`840` train / `360` test, `random_state=0`) followed by `MinMaxScaler` normalization.

### 3. Supervised Classification Models
Benchmarked three distinct model families on the held-out test set (360 samples), evaluated via accuracy, weighted precision/recall/F1, confusion matrices, and multi-class ROC-AUC curves:

| Model | Key Configuration | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `max_iter=5000` | **34.17%** | 0.3553 | 0.3417 | **0.3240** |
| **Neural Network (Keras)** | `128 -> Dropout(0.3) -> 64 -> Dropout(0.3) -> 32 -> 3 (softmax)`, `Adam(lr=1e-4)`, `EarlyStopping(patience=10)` | 33.33% | **0.3909** | 0.3333 | 0.2669 |
| **K-Nearest Neighbors** | `K=5` | 31.11% | 0.3140 | 0.3111 | 0.3023 |

### 4. Unsupervised Clustering & Dimensionality Reduction
- Standardized features with `StandardScaler` and applied `KMeans(n_clusters=3, random_state=42, n_init=10)` with 2D `PCA` visualization.
- **Cluster Sizes:** 509 / 347 / 344
- **Inertia:** 11,978.03
- **Silhouette Score:** 0.1080

---

## Key Diagnostic Findings

- All supervised models performed near the 3-class random baseline (~31%–34%), with Logistic Regression achieving the highest accuracy (34.17%) and F1 score (0.3240).
- Rather than treating low accuracy as a tuning issue alone, correlation diagnostics (`|r| <= 0.0527`) and unsupervised clustering (`Silhouette = 0.1080`) confirmed weak linear signal and overlapping feature distributions across price categories—highlighting the need for stronger predictive features or domain engineering before deployment.

---

## Tech Stack

- **Language:** Python
- **Data & Visualization:** pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning & Deep Learning:** scikit-learn, TensorFlow / Keras
- **Environment:** Jupyter Notebook (`11_CSE422_Lab_2_M25.ipynb`)

---
