# Cryptocurrency Investment Analysis

Capstone project by **Albert Garcia Diaz** from EPFL

Unsupervised machine learning analysis of 9,000+ cryptocurrencies to identify clusters of coins with similar characteristics, and surface candidates worth investigating for investment.

---

## Problem Statement

The cryptocurrency market contains thousands of assets with wildly varying properties. The goal of this project is to cluster all known cryptocurrencies into meaningful groups using unsupervised learning — so that an investor can identify which coins share characteristics with established top-100 assets and which are outliers.

---

## Dataset

- **Source:** [CryptoCompare Coin List API](https://min-api.cryptocompare.com/data/all/coinlist) (free, public JSON)
- **Size:** ~9,000+ coins, 32 raw features
- **Key features used:**
  - `Algorithm`, `ProofType`, `AssetTokenStatus`, `PlatformType`, `BuiltOn`
  - `BlockReward`, `BlockNumber`, `MaxSupply`, `TotalCoinsMined`, `DecimalPoints`
  - `IsUsedInDefi`, `IsUsedInNft`, `IsTrading`
  - `Taxonomy`, `Rating` (Weiss ratings)
  - `AssetLaunchDate`, `ContentCreatedOn` (converted to year features)

---

## Notebooks

| Notebook | Description |
|---|---|
| `project-proposal-Albert_Garcia_Diaz.ipynb` | Project proposal: problem definition, EDA plan, ML strategy |
| `Cryptocurrencies_analysis.ipynb` | Full analysis: data cleaning, feature engineering, clustering, results |
| `test.ipynb` | DBSCAN scratch work / prototype |

---

## Methodology

### 1. Data Cleaning
- Dropped non-informative columns (descriptions, URLs, images)
- Filled or imputed nulls per feature (median, mode, or sentinel values)
- Applied `log1p` transforms to skewed numeric features (`BlockReward`, `MaxSupply`, `BlockNumber`, `DecimalPoints`)
- Converted date fields to numeric year features (`Year_created`, `Year_launched`)
- Handled malformed dates (wrong separators, `dd-mm-yyyy` format, `0000-00-00` placeholders)

### 2. Feature Engineering
- One-hot encoded categorical columns: `Algorithm`, `ProofType`, `AssetTokenStatus`, `PlatformType`, `BuiltOn`
- Expanded nested `Rating` (Weiss) and `Taxonomy` dicts into separate dummy columns
- Created `has_difficulty` boolean from the `Difficulty` field
- Dropped low-variance dummies (fewer than 10 samples in either class)

### 3. Dimensionality Reduction
- **PCA** — reduced to 3 principal components for K-Means
- **t-SNE** — reduced to 2 components, used as alternative input for DBSCAN

### 4. Clustering
- **K-Means** — elbow curve used to select `k=4`; coins assigned to 4 clusters
- **DBSCAN** — parameter grid search over `eps`, `min_samples`, and `metric` to find configurations with ≤10 clusters, <2000 noise points, and Silhouette score >0.1

---

## Results

- After cleaning, ~9,000 coins reduced to a few hundred with sufficient data quality
- **DBSCAN + PCA** produced the most meaningful clusters: Class 0 contains the majority of well-known top-100 coins (Bitcoin, Ethereum, Monero, Dogecoin, etc.)
- **K-Means** produced balanced clusters but did not clearly separate top-100 coins from the rest
- Coins in the DBSCAN outlier class (`Class = -1`) are unique assets that don't fit any established pattern

---

## Stack

- Python 3
- `pandas`, `numpy`
- `scikit-learn` — `StandardScaler`, `MinMaxScaler`, `PCA`, `TSNE`, `KMeans`, `DBSCAN`
- `hvplot`, `plotly.express` — interactive visualizations
- `seaborn`, `matplotlib` — static plots
- `requests` — live data fetching from CryptoCompare API

---

## How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn hvplot plotly seaborn matplotlib requests path
   ```

2. Open the main analysis notebook:
   ```bash
   jupyter notebook Cryptocurrencies_analysis.ipynb
   ```

3. Run all cells top to bottom. Data is fetched live from the CryptoCompare API — no local data file required.
