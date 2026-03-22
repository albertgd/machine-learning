# Cryptocurrency Investment Analysis

Capstone project by **Albert Garcia Diaz** from EPFL

Unsupervised machine learning analysis of the top 500 cryptocurrencies by market cap to cluster them by **investment profile** — using real financial performance data (returns, volatility, Sharpe ratio, drawdown) combined with on-chain metadata.

---

## Problem Statement

The cryptocurrency market contains thousands of assets with wildly varying properties. The goal of this project is to cluster the top coins by market cap into meaningful investment groups using unsupervised learning — so that an investor can identify which coins share risk/return characteristics and surface outliers with unique profiles.

---

## Dataset

- **Source:** [CryptoCompare API](https://min-api.cryptocompare.com) (free tier)
  - `/data/all/coinlist` — full coin metadata catalog
  - `/data/top/mktcapfull` — top 500 coins by market cap with current price/volume
  - `/data/v2/histoday` — 1 year of daily OHLCV price history per coin
- **Final dataset:** 200 coins with complete metadata + market data + price history
- **Features used:**

| Category | Features |
|---|---|
| Financial performance | `annualized_return`, `volatility`, `sharpe_ratio`, `max_drawdown`, `avg_daily_vol_usd` |
| Market snapshot | `market_cap`, `price_usd`, `volume_24h_usd`, `change_pct_24h`, `circulating_supply` |
| On-chain metadata | `Algorithm`, `ProofType`, `AssetTokenStatus`, `IsTrading`, `IsUsedInDefi`, `IsUsedInNft` |
| Taxonomy / ratings | `Taxonomy` (FCA, FINMA, Industry), `Rating` (Weiss) |
| Temporal | `Year_created` (from `ContentCreatedOn`) |

---

## Notebooks

| Notebook | Description |
|---|---|
| `project-proposal-Albert_Garcia_Diaz.ipynb` | Project proposal: problem definition, EDA plan, ML strategy |
| `Cryptocurrencies_analysis.ipynb` | Full analysis: data fetching, cleaning, feature engineering, clustering, results |

---

## Methodology

### 1. Data Collection
- Fetched the top 500 coins by market cap from CryptoCompare
- For each coin, retrieved 1 year of daily OHLCV price history
- Merged financial features with the full coin metadata catalog
- API responses are cached to `data_cache/` — subsequent runs require no API calls

### 2. Financial Feature Engineering
- **Annualised return** — compound annual growth from 1-year price history
- **Volatility** — annualised standard deviation of daily returns
- **Sharpe ratio** — risk-adjusted return (return / volatility, risk-free rate = 0)
- **Max drawdown** — worst peak-to-trough loss over the year
- **Avg daily volume (USD)** — proxy for liquidity

### 3. Data Cleaning
- Dropped non-informative columns (descriptions, URLs, images)
- Filled nulls per feature (median, mode, or sentinel values `-1` / `N/A`)
- Applied `log1p` transforms to skewed numeric features where present (`BlockReward`, `MaxSupply`, etc.)
- Converted date fields to numeric year features (`Year_created`, `Year_launched`)
- Guarded all column accesses — missing metadata columns are skipped cleanly

### 4. Feature Engineering (categorical)
- One-hot encoded: `Algorithm`, `ProofType`, `AssetTokenStatus`
- Expanded nested `Rating` (Weiss) and `Taxonomy` dicts into dummy columns
- Dropped low-variance dummies (fewer than 10 samples in either class)

### 5. Dimensionality Reduction
- **PCA** — reduced to 3 principal components for K-Means and DBSCAN
- **t-SNE** — reduced to 2 components as alternative input

### 6. Clustering
- **DBSCAN** — grid search over `eps` (0.1–1.0), `min_samples` (2–18), and `metric` (cosine, cityblock, euclidean) to find the configuration with the best Silhouette score and fewest noise points. Best result: `eps=0.5, min_samples=18, cosine` → **2 clusters, Silhouette 0.429**
- **K-Means** — elbow curve used to select `k=4` → **4 clusters**

---

## Results

**200 coins** with complete financial + metadata profiles after filtering.

### KMeans (k=4)

| Cluster | Coins | Avg Annual Return | Avg Sharpe | Avg Volatility | Character |
|---|---|---|---|---|---|
| 0 | 137 | -57% | -0.65 | 117% | Mid/small caps — mostly underperformers |
| 1 | 1 | +726,626% | 1.69 | 85,739% | Rain — extreme outlier |
| 2 | 1 | -19% | -0.25 | 44% | **Bitcoin** — uniquely low volatility |
| 3 | 61 | +344% | 0.53 | 451% | Large caps + stables — best risk-adjusted group |

### DBSCAN (eps=0.5, min_samples=18, cosine)

| Group | Coins | Silhouette | Character |
|---|---|---|---|
| Noise (-1) | 7 | — | **Unique profiles**: BTC, ETH, WBTC, tBTC, Rain, OpenLedger, BabyDoge |
| Cluster 0 | 193 | 0.429 | Mainstream crypto universe |

**Key findings:**
- Bitcoin is isolated by KMeans due to its uniquely low volatility compared to all other assets
- KMeans Cluster 3 (large caps + stablecoins) shows the best Sharpe ratio (0.53)
- DBSCAN noise coins (BTC, ETH, WBTC, tBTC) represent structurally unique investment profiles and are the most interesting candidates for further analysis
- Rain is a significant statistical outlier and should be excluded from comparative analysis

---

## Stack

- Python 3.14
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

3. Run all cells top to bottom.
   - **First run:** fetches data live from CryptoCompare (~506 API calls, ~60s). Results are saved to `data_cache/`.
   - **Subsequent runs:** loads from cache instantly — no API calls needed.
   - The free CryptoCompare API has a rolling 3,000 calls/hour limit. If you hit it, wait for the window to reset before the first run.
