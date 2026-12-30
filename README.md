# Yes Bank Stock Closing Price Prediction

End-to-end exploratory data analysis (EDA) and leak-free regression pipeline predicting Yes Bank's monthly closing stock price from **July 2005 to November 2020**, spanning its early growth phase, peak bull rally, and the post-2018 governance crisis.

---

## Business Context

Yes Bank is a prominent Indian private-sector bank. Beginning in **September 2018**, governance concerns and the fraud case involving former CEO Rana Kapoor triggered a steep sell-off and extreme volatility. This project examines how structural regime shifts affect stock prices and compares standard same-month OHLC regression against strictly causal pre-trade forecasting.

---

## Dataset Summary

Source file: [`data/data_YesBank_StockPrices.csv`](data/data_YesBank_StockPrices.csv)

- **Observations:** 185 monthly rows (`Jul-05` to `Nov-20`)
- **Data Quality:** 0 missing values, 0 duplicate rows, 0 OHLC bound violations (`Low ≤ Open ≤ High` and `Low ≤ Close ≤ High`)

| Field | Description | Min (INR) | Median (INR) | Max (INR) | Mean (INR) | Std (INR) | IQR Outliers |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Date` | Record month and year (`%b-%y`) | Jul-05 | — | Nov-20 | — | — | — |
| `Open` | Monthly opening price | 10.00 | 62.98 | 369.95 | 105.54 | 98.88 | 9 |
| `High` | Highest price reached during the month | 11.24 | 72.55 | 404.00 | 116.10 | 106.33 | 5 |
| `Low` | Lowest price reached during the month | 5.55 | 58.00 | 345.50 | 94.95 | 91.22 | 9 |
| `Close` | Monthly closing price (target) | 9.98 | 62.54 | 367.90 | 105.20 | 98.58 | 9 |

> **Note:** In the original assignment slide deck, the `Close` field description contained a typo ("Occupations of the speaker"). It represents the **monthly closing stock price (INR)**.

### Key Verified Insights

- **Market Regimes:** Growth (`2005–2013`, 102 months), Rally (`2014–Aug 2018`, 56 months), Crisis (`Sep 2018–Nov 2020`, 27 months).
- **Historical Extremes:** Peak High of **₹404.00** (`Aug-18`), Peak Close of **₹367.90** (`Jul-18`), Lowest Low of **₹5.55** (`Mar-20`), Lowest Close of **₹9.98** (`Mar-09`).
- **Hypothesis Check:** `Corr(Close(n), Open(n+1)) = 0.99995`, confirming near-identical rollover between consecutive monthly sessions.
- **Target Skewness Correction:** Raw `Close` skewness = **1.265** → `log1p(Close)` skewness = **0.002**.
- **Feature Correlations with `Close`:** `Open` (`0.97797`), `High` (`0.98505`), `Low` (`0.99536`).
- **Intra-Month Volatility (`High - Low`):** Median ₹13.45, Max ₹183.85 (18 IQR outliers concentrated around crisis shocks).

---

## Project Architecture

```mermaid
flowchart LR
    A["1. EDA & Audit<br/>(Nulls, Duplicates, 20 UBM Charts)"] --> B["2. Data Wrangling<br/>(IQR Outliers, Market Regimes)"]
    B --> C["3. Feature Engineering<br/>(Causal Lags, Centered VIF)"]
    C --> D["4. Preprocessing<br/>(80/20 Time Split, StandardScaler, log1p)"]
    D --> E["5. Modeling & Tuning<br/>(6 Regressors, TimeSeriesSplit CV)"]
    E --> F["6. Explainability<br/>(Actual vs Pred, Residuals, Coefficients)"]
```

---

## Repository Structure

```text
yes-bank-stock-price-prediction/
├── data/
│   └── data_YesBank_StockPrices.csv       # 185-row monthly OHLC dataset
├── notebooks/
│   └── Yes_Bank_Stock_Price_Prediction.ipynb  # Complete template-aligned EDA & ML notebook
├── src/
│   ├── __init__.py
│   └── yes_bank_pipeline.py               # Modular, CLI-runnable Python pipeline
├── tests/
│   └── test_dataset.py                    # Dependency-free data integrity tests
├── reports/                               # Output directory for saved charts & CSVs
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Methodology Highlights

1. **All 20 UBM Visualizations:** Structured across Univariate (distributions, boxplots, volatility spread, regime counts), Bivariate (trajectory, yearly comparison, seasonality, hypothesis scatter, OHLC regression plots, lagged volatility), and Multivariate (Plotly candlestick, causal moving averages, correlation heatmap, pair plot, centered VIF, regime volatility violin plot).
2. **No Data Leakage:**
   - Chronological **80/20 train/test split** preserves temporal ordering.
   - `StandardScaler` is fit **only** on the training partition.
   - Lagged rolling features (`MA_3_Lag`, `MA_6_Lag`, `MA_12_Lag`, `Volatility_3M_Lag`) apply `.shift(1)` so `Close(t)` never leaks into its own predictors.
   - `Next_Open` is used strictly for the hypothesis check and never fed to any model.
3. **Two Modeling Experiments:**
   - **Experiment A (OHLC Baseline):** Same-month `['Open', 'High', 'Low']` → raw `Close` (matches the standard benchmark setup; note that `High`/`Low` are only known at month-end).
   - **Experiment B (Strictly Causal Pre-Trade):** Start-of-month `['Open', 'Prev_Close', 'MA_3_Lag']` → `log1p(Close)` with `expm1` back-transformation for honest real-world evaluation.
4. **Six Tuned Regressors:** `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet`, `DecisionTreeRegressor`, and `RandomForestRegressor`, tuned with `TimeSeriesSplit(n_splits=5)` and `GridSearchCV` optimizing negative RMSE.

---

## Quickstart

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/bala2007-lgtm113/yes-bank-stock-price-prediction.git
cd yes-bank-stock-price-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Data Integrity Tests

```bash
python3 -m unittest discover -s tests -v
```

### 3. Run the Full Pipeline (Headless / Save Outputs)

```bash
python3 -m src.yes_bank_pipeline --save-plots --no-show
```

Generated charts and model comparison CSVs are saved to `reports/`. Omit `--no-show` to display plots interactively.

### 4. Open the Notebook

```bash
jupyter notebook notebooks/Yes_Bank_Stock_Price_Prediction.ipynb
```

Or upload `notebooks/Yes_Bank_Stock_Price_Prediction.ipynb` directly to Google Colab and ensure `data/data_YesBank_StockPrices.csv` is accessible in the working directory (the notebook also supports a clean path lookup).

---

## License

This project is licensed under the [MIT License](LICENSE).
