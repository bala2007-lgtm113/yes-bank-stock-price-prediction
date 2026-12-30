"""Yes Bank Stock Closing Price Prediction — Modular Analysis & ML Pipeline.

Reproduces the full workflow:
  1. Dataset loading & chronological ordering (Jul-2005 to Nov-2020, 185 rows)
  2. Data inspection, null/duplicate audit, & descriptive statistics
  3. Data wrangling, IQR outlier audit, & strictly causal feature engineering
  4. Hypothesis check: Corr(Close(n), Open(n+1))
  5. All 20 UBM (Univariate, Bivariate, Multivariate) visualizations
  6. VIF multicollinearity audit & leak-free StandardScaler + log1p target
  7. 6 Regression models tuned with TimeSeriesSplit + GridSearchCV
  8. Actual vs Predicted, residual diagnostics, & coefficient explainability

Usage:
    python -m src.yes_bank_pipeline
    python -m src.yes_bank_pipeline --save-plots --no-show
"""

from __future__ import annotations

import argparse
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "data_YesBank_StockPrices.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reports"

REGIME_ORDER = ["Growth (2005-2013)", "Rally (2014-2018)", "Crisis (2018-2020)"]
REGIME_PALETTE = ["#0d9488", "#1648a8", "#dc2626"]


def configure_style() -> None:
    """Apply consistent Matplotlib and Seaborn styling."""
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.figsize"] = (11, 4.8)


def load_dataset(csv_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the monthly OHLC CSV, parse `%b-%y` dates, and sort chronologically."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    df = pd.read_csv(csv_path)
    df["Date_Parsed"] = pd.to_datetime(df["Date"].str.strip(), format="%b-%y")
    return df.sort_values("Date_Parsed").reset_index(drop=True)


def inspect_dataset(df: pd.DataFrame, save_dir: Path | None = None, show: bool = True) -> None:
    """Print shape, schema, duplicates, missing values, summary stats, and skewness."""
    print(f"Rows x Columns: {df.shape[0]} x {df.shape[1]}")
    df.info()
    print("\nDuplicate Row Count:", df.duplicated().sum())
    print("\nMissing Values per Column:\n", df.isnull().sum())
    print("\nUnique Values per Column:\n", df.nunique())
    print("\nSummary Statistics:\n", df[["Open", "High", "Low", "Close"]].describe().T.round(2))
    print("\nSkewness:\n", df[["Open", "High", "Low", "Close"]].skew().round(3))

    fig, ax = plt.subplots(figsize=(8, 2.8))
    sns.heatmap(
        df[["Date", "Open", "High", "Low", "Close"]].isnull(),
        cbar=False,
        yticklabels=False,
        cmap="viridis",
        ax=ax,
    )
    ax.set_title("Missing Values Heatmap (All Clear — 0 Nulls)")
    _finalize_plot(fig, "00_missing_values_heatmap.png", save_dir, show)


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create calendar, volatility, target-transform, and strictly causal lag features."""
    out = data.copy()
    out["Year"] = out["Date_Parsed"].dt.year
    out["Month"] = out["Date_Parsed"].dt.month
    out["Quarter"] = out["Date_Parsed"].dt.quarter
    out["Monthly_Range"] = out["High"] - out["Low"]
    out["Range_Pct"] = (out["Monthly_Range"] / out["Open"]) * 100.0
    out["Body_Change"] = out["Close"] - out["Open"]
    out["Prev_Close"] = out["Close"].shift(1)
    # Used strictly for EDA hypothesis verification — never passed as a model feature
    out["Next_Open"] = out["Open"].shift(-1)
    out["Return_Pct"] = out["Close"].pct_change() * 100.0
    # shift(1) guarantees Close(t) never leaks into its own rolling predictors
    out["MA_3_Lag"] = out["Close"].shift(1).rolling(3).mean()
    out["MA_6_Lag"] = out["Close"].shift(1).rolling(6).mean()
    out["MA_12_Lag"] = out["Close"].shift(1).rolling(12).mean()
    out["Volatility_3M_Lag"] = out["Return_Pct"].shift(1).rolling(3).std()
    out["Log_Close"] = np.log1p(out["Close"])
    out["Regime"] = np.where(
        out["Date_Parsed"] < "2014-01-01",
        REGIME_ORDER[0],
        np.where(out["Date_Parsed"] < "2018-09-01", REGIME_ORDER[1], REGIME_ORDER[2]),
    )
    return out


def audit_outliers_and_hypothesis(df_fe: pd.DataFrame) -> pd.DataFrame:
    """Run IQR outlier audit and verify Corr(Close(n), Open(n+1)) hypothesis."""
    print("\n--- IQR Outlier Audit ---")
    audit_rows = []
    for col in ["Open", "High", "Low", "Close", "Monthly_Range"]:
        q1, q3 = df_fe[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df_fe[col] < lower) | (df_fe[col] > upper)).sum())
        print(f"{col:14s}: IQR={iqr:6.2f} | Bounds=[{lower:7.2f}, {upper:6.2f}] | Outliers={n_out}")
        audit_rows.append({"Feature": col, "Q1": q1, "Q3": q3, "IQR": iqr, "Outliers": n_out})

    r_next = df_fe[["Close", "Next_Open"]].dropna().corr().iloc[0, 1]
    print(f"\nHypothesis Check — Corr(Close(n), Open(n+1)) = {r_next:.5f}")
    print(
        f"Skewness — Raw Close: {df_fe['Close'].skew():.3f} | "
        f"Log1p(Close): {df_fe['Log_Close'].skew():.3f}"
    )
    return pd.DataFrame(audit_rows)


def compute_vif(df_fe: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Compute centered Variance Inflation Factors (with intercept) for predictors."""
    cols = features or ["Open", "High", "Low"]
    x_clean = add_constant(df_fe[cols].dropna())
    vifs = [
        variance_inflation_factor(x_clean.values, idx + 1)
        for idx in range(len(cols))
    ]
    return pd.DataFrame({"Feature": cols, "VIF": vifs})


def _finalize_plot(fig: plt.Figure, filename: str, save_dir: Path | None, show: bool) -> None:
    """Optionally save and/or display a Matplotlib figure, then close it."""
    fig.tight_layout()
    if save_dir is not None:
        fig_dir = save_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / filename, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def generate_ubm_charts(df_fe: pd.DataFrame, save_dir: Path | None = None, show: bool = True) -> None:
    """Generate all 20 Univariate, Bivariate, and Multivariate EDA charts."""
    # Chart 1: Raw Close Price Distribution
    fig, ax = plt.subplots()
    sns.histplot(df_fe["Close"], kde=True, bins=20, color="#1648a8", ax=ax)
    ax.set_title(f"Raw Close Distribution (Skew: {df_fe['Close'].skew():.3f})")
    ax.set_xlabel("Close Price (INR)")
    _finalize_plot(fig, "01_raw_close_distribution.png", save_dir, show)

    # Chart 2: Log1p(Close) Transformed Distribution
    fig, ax = plt.subplots()
    sns.histplot(df_fe["Log_Close"], kde=True, bins=20, color="#0d9488", ax=ax)
    ax.set_title(f"Log1p(Close) Distribution (Skew: {df_fe['Log_Close'].skew():.3f})")
    ax.set_xlabel("log1p(Close)")
    _finalize_plot(fig, "02_log_close_distribution.png", save_dir, show)

    # Chart 3: OHLC Boxplots & Outlier Audit
    fig, ax = plt.subplots()
    sns.boxplot(
        data=df_fe[["Open", "High", "Low", "Close"]],
        palette=["#0b1e3d", "#1648a8", "#0d9488", "#d97706"],
        ax=ax,
    )
    ax.set_title("OHLC Price Distributions & High-Value Outliers")
    ax.set_ylabel("Price (INR)")
    _finalize_plot(fig, "03_ohlc_boxplots.png", save_dir, show)

    # Chart 4: Monthly Return % Distribution
    fig, ax = plt.subplots()
    sns.histplot(df_fe["Return_Pct"].dropna(), kde=True, bins=25, color="#6366f1", ax=ax)
    ax.axvline(0, color="#dc2626", linestyle="--")
    ax.set_title("Distribution of Month-over-Month Returns (%)")
    ax.set_xlabel("Return (%)")
    _finalize_plot(fig, "04_monthly_return_distribution.png", save_dir, show)

    # Chart 5: Monthly Trading Range (High - Low Spread)
    fig, ax = plt.subplots()
    ax.bar(
        df_fe["Date_Parsed"],
        df_fe["Monthly_Range"],
        width=22,
        color=np.where(df_fe["Date_Parsed"] >= "2018-09-01", "#dc2626", "#1648a8"),
    )
    ax.set_title("Intra-Month Volatility (High - Low Spread)")
    ax.set_ylabel("Spread (INR)")
    _finalize_plot(fig, "05_monthly_range_spread.png", save_dir, show)

    # Chart 6: Observation Count by Market Regime
    fig, ax = plt.subplots()
    sns.countplot(
        data=df_fe,
        x="Regime",
        hue="Regime",
        order=REGIME_ORDER,
        palette=REGIME_PALETTE,
        legend=False,
        ax=ax,
    )
    ax.set_title("Observation Count by Market Regime")
    ax.set_ylabel("Months")
    _finalize_plot(fig, "06_regime_counts.png", save_dir, show)

    # Chart 7: Closing Price Trajectory Over Time
    fig, ax = plt.subplots()
    ax.plot(df_fe["Date_Parsed"], df_fe["Close"], color="#1648a8", linewidth=2)
    ax.axvline(pd.Timestamp("2018-09-01"), color="#dc2626", linestyle="--", label="Sep 2018 Crisis")
    ax.set_title("Yes Bank Monthly Closing Price (Jul 2005 - Nov 2020)")
    ax.set_ylabel("Close (INR)")
    ax.legend()
    _finalize_plot(fig, "07_close_trajectory.png", save_dir, show)

    # Chart 8: Yearly Average Close vs Peak High
    yr = df_fe.groupby("Year").agg(Avg_Close=("Close", "mean"), Max_High=("High", "max"))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    yr.plot(kind="bar", color=["#1648a8", "#cbd5e1"], ax=ax)
    ax.set_title("Yearly Average Close vs Peak High")
    ax.set_ylabel("Price (INR)")
    ax.tick_params(axis="x", rotation=45)
    _finalize_plot(fig, "08_yearly_avg_vs_peak.png", save_dir, show)

    # Chart 9: Calendar Month Seasonality (Avg Return %)
    mo = df_fe.groupby("Month")["Return_Pct"].mean()
    colors = ["#0d9488" if v >= 0 else "#dc2626" for v in mo.values]
    fig, ax = plt.subplots()
    ax.bar(mo.index, mo.values, color=colors)
    ax.axhline(0, color="#64748b")
    ax.set_xticks(
        range(1, 13),
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    )
    ax.set_title("Average Monthly Return % by Calendar Month")
    ax.set_ylabel("Avg Return (%)")
    _finalize_plot(fig, "09_month_seasonality.png", save_dir, show)

    # Chart 10: Close(n) vs Open(n+1) Hypothesis Test
    sub = df_fe[["Close", "Next_Open"]].dropna()
    fig, ax = plt.subplots()
    ax.scatter(sub["Close"], sub["Next_Open"], alpha=0.7, color="#0d9488")
    ax.set_title(f"Hypothesis Check: Close(n) vs Open(n+1) (r = {sub.corr().iloc[0, 1]:.5f})")
    ax.set_xlabel("Close Price (Month n)")
    ax.set_ylabel("Open Price (Month n+1)")
    _finalize_plot(fig, "10_close_vs_next_open.png", save_dir, show)

    # Chart 11: Open vs Close
    fig, ax = plt.subplots()
    sns.regplot(
        data=df_fe,
        x="Open",
        y="Close",
        scatter_kws={"alpha": 0.65, "color": "#1648a8"},
        line_kws={"color": "#dc2626"},
        ax=ax,
    )
    ax.set_title(f"Open vs Close (r = {df_fe['Open'].corr(df_fe['Close']):.5f})")
    _finalize_plot(fig, "11_open_vs_close.png", save_dir, show)

    # Chart 12: High vs Close
    fig, ax = plt.subplots()
    sns.regplot(
        data=df_fe,
        x="High",
        y="Close",
        scatter_kws={"alpha": 0.65, "color": "#0b1e3d"},
        line_kws={"color": "#dc2626"},
        ax=ax,
    )
    ax.set_title(f"High vs Close (r = {df_fe['High'].corr(df_fe['Close']):.5f})")
    _finalize_plot(fig, "12_high_vs_close.png", save_dir, show)

    # Chart 13: Low vs Close
    fig, ax = plt.subplots()
    sns.regplot(
        data=df_fe,
        x="Low",
        y="Close",
        scatter_kws={"alpha": 0.65, "color": "#0d9488"},
        line_kws={"color": "#dc2626"},
        ax=ax,
    )
    ax.set_title(f"Low vs Close (r = {df_fe['Low'].corr(df_fe['Close']):.5f})")
    _finalize_plot(fig, "13_low_vs_close.png", save_dir, show)

    # Chart 14: Lagged 3-Month Volatility Over Time
    fig, ax = plt.subplots()
    ax.plot(df_fe["Date_Parsed"], df_fe["Volatility_3M_Lag"], color="#d97706", linewidth=1.8)
    ax.axvline(pd.Timestamp("2018-09-01"), color="#dc2626", linestyle="--")
    ax.set_title("Lagged 3-Month Return Volatility (%)")
    ax.set_ylabel("Std Dev of Returns (%)")
    _finalize_plot(fig, "14_lagged_volatility.png", save_dir, show)

    # Chart 15: Interactive Candlestick Chart (Plotly)
    candle_fig = go.Figure(
        data=[
            go.Candlestick(
                x=df_fe["Date_Parsed"],
                open=df_fe["Open"],
                high=df_fe["High"],
                low=df_fe["Low"],
                close=df_fe["Close"],
            )
        ]
    )
    candle_fig.add_shape(
        type="line",
        x0="2018-09-01",
        x1="2018-09-01",
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line={"color": "crimson", "dash": "dash"},
    )
    candle_fig.update_layout(
        title="Yes Bank Monthly Candlestick Chart (Jul 2005 - Nov 2020)",
        yaxis_title="Price (INR)",
        xaxis_rangeslider_visible=False,
        template="plotly_white",
    )
    if save_dir is not None:
        fig_dir = save_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        candle_fig.write_html(fig_dir / "15_candlestick_interactive.html")
    if show:
        candle_fig.show()

    # Chart 16: Close Price vs Causal Moving Averages
    fig, ax = plt.subplots()
    ax.plot(df_fe["Date_Parsed"], df_fe["Close"], label="Close", color="#1648a8", linewidth=2)
    ax.plot(df_fe["Date_Parsed"], df_fe["MA_3_Lag"], label="MA-3 Lag", linestyle="--", color="#0d9488")
    ax.plot(df_fe["Date_Parsed"], df_fe["MA_12_Lag"], label="MA-12 Lag", linewidth=1.8, color="#d97706")
    ax.set_title("Close Price vs Causal Moving Averages")
    ax.set_ylabel("Price (INR)")
    ax.legend()
    _finalize_plot(fig, "16_causal_moving_averages.png", save_dir, show)

    # Chart 17: Pearson Correlation Heatmap
    cols = ["Open", "High", "Low", "Close", "Monthly_Range", "Prev_Close", "MA_3_Lag", "Return_Pct"]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    sns.heatmap(
        df_fe[cols].corr(),
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix — Raw & Engineered Features")
    _finalize_plot(fig, "17_correlation_heatmap.png", save_dir, show)

    # Chart 18: Pair Plot by Market Regime
    pair_grid = sns.pairplot(
        df_fe[["Open", "High", "Low", "Close", "Regime"]],
        hue="Regime",
        diag_kind="kde",
        corner=True,
    )
    pair_grid.figure.suptitle("Pair Plot Colored by Market Regime", y=1.02)
    if save_dir is not None:
        fig_dir = save_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        pair_grid.savefig(fig_dir / "18_pairplot_by_regime.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(pair_grid.figure)

    # Chart 19: Variance Inflation Factor (VIF)
    vif_df = compute_vif(df_fe, ["Open", "High", "Low"])
    print("\n--- Centered VIF (OHLC Predictors) ---")
    print(vif_df.round(2))
    fig, ax = plt.subplots()
    sns.barplot(data=vif_df, x="Feature", y="VIF", color="#dc2626", ax=ax)
    ax.axhline(10, color="#0b1e3d", linestyle="--", label="VIF = 10 Severe Threshold")
    ax.set_title("Multicollinearity Audit (Centered VIF) — OHLC Features")
    ax.set_ylabel("VIF")
    ax.legend()
    _finalize_plot(fig, "19_vif_audit.png", save_dir, show)

    # Chart 20: Volatility Spread Across Market Regimes
    fig, ax = plt.subplots()
    sns.violinplot(
        data=df_fe,
        x="Regime",
        y="Monthly_Range",
        hue="Regime",
        order=REGIME_ORDER,
        palette=REGIME_PALETTE,
        legend=False,
        ax=ax,
    )
    ax.set_title("Monthly Volatility Spread Across Regimes")
    ax.set_ylabel("High - Low (INR)")
    _finalize_plot(fig, "20_volatility_by_regime.png", save_dir, show)


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_features: int) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, MAPE%, R2, and Adjusted R2."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100)
    r2 = float(r2_score(y_true, y_pred))
    n = len(y_true)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - n_features - 1, 1)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE_%": mape, "R2": r2, "Adj_R2": adj_r2}


def run_experiment(
    data: pd.DataFrame,
    features: list[str],
    use_log: bool = False,
    label: str = "Experiment",
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame, np.ndarray, np.ndarray]:
    """Train and tune 6 regression models using chronological split and TimeSeriesSplit CV."""
    sub = data.dropna(subset=features + ["Close"]).reset_index(drop=True)
    x_values = sub[features].values
    y_raw = sub["Close"].values
    y = np.log1p(y_raw) if use_log else y_raw

    # Chronological 80/20 split prevents future leakage
    split_idx = int(len(sub) * 0.8)
    x_train, x_test = x_values[:split_idx], x_values[split_idx:]
    y_train, y_train_raw, y_test_raw = y[:split_idx], y_raw[:split_idx], y_raw[split_idx:]

    # Fit scaler strictly on training partition
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    tscv = TimeSeriesSplit(n_splits=5)
    models = {
        "LinearRegression": (LinearRegression(), {}),
        "Ridge": (Ridge(), {"alpha": [0.01, 0.1, 1.0, 5.0, 10.0, 25.0]}),
        "Lasso": (Lasso(max_iter=5000), {"alpha": [0.01, 0.05, 0.1, 0.5, 1.0]}),
        "ElasticNet": (
            ElasticNet(max_iter=5000),
            {"alpha": [0.01, 0.1, 0.5, 1.0], "l1_ratio": [0.2, 0.5, 0.8]},
        ),
        "DecisionTree": (DecisionTreeRegressor(random_state=42), {"max_depth": [3, 5, 8, None]}),
        "RandomForest": (
            RandomForestRegressor(random_state=42),
            {"n_estimators": [100, 200], "max_depth": [4, 8, None]},
        ),
    }

    rows = []
    best_map: dict[str, object] = {}
    for name, (est, grid) in models.items():
        if grid:
            gs = GridSearchCV(
                est,
                grid,
                cv=tscv,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            gs.fit(x_train_s, y_train)
            best, params = gs.best_estimator_, str(gs.best_params_)
        else:
            best, params = est.fit(x_train_s, y_train), "Default"

        pred_tr = np.expm1(best.predict(x_train_s)) if use_log else best.predict(x_train_s)
        pred_te = np.expm1(best.predict(x_test_s)) if use_log else best.predict(x_test_s)
        m_tr = evaluate_metrics(y_train_raw, pred_tr, len(features))
        m_te = evaluate_metrics(y_test_raw, pred_te, len(features))
        rows.append(
            {
                "Model": name,
                "Params": params,
                "Train_RMSE": m_tr["RMSE"],
                "Test_RMSE": m_te["RMSE"],
                "MAE": m_te["MAE"],
                "MAPE_%": m_te["MAPE_%"],
                "Train_R2": m_tr["R2"],
                "Test_R2": m_te["R2"],
                "Adj_R2": m_te["Adj_R2"],
            }
        )
        best_map[name] = best

    results = pd.DataFrame(rows).sort_values("Test_RMSE").reset_index(drop=True)
    print(f"\n=== {label} ===")
    print(results.round(4).to_string(index=False))
    return results, best_map, sub.iloc[split_idx:], x_test_s, y_test_raw


def plot_diagnostics(
    res_df: pd.DataFrame,
    models_map: dict[str, object],
    test_df: pd.DataFrame,
    x_test_s: np.ndarray,
    y_test_raw: np.ndarray,
    features: list[str],
    use_log: bool,
    tag: str,
    save_dir: Path | None = None,
    show: bool = True,
) -> None:
    """Plot Actual vs Predicted, residuals scatter, and print standardized coefficients."""
    winner_name = str(res_df.iloc[0]["Model"])
    winner = models_map[winner_name]
    raw_pred = winner.predict(x_test_s)
    y_pred = np.expm1(raw_pred) if use_log else raw_pred
    residuals = y_test_raw - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    axes[0].plot(test_df["Date_Parsed"], y_test_raw, label="Actual Close", color="#1648a8", linewidth=2)
    axes[0].plot(
        test_df["Date_Parsed"],
        y_pred,
        label=f"Predicted ({winner_name})",
        color="#dc2626",
        linestyle="--",
        linewidth=2,
    )
    axes[0].set_title(f"{tag} — Actual vs Predicted ({winner_name})")
    axes[0].set_ylabel("Price (INR)")
    axes[0].legend()

    axes[1].scatter(y_pred, residuals, color="#0b1e3d", alpha=0.8)
    axes[1].axhline(0, color="#dc2626", linestyle="--")
    axes[1].set_title(f"{tag} — Residuals vs Predicted Close")
    axes[1].set_xlabel("Predicted Price (INR)")
    axes[1].set_ylabel("Residual (INR)")
    _finalize_plot(fig, f"diagnostics_{tag.lower().replace(' ', '_')}.png", save_dir, show)

    if hasattr(winner, "coef_"):
        print(f"\nStandardized Coefficients ({tag} — {winner_name}):")
        print(pd.DataFrame({"Feature": features, "Std_Coef": winner.coef_}).round(4).to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Yes Bank Stock Price Prediction pipeline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to OHLC CSV.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for saved plots/CSVs.")
    parser.add_argument("--save-plots", action="store_true", help="Save all charts to output-dir/figures/.")
    parser.add_argument("--no-show", action="store_true", help="Suppress interactive plot display.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_style()

    save_dir = args.output_dir if args.save_plots else None
    show = not args.no_show

    df = load_dataset(args.data)
    inspect_dataset(df, save_dir=save_dir, show=show)

    df_fe = engineer_features(df)
    audit_outliers_and_hypothesis(df_fe)
    generate_ubm_charts(df_fe, save_dir=save_dir, show=show)

    ohlc_features = ["Open", "High", "Low"]
    res_ohlc, models_ohlc, test_df_ohlc, x_test_ohlc, y_test_ohlc = run_experiment(
        df_fe, ohlc_features, use_log=False, label="Experiment A: OHLC Standard Baseline"
    )
    plot_diagnostics(
        res_ohlc,
        models_ohlc,
        test_df_ohlc,
        x_test_ohlc,
        y_test_ohlc,
        ohlc_features,
        use_log=False,
        tag="Experiment A OHLC",
        save_dir=save_dir,
        show=show,
    )

    causal_features = ["Open", "Prev_Close", "MA_3_Lag"]
    res_causal, models_causal, test_df_c, x_test_c, y_test_c = run_experiment(
        df_fe, causal_features, use_log=True, label="Experiment B: Strictly Causal Pre-Trade (Log1p)"
    )
    plot_diagnostics(
        res_causal,
        models_causal,
        test_df_c,
        x_test_c,
        y_test_c,
        causal_features,
        use_log=True,
        tag="Experiment B Causal",
        save_dir=save_dir,
        show=show,
    )

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        res_ohlc.to_csv(save_dir / "results_experiment_a_ohlc.csv", index=False)
        res_causal.to_csv(save_dir / "results_experiment_b_causal.csv", index=False)
        print(f"\nSaved plots and metric tables to {save_dir}")


if __name__ == "__main__":
    main()
