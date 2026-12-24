"""House Price Prediction System — Week 4 Python Internship Project.

End-to-end regression ML pipeline featuring:
- Real-world data cleaning, casing normalization, duplicate & outlier removal
- Domain feature engineering (zero target leakage!)
- Leakage-free ColumnTransformer + Pipeline preprocessing
- 4-model benchmarking with 5-Fold Cross-Validation:
  Linear Regression (baseline), Ridge Regression, Random Forest, Gradient Boosting
- Model evaluation using R², RMSE, MAE, and MAPE (%)
- Permutation feature importance & city benchmark analytics
- Model persistence (joblib) with residual std for 90% prediction intervals
- High-resolution Matplotlib charts & 2x2 executive dashboard
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "housing_data.csv"
CLEANED_PATH = BASE_DIR / "data" / "housing_cleaned.csv"
MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"
OUTPUTS_DIR = BASE_DIR / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
METRICS_PATH = OUTPUTS_DIR / "model_metrics.json"
REPORT_PATH = OUTPUTS_DIR / "evaluation_report.txt"

TARGET_COL = "price_lakhs"

RAW_NUMERIC_FEATURES = [
    "area_sqft",
    "bhk",
    "bathrooms",
    "property_age_years",
    "floor_number",
    "total_floors",
    "metro_distance_km",
    "parking_spaces",
    "has_balcony",
    "has_lift",
    "has_security",
]

ENGINEERED_FEATURES = [
    "floor_ratio",
    "bath_per_bhk",
    "amenities_score",
]

NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES
CATEGORICAL_FEATURES = ["city", "furnishing_status"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Dark visual palette
BG_COLOR = "#0f172a"
PANEL_COLOR = "#162032"
GRID_COLOR = "#263449"
TEXT_COLOR = "#e2e8f0"
MUTED_COLOR = "#94a3b8"
ACCENT_BLUE = "#38bdf8"
ACCENT_GREEN = "#4ade80"
ACCENT_AMBER = "#fbbf24"
ACCENT_PURPLE = "#a78bfa"
ACCENT_CORAL = "#fb7185"


def format_price_lakhs(lakhs: float) -> str:
    """Format INR Lakhs neatly as Crores or Lakhs."""
    if lakhs >= 100:
        return f"Rs. {lakhs / 100:.2f} Cr"
    return f"Rs. {lakhs:.2f} L"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free domain features from raw property attributes."""
    out = df.copy()
    safe_floors = out["total_floors"].replace(0, np.nan)
    safe_bhk = out["bhk"].replace(0, np.nan)

    out["floor_ratio"] = (out["floor_number"] / safe_floors).clip(0, 1).fillna(0.5)
    out["bath_per_bhk"] = (out["bathrooms"] / safe_bhk).fillna(1.0)
    out["amenities_score"] = (
        out["has_balcony"].fillna(0)
        + out["has_lift"].fillna(0)
        + out["has_security"].fillna(0)
        + (out["parking_spaces"].fillna(0) > 0).astype(float)
    )
    return out


def load_and_clean_data(data_path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load raw listings, remove duplicates & impossible outliers, and engineer features."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Housing dataset not found at {data_path}. Run generate_housing_data.py first."
        )

    df = pd.read_csv(data_path)
    audit: dict[str, int] = {"raw_rows": int(len(df))}

    # Standardize text columns using np.nan (compatible with scikit-learn SimpleImputer)
    df["city"] = df["city"].where(df["city"].notna(), np.nan)
    df["city"] = df["city"].apply(
        lambda v: v.strip().title() if isinstance(v, str) and v.strip() else np.nan
    ).astype(object)
    df["furnishing_status"] = df["furnishing_status"].where(df["furnishing_status"].notna(), np.nan)
    df["furnishing_status"] = df["furnishing_status"].apply(
        lambda v: v.strip().title() if isinstance(v, str) and v.strip() else np.nan
    ).astype(object)

    # Convert numeric columns safely
    for col in RAW_NUMERIC_FEATURES + [TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop exact duplicate listings
    before = len(df)
    df = df.drop_duplicates(subset=["listing_id"]).copy()
    audit["duplicates_removed"] = int(before - len(df))

    # Drop rows missing essential identifiers or target
    before = len(df)
    df = df.dropna(subset=["city", "area_sqft", "bhk", TARGET_COL]).copy()
    audit["missing_critical_removed"] = int(before - len(df))

    # Domain validity filter for impossible typos
    before = len(df)
    valid_area = (df["area_sqft"] >= 250) & (df["area_sqft"] <= 6000)
    valid_price = (df[TARGET_COL] >= 10) & (df[TARGET_COL] <= 1200)
    df = df.loc[valid_area & valid_price].copy()
    audit["domain_outliers_removed"] = int(before - len(df))

    # Compute price_per_sqft for EDA only — NEVER passed into MODEL_FEATURES
    df["price_per_sqft"] = (df[TARGET_COL] * 1e5) / df["area_sqft"]

    # IQR outlier filter on city-normalized price_per_sqft (catches 10x price typos)
    before = len(df)
    city_q1 = df.groupby("city")["price_per_sqft"].transform(lambda s: s.quantile(0.25))
    city_q3 = df.groupby("city")["price_per_sqft"].transform(lambda s: s.quantile(0.75))
    iqr = city_q3 - city_q1
    keep_mask = (df["price_per_sqft"] >= city_q1 - 2.0 * iqr) & (
        df["price_per_sqft"] <= city_q3 + 2.0 * iqr
    )
    df = df.loc[keep_mask].copy()
    audit["price_outliers_removed"] = int(before - len(df))

    audit["missing_imputed_in_pipeline"] = int(
        df[RAW_NUMERIC_FEATURES + CATEGORICAL_FEATURES].isna().sum().sum()
    )

    # Note: median imputation for bath_per_bhk/floor_ratio stays safe;
    # primary imputation for raw features happens strictly inside ColumnTransformer
    df = add_engineered_features(df).reset_index(drop=True)
    audit["clean_rows"] = int(len(df))
    return df, audit


def build_preprocessor() -> ColumnTransformer:
    """Create leakage-free numeric + categorical preprocessing pipeline."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def build_candidate_models() -> dict[str, Pipeline]:
    """Build 4 regression pipelines including Linear Regression baseline."""
    return {
        "Linear Regression": Pipeline(
            [("prep", build_preprocessor()), ("model", LinearRegression())]
        ),
        "Ridge Regression": Pipeline(
            [("prep", build_preprocessor()), ("model", Ridge(alpha=5.0))]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("model", RandomForestRegressor(n_estimators=220, max_depth=16, random_state=42, n_jobs=-1)),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("model", GradientBoostingRegressor(n_estimators=220, learning_rate=0.06, max_depth=4, random_state=42)),
            ]
        ),
    }


def _apply_dark_style(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_COLOR)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED_COLOR, labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID_COLOR)


def generate_charts(
    df: pd.DataFrame,
    results_df: pd.DataFrame,
    best_name: str,
    y_test: pd.Series,
    y_pred: np.ndarray,
    importance_df: pd.DataFrame,
    charts_dir: Path = CHARTS_DIR,
) -> list[Path]:
    """Create 4 detailed Matplotlib charts plus a 2x2 executive dashboard PNG."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. EDA: Correlation Heatmap + Area vs Price Scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), facecolor=BG_COLOR)
    corr_cols = ["price_lakhs", "area_sqft", "bhk", "bathrooms", "metro_distance_km", "property_age_years", "amenities_score"]
    corr = df[corr_cols].corr()
    short_lbls = ["Price", "Area", "BHK", "Bath", "Metro km", "Age", "Amenities"]
    im = ax1.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax1.set_xticks(range(len(short_lbls)))
    ax1.set_yticks(range(len(short_lbls)))
    ax1.set_xticklabels(short_lbls, rotation=30, ha="right", color=TEXT_COLOR, fontsize=8.8)
    ax1.set_yticklabels(short_lbls, color=TEXT_COLOR, fontsize=8.8)
    for i in range(len(short_lbls)):
        for j in range(len(short_lbls)):
            val = corr.values[i, j]
            tc = "#f8fafc" if abs(val) > 0.55 else "#0f172a"
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center", color=tc, fontsize=7.6, fontweight="bold")
    ax1.set_title("Feature Correlation Matrix", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=10)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04).ax.tick_params(colors=MUTED_COLOR)

    _apply_dark_style(ax2)
    sample_df = df.sample(min(600, len(df)), random_state=42)
    top_cities = ["Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Jaipur"]
    palette = [ACCENT_CORAL, ACCENT_BLUE, ACCENT_AMBER, ACCENT_GREEN, ACCENT_PURPLE]
    for city, col in zip(top_cities, palette):
        sub = sample_df.loc[sample_df["city"] == city]
        ax2.scatter(sub["area_sqft"], sub[TARGET_COL], alpha=0.65, s=26, color=col, label=city)
    ax2.set_xlabel("Area (sq ft)", color=MUTED_COLOR)
    ax2.set_ylabel("Price (Rs. Lakhs)", color=MUTED_COLOR)
    ax2.set_title("Price vs. Area Across Major Cities", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=10)
    ax2.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)
    p1 = charts_dir / "01_eda_correlations.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    saved.append(p1)

    # 2. Model Comparison (R² & RMSE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0), facecolor=BG_COLOR)
    _apply_dark_style(ax1)
    _apply_dark_style(ax2)
    colors_r2 = [ACCENT_GREEN if m == best_name else ACCENT_BLUE for m in results_df["model"]]
    b1 = ax1.bar(results_df["model"], results_df["test_r2"], color=colors_r2, width=0.58)
    for bar, val in zip(b1, results_df["test_r2"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", color=TEXT_COLOR, fontsize=9, fontweight="bold")
    ax1.set_ylim(max(0, float(results_df["test_r2"].min()) - 0.12), 1.05)
    ax1.set_title("Test R² Score (Higher is Better)", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=10)
    ax1.tick_params(axis="x", rotation=14, labelsize=8.8)

    colors_rmse = [ACCENT_GREEN if m == best_name else ACCENT_CORAL for m in results_df["model"]]
    b2 = ax2.bar(results_df["model"], results_df["test_rmse"], color=colors_rmse, width=0.58)
    for bar, val in zip(b2, results_df["test_rmse"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + float(results_df["test_rmse"].max()) * 0.025, f"{val:.1f}L", ha="center", color=TEXT_COLOR, fontsize=9, fontweight="bold")
    ax2.set_ylim(0, float(results_df["test_rmse"].max()) * 1.2)
    ax2.set_title("Test RMSE in Rs. Lakhs (Lower is Better)", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=10)
    ax2.tick_params(axis="x", rotation=14, labelsize=8.8)

    fig.suptitle("Regression Model Benchmark (Linear Baseline vs Ensembles)", color=TEXT_COLOR, fontsize=13.5, fontweight="bold", y=0.98)
    p2 = charts_dir / "02_model_comparison.png"
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(p2, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    saved.append(p2)

    # 3. Actual vs Predicted + Residuals
    residuals = y_test.to_numpy() - y_pred
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), facecolor=BG_COLOR)
    _apply_dark_style(ax1)
    _apply_dark_style(ax2)
    ax1.scatter(y_test, y_pred, alpha=0.55, s=24, color=ACCENT_BLUE, edgecolors="none")
    lim_max = max(float(y_test.max()), float(y_pred.max()))
    ax1.plot([0, lim_max], [0, lim_max], color=ACCENT_AMBER, linestyle="--", linewidth=2, label="Perfect Prediction")
    ax1.set_xlabel("Actual Price (Rs. Lakhs)", color=MUTED_COLOR)
    ax1.set_ylabel("Predicted Price (Rs. Lakhs)", color=MUTED_COLOR)
    ax1.set_title(f"Actual vs. Predicted — {best_name}", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=10)
    ax1.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=9)

    ax2.hist(residuals, bins=32, color=ACCENT_PURPLE, edgecolor=BG_COLOR, alpha=0.88)
    ax2.axvline(0, color=ACCENT_AMBER, linestyle="--", linewidth=2)
    ax2.set_xlabel("Residual (Actual - Predicted, Rs. Lakhs)", color=MUTED_COLOR)
    ax2.set_ylabel("Listings Count", color=MUTED_COLOR)
    ax2.set_title("Residual Error Distribution", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=10)
    p3 = charts_dir / "03_actual_vs_predicted.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    saved.append(p3)

    # 4. Feature Importance (Permutation)
    fig, ax = plt.subplots(figsize=(10.5, 5.3), facecolor=BG_COLOR)
    _apply_dark_style(ax)
    top_imp = importance_df.head(10).sort_values("importance", ascending=True)
    ax.barh(top_imp["feature"], top_imp["importance"], color=ACCENT_GREEN, height=0.62)
    for i, val in enumerate(top_imp["importance"]):
        ax.text(val + top_imp["importance"].max() * 0.02, i, f"{val:.3f}", va="center", color=TEXT_COLOR, fontsize=8.5)
    ax.set_xlim(0, top_imp["importance"].max() * 1.18)
    ax.set_xlabel("Mean Decrease in R² (Permutation Importance)", color=MUTED_COLOR)
    ax.set_title(f"Top Price Drivers — {best_name}", color=TEXT_COLOR, fontsize=13.5, fontweight="bold", pad=12)
    p4 = charts_dir / "04_feature_importance.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    saved.append(p4)

    # 5. Executive 2x2 Dashboard (ideal for README & LinkedIn!)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.7), facecolor=BG_COLOR)
    best_row = results_df.iloc[0]
    short_map = {
        "Gradient Boosting": "GradBoost",
        "Random Forest": "RandForest",
        "Linear Regression": "LinearReg",
        "Ridge Regression": "RidgeReg",
    }
    short_lbl = [short_map.get(m, m[:9]) for m in results_df["model"]]

    # Top-left: Model R² Benchmark
    ax = axes[0, 0]
    _apply_dark_style(ax)
    cols = [ACCENT_GREEN if m == best_name else ACCENT_BLUE for m in results_df["model"]]
    bars = ax.bar(short_lbl, results_df["test_r2"], color=cols, width=0.58)
    for bar, val, rmse in zip(bars, results_df["test_r2"], results_df["test_rmse"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"R²={val:.3f}\n({rmse:.1f}L)", ha="center", color=TEXT_COLOR, fontsize=8.2, fontweight="bold")
    ax.set_ylim(max(0, float(results_df["test_r2"].min()) - 0.1), 1.09)
    ax.set_title("Model Benchmark — Test R² & RMSE", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=8)

    # Top-right: Actual vs Predicted
    ax = axes[0, 1]
    _apply_dark_style(ax)
    ax.scatter(y_test, y_pred, alpha=0.55, s=20, color=ACCENT_BLUE, edgecolors="none")
    ax.plot([0, lim_max], [0, lim_max], color=ACCENT_AMBER, linestyle="--", linewidth=2, label="Ideal Fit (y = x)")
    ax.set_xlabel("Actual Price (Rs. Lakhs)", color=MUTED_COLOR, fontsize=9)
    ax.set_ylabel("Predicted Price (Rs. Lakhs)", color=MUTED_COLOR, fontsize=9)
    ax.set_title(f"Actual vs. Predicted — {best_name}", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=8)
    ax.legend(facecolor=PANEL_COLOR, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8.5)

    # Bottom-left: Feature Importance
    ax = axes[1, 0]
    _apply_dark_style(ax)
    top8 = importance_df.head(8).sort_values("importance", ascending=True)
    ax.barh(top8["feature"], top8["importance"], color=ACCENT_PURPLE, height=0.62)
    for i, val in enumerate(top8["importance"]):
        ax.text(val + top8["importance"].max() * 0.02, i, f"{val:.3f}", va="center", color=TEXT_COLOR, fontsize=8.2)
    ax.set_xlim(0, top8["importance"].max() * 1.18)
    ax.set_title("Top Property Price Drivers (Permutation)", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=8)

    # Bottom-right: Median Price per sq ft by City
    ax = axes[1, 1]
    _apply_dark_style(ax)
    city_med = df.groupby("city")["price_per_sqft"].median().sort_values(ascending=True)
    c_cols = [ACCENT_AMBER if i == len(city_med) - 1 else ACCENT_TEAL for i in range(len(city_med))]
    ax.barh(city_med.index, city_med.values, color=c_cols, height=0.62)
    for i, val in enumerate(city_med.values):
        ax.text(val + city_med.max() * 0.02, i, f"Rs. {val:,.0f}", va="center", color=TEXT_COLOR, fontsize=8.2)
    ax.set_xlim(0, city_med.max() * 1.24)
    ax.set_xlabel("Median Price per sq ft (Rs.)", color=MUTED_COLOR, fontsize=9)
    ax.set_title("Median Price per sq ft by City", color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=8)

    banner = (
        f"Best Model: {best_name}   |   "
        f"R² Score: {best_row['test_r2']:.4f}   |   "
        f"RMSE: Rs. {best_row['test_rmse']:.2f} L   |   "
        f"MAE: Rs. {best_row['test_mae']:.2f} L   |   "
        f"MAPE: {best_row['test_mape']*100:.2f}%"
    )
    fig.suptitle(
        "House Price Prediction System — ML Dashboard & Streamlit App",
        color="#f8fafc",
        fontsize=15.5,
        fontweight="bold",
        y=0.968,
    )
    fig.text(0.5, 0.922, banner, ha="center", color=ACCENT_AMBER, fontsize=10.3, fontweight="bold")
    fig.text(
        0.5,
        0.015,
        "Week 4 Python Internship • Scikit-learn + Streamlit Deploy-Ready • github.com/Udish-dev/house-price-prediction",
        ha="center",
        color=MUTED_COLOR,
        fontsize=8.8,
    )
    p5 = charts_dir / "house_price_dashboard.png"
    fig.tight_layout(rect=[0.01, 0.03, 0.99, 0.90])
    fig.savefig(p5, dpi=180, facecolor=BG_COLOR)
    plt.close(fig)
    saved.append(p5)
    return saved


ACCENT_TEAL = "#2dd4bf"


def train_and_save() -> None:
    """Run full cleaning, benchmarking, explainability, saving, and chart export."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df, audit = load_and_clean_data()
    df.to_csv(CLEANED_PATH, index=False)

    X = df[MODEL_FEATURES]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    candidates = build_candidate_models()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    benchmark_rows = []
    fitted_models: dict[str, Pipeline] = {}
    for name, pipe in candidates.items():
        cv_out = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring=["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"],
            n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
        pred = pipe.predict(X_test)
        benchmark_rows.append(
            {
                "model": name,
                "cv_r2": float(np.mean(cv_out["test_r2"])),
                "cv_rmse": float(-np.mean(cv_out["test_neg_root_mean_squared_error"])),
                "test_r2": float(r2_score(y_test, pred)),
                "test_rmse": float(root_mean_squared_error(y_test, pred)),
                "test_mae": float(mean_absolute_error(y_test, pred)),
                "test_mape": float(mean_absolute_percentage_error(y_test, pred)),
            }
        )

    results_df = pd.DataFrame(benchmark_rows).sort_values("cv_r2", ascending=False).reset_index(drop=True)
    best_name = str(results_df.iloc[0]["model"])
    best_model = fitted_models[best_name]
    y_pred_best = best_model.predict(X_test)
    residual_std = float(np.std(y_test.to_numpy() - y_pred_best, ddof=1))

    # Relative residual std for proportional 90% price intervals across cheap/expensive homes
    rel_residuals = (y_test.to_numpy() - y_pred_best) / np.maximum(y_pred_best, 10.0)
    rel_std = float(np.std(rel_residuals, ddof=1))

    # Permutation importance on original human-readable features
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=8, random_state=42, scoring="r2", n_jobs=1
    )
    importance_df = (
        pd.DataFrame({"feature": MODEL_FEATURES, "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Save city median price-per-sqft benchmarks for the Streamlit UI
    city_benchmarks = {
        city: {
            "median_ppsf": round(float(grp["price_per_sqft"].median()), 0),
            "median_price_lakhs": round(float(grp[TARGET_COL].median()), 2),
            "count": int(len(grp)),
        }
        for city, grp in df.groupby("city")
    }

    # Persist model bundle (best + Linear Regression baseline!)
    bundle = {
        "best_model_name": best_name,
        "best_model": best_model,
        "linear_model": fitted_models["Linear Regression"],
        "residual_std": residual_std,
        "relative_residual_std": rel_std,
        "model_features": MODEL_FEATURES,
        "cities": sorted(df["city"].unique().tolist()),
        "furnishings": ["Unfurnished", "Semi-Furnished", "Furnished"],
        "city_benchmarks": city_benchmarks,
        "benchmark": results_df.to_dict(orient="records"),
        "feature_importance": importance_df.to_dict(orient="records"),
        "audit": audit,
    }
    joblib.dump(bundle, MODEL_PATH)

    chart_paths = generate_charts(df, results_df, best_name, y_test, y_pred_best, importance_df)

    # Save metrics JSON
    metrics_payload = {
        "audit": audit,
        "best_model": best_name,
        "residual_std_lakhs": round(residual_std, 2),
        "relative_residual_std": round(rel_std, 4),
        "benchmark": results_df.to_dict(orient="records"),
        "top_features": importance_df.head(10).to_dict(orient="records"),
        "city_benchmarks": city_benchmarks,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Human-readable evaluation report
    lines = [
        "=" * 78,
        "          HOUSE PRICE PREDICTION SYSTEM - EVALUATION REPORT",
        "=" * 78,
        "DATA CLEANING AUDIT",
        f"  Raw rows loaded            : {audit['raw_rows']:,}",
        f"  Duplicates removed         : {audit['duplicates_removed']:,}",
        f"  Missing critical removed   : {audit['missing_critical_removed']:,}",
        f"  Domain outliers removed    : {audit['domain_outliers_removed']:,}",
        f"  City-IQR outliers removed  : {audit['price_outliers_removed']:,}",
        f"  Clean rows retained        : {audit['clean_rows']:,}",
        f"  Missing values imputed (CV): {audit['missing_imputed_in_pipeline']:,} (inside sklearn Pipeline)",
        f"  Train / Test split         : {len(X_train):,} / {len(X_test):,} (80/20)",
        "",
        "MODEL BENCHMARK (5-Fold CV + Held-Out Test Set)",
        f"{'Model':<22}{'CV R²':>9}{'Test R²':>10}{'RMSE (L)':>11}{'MAE (L)':>10}{'MAPE %':>9}",
        "-" * 78,
    ]
    for _, row in results_df.iterrows():
        mark = " *" if row["model"] == best_name else ""
        lines.append(
            f"{row['model'] + mark:<22}{row['cv_r2']:>9.4f}{row['test_r2']:>10.4f}"
            f"{row['test_rmse']:>11.2f}{row['test_mae']:>10.2f}{row['test_mape']*100:>8.2f}%"
        )
    lines.extend(
        [
            "-" * 78,
            f"Selected Best Model : {best_name}",
            f"90% Interval Spread : +/- {rel_std * 1.645 * 100:.1f}% (proportional to estimate)",
            "",
            "TOP 6 PRICE DRIVERS (Permutation Importance)",
        ]
    )
    for _, row in importance_df.head(6).iterrows():
        lines.append(f"  - {row['feature']:<22}: {row['importance']:.4f}")
    lines.append("=" * 78)

    report_text = "\n".join(lines)
    REPORT_PATH.write_text(report_text + "\n", encoding="utf-8")
    print(report_text)
    print(f"\nSaved model bundle : {MODEL_PATH}")
    print(f"Saved metrics JSON : {METRICS_PATH}")
    print(f"Saved charts       : {len(chart_paths)} PNGs in {CHARTS_DIR}")


if __name__ == "__main__":
    train_and_save()
