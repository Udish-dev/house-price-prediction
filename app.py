"""Interactive Streamlit Web App for the House Price Prediction System.

Features:
- Instant property price estimation (Best Model or Linear Regression baseline)
- 90% confidence price interval & city median price-per-sqft benchmark
- Interactive What-If area sensitivity curve
- Model performance & explainability dashboard tab
- Dataset explorer & batch CSV price scorer tab
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from train_model import (
    CHARTS_DIR,
    CLEANED_PATH,
    MODEL_FEATURES,
    MODEL_PATH,
    add_engineered_features,
    format_price_lakhs,
    train_and_save,
)

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_bundle() -> dict:
    """Load saved model bundle (train automatically if missing)."""
    if not MODEL_PATH.exists():
        train_and_save()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_clean_dataset() -> pd.DataFrame | None:
    if CLEANED_PATH.exists():
        return pd.read_csv(CLEANED_PATH)
    return None


bundle = load_bundle()
df_clean = load_clean_dataset()

# --- Header ---
st.title("🏠 House Price Prediction System")
st.caption(
    f"Week 4 Python Internship • End-to-End ML App • Active Best Model: **{bundle['best_model_name']}** "
    "| Deployed with Streamlit & Scikit-learn"
)

# --- Sidebar Inputs ---
st.sidebar.header("Property Details")
model_choice = st.sidebar.radio(
    "Select Model",
    [f"Best Model ({bundle['best_model_name']})", "Linear Regression (Baseline)"],
)
active_model = (
    bundle["best_model"] if model_choice.startswith("Best") else bundle["linear_model"]
)

city = st.sidebar.selectbox("City", bundle["cities"], index=0)
area_sqft = st.sidebar.slider("Area (sq ft)", 350, 4500, 1450, step=25)
bhk = st.sidebar.selectbox("BHK (Bedrooms)", [1, 2, 3, 4, 5], index=2)
bathrooms = st.sidebar.selectbox("Bathrooms", [1, 2, 3, 4, 5, 6], index=min(bhk, 5) - 1)
age = st.sidebar.slider("Property Age (years)", 0, 35, 4)
total_floors = st.sidebar.slider("Total Floors in Building", 1, 35, 14)
floor_number = st.sidebar.slider("Floor Number", 1, total_floors, min(6, total_floors))
metro_dist = st.sidebar.slider("Distance to Metro (km)", 0.2, 14.0, 2.0, step=0.2)
furnishing = st.sidebar.selectbox("Furnishing Status", bundle["furnishings"], index=1)
parking = st.sidebar.selectbox("Parking Spaces", [0, 1, 2], index=1)

st.sidebar.subheader("Amenities")
col_a, col_b = st.sidebar.columns(2)
has_balcony = int(col_a.checkbox("Balcony", value=True))
has_lift = int(col_b.checkbox("Lift", value=True))
has_security = int(st.sidebar.checkbox("24x7 Security", value=True))

input_raw = pd.DataFrame(
    [
        {
            "city": city,
            "area_sqft": float(area_sqft),
            "bhk": float(bhk),
            "bathrooms": float(bathrooms),
            "property_age_years": float(age),
            "floor_number": float(floor_number),
            "total_floors": float(total_floors),
            "metro_distance_km": float(metro_dist),
            "furnishing_status": furnishing,
            "parking_spaces": float(parking),
            "has_balcony": float(has_balcony),
            "has_lift": float(has_lift),
            "has_security": float(has_security),
        }
    ]
)
input_df = add_engineered_features(input_raw)[MODEL_FEATURES]

pred_lakhs = float(max(10.0, active_model.predict(input_df)[0]))
rel_spread = float(bundle["relative_residual_std"]) * 1.645
low_lakhs = max(10.0, pred_lakhs * (1.0 - rel_spread))
high_lakhs = pred_lakhs * (1.0 + rel_spread)
est_ppsf = (pred_lakhs * 1e5) / area_sqft
city_bench = bundle["city_benchmarks"][city]
delta_pct = ((est_ppsf - city_bench["median_ppsf"]) / city_bench["median_ppsf"]) * 100

# --- Main Tabs ---
tab_predict, tab_insights, tab_batch = st.tabs(
    ["💰 Predict Price", "📊 Model Performance & Insights", "📁 Batch CSV & Explorer"]
)

with tab_predict:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimated Market Price", format_price_lakhs(pred_lakhs))
    m2.metric("90% Price Range", f"{format_price_lakhs(low_lakhs)} – {format_price_lakhs(high_lakhs)}")
    m3.metric(
        "Price / sq ft",
        f"Rs. {est_ppsf:,.0f}",
        f"{delta_pct:+.1f}% vs {city} median",
    )
    m4.metric(f"{city} Median Price", format_price_lakhs(city_bench["median_price_lakhs"]))

    st.divider()
    st.subheader("What-If Analysis: Price vs. Area Sensitivity")
    area_grid = np.linspace(500, 3500, 25)
    grid_df = pd.concat([input_raw] * len(area_grid), ignore_index=True)
    grid_df["area_sqft"] = area_grid
    grid_df = add_engineered_features(grid_df)[MODEL_FEATURES]
    grid_preds = np.maximum(10.0, active_model.predict(grid_df))

    fig, ax = plt.subplots(figsize=(10, 3.8), facecolor="#0f172a")
    ax.set_facecolor("#162032")
    ax.plot(area_grid, grid_preds, color="#38bdf8", linewidth=2.4, label="Predicted Price")
    ax.fill_between(
        area_grid,
        grid_preds * (1 - rel_spread),
        grid_preds * (1 + rel_spread),
        color="#38bdf8",
        alpha=0.16,
        label="90% Prediction Range",
    )
    ax.scatter([area_sqft], [pred_lakhs], color="#fbbf24", s=90, zorder=5, label="Your Selection")
    ax.set_xlabel("Area (sq ft)", color="#94a3b8")
    ax.set_ylabel("Estimated Price (Rs. Lakhs)", color="#94a3b8")
    ax.grid(color="#263449", linestyle="--", linewidth=0.7)
    ax.tick_params(colors="#94a3b8")
    ax.legend(facecolor="#162032", edgecolor="#263449", labelcolor="#e2e8f0")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#263449")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("View Property Feature Payload"):
        st.dataframe(input_df, width="stretch")

with tab_insights:
    st.subheader("5-Fold Cross-Validation & Held-Out Test Benchmark")
    bench_df = pd.DataFrame(bundle["benchmark"])
    st.dataframe(
        bench_df.style.format(
            {
                "cv_r2": "{:.4f}",
                "cv_rmse": "{:.2f} L",
                "test_r2": "{:.4f}",
                "test_rmse": "{:.2f} L",
                "test_mae": "{:.2f} L",
                "test_mape": "{:.2%}",
            }
        ),
        width="stretch",
    )

    dash_img = CHARTS_DIR / "house_price_dashboard.png"
    if dash_img.exists():
        st.image(str(dash_img), caption="Executive ML Dashboard", width="stretch")

    c1, c2 = st.columns(2)
    for col, fname, caption in [
        (c1, "01_eda_correlations.png", "EDA: Correlations & Price vs Area"),
        (c2, "04_feature_importance.png", "Permutation Feature Importance"),
    ]:
        img_path = CHARTS_DIR / fname
        if img_path.exists():
            col.image(str(img_path), caption=caption, width="stretch")

with tab_batch:
    st.subheader("Batch Price Prediction (Upload CSV)")
    st.write(
        "Upload a CSV containing property columns (`city`, `area_sqft`, `bhk`, `bathrooms`, "
        "`property_age_years`, `floor_number`, `total_floors`, `metro_distance_km`, "
        "`furnishing_status`, `parking_spaces`, `has_balcony`, `has_lift`, `has_security`)."
    )
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        batch_raw = pd.read_csv(uploaded)
        batch_feat = add_engineered_features(batch_raw)[MODEL_FEATURES]
        batch_raw["predicted_price_lakhs"] = np.round(np.maximum(10.0, active_model.predict(batch_feat)), 2)
        batch_raw["low_90_lakhs"] = np.round(batch_raw["predicted_price_lakhs"] * (1 - rel_spread), 2)
        batch_raw["high_90_lakhs"] = np.round(batch_raw["predicted_price_lakhs"] * (1 + rel_spread), 2)
        st.dataframe(batch_raw.head(20), width="stretch")
        st.download_button(
            "Download Scored CSV",
            batch_raw.to_csv(index=False).encode("utf-8"),
            file_name="house_price_predictions.csv",
            mime="text/csv",
        )

    if df_clean is not None:
        st.divider()
        st.subheader("Cleaned Training Dataset Preview")
        city_filter = st.multiselect("Filter by City", bundle["cities"], default=bundle["cities"][:3])
        filtered = df_clean.loc[df_clean["city"].isin(city_filter)] if city_filter else df_clean
        st.dataframe(filtered.head(50), width="stretch")
