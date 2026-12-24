# House Price Prediction System (End-to-End ML + Streamlit)

An advanced **Week 4 Python Internship** project that predicts Indian residential property prices across 8 major cities using a leakage-free **Scikit-learn** regression pipeline, benchmarks **Linear Regression** against ensemble models, saves the trained model, and serves live predictions through a deploy-ready **Streamlit** web app.

![House Price Prediction Dashboard](outputs/charts/house_price_dashboard.png)

---

## Key Features

- **Real-World Data Cleaning Pipeline**: Deduplicates listings, normalizes city casing/whitespace, drops impossible typos (`area < 250 sq ft`), removes city-normalized IQR price outliers, and logs a full cleaning audit.
- **Leak-Free Feature Engineering**: Engineers `floor_ratio`, `bath_per_bhk`, and `amenities_score` while ensuring `price_per_sqft` is used strictly for EDA and **never** leaked into training features.
- **4-Model Regression Benchmark (5-Fold CV + Test Set)**: Compares **Linear Regression** (baseline), **Ridge Regression**, **Random Forest**, and **Gradient Boosting** on **R²**, **RMSE**, **MAE**, and **MAPE (%)**.
- **Explainability**: Permutation feature importance ranking showing the top drivers of property value.
- **Model Persistence**: Saves both the **best model** and **Linear Regression baseline** inside `models/house_price_model.joblib`, along with residual spread for **90% prediction intervals** and city median benchmarks.
- **Interactive Streamlit Web App (`app.py`)**:
  - Model switcher (**Best Model** vs **Linear Regression**)
  - Instant price estimate, **90% confidence range**, and **price/sq ft vs city median**
  - Live **What-If Area Sensitivity** chart (`500` – `3,500` sq ft)
  - Model performance & EDA charts tab
  - **Batch CSV prediction uploader** with downloadable results
- **Google Colab Ready**: Includes `house_price_prediction.ipynb`.

---

## How to Run Locally

```bash
# Install dependencies
pip install -r requirements.txt

# (Optional) Regenerate synthetic housing dataset
python3 generate_housing_data.py

# Clean data, benchmark models, save model & generate charts
python3 train_model.py

# Run unit tests
python3 -m unittest test_house_price.py -v

# Launch interactive Streamlit app
streamlit run app.py
```

## Deploy to Streamlit Community Cloud (Free)

1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Select repository **`Udish-dev/house-price-prediction`**, branch **`main`**, main file **`app.py`**.
3. Click **Deploy** — the included `.streamlit/config.toml` and `requirements.txt` configure everything automatically!

---

## Project Structure

```text
house-price-prediction/
├── .streamlit/config.toml         # Dark theme config for Streamlit Cloud
├── data/
│   ├── housing_data.csv           # 2,426 raw property listings (with noise/outliers)
│   └── housing_cleaned.csv        # Cleaned dataset after outlier filtering
├── models/
│   └── house_price_model.joblib   # Saved best model + Linear Regression + benchmarks
├── outputs/
│   ├── charts/
│   │   ├── house_price_dashboard.png
│   │   ├── 01_eda_correlations.png
│   │   ├── 02_model_comparison.png
│   │   ├── 03_actual_vs_predicted.png
│   │   └── 04_feature_importance.png
│   ├── evaluation_report.txt      # Cleaning audit & model comparison report
│   └── model_metrics.json         # Machine-readable metrics payload
├── generate_housing_data.py       # Synthetic Indian housing dataset generator
├── train_model.py                 # End-to-end training & chart pipeline
├── app.py                         # Interactive Streamlit web application
├── house_price_prediction.ipynb   # Google Colab notebook
├── test_house_price.py            # Unit tests
├── requirements.txt
└── README.md
```
