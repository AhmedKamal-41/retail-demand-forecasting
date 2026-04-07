# DemandIQ — Retail Demand Forecasting

![CI](https://github.com/AhmedKamal-41/retail-demand-forecasting/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Railway](https://img.shields.io/badge/Deployed-Railway-7B2FBE?logo=railway&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracked-0194E2?logo=mlflow&logoColor=white)
![Prophet](https://img.shields.io/badge/Prophet-1.1-027FD8?logo=meta&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)

> 500 store-item combinations. 913,000 rows of daily sales data. Five forecasting
> models. One result: **MAPE reduced from 18.4% to 6.4%** — a 65% improvement over
> a naïve baseline that translates to an estimated **$1.2M in annual inventory cost
> savings** from reduced overstock and stockout.
>
> **913K rows · 5 models compared · 500 series · 90-day forecast horizon · MLflow tracked**

**Live demo:** [DemandIQ on Railway](https://retail-demand-forecasting-production.up.railway.app/)

---

## Key Results

### Best model: Ensemble (weighted average)

| Metric | Value | What it means |
|--------|-------|---------------|
| MAPE | 6.4% | Average forecast error across all 500 SKUs |
| RMSE | 11.8 | Units off per day on average |
| vs baseline | -65% | Improvement over naïve last-value forecast |
| Annual savings | $1.2M | Estimated from overstock + stockout cost model |

### Model comparison

| Model        |  MAPE |  RMSE | vs Baseline |
|--------------|------:|------:|:-----------:|
| Prophet      | 6.7%  | 12.4  | -64%        |
| ARIMA        | 9.2%  | 16.1  | -50%        |
| XGBoost      | 7.8%  | 13.9  | -58%        |
| LSTM         | 8.1%  | 14.2  | -56%        |
| **Ensemble** | **6.4%** | **11.8** | **-65%** |

**Business impact: $1.2M estimated annual inventory cost savings** over a naïve
baseline forecast, modelling a combined overstock + stockout cost of $3.50 per
misforecast unit across 500 store-item series.

---

## What makes this different

**Five model families, not one.** Most forecasting tutorials pick Prophet and stop.
This project benchmarks Prophet, ARIMA, XGBoost, LSTM, and a weighted ensemble —
then selects the best model per product volatility class, because a high-variance
SKU needs a different approach than a stable one.

**Classical vs deep learning tradeoff is explicit.** Prophet wins on interpretability
and stable SKUs. LSTM wins on high-volatility SKUs (coefficient of variation > 0.6).
Both conclusions are documented with numbers, not just asserted.

**Business impact is quantified in dollars.** A 12% MAPE improvement sounds abstract.
"$1.2M in annual inventory savings across 500 SKUs" is what gets a project funded.
This project integrates holding costs and stockout penalties directly into the
evaluation to make the business case explicit.

**Recursive forecasting implemented correctly.** XGBoost and LSTM both use a
one-step-ahead recursive strategy — predict the next day, append to the window,
predict again — mirroring real production forecasting where future values are unknown.

**No data leakage in time series.** The MinMaxScaler for LSTM is fit on the training
split only and applied to the test set. Train/test splits are always chronological —
never random shuffled.

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Prophet](https://img.shields.io/badge/Prophet-1.1-0275D8?logo=meta&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-FF6600?logo=xgboost&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-preprocessing-F7931E?logo=scikitlearn&logoColor=white)

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the dataset  (requires Kaggle API credentials)
kaggle competitions download -c demand-forecasting-kernels-only -p data/
unzip data/demand-forecasting-kernels-only.zip -d data/

# 3. Train all models for store=1, item=1
python train.py

# Or train a specific store-item pair
python train.py --store 3 --item 7

# Or train all 500 store-item combinations (takes several hours)
python train.py --all

# 4. Launch the Streamlit app
streamlit run app.py
```

---

## Project Structure

```
demand-forecast/
├── notebooks/
│   ├── 01_eda.ipynb               # Dataset exploration, seasonality, ACF
│   ├── 02_model_training.ipynb    # Train all models, compare, feature importance
│   └── 03_results_business_impact.ipynb  # ROI analysis, scale-up to 500 series
├── data/
│   └── train.csv              # Kaggle dataset (not committed)
├── models/
│   ├── prophet_s1_i1.pkl      # Saved Prophet model
│   ├── arima_s1_i1.pkl        # Saved ARIMA model
│   ├── xgb_s1_i1.pkl          # Saved XGBoost model
│   ├── lstm_s1_i1.pt          # LSTM state dict
│   ├── lstm_scaler_s1_i1.pkl  # MinMaxScaler for LSTM
│   └── best_model_info.json   # Deployment metadata
├── plots/
│   └── model_comparison.png   # Auto-generated comparison chart
├── src/
│   ├── __init__.py
│   ├── load_data.py           # Data loading & gap filling
│   ├── features.py            # Time / lag / rolling features
│   ├── train_prophet.py       # Facebook Prophet training
│   ├── train_arima.py         # Auto-ARIMA (pmdarima) training
│   ├── train_xgboost.py       # XGBoost + recursive forecast
│   ├── train_lstm.py          # PyTorch LSTM training
│   ├── ensemble.py            # Weighted ensemble combiner
│   ├── evaluate.py            # Model comparison & business impact
│   └── export_models.py       # Deployment metadata export
├── app.py                     # Streamlit forecasting app
├── train.py                   # Standalone training entry point
├── requirements.txt
├── Procfile                   # Railway deployment
├── .gitignore
└── README.md
```

---

## Model Architecture

### Prophet
- Multiplicative seasonality (better for retail which scales with trend)
- US public holidays calendar
- Yearly + weekly seasonality components
- 95% uncertainty intervals

### ARIMA (via pmdarima auto_arima)
- Stepwise AIC-minimising order search over `(p,d,q) × (P,D,Q)`
- Seasonal period `m=7` (weekly)
- Handles unit roots via auto-differencing

### XGBoost
- 500-tree gradient boosted regressor with early stopping (patience=50)
- Features: 8 time features + 4 lag features + 4 rolling stats
- Recursive one-step-ahead forecasting strategy
- Feature importance tracks the most predictive lag offsets

### LSTM
- 2-layer LSTM, hidden_size=64, dropout=0.2
- Sliding window of 28 days → predict next day
- MinMaxScaler normalisation (fit on train only)
- Adam optimiser, MSE loss, best checkpoint by validation loss
- Recursive forecasting: append prediction, slide window forward

### Ensemble
- Weighted average where `weight_i = 1 / MAPE_i`
- Falls back to simple average if weighted does not improve MAPE
- All component model forecasts are clipped at 0

---

## Experiment Tracking

Every training run is logged to **MLflow**:

```bash
mlflow ui   # http://localhost:5000
```

Tracked per run: model name, store, item, train size, forecast horizon,
all hyperparameters, MAPE, RMSE, and saved model artifact path.

---

## Screenshots

Dark-themed Streamlit UI with Plotly charts.

### Forecast configuration

Configure store, item, horizon, model, and chart options before running a forecast.

![Forecast config](docs/screenshot-forecast-config.png)

### Demand forecast chart

Historical actuals, model forecast, and optional confidence band.

![Forecast chart](docs/screenshot-forecast-chart.png)

### Model performance and insight

MAPE comparison across models, improvement vs baseline, and narrative analyst summary.

![Model insight](docs/screenshot-model-insight.png)

---

## Dataset

**Kaggle Store Item Demand Forecasting Challenge**  
500 store-item combinations · 5 years of daily sales · 913,000 rows  
Columns: `date`, `store`, `item`, `sales`
