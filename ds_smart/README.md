# 🏙️ SmartCity Pulse

An AI-driven urban analytics dashboard built with Streamlit that simulates and analyzes smart city data across multiple real-world cities.

---

## Features

- **Multi-city support** — Analyze Smart City, New York, London, Dubai, Singapore, Mumbai, Tokyo, and Berlin
- **Environment Monitor** — Track AQI, temperature, humidity, PM2.5, and CO2 trends
- **Traffic Flow Analyzer** — Hourly and weekly congestion patterns by area
- **Energy Dashboard** — Sector-wise consumption, cost, and renewable energy breakdown
- **Population Insights** — Migration flows, employment rates, income, and living cost index
- **AI Predictions** — ML models for AQI, traffic congestion, and energy forecasting
- **Report Generator** — Generate and download city summary reports

---

## Project Structure

```
ds_smart/
├── app.py                  # Main Streamlit dashboard
├── data_generator.py       # Synthetic city data generation
├── ml_models.py            # ML model training and prediction
├── report_generator.py     # Report generation utility
├── data/                   # Generated CSV datasets
│   ├── <city>_environment_data.csv
│   ├── <city>_traffic_data.csv
│   ├── <city>_energy_data.csv
│   └── <city>_population_data.csv
├── models/                 # Saved ML model files (auto-created)
└── reports/                # Generated reports (auto-created)
```

---

## Installation

```bash
pip install streamlit pandas numpy plotly seaborn scikit-learn matplotlib
```

---

## Running the App

```bash
cd ds_smart
python -m streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | Key metrics and summary charts for the selected city |
| 🌍 Environment | AQI, temperature, humidity trends and heatmaps |
| 🚗 Traffic | Hourly/weekly congestion patterns and speed analysis |
| ⚡ Energy | Sector consumption, cost, and temperature correlation |
| 👥 Population | Growth trends, migration flows, and economic indicators |
| 🤖 AI Predictions | Predict AQI and traffic congestion using trained ML models |
| 📊 Reports | Generate and download city summary reports |

---

## ML Models

Three Random Forest models are trained automatically on first run:

- **AQI Predictor** — Features: temperature, humidity, month, day of week, quarter
- **Traffic Predictor** — Features: hour, day of week, month
- **Energy Predictor** — Features: sector (one-hot encoded), month, day of week, quarter

Models are saved to `models/smart_city_models.pkl` and reloaded on subsequent runs.

---

## Supported Cities

| City | Areas |
|------|-------|
| Smart City | Downtown, Residential North, Industrial South, Commercial East, Suburban West |
| New York | Manhattan, Brooklyn, Queens, Bronx, Staten Island |
| London | Westminster, Camden, Tower Hamlets, Kensington, Greenwich |
| Dubai | Downtown Dubai, Dubai Marina, Jumeirah, Deira, Business Bay |
| Singapore | CBD, Orchard, Marina Bay, Jurong, Tampines |
| Mumbai | South Mumbai, Western Suburbs, Central Mumbai, Eastern Suburbs, Navi Mumbai |
| Tokyo | Shibuya, Shinjuku, Ginza, Harajuku, Akihabara |
| Berlin | Mitte, Kreuzberg, Charlottenburg, Prenzlauer Berg, Friedrichshain |

---

## Tech Stack

- [Streamlit](https://streamlit.io/) — Dashboard UI
- [Plotly](https://plotly.com/) — Interactive charts
- [scikit-learn](https://scikit-learn.org/) — ML models
- [Pandas / NumPy](https://pandas.pydata.org/) — Data processing
