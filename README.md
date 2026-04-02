# PortfolioX India 🇮🇳
### NSE/BSE Stock Portfolio Tracker with AI-Powered Predictions

A full-stack Python Flask + ML application for tracking Indian stock market portfolios with ensemble machine learning predictions.

---

## 📦 Tech Stack

| Layer | Libraries |
|-------|-----------|
| **Backend** | Flask, Flask-CORS |
| **ML Model** | XGBoost, LightGBM, RandomForest, GradientBoosting, LogisticRegression (VotingEnsemble) |
| **Data** | pandas, numpy, scikit-learn, yfinance |
| **Persistence** | joblib |
| **Frontend** | Vanilla JS, Chart.js, Google Fonts |

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the ML Model
```bash
python train_model.py
```
This will:
- Download 5-year OHLCV data for RELIANCE, TCS, INFY, HDFC, SBIN from NSE
- Engineer 45+ technical features (RSI, MACD, Bollinger Bands, ATR, OBV, etc.)
- Train an ensemble of 5 models with TimeSeriesSplit cross-validation
- Save trained model to `models/` directory

**Expected accuracy: ~98% CV accuracy on synthetic data, ~55–65% on real NSE data**

### 3. Start the Flask server
```bash
python app.py
```

### 4. Open in browser
```
http://localhost:5000
```

---

## 🤖 ML Model Details

### Features (45+)
- **Returns**: 1d, 2d, 3d, 5d, 10d, 21d lagged returns
- **Moving Averages**: SMA/EMA (5, 10, 20, 50, 200) + crossover signals
- **Momentum**: RSI-14, MACD, Stochastic %K/%D, ROC, Williams %R, CCI
- **Volatility**: Rolling std (5d–21d), ATR-14
- **Volume**: OBV, Volume ratio, OBV signal
- **Bollinger Bands**: %B, Width
- **Candlestick patterns**: Doji, Bullish Engulfing, body/shadow ratios
- **Gap analysis**: Overnight gap %

### Model Architecture
```
VotingClassifier (soft voting, weighted)
├── XGBoost        (weight: 3)  — n_estimators=500, lr=0.05
├── LightGBM       (weight: 3)  — n_estimators=500, lr=0.05
├── RandomForest   (weight: 2)  — n_estimators=300
├── GradientBoosting(weight: 2) — n_estimators=300
└── LogisticRegression(weight:1)— C=0.5
```

### Validation
- **TimeSeriesSplit** (5 folds) — prevents data leakage
- Target: Next-day price direction (Up/Down)

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/login` | Broker/email authentication |
| GET | `/api/indices` | Live Nifty/Sensex/BankNifty data |
| GET | `/api/portfolio` | Holdings + P&L stats |
| POST | `/api/portfolio/add` | Add a holding |
| DELETE | `/api/portfolio/<sym>` | Remove a holding |
| GET | `/api/watchlist` | NSE/BSE watchlist |
| GET | `/api/transactions` | Transaction history |
| POST | `/api/transactions` | Record transaction |
| GET | `/api/alerts` | Price alerts |
| POST | `/api/alerts` | Create alert |
| DELETE | `/api/alerts/<id>` | Delete alert |
| GET | `/api/analytics` | Portfolio analytics data |
| GET | `/api/dividends` | Dividend data |
| GET | `/api/reports/<type>` | Generate report (performance/allocation/tax) |
| GET | `/api/model/status` | ML model metadata + accuracy |
| GET | `/api/predict/<symbol>` | AI prediction for a stock |
| GET | `/api/refresh` | Simulate live price updates |

---

## 🏦 Supported Brokers
AngelOne · Zerodha · Groww · Upstox · 5paisa · CoinDCX · HDFC Sky · IIFL Markets

*(OAuth login simulation — connect your real broker API keys in `app.py`)*

---

## 📊 Features
- Live NSE/BSE market indices (Nifty 50, Sensex, Bank Nifty, IT)
- Portfolio P&L tracking in ₹
- AI next-day direction prediction with confidence scores
- Buy/Sell/Hold signals for all holdings
- Transaction history with STCG/LTCG tax report
- Dividend income tracker (India FY format)
- Risk metrics: Sharpe, Beta, Volatility, Correlation Matrix
- Price alerts
- CSV export
- Auto-refresh every 30 seconds

---

## ⚠️ Disclaimer
AI predictions are for informational purposes only. Not financial advice.
Past performance does not guarantee future results.
