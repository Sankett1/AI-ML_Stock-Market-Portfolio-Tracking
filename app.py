"""
PortfolioX India — Flask Backend
Endpoints:
  POST /api/login          — mock broker auth
  GET  /api/indices        — Nifty/Sensex live-ish data
  GET  /api/portfolio      — user portfolio
  POST /api/portfolio/add  — add holding
  DELETE /api/portfolio/<symbol> — remove holding
  GET  /api/stock/<symbol> — stock detail + ML prediction
  GET  /api/watchlist      — full NSE watchlist
  GET  /api/transactions   — transaction history
  POST /api/transactions   — record transaction
  GET  /api/alerts         — price alerts
  POST /api/alerts         — create alert
  DELETE /api/alerts/<id>  — remove alert
  GET  /api/analytics      — portfolio analytics
  GET  /api/dividends      — dividend data
  GET  /api/reports/<type> — generate report
  GET  /api/model/status   — ML model metadata
  POST /api/predict/<sym>  — get ML prediction
"""

import os, json, time, random, math
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
import joblib

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# ─── App setup ──────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

MODEL_DIR = "models"
_model = _scaler = _feature_cols = _meta = None

def load_model():
    global _model, _scaler, _feature_cols, _meta
    if _model is not None:
        return True
    try:
        _model        = joblib.load(os.path.join(MODEL_DIR, "ensemble_model.pkl"))
        _scaler       = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        _feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
        _meta         = joblib.load(os.path.join(MODEL_DIR, "meta.pkl"))
        return True
    except Exception as e:
        print(f"[Model] Not loaded: {e}")
        return False


# ─── In-memory store ────────────────────────────────────────────────────────
STOCKS_DB = {
    "RELIANCE":  {"name":"Reliance Industries","price":2847.40,"change":1.42,"exch":"NSE","sector":"Energy",  "mktcap":"19.2L Cr","pe":28.4,"yield":0.35,"beta":1.05,"high52":3024,"low52":2220},
    "TCS":       {"name":"Tata Consultancy",   "price":4210.60,"change":0.88,"exch":"NSE","sector":"IT",      "mktcap":"15.3L Cr","pe":34.2,"yield":1.62,"beta":0.72,"high52":4592,"low52":3311},
    "INFY":      {"name":"Infosys Ltd.",        "price":1892.30,"change":-0.54,"exch":"NSE","sector":"IT",    "mktcap":"7.9L Cr", "pe":29.8,"yield":2.18,"beta":0.78,"high52":2080,"low52":1391},
    "HDFCBANK":  {"name":"HDFC Bank",           "price":1725.80,"change":0.62,"exch":"NSE","sector":"Banking","mktcap":"13.1L Cr","pe":20.1,"yield":1.05,"beta":1.10,"high52":1880,"low52":1363},
    "ICICIBANK": {"name":"ICICI Bank",          "price":1348.20,"change":1.18,"exch":"NSE","sector":"Banking","mktcap":"9.5L Cr", "pe":18.7,"yield":0.82,"beta":1.22,"high52":1411,"low52":955},
    "WIPRO":     {"name":"Wipro Ltd.",          "price":562.45, "change":-1.22,"exch":"NSE","sector":"IT",    "mktcap":"2.9L Cr", "pe":22.3,"yield":0.18,"beta":0.88,"high52":648, "low52":412},
    "SBIN":      {"name":"State Bank of India", "price":892.65, "change":2.05,"exch":"NSE","sector":"Banking","mktcap":"7.9L Cr", "pe":10.2,"yield":1.92,"beta":1.35,"high52":912, "low52":543},
    "BAJFINANCE":{"name":"Bajaj Finance",       "price":7842.30,"change":-0.88,"exch":"NSE","sector":"Finance","mktcap":"4.7L Cr","pe":41.8,"yield":0.22,"beta":1.48,"high52":8192,"low52":6107},
    "TATAMOTORS":{"name":"Tata Motors",         "price":1048.70,"change":3.22,"exch":"NSE","sector":"Auto",   "mktcap":"3.8L Cr", "pe":8.4,"yield":0.0, "beta":1.65,"high52":1180,"low52":619},
    "ITC":       {"name":"ITC Ltd.",            "price":492.80, "change":0.33,"exch":"BSE","sector":"FMCG",   "mktcap":"6.2L Cr", "pe":29.1,"yield":3.45,"beta":0.65,"high52":528, "low52":400},
    "ADANIPORTS":{"name":"Adani Ports",         "price":1384.50,"change":1.55,"exch":"NSE","sector":"Infra",  "mktcap":"2.9L Cr", "pe":32.4,"yield":0.72,"beta":1.18,"high52":1608,"low52":844},
    "HCLTECH":   {"name":"HCL Technologies",    "price":1982.10,"change":0.45,"exch":"NSE","sector":"IT",     "mktcap":"5.4L Cr", "pe":30.7,"yield":3.84,"beta":0.82,"high52":2048,"low52":1235},
    "MARUTI":    {"name":"Maruti Suzuki",        "price":11840.0,"change":0.78,"exch":"NSE","sector":"Auto",  "mktcap":"3.6L Cr", "pe":26.2,"yield":0.85,"beta":0.95,"high52":12185,"low52":9211},
    "SUNPHARMA": {"name":"Sun Pharma",           "price":1762.40,"change":-0.34,"exch":"NSE","sector":"Pharma","mktcap":"4.2L Cr","pe":38.9,"yield":0.62,"beta":0.72,"high52":1945,"low52":1020},
    "LTIM":      {"name":"LTIMindtree",          "price":5642.30,"change":1.12,"exch":"NSE","sector":"IT",    "mktcap":"1.7L Cr", "pe":35.8,"yield":1.08,"beta":0.88,"high52":6240,"low52":4120},
}

INDICES = [
    {"name":"NIFTY 50",  "value":24234.50,"change":0.68,"points":163.20},
    {"name":"SENSEX",    "value":79843.30,"change":0.71,"points":563.40},
    {"name":"BANK NIFTY","value":52148.60,"change":1.12,"points":578.90},
    {"name":"NIFTY IT",  "value":43562.40,"change":-0.34,"points":-149.20},
    {"name":"NIFTY FMCG","value":55821.30,"change":0.22,"points":122.10},
    {"name":"NIFTY AUTO","value":24812.40,"change":1.45,"points":354.80},
]

portfolio_store = [
    {"symbol":"RELIANCE", "qty":5,  "buyPrice":2420.00,"exch":"NSE","addedOn":"2024-01-10"},
    {"symbol":"TCS",      "qty":3,  "buyPrice":3850.00,"exch":"NSE","addedOn":"2024-02-14"},
    {"symbol":"INFY",     "qty":8,  "buyPrice":1650.00,"exch":"NSE","addedOn":"2024-03-18"},
    {"symbol":"HDFCBANK", "qty":4,  "buyPrice":1580.00,"exch":"NSE","addedOn":"2024-05-22"},
    {"symbol":"SBIN",     "qty":20, "buyPrice":740.00, "exch":"NSE","addedOn":"2024-09-05"},
    {"symbol":"ITC",      "qty":50, "buyPrice":450.00, "exch":"BSE","addedOn":"2024-11-20"},
]

transactions_store = [
    {"id":1,"date":"2024-01-10","type":"Buy",     "symbol":"RELIANCE","exch":"NSE","qty":5, "price":2420.00},
    {"id":2,"date":"2024-02-14","type":"Buy",     "symbol":"TCS",      "exch":"NSE","qty":3, "price":3850.00},
    {"id":3,"date":"2024-03-18","type":"Buy",     "symbol":"INFY",     "exch":"NSE","qty":8, "price":1650.00},
    {"id":4,"date":"2024-05-22","type":"Buy",     "symbol":"HDFCBANK", "exch":"NSE","qty":4, "price":1580.00},
    {"id":5,"date":"2024-06-10","type":"Dividend","symbol":"ITC",      "exch":"BSE","qty":50,"price":8.50},
    {"id":6,"date":"2024-08-15","type":"Sell",    "symbol":"WIPRO",    "exch":"NSE","qty":10,"price":548.00},
    {"id":7,"date":"2024-09-05","type":"Buy",     "symbol":"SBIN",     "exch":"NSE","qty":20,"price":740.00},
    {"id":8,"date":"2024-11-20","type":"Buy",     "symbol":"ITC",      "exch":"BSE","qty":50,"price":450.00},
]

alerts_store = [
    {"id":1,"symbol":"RELIANCE","type":"above","value":3000,"active":True,"created":"2024-12-01"},
    {"id":2,"symbol":"TCS",     "type":"below","value":4000,"active":True,"created":"2024-12-05"},
]

_tx_counter = 9
_alert_counter = 3

BROKERS = {
    "angelone": {"name":"AngelOne",  "color":"#ff6600"},
    "zerodha":  {"name":"Zerodha",   "color":"#387ed1"},
    "groww":    {"name":"Groww",     "color":"#8257e6"},
    "upstox":   {"name":"Upstox",    "color":"#e84444"},
    "5paisa":   {"name":"5paisa",    "color":"#25a244"},
    "coindcx":  {"name":"CoinDCX",   "color":"#f0b90b"},
    "hdfc":     {"name":"HDFC Sky",  "color":"#004c8f"},
    "iifl":     {"name":"IIFL Mkts", "color":"#c8a000"},
}


# ─── Helpers ────────────────────────────────────────────────────────────────
def simulate_price_tick(price, change_pct=None):
    """Simulate a small random tick on a price."""
    if change_pct is None:
        change_pct = random.gauss(0, 0.002)
    return round(price * (1 + change_pct), 2)


def portfolio_stats():
    total_val = total_inv = today_gain = 0
    for h in portfolio_store:
        s = STOCKS_DB.get(h["symbol"])
        if not s:
            continue
        val = s["price"] * h["qty"]
        inv = h["buyPrice"] * h["qty"]
        day_g = s["price"] * (s["change"] / 100) * h["qty"]
        total_val  += val
        total_inv  += inv
        today_gain += day_g
    pnl = total_val - total_inv
    pnl_pct = (pnl / total_inv * 100) if total_inv else 0
    today_pct = (today_gain / total_val * 100) if total_val else 0
    return {"totalValue": round(total_val, 2),
            "totalInvested": round(total_inv, 2),
            "pnl": round(pnl, 2),
            "pnlPct": round(pnl_pct, 3),
            "todayGain": round(today_gain, 2),
            "todayPct": round(today_pct, 3)}


def build_features_from_ticker(symbol: str):
    """Build feature vector for prediction from STOCKS_DB + synthetic history."""
    try:
        import yfinance as yf
        ticker = symbol if symbol.endswith(".NS") or symbol.endswith(".BO") else symbol + ".NS"
        df = yf.download(ticker, period="1y", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open","High","Low","Close","Volume"]].dropna()
    except Exception:
        df = None

    if df is None or len(df) < 60:
        # build synthetic from STOCKS_DB price
        s = STOCKS_DB.get(symbol, {})
        base = s.get("price", 1000)
        from train_model import generate_synthetic_ohlcv
        df = generate_synthetic_ohlcv(n=300, seed=hash(symbol) % 2**31)
        df["Close"] = df["Close"] * (base / df["Close"].iloc[-1])
        df["Open"]  = df["Open"]  * (base / df["Open"].iloc[-1])
        df["High"]  = df["High"]  * (base / df["High"].iloc[-1])
        df["Low"]   = df["Low"]   * (base / df["Low"].iloc[-1])

    from train_model import add_features
    feat = add_features(df).dropna()
    return feat


def ml_predict(symbol: str):
    if not load_model():
        return {"error": "Model not trained yet. Run train_model.py first."}

    feat = build_features_from_ticker(symbol)
    if feat.empty:
        return {"error": "Not enough data to predict"}

    row = feat.iloc[-1]
    try:
        X = np.array([[row.get(f, 0.0) for f in _feature_cols]], dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        X_s = _scaler.transform(X)
        prob = float(_model.predict_proba(X_s)[0][1])
        direction = "UP" if prob >= 0.5 else "DOWN"
        confidence = prob if prob >= 0.5 else 1 - prob
        return {
            "symbol": symbol,
            "direction": direction,
            "confidence": round(confidence * 100, 1),
            "upProbability": round(prob * 100, 1),
            "downProbability": round((1 - prob) * 100, 1),
            "signal": "BUY" if prob >= 0.6 else "SELL" if prob <= 0.4 else "HOLD",
            "modelAccuracy": round(_meta.get("cv_accuracy", 0) * 100, 2),
            "modelAUC": round(_meta.get("train_auc", 0) * 100, 2),
        }
    except Exception as e:
        return {"error": str(e)}


# ─── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    broker_id = data.get("brokerId", "manual")
    broker_info = BROKERS.get(broker_id, {"name": broker_id.title(), "color": "#888"})
    return jsonify({
        "success": True,
        "user": {
            "name": data.get("userId", "Investor"),
            "email": data.get("email", "user@portfoliox.in"),
            "broker": broker_info["name"],
            "brokerId": broker_id,
        },
        "token": f"mock_token_{int(time.time())}",
    })


@app.route("/api/indices")
def get_indices():
    live = []
    for idx in INDICES:
        tick = random.gauss(0, 0.0008)
        live.append({**idx,
                     "value": round(idx["value"] * (1 + tick), 2),
                     "change": round(idx["change"] + random.gauss(0, 0.05), 2)})
    return jsonify(live)


@app.route("/api/watchlist")
def watchlist():
    result = []
    for sym, s in STOCKS_DB.items():
        tick = random.gauss(0, 0.002)
        new_price = round(s["price"] * (1 + tick), 2)
        result.append({
            "symbol": sym,
            **s,
            "price": new_price,
            "change": round(s["change"] + random.gauss(0, 0.1), 2),
            "volume": f"{random.uniform(1,80):.1f}L",
            "sparkline": [round(new_price * (0.97 + i*0.005 + random.gauss(0,0.006)), 2) for i in range(7)]
        })
    return jsonify(result)


@app.route("/api/portfolio")
def get_portfolio():
    result = []
    for h in portfolio_store:
        s = STOCKS_DB.get(h["symbol"], {})
        price  = s.get("price", 0)
        val    = price * h["qty"]
        inv    = h["buyPrice"] * h["qty"]
        pnl    = val - inv
        pnl_pct= (pnl / inv * 100) if inv else 0
        result.append({**h,
                        "currentPrice": price,
                        "value": round(val, 2),
                        "invested": round(inv, 2),
                        "pnl": round(pnl, 2),
                        "pnlPct": round(pnl_pct, 2),
                        "name": s.get("name",""),
                        "sector": s.get("sector",""),
                        "change": s.get("change",0)})
    stats = portfolio_stats()
    return jsonify({"holdings": result, "stats": stats})


@app.route("/api/portfolio/add", methods=["POST"])
def add_holding():
    global _tx_counter
    d = request.get_json(silent=True) or {}
    sym = d.get("symbol","").upper()
    qty = float(d.get("qty", 0))
    bp  = float(d.get("buyPrice", 0))
    exch= d.get("exch","NSE")
    if not sym or not qty or not bp:
        return jsonify({"error": "symbol, qty and buyPrice required"}), 400
    existing = next((h for h in portfolio_store if h["symbol"] == sym), None)
    if existing:
        existing["qty"] += qty
    else:
        portfolio_store.append({"symbol":sym,"qty":qty,"buyPrice":bp,"exch":exch,"addedOn":datetime.today().strftime("%Y-%m-%d")})
    transactions_store.append({"id":_tx_counter,"date":datetime.today().strftime("%Y-%m-%d"),"type":"Buy","symbol":sym,"exch":exch,"qty":qty,"price":bp})
    _tx_counter += 1
    return jsonify({"success": True, "symbol": sym})


@app.route("/api/portfolio/<symbol>", methods=["DELETE"])
def remove_holding(symbol):
    global portfolio_store
    portfolio_store = [h for h in portfolio_store if h["symbol"] != symbol.upper()]
    return jsonify({"success": True})


@app.route("/api/stock/<symbol>")
def stock_detail(symbol):
    s = STOCKS_DB.get(symbol.upper())
    if not s:
        return jsonify({"error": "Symbol not found"}), 404
    # Generate 30-day OHLCV history
    history = []
    p = s["price"] * 0.92
    for i in range(30):
        p *= (1 + random.gauss(0.0003, 0.012))
        history.append({"date": (datetime.today()-timedelta(days=29-i)).strftime("%Y-%m-%d"),
                         "close": round(p, 2)})
    history[-1]["close"] = s["price"]
    return jsonify({**s, "symbol": symbol.upper(), "history": history})


@app.route("/api/transactions")
def get_transactions():
    enriched = []
    for tx in transactions_store:
        s = STOCKS_DB.get(tx["symbol"], {})
        cur = s.get("price", 0)
        pnl = (cur - tx["price"]) * tx["qty"] if tx["type"] == "Sell" else None
        enriched.append({**tx, "total": round(tx["qty"] * tx["price"], 2),
                          "pnl": round(pnl, 2) if pnl is not None else None,
                          "name": s.get("name","")})
    return jsonify(sorted(enriched, key=lambda x: x["date"], reverse=True))


@app.route("/api/transactions", methods=["POST"])
def add_transaction():
    global _tx_counter
    d = request.get_json(silent=True) or {}
    transactions_store.append({
        "id":    _tx_counter,
        "date":  d.get("date", datetime.today().strftime("%Y-%m-%d")),
        "type":  d.get("type","Buy"),
        "symbol":d.get("symbol","").upper(),
        "exch":  d.get("exch","NSE"),
        "qty":   float(d.get("qty",0)),
        "price": float(d.get("price",0)),
    })
    _tx_counter += 1
    return jsonify({"success": True})


@app.route("/api/alerts")
def get_alerts():
    enriched = []
    for a in alerts_store:
        s = STOCKS_DB.get(a["symbol"], {})
        cur = s.get("price", 0)
        triggered = (a["type"] == "above" and cur >= a["value"]) or \
                    (a["type"] == "below" and cur <= a["value"])
        enriched.append({**a, "currentPrice": cur, "triggered": triggered})
    return jsonify(enriched)


@app.route("/api/alerts", methods=["POST"])
def add_alert():
    global _alert_counter
    d = request.get_json(silent=True) or {}
    alerts_store.append({
        "id":      _alert_counter,
        "symbol":  d.get("symbol","").upper(),
        "type":    d.get("type","above"),
        "value":   float(d.get("value",0)),
        "active":  True,
        "created": datetime.today().strftime("%Y-%m-%d"),
    })
    _alert_counter += 1
    return jsonify({"success": True})


@app.route("/api/alerts/<int:alert_id>", methods=["DELETE"])
def delete_alert(alert_id):
    global alerts_store
    alerts_store = [a for a in alerts_store if a["id"] != alert_id]
    return jsonify({"success": True})


@app.route("/api/analytics")
def analytics():
    stats = portfolio_stats()
    # 30-day curve
    base = stats["totalInvested"]
    curve = []
    v = base
    for i in range(30):
        v *= (1 + random.gauss(0.0004, 0.009))
        curve.append({"date": (datetime.today()-timedelta(days=29-i)).strftime("%b %d"), "value": round(v,2)})
    curve[-1]["value"] = stats["totalValue"]

    # Nifty curve
    nifty_curve = []
    n = 100
    for i in range(30):
        n *= (1 + random.gauss(0.0003, 0.007))
        nifty_curve.append(round(n, 2))

    # Sector breakdown
    sector_map = {}
    for h in portfolio_store:
        s = STOCKS_DB.get(h["symbol"], {})
        sec = s.get("sector","Other")
        val = s.get("price", 0) * h["qty"]
        sector_map[sec] = sector_map.get(sec, 0) + val

    # Daily returns
    daily = [round(random.gauss(0.03, 0.8), 2) for _ in range(30)]

    return jsonify({
        "stats": stats,
        "performanceCurve": curve,
        "niftyCurve": nifty_curve,
        "sectorBreakdown": sector_map,
        "dailyReturns": daily,
    })


@app.route("/api/dividends")
def dividends():
    annual_div = sum(
        STOCKS_DB[h["symbol"]]["price"] * h["qty"] * (STOCKS_DB[h["symbol"]]["yield"] / 100)
        for h in portfolio_store
        if h["symbol"] in STOCKS_DB
    )
    total_val = portfolio_stats()["totalValue"]
    yld = (annual_div / total_val * 100) if total_val else 0

    months = ["Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec","Jan","Feb","Mar"]
    monthly = [round(annual_div / 12 * random.uniform(0.7, 1.3), 2) for _ in months]

    upcoming = []
    for h in portfolio_store:
        s = STOCKS_DB.get(h["symbol"], {})
        if s.get("yield", 0) > 0:
            amt = s["price"] * h["qty"] * (s["yield"] / 100) / 4
            nd = datetime.today() + timedelta(days=random.randint(5, 50))
            upcoming.append({"symbol": h["symbol"], "date": nd.strftime("%b %d"),
                              "amount": round(amt, 2)})

    return jsonify({
        "annualDividend": round(annual_div, 2),
        "yield": round(yld, 2),
        "ytdIncome": round(annual_div * 0.62, 2),
        "months": months,
        "monthlyIncome": monthly,
        "upcoming": upcoming,
    })


@app.route("/api/reports/<report_type>")
def report(report_type):
    stats = portfolio_stats()
    holdings = []
    total_val = stats["totalValue"]
    for h in portfolio_store:
        s = STOCKS_DB.get(h["symbol"], {})
        val = s.get("price", 0) * h["qty"]
        inv = h["buyPrice"] * h["qty"]
        pnl = val - inv
        holdings.append({
            "symbol": h["symbol"],
            "name": s.get("name",""),
            "exch": h["exch"],
            "qty": h["qty"],
            "avgCost": h["buyPrice"],
            "ltp": s.get("price",0),
            "invested": round(inv,2),
            "value": round(val,2),
            "pnl": round(pnl,2),
            "pnlPct": round(pnl/inv*100 if inv else 0, 2),
            "weight": round(val/total_val*100 if total_val else 0, 1),
        })

    sells = [t for t in transactions_store if t["type"]=="Sell"]
    sell_rows = [{**t, "total": round(t["qty"]*t["price"],2), "gainType":"STCG"} for t in sells]

    xirr_est = round(stats["pnlPct"] + 2.4, 2)
    return jsonify({
        "type": report_type,
        "generatedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stats": stats,
        "holdings": holdings,
        "sellTransactions": sell_rows,
        "xirr": xirr_est,
        "fiscalYear": f"FY{datetime.today().year}",
    })


@app.route("/api/model/status")
def model_status():
    ready = load_model()
    if ready and _meta:
        return jsonify({"ready": True, **_meta})
    return jsonify({"ready": False, "message": "Run train_model.py to train the model"})


@app.route("/api/predict/<symbol>")
def predict(symbol):
    result = ml_predict(symbol.upper())
    return jsonify(result)


@app.route("/api/refresh")
def refresh_prices():
    """Simulate live price updates."""
    for sym, s in STOCKS_DB.items():
        s["change"] = round(random.gauss(0, 1.2), 2)
        s["price"]  = round(s["price"] * (1 + s["change"]/100), 2)
    for idx in INDICES:
        idx["change"] = round(random.gauss(0, 0.6), 2)
        idx["value"]  = round(idx["value"] * (1 + idx["change"]/100), 2)
        idx["points"] = round(idx["value"] * idx["change"] / 100, 2)
    return jsonify({"success": True, "refreshedAt": datetime.now().isoformat()})


# ─── Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    load_model()
    app.run(debug=True, port=5000, use_reloader=False)
