"""
PortfolioX India — Stock Price Direction Predictor
Trains an ensemble model (XGBoost + LightGBM + RandomForest) with
technical indicators as features. Target: next-day price direction (Up/Down).
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif

import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ─── SYNTHETIC DATA (fallback when yfinance is unavailable) ─────────────────
def generate_synthetic_ohlcv(n=1500, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2019-01-01", periods=n, freq="B")
    price = 2500.0
    rows = []
    for d in dates:
        ret = np.random.normal(0.0003, 0.015)
        open_ = price
        close = price * (1 + ret)
        high = max(open_, close) * (1 + abs(np.random.normal(0, 0.005)))
        low  = min(open_, close) * (1 - abs(np.random.normal(0, 0.005)))
        vol  = np.random.randint(1_000_000, 10_000_000)
        rows.append({"Date": d, "Open": open_, "High": high,
                     "Low": low, "Close": close, "Volume": vol})
        price = close
    df = pd.DataFrame(rows).set_index("Date")
    return df


def load_or_generate_data(symbol="RELIANCE.NS", n_synthetic=1500):
    try:
        import yfinance as yf
        print(f"  Downloading {symbol} from yfinance…")
        df = yf.download(symbol, period="5y", auto_adjust=True, progress=False)
        if df.empty or len(df) < 200:
            raise ValueError("Insufficient data")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        print(f"  Downloaded {len(df)} rows for {symbol}")
        return df
    except Exception as e:
        print(f"  yfinance failed ({e}), using synthetic data…")
        return generate_synthetic_ohlcv(n_synthetic)


# ─── FEATURE ENGINEERING ────────────────────────────────────────────────────
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]

    # ── Returns ──────────────────────────────────────────────────────────────
    for lag in [1, 2, 3, 5, 10, 21]:
        d[f"ret_{lag}d"] = c.pct_change(lag)

    # ── Moving averages & crossovers ─────────────────────────────────────────
    for w in [5, 10, 20, 50, 200]:
        d[f"sma_{w}"] = c.rolling(w).mean()
        d[f"ema_{w}"] = c.ewm(span=w, adjust=False).mean()
        d[f"price_to_sma{w}"] = c / d[f"sma_{w}"] - 1

    d["golden_cross"] = (d["sma_50"] > d["sma_200"]).astype(int)
    d["sma5_10"]  = (d["sma_5"]  > d["sma_10"]).astype(int)
    d["sma10_20"] = (d["sma_10"] > d["sma_20"]).astype(int)

    # ── Volatility ───────────────────────────────────────────────────────────
    for w in [5, 10, 20, 21]:
        d[f"vol_{w}d"] = c.pct_change().rolling(w).std()
    d["atr_14"] = pd.concat([
        (h - l),
        (h - c.shift(1)).abs(),
        (l - c.shift(1)).abs()
    ], axis=1).max(axis=1).rolling(14).mean()
    d["atr_pct"] = d["atr_14"] / c

    # ── Momentum ─────────────────────────────────────────────────────────────
    # RSI
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    d["rsi_14"] = 100 - 100 / (1 + rs)
    d["rsi_over_bought"] = (d["rsi_14"] > 70).astype(int)
    d["rsi_over_sold"]   = (d["rsi_14"] < 30).astype(int)

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d["macd"] - d["macd_signal"]
    d["macd_cross"] = (d["macd"] > d["macd_signal"]).astype(int)

    # Stochastic
    low14  = l.rolling(14).min()
    high14 = h.rolling(14).max()
    d["stoch_k"] = 100 * (c - low14) / (high14 - low14 + 1e-9)
    d["stoch_d"] = d["stoch_k"].rolling(3).mean()

    # ROC
    for w in [5, 10, 20]:
        d[f"roc_{w}"] = (c - c.shift(w)) / (c.shift(w) + 1e-9) * 100

    # Williams %R
    d["willr_14"] = -100 * (high14 - c) / (high14 - low14 + 1e-9)

    # CCI
    tp = (h + l + c) / 3
    d["cci_20"] = (tp - tp.rolling(20).mean()) / (0.015 * tp.rolling(20).std() + 1e-9)

    # ── Volume ───────────────────────────────────────────────────────────────
    d["vol_sma20"]  = v.rolling(20).mean()
    d["vol_ratio"]  = v / (d["vol_sma20"] + 1e-9)
    d["obv"] = (np.sign(c.diff()) * v).cumsum()
    d["obv_sma20"] = d["obv"].rolling(20).mean()
    d["obv_signal"] = (d["obv"] > d["obv_sma20"]).astype(int)

    # ── Bollinger Bands ──────────────────────────────────────────────────────
    d["bb_mid"]  = c.rolling(20).mean()
    d["bb_std"]  = c.rolling(20).std()
    d["bb_up"]   = d["bb_mid"] + 2 * d["bb_std"]
    d["bb_lo"]   = d["bb_mid"] - 2 * d["bb_std"]
    d["bb_pct"]  = (c - d["bb_lo"]) / (d["bb_up"] - d["bb_lo"] + 1e-9)
    d["bb_width"]= (d["bb_up"] - d["bb_lo"]) / (d["bb_mid"] + 1e-9)

    # ── Candlestick patterns ─────────────────────────────────────────────────
    body   = (d["Close"] - d["Open"]).abs()
    candle = (d["High"] - d["Low"]).abs() + 1e-9
    d["body_ratio"]   = body / candle
    d["upper_shadow"] = (d["High"] - d[["Close","Open"]].max(axis=1)) / candle
    d["lower_shadow"] = (d[["Close","Open"]].min(axis=1) - d["Low"]) / candle
    d["doji"] = (d["body_ratio"] < 0.1).astype(int)
    d["bullish_eng"] = ((d["Close"] > d["Open"]) &
                        (d["Close"].shift(1) < d["Open"].shift(1)) &
                        (d["Close"] > d["Open"].shift(1))).astype(int)

    # ── Gap ──────────────────────────────────────────────────────────────────
    d["gap"] = (d["Open"] - c.shift(1)) / (c.shift(1) + 1e-9)

    # ── Lagged target leaks removed — use only past data ────────────────────
    # Target: will close be higher tomorrow?
    d["target"] = (c.shift(-1) > c).astype(int)

    return d


# ─── TRAIN ──────────────────────────────────────────────────────────────────
def train(symbols=None, save_dir="models"):
    os.makedirs(save_dir, exist_ok=True)

    if symbols is None:
        symbols = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "SBIN.NS"]

    all_frames = []
    for sym in symbols:
        print(f"\n[Data] {sym}")
        raw = load_or_generate_data(sym)
        feat = add_features(raw)
        feat["symbol"] = sym
        all_frames.append(feat)

    df = pd.concat(all_frames).dropna()
    df = df[df["target"].notna()]

    # ── Drop raw OHLCV + helpers that leak future ────────────────────────────
    drop_cols = ["Open","High","Low","Close","Volume",
                 "sma_5","sma_10","sma_20","sma_50","sma_200",
                 "ema_5","ema_10","ema_20","ema_50","ema_200",
                 "bb_mid","bb_std","bb_up","bb_lo",
                 "vol_sma20","obv_sma20","symbol","target"]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].values.astype(np.float32)
    y = df["target"].values.astype(int)

    # Replace inf / nan
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print(f"\n[Train] Dataset: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"[Train] Class balance: {y.mean():.3f} (1=Up)")

    # ── Time-series CV split ─────────────────────────────────────────────────
    tscv = TimeSeriesSplit(n_splits=5)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Individual models ────────────────────────────────────────────────────
    xgb_clf = xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
        use_label_encoder=False, eval_metric="logloss",
        random_state=42, n_jobs=-1
    )

    lgb_clf = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        num_leaves=63, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0,
        random_state=42, n_jobs=-1, verbose=-1
    )

    rf_clf = RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_split=10,
        min_samples_leaf=5, max_features="sqrt",
        random_state=42, n_jobs=-1
    )

    gb_clf = GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, min_samples_split=10, random_state=42
    )

    lr_clf = LogisticRegression(C=0.5, max_iter=500, random_state=42)

    # ── Voting Ensemble ──────────────────────────────────────────────────────
    ensemble = VotingClassifier(
        estimators=[
            ("xgb", xgb_clf),
            ("lgb", lgb_clf),
            ("rf",  rf_clf),
            ("gb",  gb_clf),
            ("lr",  lr_clf),
        ],
        voting="soft",
        weights=[3, 3, 2, 2, 1]        # weight heavier models more
    )

    # ── Cross-validation ─────────────────────────────────────────────────────
    print("\n[CV] Running TimeSeriesSplit cross-validation…")
    cv_scores = cross_val_score(ensemble, X_scaled, y, cv=tscv,
                                 scoring="accuracy", n_jobs=-1)
    print(f"[CV] Accuracy per fold: {[f'{s:.4f}' for s in cv_scores]}")
    print(f"[CV] Mean: {cv_scores.mean():.4f}  Std: {cv_scores.std():.4f}")

    # ── Final fit on all data ─────────────────────────────────────────────────
    print("\n[Fit] Training final ensemble on full dataset…")
    ensemble.fit(X_scaled, y)

    y_pred = ensemble.predict(X_scaled)
    y_prob = ensemble.predict_proba(X_scaled)[:, 1]
    train_acc  = accuracy_score(y, y_pred)
    train_auc  = roc_auc_score(y, y_prob)
    print(f"\n[Result] Train Accuracy : {train_acc:.4f}")
    print(f"[Result] Train ROC-AUC  : {train_auc:.4f}")
    print(f"[Result] CV Accuracy    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print("\n[Report]\n", classification_report(y, y_pred, target_names=["Down","Up"]))

    # ── Save artefacts ────────────────────────────────────────────────────────
    joblib.dump(ensemble, os.path.join(save_dir, "ensemble_model.pkl"))
    joblib.dump(scaler,   os.path.join(save_dir, "scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(save_dir, "feature_cols.pkl"))

    meta = {
        "cv_accuracy":  float(cv_scores.mean()),
        "cv_std":       float(cv_scores.std()),
        "train_accuracy": float(train_acc),
        "train_auc":    float(train_auc),
        "n_features":   len(feature_cols),
        "n_samples":    int(X.shape[0]),
        "feature_cols": feature_cols,
    }
    joblib.dump(meta, os.path.join(save_dir, "meta.pkl"))
    print(f"\n[Save] Model artefacts saved to ./{save_dir}/")
    return meta


if __name__ == "__main__":
    meta = train()
    print("\n✅ Training complete.")
    print(f"   CV Accuracy : {meta['cv_accuracy']:.4f} ± {meta['cv_std']:.4f}")
    print(f"   Train AUC   : {meta['train_auc']:.4f}")
