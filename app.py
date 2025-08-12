
# app.py
# Streamlit Quote Stuffing Sandbox — demonstrator for L2-based detection
# Run: streamlit run app.py

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from typing import Optional, Tuple, List
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.cluster import DBSCAN
from sqlalchemy import create_engine
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, average_precision_score
from sklearn.neighbors import NearestNeighbors
try:
    from kneed import KneeLocator
    HAVE_KNEED = True
except Exception:
    HAVE_KNEED = False

st.set_page_config(page_title="Quote Stuffing Sandbox", layout="wide")

# ===== Style (inspired by your framework) =====
PRIMARY = "#00d4ff"
ACCENT = "#0080ff"
BG = "#0a0e1a"
FG = "#e0e0e0"
SUBDUE = "#8892b0"
st.markdown(f"""
<style>
.stApp {{
  background: {BG};
  color: {FG};
  font-family: ui-sans-serif, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji";
}}
.block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; }}
.section {{
  background: linear-gradient(135deg, #1a1f35 0%, #151929 100%);
  border: 1px solid #2a3f5f;
  border-radius: 18px;
  padding: 18px;
  margin-bottom: 16px;
}}
.section-title {{
  color: {PRIMARY};
  font-size: 20px;
  font-weight: 700;
  display: flex;
  align-items: center;
  gap: 8px;
}}
.metric-card {{
  background: linear-gradient(135deg, #1a1f35 0%, #151929 100%);
  border: 1px solid #2a3f5f;
  border-radius: 14px;
  padding: 14px 16px;
}}
.metric-label {{ color: {SUBDUE}; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; }}
.metric-value {{ font-size: 28px; font-weight: 800; color: {PRIMARY}; }}
.badge {{
  background: rgba(0, 212, 255, 0.15);
  color: {PRIMARY};
  padding: 4px 10px;
  border-radius: 999px;
  font-weight: 600;
  font-size: 12px;
  border: 1px solid rgba(0, 212, 255, 0.3);
}}
.alert {{
  border: 1px solid #ff4444;
  background: linear-gradient(135deg, rgba(255, 68, 68, 0.12) 0%, rgba(255,68,68,0.06) 100%);
  border-radius: 10px;
  padding: 12px;
  color: {FG};
  margin-top: 10px;
}}
</style>
""", unsafe_allow_html=True)

# ===== Header =====
st.markdown(f"""
<div style="background: linear-gradient(135deg, #1a1f35 0%, #0d1117 100%); padding: 18px; border-bottom: 2px solid {PRIMARY}; border-radius: 14px;">
  <div style="font-size: 30px; background: linear-gradient(90deg, {PRIMARY}, {ACCENT}); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800; margin-bottom: 4px;">
    Quote Stuffing Detection — L2 Order Book Sandbox
  </div>
  <div style="color: {SUBDUE}; font-size: 14px;">Demonstrates spread shocks, quote imbalance, and anomaly detection (IF/DBSCAN/RF)</div>
</div>
""", unsafe_allow_html=True)

# ===== Sidebar controls =====
st.sidebar.header("Controls")

data_source = st.sidebar.selectbox("Data Source", ["Synthetic demo", "CSV upload", "PostgreSQL (Railway)"])
ticker = st.sidebar.text_input("Ticker", "AAPL").upper()
minutes = st.sidebar.slider("Minutes", min_value=5, max_value=180, value=45, step=5)
freq_ms = st.sidebar.selectbox("Sampling frequency", ["1000 ms", "500 ms", "200 ms", "100 ms"])
freq_ms_val = int(freq_ms.split()[0])
levels = st.sidebar.slider("Depth levels", 1, 10, 5, 1)

with st.sidebar.expander("Quote Stuffing Injection (synthetic)"):
    inject = st.checkbox("Inject stuffing", value=True)
    inject_start_min = st.slider("Start minute", 1, max(1, minutes-2), min(5, minutes-2) if minutes>=7 else 1, 1)
    inject_len_min = st.slider("Length (minutes)", 1, max(1, minutes-1), min(3, minutes-1), 1)
    burst_rate = st.slider("Burst multiplier", 1.0, 12.0, 6.0, 0.5)
    side_bias = st.selectbox("Bias", ["ask-dominant", "bid-dominant"])

with st.sidebar.expander("Model Settings"):
    model_choice = st.selectbox("Detector", ["IsolationForest", "DBSCAN", "RandomForest (needs labels)", "Ensemble (IF ∪ DBSCAN)"])
    contamination = st.slider("IF contamination", 0.001, 0.2, 0.03, 0.001)
    eps = st.slider("DBSCAN eps", 0.1, 5.0, 1.2, 0.1)
    min_samples = st.slider("DBSCAN min_samples", 3, 50, 12, 1)
    win = st.slider("Rolling window (pts)", 5, 600, 60, 5)

with st.sidebar.expander("Imbalance Method"):
    imb_mode = st.radio("Compute imbalance using:", ["Top-N levels", "Price-aligned window (bps)"], index=0)
    bps_window = st.slider("Window (bps from mid)", 1, 100, 25, 1)

with st.sidebar.expander("Order Book Heatmap"):
    normalize_side = st.checkbox("Normalize sizes per timestamp (side-wise)", value=True)
    log_scale = st.checkbox("Log1p scale sizes", value=True)
with st.sidebar.expander("PostgreSQL (optional)"):
    db_url = st.text_input("SQLAlchemy URL", value=os.getenv("DB_URL", ""))
    table = st.text_input("L2 table", value="")
    ts_col = st.text_input("Timestamp col", value="ts")
    side_col = st.text_input("Side col", value="side")
    price_col = st.text_input("Price col", value="price")
    size_col = st.text_input("Size col", value="size")
    level_col = st.text_input("Level col", value="level")
    label_col = st.text_input("Label col (optional)", value="is_synthetic")


with st.sidebar.expander("Auto-Tune (Beta)"):
    tune_target = st.selectbox("What to tune?", ["DBSCAN", "IsolationForest", "RandomForest", "Ensemble (IF ∪ DBSCAN)"])
    objective = st.selectbox("Objective", ["Point F1", "Window F1 (IoU ≥ 0.1)", "Point AP (RF only)"])
    val_ratio = st.slider("Validation fraction (last % of time)", 10, 50, 30, 5)
    max_trials = st.slider("Search budget (combinations)", 5, 60, 20, 5)
    use_knee = st.checkbox("Use k-distance knee for DBSCAN eps (requires kneed)", value=True)
    run_tune = st.button("Run Auto-Tune", use_container_width=True)



run_btn = st.sidebar.button("Run detection", use_container_width=True)

# ===== Data helpers =====
def gen_synthetic_l2(ticker: str, minutes: int, freq_ms: int, levels: int, inject: bool,
                     inject_start_min: int, inject_len_min: int, burst_rate: float, side_bias: str) -> pd.DataFrame:
    total_points = int((minutes*60_000)/freq_ms)
    idx = pd.date_range("2025-07-25 09:30:00", periods=total_points, freq=f"{freq_ms}ms")

    rng = np.random.default_rng(7)
    mid = 200 + rng.standard_normal(total_points).cumsum()*0.002
    tick = 0.01

    rows = []
    inj_mask = np.zeros(total_points, dtype=bool)
    if inject:
        start_i = int((inject_start_min*60_000)/freq_ms)
        end_i = int(((inject_start_min+inject_len_min)*60_000)/freq_ms)
        end_i = min(end_i, total_points-1)
        if end_i > start_i:
            inj_mask[start_i:end_i] = True

    for i, t in enumerate(idx):
        base_spread = 0.01 + abs(rng.normal(0, 0.003))
        best_bid = mid[i] - base_spread/2
        best_ask = mid[i] + base_spread/2

        bid_prices = [best_bid - (lvl*tick) for lvl in range(levels)]
        ask_prices = [best_ask + (lvl*tick) for lvl in range(levels)]

        base_size = 100 + abs(rng.normal(0, 30))
        ask_mult = 1.0
        bid_mult = 1.0
        if inj_mask[i]:
            if side_bias == "ask-dominant":
                ask_mult = burst_rate
                best_ask += abs(rng.normal(0, 0.05)) * (burst_rate/3)
            else:
                bid_mult = burst_rate
                best_bid -= abs(rng.normal(0, 0.05)) * (burst_rate/3)
            bid_prices = [best_bid - (lvl*tick) for lvl in range(levels)]
            ask_prices = [best_ask + (lvl*tick) for lvl in range(levels)]

        for lvl, p in enumerate(bid_prices, start=1):
            rows.append((t, ticker, "bid", float(p), float(max(1.0, base_size*bid_mult*np.clip(rng.lognormal(0,0.25),0.5,5.0))), lvl, bool(inj_mask[i])))
        for lvl, p in enumerate(ask_prices, start=1):
            rows.append((t, ticker, "ask", float(p), float(max(1.0, base_size*ask_mult*np.clip(rng.lognormal(0,0.25),0.5,5.0))), lvl, bool(inj_mask[i])))

    return pd.DataFrame(rows, columns=["ts", "symbol", "side", "price", "size", "level", "is_synthetic"])

def load_from_csv() -> Optional[pd.DataFrame]:
    up = st.file_uploader("Upload CSV with columns [ts, symbol, side, price, size, level, (optional) is_synthetic]", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        if "ts" in df.columns:
            df["ts"] = pd.to_datetime(df["ts"])
        return df
    return None

def load_from_db(url: str, table: str, ts_col: str, side_col: str, price_col: str, size_col: str, level_col: str, label_col: Optional[str]) -> pd.DataFrame:
    engine = create_engine(url)
    cols = [ts_col, "symbol", side_col, price_col, size_col, level_col]
    if label_col:
        cols.append(label_col)
    sql = f"SELECT {', '.join(cols)} FROM {table}"
    df = pd.read_sql(sql, engine)
    rename = {ts_col:"ts", side_col:"side", price_col:"price", size_col:"size", level_col:"level"}
    if label_col and label_col in df.columns:
        rename[label_col] = "is_synthetic"
    df = df.rename(columns=rename)
    if "ts" in df.columns:
        df["ts"] = pd.to_datetime(df["ts"])
    return df

# ===== Features =====
def compute_best_quotes(df: pd.DataFrame) -> pd.DataFrame:
    bids = df[df["side"]=="bid"].groupby("ts")["price"].max().rename("best_bid")
    asks = df[df["side"]=="ask"].groupby("ts")["price"].min().rename("best_ask")
    out = pd.concat([bids, asks], axis=1).dropna()
    out["spread"] = out["best_ask"] - out["best_bid"]
    out["mid"] = (out["best_ask"] + out["best_bid"]) / 2.0
    return out

def compute_imbalance_levels(df: pd.DataFrame, levels: int) -> pd.Series:
    def per_ts(group):
        bids = group[group["side"]=="bid"].sort_values("price", ascending=False).head(levels)["size"].sum()
        asks = group[group["side"]=="ask"].sort_values("price", ascending=True).head(levels)["size"].sum()
        denom = bids + asks if (bids+asks)!=0 else 1.0
        return (bids - asks) / denom
    return df.groupby("ts").apply(per_ts).rename("quote_imbalance")

def compute_imbalance_price_window(df: pd.DataFrame, mid_by_ts: pd.Series, bps_window: float) -> pd.Series:
    # Include orders within +/- bps from mid on each side
    df = df.copy()
    df = df.join(mid_by_ts, on="ts")  # adds 'mid'
    bps = bps_window / 10000.0
    def per_ts(group):
        m = group["mid"].iloc[0]
        bid_cut = m * (1 - bps)
        ask_cut = m * (1 + bps)
        bids = group[(group["side"]=="bid") & (group["price"] >= bid_cut)]["size"].sum()
        asks = group[(group["side"]=="ask") & (group["price"] <= ask_cut)]["size"].sum()
        denom = bids + asks if (bids+asks)!=0 else 1.0
        return (bids - asks) / denom
    return df.groupby("ts").apply(per_ts).rename("quote_imbalance")

def compute_features(df: pd.DataFrame, win: int, levels_for_imb: int, imb_mode: str, bps_window: int) -> pd.DataFrame:
    best = compute_best_quotes(df)
    if imb_mode == "Top-N levels":
        imb = compute_imbalance_levels(df, levels_for_imb)
    else:
        imb = compute_imbalance_price_window(df, best["mid"], bps_window)
    feat = best.join(imb, how="inner")
    feat["spread_vol"] = feat["spread"].rolling(win, min_periods=max(5, win//5)).std().fillna(0.0)
    feat["mid_ret"] = feat["mid"].pct_change().fillna(0.0)
    for c in ["spread", "spread_vol", "quote_imbalance", "mid_ret"]:
        std = feat[c].std()
        feat[f"z_{c}"] = (feat[c] - feat[c].mean()) / (std if std and std>0 else 1.0)
    return feat.dropna()

def align_label(df_l2: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    if "is_synthetic" in df_l2.columns:
        lab = df_l2.groupby("ts")["is_synthetic"].max().astype(int)
        feat = feat.join(lab, how="left")
    return feat

# ===== Detectors =====
def detect_if(X: np.ndarray, contamination: float) -> np.ndarray:
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=42)
    pred = iso.fit_predict(X)
    return (pred == -1).astype(int)

def detect_dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    db = DBSCAN(eps=eps, min_samples=min_samples)
    lbl = db.fit_predict(X)
    return (lbl == -1).astype(int)

def detect_rf(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, RandomForestClassifier]:
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
    rf.fit(X, y)
    pred = rf.predict(X)
    return pred, rf

# ===== Pipeline =====
def run_pipeline(df_l2: pd.DataFrame, win: int, levels_for_imb: int, imb_mode: str, bps_window: int,
                 model_choice: str, contamination: float, eps: float, min_samples: int) -> Tuple[pd.DataFrame, np.ndarray, Optional[RandomForestClassifier]]:
    feat = compute_features(df_l2, win=win, levels_for_imb=levels_for_imb, imb_mode=imb_mode, bps_window=bps_window)
    feat = align_label(df_l2, feat)

    use_cols = ["z_spread", "z_spread_vol", "z_quote_imbalance", "z_mid_ret"]
    X = feat[use_cols].values
    rf_model = None

    if model_choice == "IsolationForest":
        pred = detect_if(X, contamination)

    elif model_choice == "DBSCAN":
        pred = detect_dbscan(X, eps, min_samples)

    elif model_choice == "RandomForest (needs labels)":
        if "is_synthetic" in feat.columns and not feat["is_synthetic"].isna().all():
            y = feat["is_synthetic"].fillna(0).astype(int).values
            pred, rf_model = detect_rf(X, y)
        else:
            st.warning("No labels found; falling back to IsolationForest.")
            pred = detect_if(X, contamination)

    else:  # Ensemble
        pi = detect_if(X, contamination)
        pd_ = detect_dbscan(X, eps, min_samples)
        pred = ((pi + pd_) >= 1).astype(int)

    feat["anomaly"] = pred
    return feat, pred, rf_model

# ===== Order Book Heatmap helpers =====
def build_heatmap(df: pd.DataFrame, side: str, levels: int, normalize_side: bool, log_scale: bool) -> Tuple[pd.DataFrame, pd.Index, pd.Index]:
    g = df[df["side"] == side]
    g = g[g["level"] <= levels]
    mat = g.pivot_table(index="level", columns="ts", values="size", aggfunc="sum").sort_index(ascending=True)
    for L in range(1, levels+1):
        if L not in mat.index:
            mat.loc[L] = 0.0
    mat = mat.sort_index(ascending=True).fillna(0.0)

    if normalize_side:
        col_sums = mat.sum(axis=0).replace(0.0, 1.0)
        mat = mat / col_sums

    if log_scale:
        mat = np.log1p(mat)

    return mat, mat.index, mat.columns

def anomaly_windows(feat: pd.DataFrame) -> pd.DataFrame:
    if "anomaly" not in feat.columns:
        return pd.DataFrame(columns=["start","end","duration_s","severity"])
    df = feat.reset_index().rename(columns={"index":"ts"}) if "index" in feat.columns else feat.reset_index()
    df = df.sort_values("ts")
    df["anomaly"] = df["anomaly"].astype(int)

    groups = []
    in_run = False
    start = None
    acc_score = 0.0

    for i, row in df.iterrows():
        contrib = float(abs(row.get("z_quote_imbalance",0)) + max(0.0, row.get("z_spread_vol",0)) + max(0.0, row.get("z_spread",0)))
        if row["anomaly"] == 1 and not in_run:
            in_run = True
            start = row["ts"]
            acc_score = contrib
        elif row["anomaly"] == 1 and in_run:
            acc_score += contrib
        elif row["anomaly"] == 0 and in_run:
            end = df.loc[i-1, "ts"]
            duration = (end - start).total_seconds()
            groups.append((start, end, duration, acc_score))
            in_run = False

    if in_run:
        end = df.iloc[-1]["ts"]
        duration = (end - start).total_seconds()
        groups.append((start, end, duration, acc_score))

    aw = pd.DataFrame(groups, columns=["start","end","duration_s","severity"])
    return aw.sort_values(["severity","duration_s"], ascending=[False, False]).reset_index(drop=True)


# ===== Auto-Tune helpers =====
def anomaly_windows_from_series(ts: pd.Series, y: np.ndarray):
    out = []
    if len(y)==0:
        return out
    in_run = False
    start = None
    for i in range(len(y)):
        if y[i]==1 and not in_run:
            in_run = True
            start = ts.iloc[i]
        elif (y[i]==0 or i==len(y)-1) and in_run:
            end = ts.iloc[i] if y[i]==0 else ts.iloc[i]
            out.append((start, end))
            in_run = False
    return out

def windows_f1(y_true: np.ndarray, y_pred: np.ndarray, ts: pd.Series, iou_thresh: float=0.1) -> float:
    T = anomaly_windows_from_series(ts, y_true)
    P = anomaly_windows_from_series(ts, y_pred)
    if len(P)==0 and len(T)==0:
        return 1.0
    if len(P)==0 or len(T)==0:
        return 0.0
    matched_T = set()
    tp = 0
    for ps, pe in P:
        p_start, p_end = pd.to_datetime(ps), pd.to_datetime(pe)
        for j,(ts_, te_) in enumerate(T):
            if j in matched_T: 
                continue
            t_start, t_end = pd.to_datetime(ts_), pd.to_datetime(te_)
            inter = max(pd.Timestamp.min, min(p_end, t_end)) - max(pd.Timestamp.min, max(p_start, t_start))
            inter_s = max(0.0, inter.total_seconds())
            union = (max(p_end, t_end) - min(p_start, t_start)).total_seconds()
            iou = (inter_s / union) if union>0 else 0.0
            if iou >= iou_thresh:
                tp += 1
                matched_T.add(j)
                break
    fp = len(P) - tp
    fn = len(T) - tp
    prec = tp / (tp + fp) if (tp+fp)>0 else 0.0
    rec = tp / (tp + fn) if (tp+fn)>0 else 0.0
    f1 = 2*prec*rec / (prec+rec) if (prec+rec)>0 else 0.0
    return f1

def k_distance_knee_eps(X: np.ndarray, min_samples: int):
    if not HAVE_KNEED or X.shape[0] < max(5, min_samples+1):
        return None
    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(X)
    dists, _ = nn.kneighbors(X)
    kth = np.sort(dists[:, -1])
    x = np.arange(len(kth))
    try:
        kl = KneeLocator(x, kth, S=1.0, curve='convex', direction='increasing')
        if kl.knee is None:
            return None
        return float(kth[int(kl.knee)])
    except Exception:
        return None

def tune_dbscan(X_train, X_val, y_val, ts_val, objective: str, max_trials: int, use_knee: bool):
    results = []
    min_samples_grid = sorted(set([8,10,12,15,20,25,30]))[:max_trials]
    eps_candidates = []
    if use_knee:
        for ms in min_samples_grid:
            knee = k_distance_knee_eps(X_val, ms)
            if knee:
                eps_candidates.extend([knee*0.7, knee*0.9, knee, knee*1.1, knee*1.3])
    if not eps_candidates:
        eps_candidates = list(np.linspace(0.2, 2.0, num=min(10, max_trials)))
    tried = 0
    for ms in min_samples_grid:
        for e in eps_candidates:
            if tried >= max_trials:
                break
            db = DBSCAN(eps=float(e), min_samples=int(ms))
            lbl = db.fit_predict(X_val)
            y_pred = (lbl == -1).astype(int)
            if "Window" in objective:
                score = windows_f1(y_val, y_pred, ts_val, iou_thresh=0.1)
            else:
                p, r, f, _ = precision_recall_fscore_support(y_val, y_pred, average="binary", zero_division=0)
                score = f
            results.append({"model":"DBSCAN","eps":float(e),"min_samples":int(ms),"score":float(score)})
            tried += 1
        if tried >= max_trials:
            break
    best = max(results, key=lambda d: d["score"]) if results else {"eps":1.0,"min_samples":12,"score":0.0}
    return {"results": results, "best": best}

def tune_if(X_train, X_val, y_val, ts_val, objective: str, max_trials: int):
    results = []
    cont_grid = list(np.linspace(0.005, 0.15, num=min(12, max_trials)))
    for c in cont_grid[:max_trials]:
        iso = IsolationForest(n_estimators=300, contamination=float(c), random_state=42)
        iso.fit(X_train)
        pred = (iso.predict(X_val) == -1).astype(int)
        if "Window" in objective:
            score = windows_f1(y_val, pred, ts_val, iou_thresh=0.1)
        else:
            p, r, f, _ = precision_recall_fscore_support(y_val, pred, average="binary", zero_division=0)
            score = f
        results.append({"model":"IF","contamination":float(c),"score":float(score)})
    best = max(results, key=lambda d: d["score"]) if results else {"contamination":0.05,"score":0.0}
    return {"results": results, "best": best}

def tune_rf(X_train, y_train, X_val, y_val, objective: str, max_trials: int):
    results = []
    configs = []
    depths = [None, 5, 10, 20]
    estimators = [200, 300, 500]
    for d in depths:
        for n in estimators:
            configs.append((n,d))
    configs = configs[:max_trials]
    best = {"n_estimators":300, "max_depth":None, "threshold":0.5, "score":0.0}
    for (n, d) in configs:
        rf = RandomForestClassifier(n_estimators=n, max_depth=d, class_weight="balanced_subsample", random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        proba = rf.predict_proba(X_val)[:,1]
        thresholds = np.linspace(0.05, 0.95, 19)
        for t in thresholds:
            pred = (proba >= t).astype(int)
            if "AP" in objective:
                score = average_precision_score(y_val, proba)
            elif "Window" in objective:
                score = windows_f1(y_val, pred, pd.Series(np.arange(len(y_val))), iou_thresh=0.1)
            else:
                p, r, f, _ = precision_recall_fscore_support(y_val, pred, average="binary", zero_division=0)
                score = f
            results.append({"model":"RF","n_estimators":n,"max_depth":d,"threshold":float(t),"score":float(score)})
            if score > best["score"]:
                best = {"n_estimators":n,"max_depth":d,"threshold":float(t),"score":float(score)}
    return {"results": results, "best": best}

def run_autotune(feat: pd.DataFrame, objective: str, target: str, max_trials: int, use_knee: bool, val_ratio: int):
    if "is_synthetic" not in feat.columns or feat["is_synthetic"].isna().all():
        st.error("Auto-Tune requires labels (is_synthetic).")
        return {}
    use_cols = ["z_spread", "z_spread_vol", "z_quote_imbalance", "z_mid_ret"]
    feat = feat.dropna()
    X = feat[use_cols].values
    y = feat["is_synthetic"].astype(int).values
    ts_idx = feat.index.to_series()

    n = len(feat)
    cut = int(n * (1 - val_ratio/100.0))
    cut = max(10, min(n-5, cut))
    X_train, X_val = X[:cut], X[cut:]
    y_train, y_val = y[:cut], y[cut:]
    ts_val = ts_idx.iloc[cut:]

    out = {"target": target, "objective": objective, "val_len": len(y_val)}
    if target == "DBSCAN":
        out.update(tune_dbscan(X_train, X_val, y_val, ts_val, objective, max_trials, use_knee))
    elif target == "IsolationForest":
        out.update(tune_if(X_train, X_val, y_val, ts_val, objective, max_trials))
    elif target == "RandomForest":
        out.update(tune_rf(X_train, y_train, X_val, y_val, objective, max_trials))
    else:  # Ensemble: tune DBSCAN and IF separately, score union
        dbr = tune_dbscan(X_train, X_val, y_val, ts_val, objective, max_trials, use_knee)
        ifr = tune_if(X_train, X_val, y_val, ts_val, objective, max_trials)
        db_best = dbr["best"]
        if_best = ifr["best"]
        db_pred = detect_dbscan(X_val, db_best["eps"], db_best["min_samples"])
        iso = IsolationForest(n_estimators=300, contamination=if_best["contamination"], random_state=42).fit(X_train)
        if_pred = (iso.predict(X_val) == -1).astype(int)
        union_pred = ((db_pred + if_pred) >= 1).astype(int)
        if "Window" in objective:
            score = windows_f1(y_val, union_pred, ts_val, iou_thresh=0.1)
        else:
            p, r, f, _ = precision_recall_fscore_support(y_val, union_pred, average="binary", zero_division=0)
            score = f
        out.update({"results": dbr["results"] + ifr["results"], "best": {"dbscan": db_best, "if": if_best, "union_score": float(score)}})
    return out

# ===== Snapshot helpers =====
def top_of_book_snapshot(df_l2: pd.DataFrame, ts, levels: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    g = df_l2[df_l2["ts"]==ts]
    bids = g[g["side"]=="bid"].sort_values("price", ascending=False).head(levels).copy()
    asks = g[g["side"]=="ask"].sort_values("price", ascending=True).head(levels).copy()
    return bids, asks

def plot_snapshot(bids: pd.DataFrame, asks: pd.DataFrame, title: str):
    # Horizontal bars by price (y) with size as x
    col1, col2 = st.columns(2)
    with col1:
        if not bids.empty:
            fig_b = px.bar(bids.sort_values("price"), x="size", y="price", orientation="h", title=f"{title} — Bids (Top-N)")
            fig_b.update_layout(height=360, margin=dict(l=10,r=10,b=10,t=40))
            st.plotly_chart(fig_b, use_container_width=True)
        else:
            st.info("No bid data for this timestamp.")
    with col2:
        if not asks.empty:
            fig_a = px.bar(asks.sort_values("price"), x="size", y="price", orientation="h", title=f"{title} — Asks (Top-N)")
            fig_a.update_layout(height=360, margin=dict(l=10,r=10,b=10,t=40))
            st.plotly_chart(fig_a, use_container_width=True)
        else:
            st.info("No ask data for this timestamp.")

# ===== Data acquisition =====
@st.cache_data(show_spinner=False)
def get_data(data_source: str, **kwargs) -> pd.DataFrame:
    if data_source == "Synthetic demo":
        return gen_synthetic_l2(**kwargs)
    elif data_source == "CSV upload":
        df = load_from_csv()
        return df if df is not None else pd.DataFrame()
    else:
        return load_from_db(**kwargs)

# ===== Main =====
auto = (data_source == "Synthetic demo")
go_run = run_btn or auto

if go_run:
    if data_source == "Synthetic demo":
        df_l2 = get_data(
            data_source,
            ticker=ticker, minutes=minutes, freq_ms=freq_ms_val, levels=levels,
            inject=inject, inject_start_min=inject_start_min, inject_len_min=inject_len_min,
            burst_rate=burst_rate, side_bias=side_bias
        )
    elif data_source == "CSV upload":
        df_l2 = get_data(data_source)
        if df_l2.empty:
            st.stop()
    else:
        if not (db_url and table):
            st.error("Provide DB URL and table for PostgreSQL mode.")
            st.stop()
        df_l2 = get_data(
            data_source,
            url=db_url, table=table, ts_col=ts_col, side_col=side_col, price_col=price_col,
            size_col=size_col, level_col=level_col, label_col=label_col
        )

    # Show sample
    with st.container():
        st.markdown("### Sample of L2 rows")
        st.dataframe(df_l2.head(20), use_container_width=True, hide_index=True)

    # Run detection
    feat, pred, rf_model = run_pipeline(
        df_l2, win=win, levels_for_imb=levels, imb_mode=imb_mode, bps_window=bps_window,
        model_choice=model_choice, contamination=contamination, eps=eps, min_samples=min_samples
    )

    # Metrics
    total_pts = len(feat)
    anom_ct = int(feat["anomaly"].sum())
    rate = (anom_ct / total_pts * 100.0) if total_pts else 0.0
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-label">Data Points</div><div class="metric-value">{:,}</div></div>'.format(total_pts), unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-label">Anomalies</div><div class="metric-value">{:,}</div></div>'.format(anom_ct), unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-label">Anomaly Rate</div><div class="metric-value">{:.2f}%</div></div>'.format(rate), unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Detector</div><div class="metric-value">{model_choice}</div></div>', unsafe_allow_html=True)

    # If labels exist, show evaluation
    if "is_synthetic" in feat.columns and not feat["is_synthetic"].isna().all():
        y_true = feat["is_synthetic"].fillna(0).astype(int).values
        y_pred = feat["anomaly"].astype(int).values
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        cm = confusion_matrix(y_true, y_pred)
        st.markdown("#### Evaluation vs Labels")
        st.write(f"Precision: **{p:.3f}**, Recall: **{r:.3f}**, F1: **{f:.3f}**")
        st.dataframe(pd.DataFrame(cm, index=["True 0","True 1"], columns=["Pred 0","Pred 1"]), use_container_width=True)

    # ===== Visuals Tabs =====
    tabs = st.tabs(["Spread & Anomalies", "Quote Imbalance", "Mid Return", "Order Book Heatmap", "Anomaly Timeline", "Snapshots (Before vs During)", "Feature Importance", "Auto-Tune Results"])

    # Spread with anomalies
    plot_df = feat.reset_index().rename(columns={"index":"ts"}) if "index" in feat.columns else feat.reset_index()
    if "ts" not in plot_df.columns:
        plot_df = plot_df.rename(columns={"level_0":"ts"})
    plot_df["anomaly_flag"] = np.where(plot_df["anomaly"]==1, "Anomaly", "Normal")

    with tabs[0]:
        fig_spread = go.Figure()
        fig_spread.add_trace(go.Scatter(x=plot_df["ts"], y=plot_df["spread"], name="Spread"))
        fig_spread.add_trace(go.Scatter(
            x=plot_df.loc[plot_df["anomaly"]==1,"ts"],
            y=plot_df.loc[plot_df["anomaly"]==1,"spread"],
            mode="markers",
            name="Anomaly",
            marker=dict(size=8)
        ))
        fig_spread.update_layout(title="Best-Bid/Ask Spread vs Anomalies", height=360, margin=dict(l=10,r=10,b=10,t=40))
        st.plotly_chart(fig_spread, use_container_width=True)

    with tabs[1]:
        fig_qi = px.line(plot_df, x="ts", y="quote_imbalance", title=f"Quote Imbalance ({'Top-N levels' if imb_mode=='Top-N levels' else f'±{bps_window} bps'})")
        fig_qi.update_layout(height=320, margin=dict(l=10,r=10,b=10,t=40))
        st.plotly_chart(fig_qi, use_container_width=True)

    with tabs[2]:
        fig_ret = px.line(plot_df, x="ts", y="mid_ret", title="Mid Return")
        fig_ret.update_layout(height=320, margin=dict(l=10,r=10,b=10,t=40))
        st.plotly_chart(fig_ret, use_container_width=True)

    with tabs[3]:
        st.markdown("#### Live Order Book Heatmap")
        colA, colB = st.columns(2)
        bid_mat, bid_levels, times = build_heatmap(df_l2, side="bid", levels=levels, normalize_side=normalize_side, log_scale=log_scale)
        ask_mat, ask_levels, times2 = build_heatmap(df_l2, side="ask", levels=levels, normalize_side=normalize_side, log_scale=log_scale)

        with colA:
            fig_bid = px.imshow(
                bid_mat.values[::-1, :],
                x=times, y=list(reversed(bid_levels)),
                aspect="auto", origin="upper", labels=dict(x="Time", y="Bid Level (1=best)", color="Size" + (" (log1p)" if log_scale else ""))
            )
            fig_bid.update_layout(title="Bid Heatmap", height=420, margin=dict(l=10,r=10,b=10,t=40))
            st.plotly_chart(fig_bid, use_container_width=True)

        with colB:
            fig_ask = px.imshow(
                ask_mat.values[::-1, :],
                x=times2, y=list(reversed(ask_levels)),
                aspect="auto", origin="upper", labels=dict(x="Time", y="Ask Level (1=best)", color="Size" + (" (log1p)" if log_scale else ""))
            )
            fig_ask.update_layout(title="Ask Heatmap", height=420, margin=dict(l=10,r=10,b=10,t=40))
            st.plotly_chart(fig_ask, use_container_width=True)

        st.caption("Tip: Enable per-timestamp normalization to highlight *relative* stacking vs absolute volume.")

    with tabs[4]:
        st.markdown("#### Micro-Timeline of Flagged Windows")
        aw = anomaly_windows(feat)
        if aw.empty:
            st.info("No anomaly windows found.")
        else:
            st.dataframe(aw, use_container_width=True, hide_index=True)
            tl = aw.copy()
            tl["label"] = "Anomaly"
            fig_tl = px.timeline(tl, x_start="start", x_end="end", y="label", color="severity", title="Anomaly Windows Timeline")
            fig_tl.update_yaxes(showticklabels=False)
            fig_tl.update_layout(height=240, margin=dict(l=10,r=10,b=10,t=40))
            st.plotly_chart(fig_tl, use_container_width=True)

    with tabs[5]:
        st.markdown("#### Before vs During Snapshot (Top-N Levels)")
        # Defaults: pick a 'normal' ts (no anomaly) and a 'during' ts (first anomaly ts)
        normal_ts = plot_df.loc[plot_df["anomaly"]==0, "ts"]
        during_ts = plot_df.loc[plot_df["anomaly"]==1, "ts"]
        sel_normal = st.selectbox("Select 'Before' timestamp", options=list(normal_ts) if len(normal_ts)>0 else list(plot_df["ts"]), index=0 if len(normal_ts)>0 else 0, key="snap_before")
        sel_during = st.selectbox("Select 'During' timestamp", options=list(during_ts) if len(during_ts)>0 else list(plot_df["ts"]), index=0 if len(during_ts)>0 else 0, key="snap_during")

        st.markdown("**Before (Normal)**")
        bids_b, asks_b = top_of_book_snapshot(df_l2, sel_normal, levels=levels)
        plot_snapshot(bids_b, asks_b, "Before")

        st.markdown("**During (Anomaly)**")
        bids_d, asks_d = top_of_book_snapshot(df_l2, sel_during, levels=levels)
        plot_snapshot(bids_d, asks_d, "During")

    with tabs[6]:
        st.markdown("#### Feature Importance (RandomForest)")
if model_choice.startswith("RandomForest") and rf_model is not None:
    feats = ["z_spread", "z_spread_vol", "z_quote_imbalance", "z_mid_ret"]
    importances = rf_model.feature_importances_
    imp_df = pd.DataFrame({"feature": feats, "importance": importances}).sort_values("importance", ascending=False)
    fig_imp = px.bar(imp_df, x="importance", y="feature", orientation="h", title="Feature Importances (RandomForest)")
    fig_imp.update_layout(height=360, margin=dict(l=10,r=10,b=10,t=40))
    st.plotly_chart(fig_imp, use_container_width=True)
    st.dataframe(imp_df, use_container_width=True, hide_index=True)
else:
    st.info("Feature importance is available when using **RandomForest (needs labels)** and labels are present.")


with tabs[7]:
    st.markdown("#### Auto-Tune Results")
    if 'run_tune' in locals() and run_tune:
        out = run_autotune(feat, objective, tune_target, max_trials, use_knee, val_ratio)
        if out:
            st.write("**Best:**", out.get("best", {}))
            if "results" in out and out["results"]:
                res_df = pd.DataFrame(out["results"]).sort_values("score", ascending=False)
                st.dataframe(res_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download tuning results CSV",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="autotune_results.csv",
                    mime="text/csv"
                )
    else:
        st.info("Use the **Auto-Tune (Beta)** panel in the sidebar to run a tuning sweep (requires labels).")
