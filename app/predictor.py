"""Electricity demand forecasting — feature engineering, LightGBM Stage-1,
and LSTM Stage-2 residual correction.

All tuneable hyperparameters are read from ``config.json`` at the project root
(one directory above this file).  Edit that file; do not hard-code values here.
"""
from __future__ import annotations

import copy
import json
import sys
import warnings
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from fastapi import HTTPException

# ── Load config ────────────────────────────────────────────────────────────────

_CONFIG_PATH = Path(__file__).parent.parent / "config.json"
with open(_CONFIG_PATH) as _f:
    _cfg = json.load(_f)

# ── Constants derived from config ──────────────────────────────────────────────

RAW_PATH   = Path(_cfg["raw_path"])

TRAIN_END  = pd.Timestamp(_cfg["split"]["train_end"])
VAL_END    = pd.Timestamp(_cfg["split"]["val_end"])
GAP_DAYS   = int(_cfg["split"]["gap_days"])

SEQ            = int(_cfg["lstm"]["seq"])
HIDDEN         = int(_cfg["lstm"]["hidden"])
NUM_LAYERS     = int(_cfg["lstm"]["num_layers"])
DROPOUT        = float(_cfg["lstm"]["dropout"])
GRAD_CLIP_NORM = float(_cfg["lstm"]["grad_clip_norm"])
HORIZON        = int(_cfg["lstm"]["horizon"])

BLEND_ALPHA = float(_cfg["blend"]["alpha"])

STAGE2_DEGRADE_THRESH_PCT = float(_cfg["stage2"]["degrade_thresh_pct"])

CAL_N_DAYS    = int(_cfg["training"]["cal_n_days"])
LSTM_EPOCHS   = int(_cfg["training"]["lstm_epochs"])
PATIENCE      = int(_cfg["training"]["patience"])
BATCH_SIZE_TR = int(_cfg["training"]["batch_size_tr"])
BATCH_SIZE_VA = int(_cfg["training"]["batch_size_va"])
LR            = float(_cfg["training"]["lr"])

TWO_PHASE_TRAINING          = bool(_cfg["two_phase"]["enabled"])
TWO_PHASE_FINETUNE_EPOCHS   = int(_cfg["two_phase"]["finetune_epochs"])
TWO_PHASE_FINETUNE_LR_RATIO = float(_cfg["two_phase"]["finetune_lr_ratio"])

SEED = int(_cfg["seed"])
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Module-level blend globals (populated by training / injected by main.py) ───

consumer_month_median:  pd.Series | None = None
consumer_median_global: dict | None      = None
global_median_val:      float            = 0.0

# ── Artifacts loaded at startup (injected by main.py's lifespan handler) ──────

_artifacts: dict = {}

# ──────────────────────────────────────────────────────────────────────────────

def load_daily(path=RAW_PATH):
    """Load 15-min interval data and resample to daily sums.

    Design note: We sum (not mean) intraday 15-min readings to get daily
    energy aggregates.  .resample('D').sum() only touches observations whose
    timestamp falls within each calendar day — no future-day leakage.
    """
    raw = pd.read_csv(
        path,
        sep=";",
        index_col=0,
        parse_dates=True,
        decimal=",",
        low_memory=False,
    )
    raw.index.name = "timestamp"
    raw = raw.sort_index()

    # 15-min → daily sums; min_count=1 returns NaN (not 0) for days with no
    # readings, so genuine gaps are not confused with true zero-consumption days.
    daily = raw.resample("D").sum(min_count=1)

    consumers = [c for c in daily.columns if c.startswith("MT_")]
    daily = daily[consumers].copy()

    print(f"Raw (15-min): {raw.shape}  →  daily: {daily.shape}")
    print(f"Date range : {daily.index[0].date()} → {daily.index[-1].date()}")
    print(f"Consumers  : {len(consumers)}")
    return daily, consumers

def preprocess(daily_df, consumers):
    """Melt wide → long and build strictly causal features.

    LEAKAGE PREVENTION
    ------------------
    * scale_c (per-consumer median) is computed from training rows only.
    * scale_c fillna uses training-only global median (no val/test leakage).
    * All lag/rolling features call .shift(1) before any window operation,
      so the feature at time t depends only on observations ≤ t-1.
    * StandardScaler is fitted on training rows only, then applied globally.
    """
    # Wide → long: one row per (consumer, date)
    long = (
        daily_df
        .reset_index()
        .melt(id_vars="timestamp", var_name="CONSUMER_ID", value_name="day_usage")
        .rename(columns={"timestamp": "date"})
    )
    long["date"] = pd.to_datetime(long["date"])

    # Integer consumer index (for potential embedding downstream)
    consumer_list = sorted(long["CONSUMER_ID"].unique())
    consumer_to_idx = {c: i for i, c in enumerate(consumer_list)}
    long["cid"] = long["CONSUMER_ID"].map(consumer_to_idx).astype("int32")

    long = long.sort_values(["CONSUMER_ID", "date"]).reset_index(drop=True)

    # ── Calendar features (circular encoding) ─────────────────────────────────
    long["t_idx"]      = (long["date"] - long["date"].min()).dt.days.astype("int32")
    dow                = long["date"].dt.dayofweek        # 0=Mon … 6=Sun
    woy                = long["date"].dt.isocalendar().week.astype(int)

    long["dow_sin"]    = np.sin(2 * np.pi * dow / 7)
    long["dow_cos"]    = np.cos(2 * np.pi * dow / 7)
    long["woy_sin"]    = np.sin(2 * np.pi * woy / 52)
    long["woy_cos"]    = np.cos(2 * np.pi * woy / 52)
    long["month_sin"]  = np.sin(2 * np.pi * long["date"].dt.month / 12)
    long["month_cos"]  = np.cos(2 * np.pi * long["date"].dt.month / 12)
    long["is_weekend"] = (dow >= 5).astype("float32")

    # ── Per-consumer scaling (fit on training data only) ──────────────────────
    # LEAKAGE CHECK: scale_map and fallback median both use only rows where
    # date <= TRAIN_END — no val/test data touches this computation.
    tr_mask   = long["date"] <= TRAIN_END
    scale_map = (
        long.loc[tr_mask]
        .groupby("CONSUMER_ID")["day_usage"]
        .median()
    )
    train_global_median = float(long.loc[tr_mask, "day_usage"].median())  # train-only fallback
    long["scale_c"] = (
        long["CONSUMER_ID"].map(scale_map)
        .fillna(train_global_median)   # FIX: was long["day_usage"].median() (leaked val/test)
        .clip(lower=1.0)
    )

    # ── Consumer size feature (log scale) ─────────────────────────────────────
    long["log_scale_c"] = np.log1p(long["scale_c"])

    # ── Log-compressed target ─────────────────────────────────────────────────
    long["y_tgt"] = np.log1p(long["day_usage"] / long["scale_c"]).clip(upper=np.log1p(5000))

    # ── Lag & rolling features ─────────────────────────────────────────────────
    # LEAKAGE CHECK: shift(1) makes the rolling window end at t-1; the lag
    # features also only see strictly past values.
    grp = long.groupby("CONSUMER_ID")["y_tgt"]

    for lag in [1, 7, 14, 28, 364]:   # 364-day lag captures year-over-year seasonality
        long[f"y_lag{lag}"] = grp.shift(lag)

    for window in [7, 14, 28]:
        long[f"y_roll{window}_mean"] = grp.transform(
            lambda x, w=window: x.shift(1).rolling(w, min_periods=1).mean()
        )
        long[f"y_roll{window}_std"] = grp.transform(
            lambda x, w=window: x.shift(1).rolling(w, min_periods=1).std().fillna(0)
        )

    feat_cols = [
        "dow_sin", "dow_cos", "woy_sin", "woy_cos",
        "month_sin", "month_cos", "is_weekend", "t_idx",
        "log_scale_c",
        "y_lag1", "y_lag7", "y_lag14", "y_lag28", "y_lag364",
        "y_roll7_mean", "y_roll7_std",
        "y_roll14_mean", "y_roll14_std",
        "y_roll28_mean", "y_roll28_std",
    ]

    # Drop rows where any feature is NaN (first 364 days per consumer due to y_lag364)
    features_df = long.dropna(subset=feat_cols).copy()

    # ── StandardScaler fitted on training partition only ──────────────────────
    scaler  = StandardScaler()
    tr_idx  = features_df["date"] <= TRAIN_END
    features_df[feat_cols] = scaler.fit(
        features_df.loc[tr_idx, feat_cols]
    ).transform(features_df[feat_cols])

    features_df.attrs["feat_cols"]        = feat_cols
    features_df.attrs["scaler"]           = scaler
    features_df.attrs["consumer_to_idx"]  = consumer_to_idx

    print(f"features_df : {features_df.shape}")
    print(f"feat_cols   : {feat_cols}")
    print(f"Date range  : {features_df['date'].min().date()} → {features_df['date'].max().date()}")
    return features_df


def _apply_blend(df):
    d = df.copy()
    d["_month"] = d["date"].dt.month
    lkp = (
        consumer_month_median
        .reset_index()
        .rename(columns={"y_tgt": "_yhat_cmm"})
    )
    d = d.merge(lkp, on=["CONSUMER_ID", "_month"], how="left")
    mask = d["_yhat_cmm"].isna()
    d.loc[mask, "_yhat_cmm"] = d.loc[mask, "CONSUMER_ID"].map(consumer_median_global)
    d.loc[d["_yhat_cmm"].isna(), "_yhat_cmm"] = global_median_val
    # BLEND_ALPHA × LightGBM + (1 − BLEND_ALPHA) × consumer×month median
    d["yhat_lgbm_blend"] = (
        BLEND_ALPHA * d["yhat_lgbm"] + (1 - BLEND_ALPHA) * d["_yhat_cmm"]
    )
    return d.drop(columns=["_month", "_yhat_cmm"])

class MultiStepLSTM(nn.Module):
    """2-layer LSTM that predicts the next HORIZON residual corrections.

    Input  x : (batch, SEQ, 1 + len(feat_cols))  — y_tgt channel + exog
    Output   : (batch, HORIZON)                   — residual for each step
    Auxiliary: (batch,)                           — mean of first min(4,H) steps
    """

    def __init__(
        self,
        input_size : int,
        hidden_size: int   = 32,
        horizon    : int   = 7,
        num_layers : int   = 2,
        dropout    : float = 0.2,
    ):
        super().__init__()
        self.horizon     = horizon
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.fc_main = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size, horizon),
        )
        self.fc_aux = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x, *, return_aux: bool = False):
        out, _  = self.lstm(x)
        h       = self.layer_norm(out[:, -1, :])
        y_main  = self.fc_main(h)                   # (batch, HORIZON)
        if not return_aux:
            return y_main
        y_aux = self.fc_aux(h).squeeze(-1)           # (batch,)
        return y_main, y_aux


class _ConsumerDailyDataset(Dataset):
    """Sliding-window dataset over (consumer, date) pairs.

    Each sample:
        x = [y_tgt channel ‖ exog features]  for SEQ past days
        y = resid_tgt                         for next HORIZON days

    LEAKAGE CHECK: context window [i : i+SEQ] covers only dates strictly
    before the target window [i+SEQ : i+SEQ+HORIZON] — no future data in x.
    """

    def __init__(self, df: pd.DataFrame):
        self.samples = []
        for cid, grp in df.sort_values(["cid", "date"]).groupby("cid"):
            grp = grp.reset_index(drop=True)
            n   = len(grp)
            if n < SEQ + HORIZON:
                continue
            scale     = max(float(grp["scale_c"].median()), 1.0)
            arr_ytgt  = grp["y_tgt"].values.astype("float32")
            arr_exog  = grp['feat_cols'].values.astype("float32")
            arr_resid = grp["resid_tgt"].fillna(0).values.astype("float32")
            arr_yraw  = grp["day_usage"].values.astype("float32")
            for i in range(n - SEQ - HORIZON + 1):
                xb   = np.concatenate(
                    [arr_ytgt[i : i+SEQ].reshape(-1, 1), arr_exog[i : i+SEQ]], axis=1
                )
                yb   = arr_resid[i+SEQ : i+SEQ+HORIZON]
                yraw = arr_yraw[i+SEQ : i+SEQ+HORIZON]
                self.samples.append((xb, yb, yraw, int(cid), scale))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        xb, yb, yraw, cid, scale = self.samples[idx]
        return (
            torch.from_numpy(xb),
            torch.from_numpy(yb),
            torch.from_numpy(yraw),
            torch.tensor(cid,   dtype=torch.long),
            torch.tensor(scale, dtype=torch.float32),
        )

_step_weight_cache: dict = {}

def train_multistep_lstm(
    model,
    dl_tr,
    dl_va          = None,
    *,
    main_loss_type : str   = "wmape",
    epochs         : int   = 100,
    lr             : float = 1e-3,
    device         : str   = "cpu",
    patience       : int   = 10,
    min_delta      : float = 1e-5,
    aux_lambda     : float = 0.2,
    aux_target     : str   = "mean4",
    w_start        : float = 1.0,
    w_end          : float = 0.8,
    rel_loss_eps   : float = 0.1,
    grad_clip_norm : float = 1.0,
    use_scheduler  : bool  = True,
    scheduler_factor  : float = 0.5,
    scheduler_patience: int   = 8,
):
    model = model.to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    if use_scheduler:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=scheduler_factor, patience=scheduler_patience
        )

    def _step_weights(H):
        key = (int(H), str(device), float(w_start), float(w_end))
        if key not in _step_weight_cache:
            w = torch.linspace(w_start, w_end, steps=H, device=device)
            _step_weight_cache[key] = w / (w.sum() + 1e-12)
        return _step_weight_cache[key]

    def _aux_target(yb):
        k = min(4, yb.shape[1])
        return yb[:, :k].mean(dim=1) if aux_target == "mean4" else yb[:, 0]

    best_val, best_state, no_improve = float("inf"), None, 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_buf = []
        for xb, yb, _, _, _ in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            ws = _step_weights(yb.shape[1])
            y_main, y_aux = model(xb, return_aux=True)
            if main_loss_type == "wmape":
                ae   = torch.abs(y_main - yb)
                # FIX: batch-level wMAPE — divide total error by total actual across batch
                # (was per-sample MAPE: .sum(1) / .sum(1) then .mean(), which
                #  over-weighted near-zero residuals after Stage-1 correction)
                loss = (ae * ws).sum() / ((torch.abs(yb) * ws).sum() + rel_loss_eps)
            else:
                lv   = (F.smooth_l1_loss(y_main, yb, beta=0.2, reduction="none") * ws).sum(1)
                loss = lv.mean()
            if aux_lambda > 0:
                loss = loss + aux_lambda * F.smooth_l1_loss(y_aux, _aux_target(yb), beta=0.2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            opt.step()
            tr_buf.append(loss.item())

        val_loss = float("nan")
        if dl_va is not None:
            model.eval()
            va_num, va_den = 0.0, 0.0
            with torch.no_grad():
                for xb, yb, _, _, _ in dl_va:
                    xb, yb = xb.to(device), yb.to(device)
                    ws = _step_weights(yb.shape[1])
                    ae = torch.abs(model(xb) - yb)
                    # FIX: accumulate numerator/denominator for true batch wMAPE
                    va_num += (ae * ws).sum().item()
                    va_den += (torch.abs(yb) * ws).sum().item()
            val_loss = va_num / (va_den + rel_loss_eps)
            if use_scheduler:
                sched.step(val_loss)
            if val_loss < best_val - min_delta:
                best_val, no_improve = val_loss, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"  Early stop @ epoch {epoch}")
                    break

        history.append({"epoch": epoch, "tr": np.mean(tr_buf), "va": val_loss})
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d}  tr={np.mean(tr_buf):.5f}  va={val_loss:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"history": history, "best_val": best_val}


# ── Inference helpers (used by main.py endpoints) ──────────────────────────────

def _build_inference_features(
    consumer_id: str,
    history: pd.DataFrame,  # columns: date, day_usage  (sorted ascending)
) -> pd.DataFrame:
    """Replicate preprocess() for one consumer without refitting."""
    feat_cols    : list[str]               = _artifacts["feat_cols"]
    scaler                                 = _artifacts["scaler"]
    scale_map    : pd.Series | None        = _artifacts["scale_map"]
    train_global_median: float             = _artifacts["train_global_median"]
    consumer_to_idx: dict[str, int]        = _artifacts["consumer_to_idx"]

    df = history.copy()
    df["date"]        = pd.to_datetime(df["date"])
    df["CONSUMER_ID"] = consumer_id
    df["cid"]         = consumer_to_idx.get(consumer_id, -1)

    # Calendar features
    df["t_idx"]      = (df["date"] - df["date"].min()).dt.days.astype("int32")
    dow              = df["date"].dt.dayofweek
    woy              = df["date"].dt.isocalendar().week.astype(int)

    df["dow_sin"]    = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"]    = np.cos(2 * np.pi * dow / 7)
    df["woy_sin"]    = np.sin(2 * np.pi * woy / 52)
    df["woy_cos"]    = np.cos(2 * np.pi * woy / 52)
    df["month_sin"]  = np.sin(2 * np.pi * df["date"].dt.month / 12)
    df["month_cos"]  = np.cos(2 * np.pi * df["date"].dt.month / 12)
    df["is_weekend"] = (dow >= 5).astype("float32")

    # Consumer scale — use pre-fitted scale_map when available; fall back to the
    # median of the supplied history so we never divide by zero.
    if scale_map is not None and consumer_id in scale_map.index:
        scale_c = float(scale_map[consumer_id])
    else:
        scale_c = float(df["day_usage"].median()) if len(df) > 0 else train_global_median
    scale_c = max(scale_c, 1.0)
    df["scale_c"]     = scale_c
    df["log_scale_c"] = np.log1p(scale_c)

    # Log-compressed target
    df["y_tgt"] = np.log1p(df["day_usage"] / scale_c).clip(upper=np.log1p(5000))

    # Lag features (strictly causal — shift keeps t depending only on ≤ t-1)
    for lag in [1, 7, 14, 28, 364]:
        df[f"y_lag{lag}"] = df["y_tgt"].shift(lag)

    for window in [7, 14, 28]:
        shifted = df["y_tgt"].shift(1)
        df[f"y_roll{window}_mean"] = shifted.rolling(window, min_periods=1).mean()
        df[f"y_roll{window}_std"]  = shifted.rolling(window, min_periods=1).std().fillna(0)

    # Drop warm-up rows with NaN features (first 364 days)
    df = df.dropna(subset=feat_cols).copy()

    # Apply the pre-fitted scaler (do NOT refit — that would use future data)
    df[feat_cols] = scaler.transform(df[feat_cols])

    return df


def _run_inference(request):
    """Run steps 1–5 and return raw outputs for forecast assembly.

    Returns
    -------
    last_date       : pd.Timestamp  — date of the last context row
    last_blend_ytgt : float         — blended Stage-1 prediction for that row
    scale_c         : float         — consumer scale factor
    residuals       : np.ndarray    — LSTM residuals, shape (HORIZON,)
    horizon         : int           — effective forecast steps (≤ HORIZON)
    """
    if not _artifacts:
        raise HTTPException(status_code=503, detail="Models not loaded")

    SEQ         : int = _artifacts["SEQ"]
    HORIZON_MAX : int = _artifacts["HORIZON"]
    horizon     : int = min(request.horizon, HORIZON_MAX)

    # ── 1. Build history DataFrame ─────────────────────────────────────────────
    history_df = (
        pd.DataFrame([{"date": r.date, "day_usage": r.day_usage} for r in request.history])
        .sort_values("date")
        .reset_index(drop=True)
    )

    # ── 2. Feature engineering ─────────────────────────────────────────────────
    feat_df = _build_inference_features(request.consumer_id, history_df)

    if len(feat_df) < SEQ:
        raise HTTPException(
            status_code=422,
            detail="Not enough non-NaN feature rows after warm-up period",
        )

    # ── 3. Stage-1 LightGBM inference ─────────────────────────────────────────
    feat_cols     : list[str] = _artifacts["feat_cols"]
    lgb_feat_cols             = feat_cols + ["cid"]
    lgb_model                 = _artifacts["lgb_model"]
    feat_df["yhat_lgbm"]      = lgb_model.predict(feat_df[lgb_feat_cols])

    # ── 4. Apply consumer×month blend (skipped if blend stats not in artifact) ──
    if _artifacts["consumer_month_median"] is not None:
        global consumer_month_median, consumer_median_global, global_median_val, BLEND_ALPHA
        consumer_month_median  = _artifacts["consumer_month_median"]
        consumer_median_global = _artifacts["consumer_median_global"]
        global_median_val      = _artifacts["global_median_val"]
        BLEND_ALPHA            = _artifacts["BLEND_ALPHA"]
        feat_df = _apply_blend(feat_df)
    else:
        feat_df["yhat_lgbm_blend"] = feat_df["yhat_lgbm"]

    # ── 5. Stage-2 LSTM residual correction ───────────────────────────────────
    lstm_model: MultiStepLSTM = _artifacts["lstm_model"]

    context  = feat_df.tail(SEQ)
    arr_ytgt = context["y_tgt"].values.astype("float32")
    arr_exog = context[feat_cols].values.astype("float32")
    x_seq    = np.concatenate([arr_ytgt.reshape(-1, 1), arr_exog], axis=1)
    x_tensor = torch.from_numpy(x_seq).unsqueeze(0)

    with torch.no_grad():
        residuals = lstm_model(x_tensor).squeeze(0).numpy()  # (HORIZON,)

    last_blend_ytgt = float(feat_df["yhat_lgbm_blend"].iloc[-1])
    scale_c         = float(feat_df["scale_c"].iloc[-1])
    last_date       = pd.Timestamp(feat_df["date"].iloc[-1])

    return last_date, last_blend_ytgt, scale_c, residuals, horizon


def predict(request):
    """Forecast electricity demand for one consumer, returning a full response."""
    from schema import DailyForecast, PredictResponse

    last_date, last_blend_ytgt, scale_c, residuals, horizon = _run_inference(request)

    forecasts: list[DailyForecast] = []
    for step in range(horizon):
        forecast_date = (last_date + timedelta(days=step + 1)).date()
        y_corrected   = last_blend_ytgt + float(residuals[step])
        predicted_kWh = float(np.expm1(y_corrected) * scale_c)
        predicted_kWh = max(predicted_kWh, 0.0)
        forecasts.append(DailyForecast(date=forecast_date, predicted_usage=predicted_kWh))

    return PredictResponse(consumer_id=request.consumer_id, forecasts=forecasts)


async def stream_predict(request):
    """Async generator yielding one SSE line per forecast step."""
    last_date, last_blend_ytgt, scale_c, residuals, horizon = _run_inference(request)

    for step in range(horizon):
        forecast_date = (last_date + timedelta(days=step + 1)).date()
        y_corrected   = last_blend_ytgt + float(residuals[step])
        predicted_kWh = float(np.expm1(y_corrected) * scale_c)
        predicted_kWh = max(predicted_kWh, 0.0)
        yield f"data: {json.dumps({'date': str(forecast_date), 'predicted_usage': predicted_kWh})}\n\n"


# ── Notebook-only training block ───────────────────────────────────────────────
# This block runs when the file is executed directly (e.g., as a notebook cell).
# It is skipped on `import predictor` so main.py can import without side-effects.

if __name__ == "__main__":
    lgb_params = {
        "objective":         "regression",
        "num_leaves":        63,
        "learning_rate":     0.05,
        "feature_fraction":  0.8,
        "bagging_fraction":  0.8,
        "bagging_freq":      5,
        "min_child_samples": 20,
        "verbose":          -1,
        "seed":              SEED,
    }
    lgb_feat_cols = feat_cols + ["cid"]

    ds_lgb_tr = lgb.Dataset(
        train_df[lgb_feat_cols], train_df["y_tgt"],
        categorical_feature=["cid"], free_raw_data=False,
    )
    ds_lgb_va = lgb.Dataset(
        val_df[lgb_feat_cols], val_df["y_tgt"],
        categorical_feature=["cid"], free_raw_data=False,
        reference=ds_lgb_tr,
    )

    lgb_model = lgb.train(
        lgb_params,
        ds_lgb_tr,
        num_boost_round=500,
        valid_sets=[ds_lgb_va],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )
