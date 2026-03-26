"""FastAPI application for electricity demand forecasting.

Inference pipeline (per request)
---------------------------------
1. Build a per-consumer wide DataFrame from the request history.
2. Reconstruct features using the pre-fitted scaler from the saved artifact.
3. Run Stage-1 LightGBM inference → apply consumer×month blend.
4. Compute Stage-1 residuals → run Stage-2 LSTM correction.
5. Decode log-compressed predictions back to kWh and return.

Saved artifact (models/electricity_demand_forecast_model.joblib) must contain:
    lgb_model      : lightgbm.Booster
    lstm_model     : MultiStepLSTM  (fully instantiated, ready for .eval())
    scaler         : sklearn.preprocessing.StandardScaler
    consumer_to_idx: dict[str, int]
    feat_cols      : list[str]

Optional keys (used when present, gracefully degraded otherwise):
    scale_map            : pd.Series  — index=CONSUMER_ID, values=median day_usage
    train_global_median  : float
    consumer_month_median: pd.Series  — MultiIndex (CONSUMER_ID, month)
    consumer_median_global: dict[str, float]
    global_median_val    : float

SEQ, HORIZON, BLEND_ALPHA are read from config.json via the predictor module.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the app directory is on sys.path regardless of where uvicorn is launched
sys.path.insert(0, str(Path(__file__).parent))

from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException

from predictor import MultiStepLSTM, _apply_blend
from schema import DailyForecast, PredictRequest, PredictResponse

import predictor as _predictor_mod

# ── Constants ──────────────────────────────────────────────────────────────────

MODEL_PATH = Path(__file__).parent.parent / "models" / "electricity_demand_forecast_model.joblib"

# ── Global model state (populated at startup) ──────────────────────────────────

_artifacts: dict[str, Any] = {}


# ── Startup / shutdown ─────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # The artifact may have been pickled while predictor ran as __main__ or
    # __mp_main__.  Inject MultiStepLSTM onto whichever module holds that name
    # so pickle's find_class() can resolve it, regardless of uvicorn's process model.
    for _alias in ("__main__", "__mp_main__"):
        _mod = sys.modules.get(_alias)
        if _mod is not None and not hasattr(_mod, "MultiStepLSTM"):
            _mod.MultiStepLSTM = _predictor_mod.MultiStepLSTM

    artifact = joblib.load(MODEL_PATH)

    model: MultiStepLSTM = artifact["lstm_model"]
    model.eval()

    _artifacts.update(
        lgb_model             = artifact["lgb_model"],
        lstm_model            = model,
        scaler                = artifact["scaler"],
        consumer_to_idx       = artifact["consumer_to_idx"],
        feat_cols             = artifact["feat_cols"],
        # Optional — present in richer artifacts, None otherwise
        scale_map             = artifact.get("scale_map"),
        train_global_median   = artifact.get("train_global_median", 1.0),
        consumer_month_median = artifact.get("consumer_month_median"),
        consumer_median_global= artifact.get("consumer_median_global"),
        global_median_val     = artifact.get("global_median_val", 0.0),
        # Hyperparameters come from config.json via the predictor module
        SEQ                   = _predictor_mod.SEQ,
        HORIZON               = _predictor_mod.HORIZON,
        BLEND_ALPHA           = _predictor_mod.BLEND_ALPHA,
    )
    yield
    _artifacts.clear()


app = FastAPI(
    title       = "Electricity Demand Forecasting",
    description = "2-stage LightGBM + LSTM residual correction for 370 consumers",
    version     = "1.0.0",
    lifespan    = lifespan,
)


# ── Feature engineering for a single consumer at inference time ────────────────

def _build_inference_features(
    consumer_id: str,
    history: pd.DataFrame,  # columns: date, day_usage  (sorted ascending)
) -> pd.DataFrame:
    """Replicate predictor.preprocess() for one consumer without refitting."""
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


# ── POST /predict ──────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Forecast electricity demand for one consumer.

    The caller must supply at least 365 days of history so the year-ago lag
    feature (y_lag364) is available for the last context window fed to both
    models.
    """
    if not _artifacts:
        raise HTTPException(status_code=503, detail="Models not loaded")

    SEQ    : int   = _artifacts["SEQ"]
    HORIZON: int   = _artifacts["HORIZON"]
    horizon: int   = min(request.horizon, HORIZON)

    # ── 1. Build history DataFrame ─────────────────────────────────────────────
    history_df = (
        pd.DataFrame([{"date": r.date, "day_usage": r.day_usage} for r in request.history])
        .sort_values("date")
        .reset_index(drop=True)
    )

    if len(history_df) < 365 + SEQ:
        raise HTTPException(
            status_code=422,
            detail=f"Need at least {365 + SEQ} history rows; got {len(history_df)}",
        )

    # ── 2. Feature engineering ─────────────────────────────────────────────────
    feat_df = _build_inference_features(request.consumer_id, history_df)

    if len(feat_df) < SEQ:
        raise HTTPException(
            status_code=422,
            detail="Not enough non-NaN feature rows after warm-up period",
        )

    # ── 3. Stage-1 LightGBM inference ─────────────────────────────────────────
    feat_cols    : list[str]  = _artifacts["feat_cols"]
    lgb_feat_cols             = feat_cols + ["cid"]
    lgb_model    : lgb.Booster = _artifacts["lgb_model"]

    feat_df["yhat_lgbm"] = lgb_model.predict(feat_df[lgb_feat_cols])

    # ── 4. Apply consumer×month blend (skipped if blend stats not in artifact) ──
    if _artifacts["consumer_month_median"] is not None:
        _predictor_mod.consumer_month_median  = _artifacts["consumer_month_median"]
        _predictor_mod.consumer_median_global = _artifacts["consumer_median_global"]
        _predictor_mod.global_median_val      = _artifacts["global_median_val"]
        _predictor_mod.BLEND_ALPHA            = _artifacts["BLEND_ALPHA"]
        feat_df = _apply_blend(feat_df)
    else:
        feat_df["yhat_lgbm_blend"] = feat_df["yhat_lgbm"]

    # ── 5. Stage-2 LSTM residual correction ───────────────────────────────────
    lstm_model: MultiStepLSTM = _artifacts["lstm_model"]

    # Take the last SEQ rows as the context window
    context      = feat_df.tail(SEQ)
    arr_ytgt     = context["y_tgt"].values.astype("float32")
    arr_exog     = context[feat_cols].values.astype("float32")
    x_seq        = np.concatenate(
        [arr_ytgt.reshape(-1, 1), arr_exog], axis=1
    )  # (SEQ, 1 + len(feat_cols))

    x_tensor = torch.from_numpy(x_seq).unsqueeze(0)  # (1, SEQ, features)

    with torch.no_grad():
        residuals = lstm_model(x_tensor).squeeze(0).numpy()  # (HORIZON,)

    # Blended Stage-1 prediction for the last context day (used as anchor)
    last_blend_ytgt = float(feat_df["yhat_lgbm_blend"].iloc[-1])

    # Decode: y_corrected = blend_prediction + residual; then expm1 * scale_c
    scale_c = float(feat_df["scale_c"].iloc[-1])
    last_date = pd.Timestamp(feat_df["date"].iloc[-1])

    forecasts: list[DailyForecast] = []
    for step in range(horizon):
        forecast_date     = (last_date + timedelta(days=step + 1)).date()
        y_corrected       = last_blend_ytgt + float(residuals[step])
        predicted_kWh     = float(np.expm1(y_corrected) * scale_c)
        predicted_kWh     = max(predicted_kWh, 0.0)  # clamp negatives
        forecasts.append(DailyForecast(date=forecast_date, predicted_usage=predicted_kWh))

    return PredictResponse(consumer_id=request.consumer_id, forecasts=forecasts)
