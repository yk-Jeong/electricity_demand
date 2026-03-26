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
from pathlib import Path

import joblib
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from predictor import MultiStepLSTM, predict as _predict, stream_predict
from schema import PredictRequest, PredictResponse

import predictor as _predictor_mod

# ── Constants ──────────────────────────────────────────────────────────────────

MODEL_PATH = Path(__file__).parent.parent / "models" / "electricity_demand_forecast_model.joblib"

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

    _predictor_mod._artifacts.update(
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
    _predictor_mod._artifacts.clear()


app = FastAPI(
    title       = "Electricity Demand Forecasting",
    description = "2-stage LightGBM + LSTM residual correction for 370 consumers",
    version     = "1.0.0",
    lifespan    = lifespan,
)


# ── POST /predict ──────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(request: PredictRequest) -> PredictResponse:
    return _predict(request)


@app.post("/predict/stream")
async def predict_stream(request: PredictRequest):
    return StreamingResponse(stream_predict(request), media_type="text/event-stream")
