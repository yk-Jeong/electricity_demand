"""Pydantic v2 schemas for predictor.py public functions.

Public surface covered
----------------------
load_daily(path)               → LoadDailyResponse
preprocess(daily_df,consumers) → list[FeatureRow]  (documentation schema)
train_multistep_lstm(...)      → TrainResult
POST /predict                  → PredictRequest → PredictResponse
"""

from datetime import date
from pydantic import BaseModel, Field, model_validator
from app.predictor import SEQ


# ── /predict request / response ────────────────────────────────────────────────

class DailyRecord(BaseModel):
    """One calendar day of raw electricity consumption."""
    date: date
    day_usage: float = Field(..., ge=0.0, description="Daily energy sum in kWh")


class PredictRequest(BaseModel):
    """Forecast request for a single consumer.

    `history` must contain at least 365 rows so the y_lag364 feature can be
    computed for the last window fed to the models.
    """
    consumer_id: str = Field(..., examples=["MT_001"])
    history: list[DailyRecord] = Field(
        ...,
        min_length=365,
        description="Chronological daily usage history (oldest first)",
    )
    horizon: int = Field(
        default=7,
        ge=1,
        le=30,
        description="Number of future days to forecast",
    )

    @model_validator(mode="after")
    def _check_history_length(self) -> "PredictRequest":
        if len(self.history) < 365 + SEQ:
            raise ValueError(
                f"Need at least {365 + SEQ} history rows; got {len(self.history)}"
            )
        return self


class DailyForecast(BaseModel):
    """Predicted electricity usage for one future day."""
    date: date
    predicted_usage: float = Field(..., ge=0.0, description="Forecast in kWh")


class PredictResponse(BaseModel):
    """Forecast result for a single consumer."""
    consumer_id: str
    forecasts: list[DailyForecast]


# ── load_daily() ───────────────────────────────────────────────────────────────

class LoadDailyResponse(BaseModel):
    """Summary of what load_daily() loaded (the full DataFrame is not serialised)."""
    n_consumers: int
    n_days: int
    date_start: date
    date_end: date
    consumers: list[str]


# ── preprocess() feature row ───────────────────────────────────────────────────

class FeatureRow(BaseModel):
    """One row of the engineered feature DataFrame returned by preprocess().

    Used as a documentation / validation schema; preprocess() itself returns a
    raw pandas DataFrame.
    """
    consumer_id: str
    date: date
    y_tgt: float = Field(description="log1p(day_usage / scale_c) — compressed target")
    # Calendar features
    dow_sin: float
    dow_cos: float
    woy_sin: float
    woy_cos: float
    month_sin: float
    month_cos: float
    is_weekend: float
    t_idx: int
    # Consumer-size feature
    log_scale_c: float
    # Lag features
    y_lag1: float
    y_lag7: float
    y_lag14: float
    y_lag28: float
    y_lag364: float = Field(description="Year-over-year lag for annual seasonality")
    # Rolling statistics (computed on shift(1) to avoid leakage)
    y_roll7_mean: float
    y_roll7_std: float
    y_roll14_mean: float
    y_roll14_std: float
    y_roll28_mean: float
    y_roll28_std: float


# ── train_multistep_lstm() ─────────────────────────────────────────────────────

class EpochLog(BaseModel):
    """Per-epoch training log entry from train_multistep_lstm()."""
    epoch: int
    tr: float = Field(description="Training wMAPE loss")
    va: float = Field(description="Validation wMAPE loss (NaN if no validation loader)")


class TrainResult(BaseModel):
    """Return value of train_multistep_lstm()."""
    history: list[EpochLog]
    best_val: float = Field(description="Best validation loss achieved (inf if no val loader)")
