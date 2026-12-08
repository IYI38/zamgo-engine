from datetime import date, datetime
from typing import Literal
from pydantic import BaseModel


FuelType = Literal["benzin", "motorin", "lpg"]
DirectionType = Literal["zam", "indirim", "sabit"]
ConfidenceTier = Literal["high_confidence", "monitoring", "none"]


class PredictionItem(BaseModel):
    prediction_date: date
    fuel_type: FuelType
    direction: DirectionType
    confidence_tier: ConfidenceTier
    probability: float
    expected_date: date | None = None
    primary_driver: str | None = None
    brent_change_pct: float | None = None
    usd_try_change_pct: float | None = None
    cost_gap_pct: float | None = None
    cost_gap_window_days: int
    current_price_try: float | None = None
    model_version: str
    created_at: datetime


class LatestPredictionsResponse(BaseModel):
    as_of: date
    fuel_count: int
    items: list[PredictionItem]


class HealthResponse(BaseModel):
    status: str
    database: str
    latest_prediction_date: date | None = None
    available_fuels: list[str]