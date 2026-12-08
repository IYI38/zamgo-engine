from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from src.api.schemas import (
    FuelType,
    HealthResponse,
    LatestPredictionsResponse,
    PredictionItem,
)
from src.db.connection import get_engine

app = FastAPI(
    title="Zamgo Fuel Prediction API",
    description="Turkiye benzin, motorin ve LPG zam/indirim tahmin motoru API servisi.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _row_to_item(row: dict) -> PredictionItem:
    data = dict(row)
    data["cost_gap_window_days"] = 30 if data["fuel_type"] == "lpg" else 10
    return PredictionItem(**data)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    engine = get_engine()
    try:
        with engine.connect() as conn:
            latest_date = conn.execute(
                text("SELECT MAX(prediction_date) FROM daily_predictions")
            ).scalar()
            fuels = conn.execute(
                text("SELECT DISTINCT fuel_type FROM daily_predictions ORDER BY fuel_type")
            ).scalars().all()

        return HealthResponse(
            status="ok",
            database="connected",
            latest_prediction_date=latest_date,
            available_fuels=list(fuels),
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"DB baglanti hatasi: {exc}")


@app.get("/predictions/latest", response_model=LatestPredictionsResponse, tags=["Predictions"])
def get_latest_predictions():
    sql = text(
        """
        SELECT DISTINCT ON (dp.fuel_type)
            dp.prediction_date,
            dp.fuel_type,
            dp.direction,
            COALESCE(dp.confidence_tier, 'none') AS confidence_tier,
            dp.probability,
            dp.expected_date,
            dp.primary_driver,
            dp.brent_change_pct,
            dp.usd_try_change_pct,
            dp.cost_gap_10d AS cost_gap_pct,
            dp.model_version,
            dp.created_at,
            fp.price_try AS current_price_try
        FROM daily_predictions dp
        LEFT JOIN LATERAL (
            SELECT price_try
            FROM raw_fuel_prices
            WHERE fuel_type = dp.fuel_type
            ORDER BY date DESC
            LIMIT 1
        ) fp ON TRUE
        WHERE dp.fuel_type IN ('benzin', 'motorin', 'lpg')
        ORDER BY dp.fuel_type, dp.prediction_date DESC;
        """
    )

    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(sql).mappings().all()

    if not rows:
        raise HTTPException(
            status_code=404,
            detail="Henuz tahmin kaydi yok. Once python -m src.models.predict calistirin.",
        )

    items = [_row_to_item(row) for row in rows]
    as_of = max(item.prediction_date for item in items)
    return LatestPredictionsResponse(
        as_of=as_of,
        fuel_count=len(items),
        items=items,
    )


@app.get(
    "/predictions/history/{fuel_type}",
    response_model=list[PredictionItem],
    tags=["Predictions"],
)
def get_prediction_history(
    fuel_type: FuelType,
    days: int = Query(default=14, ge=1, le=90),
):
    sql = text(
        """
        SELECT
            dp.prediction_date,
            dp.fuel_type,
            dp.direction,
            COALESCE(dp.confidence_tier, 'none') AS confidence_tier,
            dp.probability,
            dp.expected_date,
            dp.primary_driver,
            dp.brent_change_pct,
            dp.usd_try_change_pct,
            dp.cost_gap_10d AS cost_gap_pct,
            dp.model_version,
            dp.created_at,
            fp.price_try AS current_price_try
        FROM daily_predictions dp
        LEFT JOIN raw_fuel_prices fp
            ON fp.date = dp.prediction_date
           AND fp.fuel_type = dp.fuel_type
        WHERE dp.fuel_type = :fuel_type
        ORDER BY dp.prediction_date DESC
        LIMIT :limit;
        """
    )

    engine = get_engine()
    with engine.connect() as conn:
        rows = conn.execute(sql, {"fuel_type": fuel_type, "limit": days}).mappings().all()

    return [_row_to_item(row) for row in rows]