-- 1. Gunluk piyasa verileri (Brent petrol ve USD/TRY)
CREATE TABLE IF NOT EXISTS raw_market_data (
    date DATE PRIMARY KEY,
    brent_usd NUMERIC(10, 4),
    usd_try NUMERIC(10, 4),
    brent_try NUMERIC(12, 4),
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Gunluk akaryakit pompa fiyatlari
CREATE TABLE IF NOT EXISTS raw_fuel_prices (
    id SERIAL PRIMARY KEY,
    date DATE NOT NULL,
    fuel_type VARCHAR(20) NOT NULL, -- 'benzin' veya 'motorin'
    price_try NUMERIC(10, 2) NOT NULL,
    city VARCHAR(50) NOT NULL DEFAULT 'istanbul_avrupa',
    source VARCHAR(50) NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (date, fuel_type, city, source)
);

CREATE INDEX IF NOT EXISTS idx_fuel_prices_type_date
    ON raw_fuel_prices (fuel_type, date);

-- 3. OTV ve KDV degisiklikleri referans tablosu
CREATE TABLE IF NOT EXISTS tax_rates (
    id SERIAL PRIMARY KEY,
    effective_date DATE NOT NULL,
    fuel_type VARCHAR(20) NOT NULL,
    otv_try NUMERIC(10, 4) NOT NULL,
    kdv_rate NUMERIC(5, 4) NOT NULL DEFAULT 0.2000,
    note TEXT,
    UNIQUE (effective_date, fuel_type)
);

-- 4. API'nin okuyacagi gunluk tahmin sonuclari
CREATE TABLE IF NOT EXISTS daily_predictions (
    id SERIAL PRIMARY KEY,
    prediction_date DATE NOT NULL,
    fuel_type VARCHAR(20) NOT NULL,
    direction VARCHAR(20) NOT NULL, -- 'zam', 'indirim', 'sabit'
    probability NUMERIC(5, 4) NOT NULL,
    expected_date DATE,
    primary_driver VARCHAR(50),     -- 'brent_petrol', 'usd_try', 'both'
    brent_change_pct NUMERIC(8, 4),
    usd_try_change_pct NUMERIC(8, 4),
    model_version VARCHAR(50) DEFAULT 'v1',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (prediction_date, fuel_type)
);

CREATE INDEX IF NOT EXISTS idx_daily_predictions_date
    ON daily_predictions (prediction_date DESC);
    
    -- Islenmis yakit vadeli verileri ve 2 kademeli uyari sutunlari
ALTER TABLE raw_market_data ADD COLUMN IF NOT EXISTS rbob_usd NUMERIC(10, 4);
ALTER TABLE raw_market_data ADD COLUMN IF NOT EXISTS ulsd_usd NUMERIC(10, 4);

ALTER TABLE daily_predictions ADD COLUMN IF NOT EXISTS confidence_tier VARCHAR(20) DEFAULT 'none';
ALTER TABLE daily_predictions ADD COLUMN IF NOT EXISTS cost_gap_10d NUMERIC(8, 2);