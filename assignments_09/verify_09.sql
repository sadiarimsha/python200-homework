-- Query 1: Row count and date range
SELECT COUNT(*) AS total_rows,
       MIN(date) AS earliest_date,
       MAX(date) AS latest_date
FROM weather_raw;

-- Result:
-- total_rows | earliest_date | latest_date
-- 366 | 2023-01-01 | 2026-12-11

-- Query 2: Rows with at least one missing weather value
SELECT COUNT(*) AS rows_with_missing_values
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result:
-- rows_with_missing_values
-- 0

-- Do the SQL results match the Python results from Step 4?
-- Yes, the SQL results match the Python results from Step 4.

-- Is the row count and latest date what I expected?
-- One year of 2023 data should be 365 rows ending 2023-12-31. I have 366 rows
-- and a later latest date (2026-12-11) because the warmup (CRUD Q1) inserted a
-- test row with today's date into weather_raw. The safe_upsert test used the
-- same date, so it updated that row instead of adding another.