-- Query 1: Raw table summary
SELECT
  COUNT(*) AS total_rows,
  MAX(loaded_at) AS latest_loaded_at
FROM weather_raw;

-- Result:
-- total_rows | latest_loaded_at
-- 365        | 2026-12-11 17:04:03.852795+00


-- Query 2: Enriched table summary
SELECT
  COUNT(*) AS total_rows,
  MAX(enriched_at) AS latest_enriched_at,
  ROUND(
    (SELECT COUNT(*) FROM weather_enriched WHERE good_for_running = true) * 100.0 / COUNT(*),
    1
  ) AS pct_good_days
FROM weather_enriched;

-- Result:
-- total_rows | latest_enriched_at | pct_good_days
-- 365        | 2026-12-16 05:10:32.798147+00 | 32.1


-- Question 1: Are the latest timestamps from the run I just finished?
-- Mixed. loaded_at is NOT from this run. It uses DEFAULT now(), which only
-- fires when a row is first inserted, and my load_raw task upserts rows
-- without sending loaded_at, so the rows that already existed kept their
-- old timestamp from Week 9.
-- enriched_at IS from this run, but only because I deleted some rows from
-- weather_enriched before running. The transform task skipped every date
-- that was still there and only enriched the deleted ones, and those rows
-- were inserted again, so they got a new now() timestamp from tonight.

-- Question 2: Is the percentage of good days for running what I expected?
-- Yes. I expected around a third of the days, because Naperville has cold,
-- snowy winters and hot, humid summers, so only the mild spring and fall
-- days count as good. My result was 32.1%, which is close to that.