-- Query 1: dates in weather_raw with no enrichment
SELECT r.date
FROM weather_raw r
LEFT JOIN weather_enriched e ON r.date = e.date
WHERE e.date IS NULL
ORDER BY r.date;

-- Result BEFORE running transform_10.py:
-- rows returned: 366
-- first date: 2023-01-01
-- last date: 2026-12-11

-- Result AFTER running transform_10.py:
-- rows returned: 0


-- Query 2: good vs. not good for running
SELECT good_for_running, COUNT(*) AS days
FROM weather_enriched
GROUP BY good_for_running;

-- Result:
-- good_for_running | days
-- true             | 117
-- false            | 249


-- Questions
-- 1. Before the transform, Query 1 returned every row in weather_raw, since
--    nothing was in weather_enriched yet. After the transform it returned
--    0 rows. That shows the incremental step works: once a date is
--    enriched it no longer shows up as unprocessed, so a second run
--    would have nothing to do.
-- 2. The "true" count in Query 2 is 117 and my Python code printed 117 good
--    days in Step 5, so they match.