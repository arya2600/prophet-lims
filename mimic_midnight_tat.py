import duckdb

con = duckdb.connect()

query = """
WITH spec AS (
    SELECT specimen_id,
           MIN(charttime) AS ct,
           MIN(storetime) AS first_store
    FROM 'data/labevents_min.parquet'
    GROUP BY specimen_id
),
g AS (
    SELECT
        CASE WHEN hour(ct) = 0 AND minute(ct) = 0 AND second(ct) = 0 THEN 'exact_midnight'
             WHEN hour(ct) = 1 THEN 'hour_1'
        END AS grp,
        date_diff('minute', ct, first_store) AS tat
    FROM spec
)
SELECT grp,
       COUNT(*) AS specimens,
       quantile_cont(tat, [0.10, 0.25, 0.50, 0.75, 0.90]) AS p10_p25_p50_p75_p90,
       ROUND(100.0 * AVG(CASE WHEN tat < 0 THEN 1 ELSE 0 END), 1) AS pct_negative,
       ROUND(100.0 * AVG(CASE WHEN tat > 360 THEN 1 ELSE 0 END), 1) AS pct_over_6h
FROM g
WHERE grp IS NOT NULL
GROUP BY grp
"""

print(con.execute(query).df().to_string(index=False))