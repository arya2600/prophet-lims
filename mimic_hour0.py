import duckdb

con = duckdb.connect()

query = """
WITH spec AS (
    -- one row per specimen, using its collection time
    SELECT specimen_id, MIN(charttime) AS ct
    FROM 'data/labevents_min.parquet'
    GROUP BY specimen_id
)
SELECT
    hour(ct) AS hr,
    COUNT(*) AS specimens,
    SUM(CASE WHEN minute(ct) = 0 AND second(ct) = 0 THEN 1 ELSE 0 END) AS exactly_on_hour,
    ROUND(100.0 * SUM(CASE WHEN minute(ct) = 0 AND second(ct) = 0 THEN 1 ELSE 0 END)
          / COUNT(*), 1) AS pct_on_hour
FROM spec
GROUP BY hr
ORDER BY hr
"""

df = con.execute(query).df()
df.to_csv("results/hour0_check.csv", index=False)
print(df.to_string(index=False))