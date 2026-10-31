import duckdb

con = duckdb.connect()

query = """
WITH spec AS (
    SELECT specimen_id,
           MIN(charttime) AS ct,
           MIN(storetime) AS first_store,
           COUNT(*)       AS n_tests
    FROM 'data/labevents_min.parquet'
    GROUP BY specimen_id
)
SELECT
    hour(ct) AS hr,
    (hour(ct) = 0 AND minute(ct) = 0 AND second(ct) = 0) AS exact_midnight,
    COUNT(*) AS specimens,
    ROUND(AVG(n_tests), 2) AS tests_per_specimen,
    MEDIAN(date_diff('minute', ct, first_store)) AS median_min_to_first_result
FROM spec
GROUP BY hr, exact_midnight
ORDER BY hr, exact_midnight
"""

df = con.execute(query).df()
df.to_csv("results/midnight_split.csv", index=False)
print(df[df.hr.isin([23, 0, 1, 2])].to_string(index=False))