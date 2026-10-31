import duckdb

con = duckdb.connect()
con.execute("SET memory_limit='4GB'")

df = con.execute("""
    WITH spec AS (
        SELECT specimen_id, MIN(charttime) AS ct, COUNT(*) AS n_tests
        FROM 'data/labevents_min.parquet'
        GROUP BY specimen_id
    )
    SELECT date_trunc('hour', ct) AS ds,
           COUNT(*)     AS specimens,
           SUM(n_tests) AS tests
    FROM spec
    WHERE ct IS NOT NULL
    GROUP BY ds
    ORDER BY ds
""").df()

df.to_csv("results/mimic_hourly_series.csv", index=False)
print("from", df.ds.min(), "to", df.ds.max(), "|", len(df), "hours with data")
print(df.specimens.describe().round(1))