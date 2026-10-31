import duckdb

con = duckdb.connect()
con.execute("SET memory_limit='4GB'")
con.execute("""
COPY (
  SELECT specimen_id,
         TRY_CAST(charttime AS TIMESTAMP) AS charttime,
         TRY_CAST(storetime AS TIMESTAMP) AS storetime
  FROM read_csv_auto('data/labevents.csv.gz', all_varchar=true)
) TO 'data/labevents_min.parquet' (FORMAT PARQUET)
""")
print("done")