import duckdb

con = duckdb.connect()
print(con.execute("""
    SELECT count(*) AS rows, count(charttime) AS with_charttime,
           count(DISTINCT specimen_id) AS specimens
    FROM 'data/labevents_min.parquet'
""").fetchall())