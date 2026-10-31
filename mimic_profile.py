import os

import duckdb

os.makedirs("results", exist_ok=True)

con = duckdb.connect()
p = "data/labevents_min.parquet"


NOT_MIDNIGHT = "CAST(charttime AS TIME) <> TIME '00:00:00'"


def save(query, filename):
    con.execute(query).df().to_csv(f"results/{filename}", index=False)
    print("saved", filename)


hourly = """
    SELECT hour(charttime) AS hr,
           count(*) AS tests,
           count(DISTINCT specimen_id) AS specimens
    FROM '{p}' {where}
    GROUP BY hr ORDER BY hr"""
save(hourly.format(p=p, where=""), "hourly_profile.csv")
save(hourly.format(p=p, where=f"WHERE {NOT_MIDNIGHT}"), "hourly_profile_clean.csv")


per_specimen = """
    SELECT n_tests, count(*) AS n_specimens
    FROM (SELECT specimen_id, count(*) AS n_tests
          FROM '{p}' {where}
          GROUP BY specimen_id)
    GROUP BY n_tests ORDER BY n_tests"""
save(per_specimen.format(p=p, where=""), "tests_per_specimen.csv")
save(per_specimen.format(p=p, where=f"WHERE {NOT_MIDNIGHT}"), "tests_per_specimen_clean.csv")


turnaround = """
    SELECT hour(charttime) AS hr,
           median(date_diff('minute', charttime, storetime)) AS median_turnaround_min
    FROM '{p}'
    WHERE storetime IS NOT NULL {and_clause}
    GROUP BY hr ORDER BY hr"""
save(turnaround.format(p=p, and_clause=""), "turnaround.csv")
save(turnaround.format(p=p, and_clause=f"AND {NOT_MIDNIGHT}"), "turnaround_clean.csv")

print("all done")