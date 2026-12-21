#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DuckDB 1.5.6 rows of the cases of tests/lateral_top1.rs (F44, TSBS lastpoint).

DuckDB holds tags(id INTEGER, hostname VARCHAR) and cpu(time TIMESTAMP WITH TIME ZONE,
tags_id INTEGER, usage_user DOUBLE), with the rows of TAGS and CPU (time as microseconds since
1970-01-01 UTC); GQE holds cpu.time as BIGINT (loader rule L2). The session time zone is
Europe/London, as in the reference database. Every case selects time as epoch_us(time), which is
what GQE returns for an L2 column; the rows are '|'-joined, NULL as "NULL", in DuckDB's order
(every case has an ORDER BY that orders its rows totally).

Run (from rust/gqe-cli), offline:
  experiment/guard/limited.sh --mem 8G -- <duckdb 1.5.6 venv>/bin/python -I \
      oracle/lateral_top1_duckdb.py
"""

import duckdb

TSBS = 1_451_827_500_000_000  # 2016-01-03 13:25:00 UTC
S = 1_000_000

TAGS = [(1, "h1"), (2, "h2"), (3, "h3"), (4, "h4"), (None, "hn"), (2, "h2b")]
CPU = [
    (TSBS, 1, 1.5), (TSBS + 10 * S, 1, 2.5), (TSBS + 20 * S, 1, 0.5),
    (TSBS, 2, 3.0), (TSBS + 10 * S, 2, -1.0),
    (TSBS + 5 * S, 3, 7.0),
    (TSBS, None, 9.0), (TSBS + 30 * S, None, 4.0),
    (TSBS + 40 * S, 5, 6.0),
]

# The cases, with `{time}` for the time column of the result.
CASES = [
    ("lastpoint",
     "SELECT DISTINCT ON (t.hostname) * FROM tags t INNER JOIN LATERAL(SELECT * FROM cpu c "
     "WHERE c.tags_id = t.id ORDER BY time DESC LIMIT 1) AS b ON true ORDER BY t.hostname, "
     "b.time DESC",
     "SELECT id, hostname, epoch_us(time), tags_id, usage_user FROM ({sql})"),
    ("left_first",
     "SELECT t.hostname, b.time, b.usage_user FROM tags t LEFT JOIN LATERAL (SELECT time, "
     "usage_user FROM cpu c WHERE c.tags_id = t.id ORDER BY time LIMIT 1) b ON true "
     "ORDER BY t.hostname",
     "SELECT hostname, epoch_us(time), usage_user FROM ({sql})"),
    ("comma_filtered",
     "SELECT t.hostname, b.u FROM tags t, LATERAL (SELECT usage_user AS u FROM cpu c WHERE "
     "c.tags_id = t.id AND c.usage_user > 1 ORDER BY c.time DESC LIMIT 1 OFFSET 0) b ORDER BY "
     "t.hostname",
     "SELECT * FROM ({sql})"),
    ("two_keys",
     "SELECT t.hostname, b.time FROM tags t JOIN LATERAL (SELECT time FROM cpu c WHERE "
     "c.tags_id = t.id ORDER BY c.tags_id, c.time DESC LIMIT 1) b ON true ORDER BY t.hostname",
     "SELECT hostname, epoch_us(time) FROM ({sql})"),
    # F27e review (F44 replacement): a DOUBLE top-1 order key, unique per tag (F27b admits it; the
    # engine checks NaN, infinities, -0.0 and ties on the GPU).
    ("double_order_key",
     "SELECT t.hostname, b.time FROM tags t JOIN LATERAL (SELECT time FROM cpu c WHERE "
     "c.tags_id = t.id ORDER BY usage_user DESC LIMIT 1) b ON true ORDER BY t.hostname",
     "SELECT hostname, epoch_us(time) FROM ({sql})"),
]


def main():
    con = duckdb.connect()
    con.execute("SET TimeZone = 'Europe/London'")
    con.execute("CREATE TABLE tags (id INTEGER, hostname VARCHAR)")
    con.execute("CREATE TABLE cpu (time TIMESTAMP WITH TIME ZONE, tags_id INTEGER, "
                "usage_user DOUBLE)")
    con.executemany("INSERT INTO tags VALUES (?, ?)", TAGS)
    con.executemany("INSERT INTO cpu VALUES (make_timestamptz(?::BIGINT), ?, ?)", CPU)
    print(f"-- duckdb {duckdb.__version__}")
    for name, sql, wrap in CASES:
        rows = con.execute(wrap.format(sql=sql)).fetchall()
        cells = ["|".join("NULL" if v is None else str(v) for v in row) for row in rows]
        print(f"{name}: {cells}")


if __name__ == "__main__":
    main()
