#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DuckDB 1.5.6 rows of tests/nullif_decimal.rs (F30, Prod-DS query_76).

DuckDB holds t(g BIGINT, kind VARCHAR, p DECIMAL(7,2)); GQE holds p as DOUBLE (loader rule L1).
Rows are '|'-joined, NULL as "NULL", DOUBLE as Python's repr (arrow-rs prints the same shortest
form for these values). Also prints typeof(NULLIF(p, 0)) (DECIMAL(7,2): the operand's type).

Run (from rust/gqe-cli): experiment/guard/limited.sh --mem 4G -- <duckdb 1.5.6 venv>/bin/python -I
oracle/nullif_decimal_duckdb.py
"""

import duckdb

ROWS = [(1, "s", "10.00"), (1, "w", "0.00"), (2, "s", "5.00"), (2, "w", "2.50"), (3, "s", "0.00"),
        (3, "w", "3.00"), (4, "w", None), (5, "s", "7.25"), (5, "w", "-1.25")]

CASES = [
    ("ratio",
     "SELECT g, CAST(max(CASE WHEN kind = 's' THEN p END) AS DOUBLE) / CAST(NULLIF(max(CASE WHEN "
     "kind = 'w' THEN p END), 0) AS DOUBLE) AS r FROM t GROUP BY g ORDER BY g"),
    ("having",
     "SELECT g FROM t GROUP BY g HAVING max(CASE WHEN kind = 's' THEN p END) > 0 AND CAST(max(CASE "
     "WHEN kind = 's' THEN p END) AS DOUBLE) / CAST(NULLIF(max(CASE WHEN kind = 'w' THEN p END), "
     "0) AS DOUBLE) > 1 ORDER BY g"),
    ("min_decimal_zero",
     "SELECT g, CAST(NULLIF(min(p), 0.0) AS DOUBLE) AS m FROM t GROUP BY g ORDER BY g"),
    ("and_integer",
     "SELECT g, CAST(NULLIF(max(CASE WHEN kind = 'w' AND g = 2 THEN p END), 0) AS DOUBLE) AS m "
     "FROM t GROUP BY g ORDER BY g"),
    ("union_constant",
     "SELECT c, CAST(NULLIF(max(CASE WHEN c = 'a' AND g = 1 THEN m END), 0) AS DOUBLE) AS r FROM "
     "(SELECT g, max(p) AS m, 'a' AS c FROM t WHERE kind = 's' GROUP BY g UNION ALL SELECT g, "
     "max(p) AS m, 'b' AS c FROM t WHERE kind = 'w' GROUP BY g) AS u GROUP BY c ORDER BY c"),
    ("column",
     "SELECT g, kind, CAST(NULLIF(p, 0) AS DOUBLE) AS v FROM t ORDER BY g, kind"),
]


def main():
    con = duckdb.connect()
    con.execute("CREATE TABLE t (g BIGINT, kind VARCHAR, p DECIMAL(7,2))")
    con.executemany("INSERT INTO t VALUES (?, ?, CAST(? AS DECIMAL(7,2)))", ROWS)
    print(f"-- duckdb {duckdb.__version__}")
    print("typeof:", con.execute("SELECT typeof(NULLIF(p, 0)) FROM t LIMIT 1").fetchone())
    for name, sql in CASES:
        rows = con.execute(sql).fetchall()
        cells = ["|".join("NULL" if v is None else repr(v) if isinstance(v, float) else str(v)
                          for v in row) for row in rows]
        print(f"{name}: {cells}")


if __name__ == "__main__":
    main()
