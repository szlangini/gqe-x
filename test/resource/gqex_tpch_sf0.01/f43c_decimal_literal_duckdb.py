# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43c r2: DuckDB 1.5.6 compares a DOUBLE with a DECIMAL literal as DOUBLE.

gqe-cli's Flight client parses `0.4` as a DECIMAL literal (parse_float_as_decimal), and DataFusion
compares a DOUBLE with it by casting the DOUBLE to DECIMAL(30 or 38, 15), which would round the
DOUBLE to 15 decimals. GQE holds DECIMAL as FLOAT64, so the cast keeps the DOUBLE, as DuckDB does
(rust/gqe-cli/src/stddev_checks.rs, decimal_coercion). The checks below fail if DuckDB compared at
the DECIMAL's or at DataFusion's scale.

Run: python -I f43c_decimal_literal_duckdb.py
"""

import duckdb

CHECKS = [
    # (sql, DuckDB's answer)
    ("SELECT typeof(0.4)", "DECIMAL(2,1)"),
    # 0.30000000000000004 > 0.3 only as DOUBLE (at scale 1 or 15 both are 0.3).
    ("SELECT 0.1::DOUBLE * 3 > 0.3", True),
    ("SELECT CAST(0.1::DOUBLE * 3 AS DECIMAL(30, 15)) > 0.3", False),
    # 0.4 + 1e-16 is the next DOUBLE above 0.4's DOUBLE: greater only as DOUBLE.
    ("SELECT (0.4::DOUBLE + 1e-16) > 0.4", True),
    ("SELECT CAST(0.4::DOUBLE + 1e-16 AS DECIMAL(30, 15)) > 0.4", False),
    # The literal's DOUBLE is the nearest DOUBLE of unscaled / 10^scale (decimal_value).
    ("SELECT 0.577106198043995::DOUBLE = CAST(577106198043995 AS DOUBLE) / 1e15", True),
    ("SELECT CAST(0.577106198043995 AS DOUBLE) = 0.577106198043995::DOUBLE", True),
]


def main():
    assert duckdb.__version__ == "1.5.6", duckdb.__version__
    con = duckdb.connect()
    for sql, expected in CHECKS:
        got = con.execute(sql).fetchone()[0]
        print(f"{sql} -> {got!r}")
        assert got == expected, (sql, got, expected)
    print("all checks hold")


if __name__ == "__main__":
    main()
