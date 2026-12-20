# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43a: the DuckDB 1.5.6 results of the anchored-pattern cases of ExecutesRegexpReplace.

Run: python -I f43a_anchored_regexp_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f36_segment_keys_duckdb.py does.

A pattern anchored at both ends (`^...$`) matches the whole string or nothing, so only the capture
assignment is an engine choice; RE2 (DuckDB) takes the leftmost-first (greedy, backtracking
priority) one. The cases cover ClickBench q28's pattern `^https?://(?:www\\.)?([^/]+)/.*$`: the
optional group taken (`x.com`), skipped by backtracking (`http://www./FRANCE` gives `www.`), taken
once of two (`www.www.INDIA` gives `www.INDIA`), no match (no `/`, a final newline), and a greedy
capture `^(.+)/.*$` whose `.` overlaps the `/` after it (the longest prefix before the last `/`),
a greedy capture before an optional group (`^(.+)(?:ab)?b$`) and a non-ASCII host.
The script asserts these properties on DuckDB's rows before printing them.
"""

import os
import sys

import duckdb

Q28 = r"^https?://(?:www\.)?([^/]+)/.*$"

URLS = ("CASE WHEN n_regionkey = 0 THEN 'http://www.' || n_name || '/p/q' WHEN n_regionkey = 1 "
        "THEN 'https://' || n_name || '/' WHEN n_regionkey = 2 THEN 'https://www.www.' || n_name "
        "|| '/x' WHEN n_regionkey = 3 THEN 'http://www./' || n_name ELSE 'http://www.' || n_name "
        "|| '.com' END")

# (name, SQL)
CASES = [
    ("re_url_optional", f"SELECT n_nationkey AS k, regexp_replace({URLS}, '{Q28}', '\\1') AS h "
     "FROM nation WHERE n_nationkey < 12 ORDER BY k"),
    # `$` (cuDF `\Z`) does not match before a final newline; `.` does not match it either
    ("re_url_optional_newline", f"SELECT n_nationkey AS k, strlen(regexp_replace('http://www.' || "
     f"n_name || '/p' || '\n', '{Q28}', '\\1')) AS l, strlen(regexp_replace('http://www.' || "
     f"n_name || '/p', '{Q28}', '\\1')) AS m FROM nation WHERE n_nationkey < 3 ORDER BY k"),
    ("re_greedy_capture", "SELECT n_nationkey AS k, regexp_replace('a/' || n_name || '/b/c', "
     "'^(.+)/.*$', '\\1') AS h FROM nation WHERE n_nationkey < 4 ORDER BY k"),
    # F43a review: a greedy capture before the optional group (`.+` keeps `ab`, the group is
    # skipped); `(.*)` is outside the grammar (a nullable referenced group)
    ("re_greedy_optional", "SELECT n_nationkey AS k, regexp_replace('x' || n_name || 'abb', "
     "'^(.+)(?:ab)?b$', '\\1') AS h FROM nation WHERE n_nationkey < 3 ORDER BY k"),
    # F43a review: a non-ASCII host (classes match code points in both engines)
    ("re_url_non_ascii", f"SELECT n_nationkey AS k, regexp_replace('http://www.\u00e4' || n_name "
     f"|| '.de/x', '{Q28}', '\\1') AS h FROM nation WHERE n_nationkey < 3 ORDER BY k"),
    # q28's shape: the replaced string as a group key, with COUNT, a byte-length SUM and a MIN
    ("re_url_group", f"SELECT regexp_replace('https://www.r' || CAST(n_regionkey AS TEXT) || "
     f"'.com/' || n_name, '{Q28}', '\\1') AS h, count(*) AS c, sum(strlen('https://www.r' || "
     "CAST(n_regionkey AS TEXT) || '.com/' || n_name)) AS l, min(n_name) AS m FROM nation GROUP "
     "BY h ORDER BY h"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    return "" if v is None else str(v)


def pretty(columns, rows):
    """gqe-cli's result banner and arrow pretty table."""
    cells = [[text(v) for v in row] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    out = [f"Results ({len(rows)} rows):", line,
           "|" + "|".join(f" {c.ljust(w)} " for c, w in zip(columns, widths)) + "|", line]
    out += ["|" + "|".join(f" {v.ljust(w)} " for v, w in zip(r, widths)) + "|" for r in cells]
    out.append(line)
    return out


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    con.execute(f"CREATE VIEW nation AS SELECT * FROM read_parquet('{fixture}/nation/*.parquet')")
    results = {}
    for name, sql in CASES:
        result = con.execute(sql)
        results[name] = ([d[0] for d in result.description], result.fetchall())
    h = dict(results["re_url_optional"][1])
    assert h[0] == "ALGERIA" and h[1] == "ARGENTINA", h  # taken / absent
    assert h[6] == "www.", h  # skipped by backtracking
    assert h[8] == "www.INDIA", h  # taken once of two
    assert h[4] == "http://www.EGYPT.com", h  # no match
    assert all(l > m for _, l, m in results["re_url_optional_newline"][1])
    assert dict(results["re_greedy_capture"][1])[0] == "a/ALGERIA/b"
    assert all(h == "x" + n + "ab" for (_, h), n in zip(results["re_greedy_optional"][1],
                                                         ["ALGERIA", "ARGENTINA", "BRAZIL"]))
    assert all(h.startswith("\u00e4") and h.endswith(".de")
               for _, h in results["re_url_non_ascii"][1])
    assert [r[0] for r in results["re_url_group"][1]] == [f"r{i}.com" for i in range(5)]
    for name, sql in CASES:
        print(f"    // {name}")
        print("    {" + repr(sql) + ",")
        for line in pretty(*results[name]):
            print(f'     "{line}\\n"')
        print("    },")


if __name__ == "__main__":
    main()
