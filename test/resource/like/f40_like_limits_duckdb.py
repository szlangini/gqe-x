# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F40 r3 (Codex review-f40-r2): DuckDB 1.5.6's LIKE results at the shift-and kernel's limits.

GQE matches LIKE only with its shift-and kernel (no cuDF fallback). The kernel holds 256 masks of
1, 2, 4 or 8 bytes (the longest middle segment: <= 8, 16, 32, 64 bytes) and 8 bytes of length per
middle segment in a block's default shared memory, 48 KiB = 49,152 bytes. These patterns sit
exactly at that limit; one more segment or byte is refused (LikeExpressionTest and
rust/gqe-cli/tests/like_escape.rs):

- P23: a 33-byte segment and 22 one-byte segments: 23 * (8 * 256 + 8) = 47,288 bytes (24: 49,344);
- P186: 186 one-byte segments: 186 * (256 + 8) = 49,104 bytes (187: 49,368);
- P64: one 64-byte segment (65 bytes have no mask width).

Run: python -I f40_like_limits_duckdb.py. Prints one line per pattern: T, F or N per string.
"""

import duckdb

LONGEST = "http://example.com/a/b/c/d/e/f/g/"
SEG64 = "0123456789" * 6 + "abcd"
P23 = "%" + LONGEST + "%" + "=%&%" * 11
P186 = "%" + "a%b%" * 93
P64 = "%" + SEG64 + "%"

FULL = "x" + LONGEST + "=1&2" * 11
CASES = {
    "P23": (P23, [FULL, FULL[:-2], LONGEST + "=&" * 10, "", None]),
    "P186": (P186, ["ab" * 93, "ab" * 92 + "a", "ba" * 93, "zz" + "ab" * 93 + "zz", None]),
    "P64": (P64, ["zz" + SEG64 + "zz", SEG64, SEG64[:-1], SEG64[1:] + "a", None]),
}

assert len(LONGEST) == 33 and len(SEG64) == 64
con = duckdb.connect()
print("duckdb", duckdb.__version__)
for name, (pattern, strings) in CASES.items():
    out = ""
    for s in strings:
        r = con.execute("SELECT ? LIKE ?", [s, pattern]).fetchone()[0]
        out += "N" if r is None else ("T" if r else "F")
    print(name, out)
