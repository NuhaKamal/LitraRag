"""Print indexed chunks from one file that contain a word, to see what was really stored.

Run:  uv run python scripts/peek_chunks.py Eatwell portions
"""

import sqlite3
import sys

file_part, word = sys.argv[1], sys.argv[2]
conn = sqlite3.connect("file:data/litrarag.db?mode=ro", uri=True)
rows = conn.execute(
    "SELECT page_number, text FROM chunks WHERE source_path LIKE ? AND text LIKE ?",
    (f"%{file_part}%", f"%{word}%"),
).fetchall()
conn.close()

print(f"{len(rows)} chunk(s)\n")
for page, text in rows:
    print(f"--- page {page} ---")
    print(repr(text))
    print()
