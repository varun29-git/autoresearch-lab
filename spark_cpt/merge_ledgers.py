"""Merge completed compact allocation ledgers into one packer predecessor.

Window 3 extends the prefixes of native-text jobs that earlier windows converted, so
its packer must reject every document windows 1 and 2 allocated. The packer takes a
single ``input_ledger``; this writes the union of earlier ``selected.sqlite``
snapshots in the ``ci1_compact_ledger_v2`` layout ``CompactLedger`` loads.

    python -m spark_cpt.merge_ledgers OUT.sqlite W2.sqlite W1.sqlite
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3
import sys


def count(conn, schema="main"):
    return conn.execute(f"SELECT COUNT(*) FROM {schema}.allocations").fetchone()[0]


def main(out, first, *rest):
    out = Path(out); temporary = out.with_suffix(".sqlite.tmp")
    shutil.copyfile(first, temporary)
    conn = sqlite3.connect(temporary)
    conn.execute("PRAGMA journal_mode=OFF"); conn.execute("PRAGMA synchronous=OFF")
    if conn.execute("SELECT value FROM metadata WHERE name='schema'").fetchone()[0] != "ci1_compact_ledger_v2":
        raise SystemExit("first ledger is not a compact v2 ledger")
    report = {"inputs": {str(first): count(conn)}, "overlap": {}}
    for path in rest:
        conn.execute("ATTACH DATABASE ? AS src", (str(Path(path).resolve()),))
        if conn.execute("SELECT value FROM src.metadata WHERE name='schema'").fetchone()[0] != "ci1_compact_ledger_v2":
            raise SystemExit("not a compact v2 ledger: " + str(path))
        before = count(conn)
        conn.execute("INSERT OR IGNORE INTO names(value) SELECT value FROM src.names")
        conn.execute("""INSERT OR IGNORE INTO allocations
            SELECT a.sha, a.row_sha, l2.id, o2.id FROM src.allocations a
            JOIN src.names l ON l.id=a.leaf JOIN names l2 ON l2.value=l.value
            JOIN src.names o ON o.id=a.owner JOIN names o2 ON o2.value=o.value""")
        conn.execute("INSERT OR IGNORE INTO drained SELECT index_sha, bin_sha FROM src.drained")
        added, incoming = count(conn) - before, count(conn, "src")
        report["inputs"][str(path)] = incoming; report["overlap"][str(path)] = incoming - added
        conn.commit(); conn.execute("DETACH DATABASE src")
    total = count(conn)
    conn.execute("INSERT OR REPLACE INTO metadata VALUES('count',?)", (str(total),))
    conn.commit()
    if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise SystemExit("merged ledger fails quick_check")
    conn.execute("VACUUM"); conn.close()
    temporary.replace(out)
    print(json.dumps(report | {"merged": total}))


if __name__ == "__main__":
    main(*sys.argv[1:])
