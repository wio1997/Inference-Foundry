"""Read graph replay and eager submission markers from exported CANN databases."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def inspect(path):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        start, end = db.execute("SELECT startTimeNs,endTimeNs FROM SESSION_TIME_INFO").fetchone()
        models = db.execute("""
            SELECT modelId, count(*)
            FROM TASK WHERE deviceId >= 0 AND startNs >= ? AND endNs <= ?
            GROUP BY modelId ORDER BY modelId
        """, (start, end)).fetchall()
        names = db.execute("""
            SELECT name.value, count(*)
            FROM CANN_API AS api JOIN STRING_IDS AS name ON name.id=api.name
            WHERE api.startNs >= ? AND api.endNs <= ?
              AND (lower(name.value) LIKE 'aclmdl%'
                OR lower(name.value) LIKE '%replay%'
                OR lower(name.value) LIKE 'aclrtlaunchkernel%'
                OR lower(name.value) LIKE 'aclnn%')
            GROUP BY name.value
            ORDER BY count(*) DESC, name.value
        """, (start, end)).fetchall()
        model_events = db.execute(
            "SELECT name FROM sqlite_schema WHERE type='table' AND name='MODEL_EXECUTE'"
        ).fetchone()
        graph_rows = db.execute("SELECT count(*) FROM MODEL_EXECUTE").fetchone()[0] if model_events else None
    return {
        "profile_window_ms": (end - start) / 1e6,
        "task_count_by_model_id": dict(models),
        "model_execute_table_rows": graph_rows,
        "aclmdl_or_replay_apis": {name: count for name, count in names
                                if name.lower().startswith("aclmdl") or "replay" in name.lower()},
        "kernel_launch_apis": {name: count for name, count in names
                               if name.lower().startswith("aclrtlaunchkernel")},
        "aclnn_api_records": sum(count for name, count in names if name.lower().startswith("aclnn")),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("databases", type=Path, nargs="+")
    args = cli.parse_args()
    print(json.dumps([inspect(path) for path in args.databases], indent=2))
