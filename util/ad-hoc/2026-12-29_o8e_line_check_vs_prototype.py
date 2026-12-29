#!/usr/bin/env python3
"""Compare the built line check's findings with the prototype's, unit by unit, over §9.17's 100 recorded units (plan §12.8, phase O8e).

Project:     juniper-orchestrator
Sub-Project: orchestrator
Author:      Paul Calnon (authored via Amp)
Created:     2026-12-29
Status:      ad-hoc, diagnostic
Retire when: RETAINED -- ad-hoc scripts are kept as provenance of record
Related:     util/orchestrator/line_check.py; juniper-ml util/ad-hoc/2026-12-28_orch_o8_line_check_prototype.py and
             reports/orchestrator-o8-line-check-prototype-2026-12-28/ledger.tsv;
             reports/orchestrator-o8a-checker-replay-2026-12-27/units.tsv (both in juniper-ml)

It runs util/orchestrator/line_check.check in this process on each unit (role_run.subject_unit's diff, the task's
files, the target file at the attempt's base commit), opening the orchestrator database read-only, and prints the
totals and every unit whose verdict or set of rules differs from the prototype's ledger. It writes nothing. The
recorded replay, with role attempts, is `juniper-orch role run line-check --units UNITS.tsv`.

Usage: python3 util/ad-hoc/2026-12-29_o8e_line_check_vs_prototype.py --units UNITS.tsv --prototype LEDGER.tsv [--db PATH] [--repo DIR]
"""

import argparse
import csv
import json
import pathlib
import sqlite3
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from orchestrator import line_check, role_run  # noqa: E402

DEFAULT_DB = pathlib.Path.home() / ".local/state/juniper/orchestrator/state.db"
DEFAULT_REPO = pathlib.Path.home() / "Development/python/Juniper/juniper-ml"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--units", required=True)
    ap.add_argument("--prototype", required=True, help="the prototype's ledger.tsv")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--repo", default=str(DEFAULT_REPO), help="the checkout the attempts' base commits are read from")
    args = ap.parse_args()
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    with open(args.units, newline="", encoding="utf-8") as fh:
        units = list(csv.DictReader(fh, delimiter="\t"))
    with open(args.prototype, newline="", encoding="utf-8") as fh:
        proto = {int(r["attempt"]): r for r in csv.DictReader(fh, delimiter="\t")}
    tally = {"sound": [0, 0], "defective": [0, 0]}
    differ = 0
    for r in units:
        unit = role_run.subject_unit(conn, int(r["attempt"]), int(r["round"]))
        task = conn.execute("SELECT title, description, files FROM tasks WHERE id = ?", (unit["task_id"],)).fetchone()

        def base(path, sha=unit["base_sha"]):
            shown = subprocess.run(["git", "-C", args.repo, "show", f"{sha}:{path}"], capture_output=True, text=True, check=False)
            return shown.stdout.splitlines() if shown.returncode == 0 else None

        got = line_check.check({"title": task["title"], "description": task["description"], "files": json.loads(task["files"] or "[]")}, unit["diff"], base)
        rules = sorted({f["rule"] for f in got["findings"]})
        verdict = "finding" if rules else "no-finding"
        tally[r["label"]][0] += 1
        tally[r["label"]][1] += verdict == "finding"
        p = proto[int(r["attempt"])]
        p_rules = sorted(p["rules"].split())
        p_whys = sorted(f["why"] for f in json.loads(p["findings"]))
        whys = sorted(f["why"] for f in got["findings"])
        if (verdict, rules, whys) != (p["verdict"], p_rules, p_whys):
            differ += 1
            print(f"attempt {r['attempt']} round {r['round']} ({r['label']}): prototype {p['verdict']} {p_rules}, built {verdict} {rules}")
            for w in sorted(set(p_whys) - set(whys)):
                print(f"  only the prototype: {w}")
            for w in sorted(set(whys) - set(p_whys)):
                print(f"  only the built check: {w}")
    print(f"built: a finding on {tally['defective'][1]} of {tally['defective'][0]} defective and on {tally['sound'][1]} of {tally['sound'][0]} sound; {differ} unit(s) differ from the prototype")
    return 0


if __name__ == "__main__":
    sys.exit(main())
