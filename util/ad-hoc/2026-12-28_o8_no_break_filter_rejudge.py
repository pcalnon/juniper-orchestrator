#!/usr/bin/env python3
"""What the checker's "no break reported" filter changes on the recorded rounds: every stored reply judged again.

Project:     juniper-orchestrator
Sub-Project: orchestrator (O8, the adversarial checker)
Author:      Paul Calnon (authored via Amp)
Created:     2026-12-28
Status:      ad-hoc, diagnostic
Retire when: RETAINED -- ad-hoc scripts are kept as provenance of record
Related:     notes/JUNIPER_2026-12-16_JUNIPER-ECOSYSTEM_ORCHESTRATOR-AGENT-DESIGN-AND-DEVELOPMENT-PLAN.md §9.17, §9.18 (in juniper-ml);
             util/orchestrator/role_run.py (reports_no_break, judge)

role_run.judge drops a finding whose `why` says the change does what the task asks (reports_no_break), and a reply
that held only such findings is `no-finding`. That changes how a new reply is judged, not the verdicts the two
recorded rounds already hold. This script measures the change on them: for each model setting it takes the newest
answer per unit, as `role compare` does, gives the reply's stored findings to the current judge() with the unit as
it was sent, and prints the counts before and after and each reply whose verdict moved. A reply that was cut off or
did not parse stays discarded.

`named` cannot rise: a finding the lead judged to name its defect is counted after the filter only while it is
still kept. It opens the orchestrator database read-only and writes nothing to it.

Usage: python3 util/ad-hoc/2026-12-28_o8_no_break_filter_rejudge.py --units UNITS.tsv --judgments FILE [--judgments FILE ...] [--json]
"""

import argparse
import collections
import csv
import json
import pathlib
import sqlite3
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "util"))
from orchestrator import role_run  # noqa: E402

STATE_DB = pathlib.Path.home() / ".local/state/juniper/orchestrator/state.db"
ANSWERED = ("finding", "no-finding", "discarded")


def tally(rows: list[dict], key: str) -> dict:
    """§12.4's counts over one setting's rows, by each row's verdict under `key` ("before" or "after")."""
    c = {"defective_finding": 0, "defective_named": 0, "sound_finding": 0, "discarded": 0}
    for r in rows:
        if r[key] == "discarded":
            c["discarded"] += 1
        elif r[key] == "finding" and r["label"] == "sound":
            c["sound_finding"] += 1
        elif r[key] == "finding":
            c["defective_finding"] += 1
            c["defective_named"] += r["named"] and (key == "before" or r["named_kept"])
    return c


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--units", required=True, help="TSV with attempt, round and label columns")
    ap.add_argument("--judgments", action="append", default=[], help="TSV with role_attempt and named (yes/no) columns; may repeat")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    with open(args.units, newline="", encoding="utf-8") as fh:
        labels = {(int(r["attempt"]), int(r["round"])): r["label"] for r in csv.DictReader(fh, delimiter="\t")}
    named = set()
    for path in args.judgments:
        with open(path, newline="", encoding="utf-8") as fh:
            named |= {int(r["role_attempt"]) for r in csv.DictReader(fh, delimiter="\t") if r["named"] == "yes"}
    conn = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    newest: dict[tuple, sqlite3.Row] = {}
    for row in conn.execute(f"SELECT id, model, state, result FROM attempts WHERE kind = 'role' AND state IN ({', '.join('?' * len(ANSWERED))}) ORDER BY id", ANSWERED):  # nosec B608 -- placeholders only
        r = json.loads(row["result"])
        unit = (r["subject"]["attempt"], r["subject"]["round"])
        if r.get("role") == "checker" and unit in labels:
            newest[(row["model"], r.get("think"), r.get("reply_cap"), *unit)] = row
    settings: dict[tuple, list[dict]] = collections.defaultdict(list)
    for (model, think, cap, attempt, round_no), row in newest.items():
        r = json.loads(row["result"])
        entry = {"role_attempt": row["id"], "attempt": attempt, "round": round_no, "label": labels[(attempt, round_no)], "before": row["state"], "after": row["state"], "named": row["id"] in named, "named_kept": False, "agreed": []}
        if r.get("parsed") and not r.get("cut_off"):
            content = json.dumps({"findings": [{k: v for k, v in f.items() if k != "dropped"} for f in r["findings"]]})
            again = role_run.judge(content, False, role_run.subject_unit(conn, attempt, round_no))
            entry["after"] = again["verdict"]
            entry["agreed"] = [f["why"] for f in again["findings"] if f["dropped"] == role_run.NO_BREAK]
            entry["named_kept"] = entry["named"] and again["verdict"] == "finding"
            others = [(old.get("dropped"), new["dropped"]) for old, new in zip(r["findings"], again["findings"]) if new["dropped"] != role_run.NO_BREAK]
            if any(old != new for old, new in others):
                raise SystemExit(f"role attempt {row['id']}: a finding's quote check changed between the record and now: {others}")
        settings[(model, think, cap)].append(entry)
    report = []
    for (model, think, cap), rows in sorted(settings.items(), key=str):
        moved = [r for r in rows if r["agreed"]]
        report.append({"model": model, "think": think, "reply_cap": cap, "units": len(rows), "before": tally(rows, "before"), "after": tally(rows, "after"), "findings_agreed": sum(len(r["agreed"]) for r in rows), "moved": moved})
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    for s in report:
        print(f"{s['model']} think {s['think']} cap {s['reply_cap']}: {s['units']} unit(s), {s['findings_agreed']} finding(s) read as agreement")
        for key in ("before", "after"):
            c = s[key]
            print(f"  {key:6}: a finding on {c['defective_finding']} defective (naming the defect on {c['defective_named']}), on {c['sound_finding']} sound; {c['discarded']} discarded")
        for r in s["moved"]:
            print(f"  role attempt {r['role_attempt']} on attempt {r['attempt']} round {r['round']} ({r['label']}): {r['before']} -> {r['after']}")
            for why in r["agreed"]:
                print(f"    {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
