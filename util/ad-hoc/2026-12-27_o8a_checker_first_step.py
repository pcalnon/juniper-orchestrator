#!/usr/bin/env python3
"""O8a's first step: do schema-constrained replies hold, do the models copy their quotes whole, and does the checker's prompt find known defects?

Project:     juniper-orchestrator
Sub-Project: orchestrator (O8a, the adversarial checker replayed)
Author:      Paul Calnon (authored via Amp)
Created:     2026-12-27
Status:      ad-hoc, diagnostic
Retire when: RETAINED -- ad-hoc scripts are kept as provenance of record
Related:     notes/JUNIPER_2026-12-16_JUNIPER-ECOSYSTEM_ORCHESTRATOR-AGENT-DESIGN-AND-DEVELOPMENT-PLAN.md §12.1, §12.5, §12.7 (in juniper-ml);
             util/orchestrator/role_run.py; conf/orchestrator/roles.yaml

The plan's §12.5 makes this O8a's first step, and its §12.7 asks for gpt-oss:20b's thinking level to be measured again
with O8a's own prompt. It sends twelve recorded units (four the lead approved, eight defective: five he sent to rework
and three whose applied diff failed a gate with a defect the diff shows) through role_run's own prompt, call and
mechanical check, to each case in CASES, and prints one JSON row per call. It writes nothing to the orchestrator
database (it opens it read-only) and records no attempt.

It loads each model in turn, which unloads whatever the worker had loaded: run it only with the worker idle and the
queue empty.

Usage: python3 util/ad-hoc/2026-12-27_o8a_checker_first_step.py [--cases N ...] [--variant findings|checks] [--out FILE]
"""

import argparse
import json
import pathlib
import sqlite3
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "util"))
from orchestrator import config, role_run  # noqa: E402

STATE_DB = pathlib.Path.home() / ".local/state/juniper/orchestrator/state.db"
# (attempt, round, label). The first six are the units of juniper-ml's 2026-12-27 think-level probe.
UNITS = [(51, 1, "sound"), (56, 1, "sound"), (240, 1, "sound"), (40, 1, "defective"), (77, 1, "defective"), (137, 2, "defective"), (241, 1, "sound"), (38, 1, "defective"), (107, 2, "defective"), (95, 2, "defective"), (109, 1, "defective"), (157, 2, "defective")]
EARLIER = {51, 56, 240, 40, 77, 137}
# --variant checks: the model lists one check per instruction of the task and flags each broken or not, giving its
# reason before the flag; only the broken checks become findings, which go through the same mechanical check. Tried
# because, in the first cases, both models reported instructions the change keeps ("The change correctly updates
# ...") as findings.
CHECKS_PREAMBLE = """You review a change that another model made to carry out the task below. Such changes often break one of the
task's instructions while appearing to follow it.

List the task's instructions, one check each, in the task's order: what to change and to what, what to keep, where
to make the change, and "change nothing else" when the task says it. For each, compare it with the diff's removed (-)
and added (+) lines. Set broken to true only when the diff does not do what that instruction says; an instruction
the diff carries out has broken false.

Reply with one JSON object and nothing else:
{"checks": [{"instruction": "...", "diff_line": "...", "why": "...", "broken": true or false}]}
- instruction: the instruction's words, copied exactly from the task, character for character.
- diff_line: one whole line of the diff, copied exactly and completely, without its leading "+", "-" or space: the
  line that shows whether the instruction is carried out (for text the task said to change and the diff left as it
  was, that unchanged line).
- why: one sentence.
"""
CHECKS_SCHEMA = {
    "type": "object",
    "properties": {"checks": {"type": "array", "items": {"type": "object", "properties": {"instruction": {"type": "string"}, "diff_line": {"type": "string"}, "why": {"type": "string"}, "broken": {"type": "boolean"}}, "required": ["instruction", "diff_line", "why", "broken"]}}},
    "required": ["checks"],
}


def as_findings(content: str) -> str:
    """A checks reply as the findings reply role_run.judge reads: the broken checks; unparsed text unchanged."""
    try:
        answer = json.loads(content)
    except ValueError:
        return content
    checks = answer.get("checks") if isinstance(answer, dict) else None
    if not isinstance(checks, list):
        return content
    return json.dumps({"findings": [c for c in checks if isinstance(c, dict) and c.get("broken") is True]})


# (model, think, units): think None sends no field.
CASES = [
    ("qwen2.5-coder:7b", None, "all"),
    ("qwen3:8b", False, "all"),
    ("qwen3:8b", True, "all"),
    ("gpt-oss:20b", "medium", "all"),
    ("gpt-oss:20b", "high", "earlier"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="*", type=int, help="run only these CASES, by index")
    parser.add_argument("--variant", choices=("findings", "checks"), default="findings")
    parser.add_argument("--out", help="also write every row, as JSON lines, to this file")
    args = parser.parse_args()
    role = config.load()["roles"]["roles"]["checker"]
    if args.variant == "checks":
        role = {**role, "preamble": CHECKS_PREAMBLE, "schema": CHECKS_SCHEMA}
    conn = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    units = {(a, r): {**role_run.subject_unit(conn, a, r), "label": label} for a, r, label in UNITS}
    rows = []
    for index, (model, think, which) in enumerate(CASES):
        if args.cases and index not in args.cases:
            continue
        for (attempt, rnd), unit in units.items():
            if which == "earlier" and attempt not in EARLIER:
                continue
            msgs = role_run.messages(role, unit)
            started = time.monotonic()
            try:
                reply = role_run.ollama_chat(model, msgs, schema=role["schema"], think=think, num_ctx=role_run.num_ctx(role), reply_cap=role["reply_cap_tokens"], temperature=role["temperature"], timeout=1800)
            except Exception as exc:  # a failed call is a row; the run goes on
                row = {"case": index, "model": model, "think": think, "attempt": attempt, "round": rnd, "error": f"{type(exc).__name__}: {exc}"}
            else:
                message = reply.get("message") or {}
                cut = reply.get("done_reason") == "length" or (reply.get("eval_count") or 0) >= role["reply_cap_tokens"]
                content = message.get("content") or ""
                judged = role_run.judge(as_findings(content) if args.variant == "checks" else content, cut, unit)
                row = {
                    "case": index, "variant": args.variant, "model": model, "think": think, "attempt": attempt, "round": rnd, "label": unit["label"],
                    "wall_s": round(time.monotonic() - started, 1), "load_s": round((reply.get("load_duration") or 0) / 1e9, 1),
                    "prompt_tokens": reply.get("prompt_eval_count"), "output_tokens": reply.get("eval_count"), "done_reason": reply.get("done_reason"),
                    "reasoning_chars": len(message.get("thinking") or ""), "parsed": judged["parsed"], "cut_off": judged["cut_off"],
                    "findings": len(judged["findings"]), "kept": judged["kept"], "dropped": [f["dropped"] for f in judged["findings"] if f.get("dropped")],
                    "verdict": judged["verdict"], "agrees": judged["verdict"] != "discarded" and (judged["verdict"] == "finding") == (unit["label"] == "defective"),
                    "kept_findings": [{k: f.get(k) for k in ("instruction", "diff_line", "why")} for f in judged["findings"] if not f.get("dropped")],
                    "dropped_findings": [{k: f.get(k) for k in ("instruction", "diff_line")} for f in judged["findings"] if f.get("dropped")],
                }
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
