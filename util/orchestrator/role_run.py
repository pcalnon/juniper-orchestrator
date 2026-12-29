"""Run a local role agent on one unit that code prepared, check its reply against the unit, record it (phase O8a).

Project:     juniper-orchestrator
Sub-Project: orchestrator
Author:      Paul Calnon (authored via Amp)
Created:     2026-12-27
Status:      permanent utility (phase O8a)
Related:     notes/JUNIPER_2026-12-16_JUNIPER-ECOSYSTEM_ORCHESTRATOR-AGENT-DESIGN-AND-DEVELOPMENT-PLAN.md (§12, in juniper-ml);
             conf/orchestrator/roles.yaml; tests/test_orchestrator.py

A local model has no tools (§12.1), so code prepares the whole unit and puts it in one prompt. The only role built is
the adversarial checker (§12.2, §12.3): its unit is one recorded attempt's diff for one round and that attempt's
task. The model answers with a schema-constrained JSON object (roles.yaml `schema`, sent as Ollama's `format`), and
with the `think` setting roles.yaml gives the model: `local_attempt.ollama_chat` sends none, and gpt-oss:20b spends
the whole reply on reasoning without one (§12.1). A model's entry may also set its own `reply_cap_tokens` over the
role's: gpt-oss:20b at `think: high` needs 8,192 where the role's 4,096 cut it off (§12.1, §12.7).

The mechanical check (§12.2) keeps a finding only when its `instruction` is a verbatim part of the task as shown (at
least MIN_INSTRUCTION characters) and its `diff_line` is one whole line of the diff, with or without the diff's own
"+", "-" or " " marker. A quote that is only part of a line is dropped: a fragment points the lead at nothing he can
find again. Before the quotes are looked at, a finding whose `why` says the change does what the task asks, and names
no break, is dropped as agreement (reports_no_break): qwen3-coder:30b wrote "correctly replaces ..., fulfilling the
task's requirement" into the findings list on 6 of 61 sound units (plan §9.18). A reply is `discarded` when it does
not parse, was cut off at the reply cap, or lost every finding it reported and at least one of them to a quote;
otherwise it is `finding` (at least one kept) or `no-finding` (none reported, or every one was agreement). An error
that is not the model's (Ollama down, a unit that cannot be read) is `error`.

Each run is an attempt of kind 'role' on the judged attempt's task, its findings in `attempts.result` and its prompt,
reply and reasoning under the primary checkout's tmp/orchestrator/roles/<id>/. A finding is a lead for the lead,
never a verdict (§12.7): nothing here changes a task's state.

The line check (plan §12.8, phase O8e) is a role whose engine is code (roles.yaml `engine: code`, its one "model"
`code`): run() calls line_check.check on the same unit, with the task's files and the target file at the attempt's
base commit, so the role attempt record, `role compare`, the ledger and the bar apply unchanged. shadow() runs it on
every round of a local attempt once local_attempt.run has recorded the attempt, and unseen_units() gives the units
only the shadow saw, for §12.8's measure.

compare() reads a role's latest answer per (unit, model), under the model's current `think` and reply cap, against
labels (sound or defective) and returns §12.4's
counts: findings on defective units, false alarms on sound ones, discarded replies, and, from the lead's judgments of
each finding on a defective unit, how many named the actual defect.
"""

from __future__ import annotations

import json
import re
import subprocess  # nosec B404 -- git show, fixed argv
import time
import urllib.request
from pathlib import Path

from orchestrator import config, context_pack, db, line_check, local_attempt, sandbox

UNITS = config.ROLE_UNITS
SUBJECT_KINDS = ("shadow", "live", "probe")  # attempts that leave a diff per round
MIN_INSTRUCTION = 8
HEADER = re.compile(r"^(diff --git |index [0-9a-f]+\.\.[0-9a-f]+|new file mode |deleted file mode |similarity index |rename (from|to) )")
VERDICTS = ("finding", "no-finding", "discarded")
# reports_no_break: words that say the change follows the task, words that say it does not, and quoted text, which is
# the task's or the diff's and not the model's judgment ('Round 3 is not warranted.' holds a "not" that reports nothing).
AGREES = re.compile(r"\b(correctly|as instructed|as (?:the task )?(?:asked|asks|required|requires|requested|specified)|match(?:es|ing) exactly|exactly what the task|follows the (?:task|instruction)|aligns with|fulfil+(?:s|ing))\b", re.IGNORECASE)
BREAKS = re.compile(r"\b(not|no|never|but|however|instead|although|though|yet|except|without|missing|still|only|rather than|incorrect\w*|wrong\w*|fail\w*|break\w*|violat\w*)\b|n't\b", re.IGNORECASE)
QUOTED = re.compile(r"`[^`]*`|\"[^\"]*\"|(?<!\w)'[^']*'(?!\w)")
NO_BREAK = "its why reports no break"


class RoleError(Exception):
    pass


def model_spec(role: dict, model: str) -> dict:
    """The model's entry in a role's `models`, or a bare one for a model the role does not list."""
    return next((m for m in role["models"] if m["name"] == model), {"name": model})


def subject_unit(conn, attempt_id: int, round_no: int | None = None) -> dict:
    """A checker unit: the attempt's task and the diff its round `round_no` applied (default: its last round with a
    diff). The diff's per-file `diff --git` and `index` lines are left out; its ---/+++ lines and hunks stay."""
    row = conn.execute("SELECT a.id, a.kind, a.task_id, a.base_sha, a.results_dir, a.result, t.title, t.description, t.files FROM attempts a JOIN tasks t ON t.id = a.task_id WHERE a.id = ?", (attempt_id,)).fetchone()
    if row is None:
        raise RoleError(f"no attempt {attempt_id}")
    if row["kind"] not in SUBJECT_KINDS or not row["results_dir"]:
        raise RoleError(f"attempt {attempt_id} is of kind {row['kind']}: only a {', '.join(SUBJECT_KINDS)} attempt has a diff to judge")
    rounds = [r["round"] for r in (json.loads(row["result"] or "{}").get("rounds") or [])]
    diffs = {n: Path(row["results_dir"]) / f"round-{n}" / "attempt.diff" for n in rounds}
    with_diff = [n for n in rounds if diffs[n].is_file()]
    if round_no is None:
        if not with_diff:
            raise RoleError(f"attempt {attempt_id} has no round with a diff")
        round_no = with_diff[-1]
    elif round_no not in with_diff:
        raise RoleError(f"attempt {attempt_id} has no diff for round {round_no}")
    diff = diffs[round_no].read_text(encoding="utf-8", errors="replace")
    diff = "".join(line for line in diff.splitlines(keepends=True) if not HEADER.match(line))
    if not diff.strip():
        raise RoleError(f"attempt {attempt_id} round {round_no}: its diff is empty")
    return {"attempt": attempt_id, "round": round_no, "task_id": row["task_id"], "base_sha": row["base_sha"], "title": row["title"], "description": row["description"] or "", "files": json.loads(row["files"] or "[]"), "diff": diff}


def reply_cap(role: dict, model: str) -> int:
    """The model's own `reply_cap_tokens` in the role's `models`, else the role's; None for a role run by code."""
    return model_spec(role, model).get("reply_cap_tokens", role.get("reply_cap_tokens"))


def num_ctx(role: dict, model: str) -> int:
    """One context size per role and model, the role's largest prompt plus the model's reply: Ollama reloads a model
    whenever the size changes, and a per-unit size cost 7 to 9 s a call on qwen2.5-coder:7b (measured 2026-12-27)."""
    return role["unit_budget_tokens"] + reply_cap(role, model) + 512


def task_text(unit: dict) -> str:
    return f"{unit['title']}\n{unit['description']}"


def messages(role: dict, unit: dict) -> list[dict]:
    user = f"TASK\n{task_text(unit)}\n\nDIFF\n{unit['diff']}\nCheck every instruction of the task, then reply with the JSON object only.\n"
    return [{"role": "system", "content": role["preamble"]}, {"role": "user", "content": user}]


def ollama_chat(model: str, msgs: list[dict], *, schema: dict, think, num_ctx: int, reply_cap: int, temperature: float, timeout: float) -> dict:
    """One schema-constrained call. `think` is sent only when the role sets it for this model."""
    body = {"model": model, "stream": False, "messages": msgs, "format": schema, "options": {"num_ctx": num_ctx, "temperature": temperature, "num_predict": reply_cap}}
    if think is not None:
        body["think"] = think
    req = urllib.request.Request(f"{local_attempt.OLLAMA}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310 -- fixed loopback URL
        return json.loads(resp.read())


def diff_lines(diff: str) -> list[str]:
    """The diff's hunk lines (context, removed and added), each with its marker."""
    return [line for line in diff.splitlines() if line[:1] in (" ", "+", "-") and not line.startswith(("+++ ", "--- "))]


def reports_no_break(why: str) -> bool:
    """Whether a finding's `why` agrees with the change: outside its quotes it says the change follows the task and
    has no word of contrast or negation. Either half missing keeps the finding: a kept agreement costs the lead one
    look, a dropped break costs him the defect."""
    said = QUOTED.sub(" ", why)
    return bool(AGREES.search(said)) and not BREAKS.search(said)


def check_finding(finding, unit: dict) -> str | None:
    """Why a finding fails the mechanical check, or None when it reports a break and both its quotes are in the unit."""
    if not isinstance(finding, dict) or not all(isinstance(finding.get(k), str) for k in ("instruction", "diff_line", "why")):
        return "not a finding with instruction, diff_line and why"
    if reports_no_break(finding["why"]):
        return NO_BREAK
    instruction = finding["instruction"].strip()
    if len(instruction) < MIN_INSTRUCTION:
        return f"its instruction is under {MIN_INSTRUCTION} characters"
    if instruction not in task_text(unit):
        return "its instruction is not in the task"
    quote = finding["diff_line"].rstrip("\r\n").rstrip()
    if not quote.strip():
        return "its diff_line is empty"
    lines = diff_lines(unit["diff"])
    if any(quote == line.rstrip() or quote == line[1:].rstrip() for line in lines):
        return None
    if any(quote.strip() in line for line in lines):
        return "its diff_line is part of a line, not the whole line"
    return "its diff_line is not in the diff"


def judge(content: str, cut_off: bool, unit: dict) -> dict:
    """Parse a reply and apply the mechanical check: {parsed, cut_off, findings (each with `dropped`), kept, verdict}."""
    try:
        answer = json.loads(content)
    except ValueError:
        answer = None
    findings = answer.get("findings") if isinstance(answer, dict) else None
    if cut_off or not isinstance(findings, list):
        return {"parsed": isinstance(findings, list), "cut_off": cut_off, "findings": findings if isinstance(findings, list) else [], "kept": 0, "verdict": "discarded"}
    checked = [{**(f if isinstance(f, dict) else {"raw": f}), "dropped": check_finding(f, unit)} for f in findings]
    kept = sum(1 for f in checked if f["dropped"] is None)
    agreed = all(f["dropped"] == NO_BREAK for f in checked)  # none reported, or every one says the change is right
    verdict = "finding" if kept else ("no-finding" if agreed else "discarded")
    return {"parsed": True, "cut_off": False, "findings": checked, "kept": kept, "verdict": verdict}


def is_code(role: dict) -> bool:
    """Whether code runs the role (roles.yaml `engine: code`, the line check) rather than a model."""
    return role.get("engine") == "code"


def base_reader(conn, unit: dict, repo: Path | None = None):
    """A reader of the unit's files at its base commit, in `repo` or else the checkout of its task's arc's target:
    path -> its lines, or None when the commit has no such file."""
    if repo is None:
        arc = conn.execute("SELECT a.target FROM tasks t JOIN arcs a ON a.id = t.arc_id WHERE t.id = ?", (unit["task_id"],)).fetchone()
        repo = sandbox.target_checkout(config.checkout(), arc["target"])

    def read(path: str) -> list[str] | None:
        shown = subprocess.run(["git", "-C", str(repo), "show", f"{unit['base_sha']}:{path}"], capture_output=True, text=True, errors="replace", check=False)
        return shown.stdout.splitlines() if shown.returncode == 0 else None

    return read


def run(conn, cfg: dict, role_name: str, attempt_id: int, model: str, round_no: int | None = None, chat=None, results: Path | None = None, timeout: float = 900, repo: Path | None = None, shadow: bool = False) -> dict:
    """Run one role agent on one unit and record it as an attempt of kind 'role'; return the recorded result. A role
    that code runs (is_code) calls line_check.check with the unit's files at its base commit, read in `repo` (default:
    the target checkout of the task's arc), and records its `version`; `shadow` marks a run that role_run.shadow made
    on a local attempt just recorded, which `role compare --unseen` counts."""
    role = (cfg["roles"]["roles"]).get(role_name)
    if role is None:
        raise RoleError(f"no role {role_name!r} in roles.yaml")
    unit = subject_unit(conn, attempt_id, round_no)
    code = is_code(role)
    msgs = None if code else messages(role, unit)
    tokens = None if code else sum(context_pack.tokens(m["content"]) for m in msgs)
    if tokens is not None and tokens > role["unit_budget_tokens"]:
        raise RoleError(f"refused: attempt {attempt_id} round {unit['round']} makes a {tokens}-token prompt, over the role's unit_budget_tokens {role['unit_budget_tokens']}")
    think = model_spec(role, model).get("think")
    cap = reply_cap(role, model)
    role_id = db.start_attempt(conn, unit["task_id"], "role", model, unit["base_sha"], None)
    out = Path(results or sandbox.results_root(config.checkout())) / "roles" / str(role_id)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"role": role_name, "subject": {"attempt": attempt_id, "round": unit["round"]}, "think": think, "prompt_tokens_estimate": tokens, "reply_cap": cap}
    if code:
        result.update(engine="code", version=line_check.VERSION)
    if shadow:
        result["shadow"] = True
    state = "error"
    try:
        if code:
            started = time.monotonic()
            found = line_check.check(unit, unit["diff"], base_reader(conn, unit, repo))
            result["model_seconds"] = round(time.monotonic() - started, 3)
            kept = len(found["findings"])
            result.update(findings=[{**f, "dropped": None} for f in found["findings"]], checked=found["checked"], kept=kept, verdict="finding" if kept else "no-finding")
            state = result["verdict"]
            return result
        (out / "prompt.json").write_text(json.dumps(msgs, indent=2), encoding="utf-8")
        started = time.monotonic()
        reply = (chat or ollama_chat)(model, msgs, schema=role["schema"], think=think, num_ctx=num_ctx(role, model), reply_cap=cap, temperature=role["temperature"], timeout=timeout)
        result["model_seconds"] = round(time.monotonic() - started, 1)
        message = reply.get("message") or {}
        content = message.get("content") or ""
        (out / "reply.txt").write_text(content, encoding="utf-8")
        if message.get("thinking"):
            (out / "thinking.txt").write_text(message["thinking"], encoding="utf-8")
        result["ollama"] = {k: reply.get(k) for k in ("prompt_eval_count", "eval_count", "load_duration", "total_duration", "done_reason")}
        result["reasoning_chars"] = len(message.get("thinking") or "")
        result.update(judge(content, reply.get("done_reason") == "length" or (reply.get("eval_count") or 0) >= cap, unit))
        state = result["verdict"]
        return result
    except Exception as exc:  # a fault in code the role runs is recorded like a model's unreachable server
        if not (code or isinstance(exc, (OSError, ValueError))):
            raise
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        try:
            (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        finally:
            db.finish_attempt(conn, role_id, state, None, result, str(out))
        result.update({"attempt_id": role_id, "state": state, "results_dir": str(out)})


def shadow(conn, cfg: dict, attempt_id: int, repo: Path | None = None, results: Path | None = None) -> dict:
    """Run every role that code runs (is_code) on each round of a local attempt that applied a diff, once the
    attempt is recorded (plan §12.8): the line check in shadow. It feeds nothing back to the model and changes no
    task or attempt; each run is a role attempt marked `shadow`. It never raises an Exception: a fault is recorded per
    run as `error`, or returned, so it cannot fail the attempt. Returns {role: [{round, state, kept, attempt_id} or
    {round, skipped} or {round, error}]} or {"error": ...}."""
    summary: dict = {}
    try:
        row = conn.execute("SELECT result FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
        rounds = [s["round"] for s in json.loads(row["result"] or "{}").get("rounds") or [] if s.get("diff_sha")]
        for name, role in cfg["roles"]["roles"].items():
            if not is_code(role):
                continue
            for model in (m["name"] for m in role["models"]):
                for n in rounds:
                    try:
                        r = run(conn, cfg, name, attempt_id, model, n, results=results, repo=repo, shadow=True)
                        summary.setdefault(name, []).append({"round": n, "state": r["state"], "kept": r.get("kept"), "attempt_id": r["attempt_id"]})
                    except RoleError as exc:  # an empty diff: nothing to check
                        summary.setdefault(name, []).append({"round": n, "skipped": str(exc)})
                    except Exception as exc:  # noqa: BLE001 -- the shadow must not fail the attempt
                        summary.setdefault(name, []).append({"round": n, "error": f"{type(exc).__name__}: {exc}"})
    except Exception as exc:  # noqa: BLE001
        summary["error"] = f"{type(exc).__name__}: {exc}"
    return summary


VERDICT_LABELS = {"approve": "sound", "rework": "defective", "exclude": None}


def unseen_units(conn, role_name: str, verdicts: dict | None = None) -> dict:
    """The units a role saw only in shadow (plan §12.8): every round that role_run.shadow ran `role_name` on, unless
    an earlier round of any attempt applied the same diff to the same task (that diff was seen, or is a repeat).
    A round that failed a gate is `defective` (gate `failed`); one that passed takes the lead's verdict, `approve`
    sound or `rework` defective (gate `passed`), and is `unjudged` without one. `verdicts` maps (attempt, round) or
    (attempt, None), for the attempt's passing round, to approve, rework or exclude; `exclude` drops a round whose
    defect the diff does not show, as §12.3's sort did. Returns {units, unjudged, excluded, repeats}."""
    verdicts = verdicts or {}
    shadowed = {(r[0], r[1]) for r in conn.execute("SELECT json_extract(result, '$.subject.attempt'), json_extract(result, '$.subject.round') FROM attempts WHERE kind = 'role' AND json_extract(result, '$.role') = ? AND json_extract(result, '$.shadow') = 1", (role_name,))}
    seen: set = set()
    found: dict = {"units": [], "unjudged": [], "excluded": [], "repeats": []}
    marks = ",".join("?" * len(SUBJECT_KINDS))
    for a in conn.execute(f"SELECT id, task_id, result FROM attempts WHERE kind IN ({marks}) ORDER BY id", SUBJECT_KINDS):  # nosec B608 -- placeholders only
        for step in json.loads(a["result"] or "{}").get("rounds") or []:
            if not step.get("diff_sha"):
                continue
            key, fresh = (a["task_id"], step["diff_sha"]), (a["task_id"], step["diff_sha"]) not in seen
            seen.add(key)
            if (a["id"], step["round"]) not in shadowed:
                continue
            unit = {"attempt": a["id"], "round": step["round"], "gate": "passed" if step.get("state") == "passed" else "failed"}
            if not fresh:
                found["repeats"].append(unit)
                continue
            verdict = verdicts.get((a["id"], step["round"])) or (verdicts.get((a["id"], None)) if unit["gate"] == "passed" else None)
            if verdict == "exclude":
                found["excluded"].append(unit)
            elif unit["gate"] == "failed" or verdict:
                found["units"].append({**unit, "label": "defective" if unit["gate"] == "failed" else VERDICT_LABELS[verdict]})
            else:
                found["unjudged"].append(unit)
    return found


def latest(conn, role: dict, role_name: str, attempt_id: int, round_no: int, model: str):
    """The newest answered (not `error`) role attempt of `role_name` by `model` on one unit, given with the `think`
    setting and reply cap the role gives the model now (for a role code runs, under line_check.VERSION), or None. An
    answer given under another setting is another instrument's: counting it would mix two rounds under one model's
    name."""
    return conn.execute(
        "SELECT * FROM attempts WHERE kind = 'role' AND model = ? AND state IN ('finding', 'no-finding', 'discarded') AND json_extract(result, '$.role') = ?"
        " AND json_extract(result, '$.subject.attempt') = ? AND json_extract(result, '$.subject.round') = ?"
        " AND json_extract(result, '$.think') IS ? AND json_extract(result, '$.reply_cap') IS ? AND json_extract(result, '$.version') IS ? ORDER BY id DESC LIMIT 1",
        (model, role_name, attempt_id, round_no, model_spec(role, model).get("think"), reply_cap(role, model), line_check.VERSION if is_code(role) else None),
    ).fetchone()


def compare(conn, cfg: dict, role_name: str, units: list[dict], models: list[str], judgments: dict[int, bool] | None = None) -> dict:
    """§12.4's counts per model over labeled units ({attempt, round, label}: sound or defective), and one ledger row
    per (unit, model). `judgments` maps a role attempt's id to whether its finding names the unit's actual defect,
    as the lead judged; a defective unit with a finding but no judgment counts as unjudged. `rules` counts, per rule
    a finding names (the line check's), the sound and the defective units it put a finding on: a finding on a sound
    unit is one that would have failed an attempt the gates and the lead passed, which the Overtoad's ruling of
    2026-12-29 asks to be counted before a finding may fail an attempt (plan §12.8)."""
    judgments = judgments or {}
    role = cfg["roles"]["roles"][role_name]
    ledger, per = [], {}
    for model in models:
        c = per[model] = {"units": 0, "answered": 0, "missing": 0, "defective": 0, "defective_finding": 0, "defective_named": 0, "defective_unjudged": 0, "sound": 0, "sound_finding": 0, "discarded": 0, "findings_dropped": 0, "seconds": 0.0, "rules": {}}
        for u in units:
            c["units"] += 1
            c[u["label"]] += 1
            row = latest(conn, role, role_name, u["attempt"], u["round"], model)
            entry = {"attempt": u["attempt"], "round": u["round"], "label": u["label"], "gate": u.get("gate"), "model": model, "role_attempt": None, "verdict": "missing", "named": None, "findings": []}
            ledger.append(entry)
            if row is None:
                c["missing"] += 1
                continue
            r = json.loads(row["result"])
            c["answered"] += 1
            c["seconds"] += r.get("model_seconds") or 0
            c["findings_dropped"] += sum(1 for f in r.get("findings") or [] if f.get("dropped"))
            entry.update(role_attempt=row["id"], verdict=row["state"], findings=[f for f in r.get("findings") or [] if not f.get("dropped")])
            for rule in sorted({f["rule"] for f in entry["findings"] if f.get("rule")}):  # the line check's findings name their rule
                c["rules"].setdefault(rule, {"sound": 0, "defective": 0})[u["label"]] += 1
            if row["state"] == "discarded":
                c["discarded"] += 1
            elif row["state"] == "finding" and u["label"] == "sound":
                c["sound_finding"] += 1
            elif row["state"] == "finding":
                c["defective_finding"] += 1
                entry["named"] = judgments.get(row["id"])
                if entry["named"] is True:
                    c["defective_named"] += 1
                elif entry["named"] is None:
                    c["defective_unjudged"] += 1
        c["seconds"] = round(c["seconds"], 1)
        c["bar"] = bar(c)
    return {"role": role_name, "models": per, "ledger": ledger}


def bar(c: dict) -> dict:
    """§12.7's bar, ruling 3: at least 30 units and 10 known defective; a finding naming the defect on at least 8 in
    10 defective units; a finding on at most 2 in 10 sound units; at most 1 reply in 10 discarded. `named` counts only
    findings the lead judged to name the defect, so it is a floor while some are unjudged."""
    answered = c["answered"] or 1
    checks = {
        "units": c["answered"] >= 30 and c["defective"] >= 10,
        "named": c["defective"] > 0 and c["defective_named"] >= 0.8 * c["defective"],
        "false_alarms": c["sound"] > 0 and c["sound_finding"] <= 0.2 * c["sound"],
        "discarded": c["discarded"] <= 0.1 * answered,
    }
    return {**checks, "met": all(checks.values()) and c["missing"] == 0 and c["defective_unjudged"] == 0}
