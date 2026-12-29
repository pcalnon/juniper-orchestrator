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

compare() reads a role's latest answer per (unit, model), under the model's current `think` and reply cap, against
labels (sound or defective) and returns §12.4's
counts: findings on defective units, false alarms on sound ones, discarded replies, and, from the lead's judgments of
each finding on a defective unit, how many named the actual defect.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

from orchestrator import config, context_pack, db, local_attempt, sandbox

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
    row = conn.execute("SELECT a.id, a.kind, a.task_id, a.base_sha, a.results_dir, a.result, t.title, t.description FROM attempts a JOIN tasks t ON t.id = a.task_id WHERE a.id = ?", (attempt_id,)).fetchone()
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
    return {"attempt": attempt_id, "round": round_no, "task_id": row["task_id"], "base_sha": row["base_sha"], "title": row["title"], "description": row["description"] or "", "diff": diff}


def reply_cap(role: dict, model: str) -> int:
    """The model's own `reply_cap_tokens` in the role's `models`, else the role's."""
    return model_spec(role, model).get("reply_cap_tokens", role["reply_cap_tokens"])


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


def run(conn, cfg: dict, role_name: str, attempt_id: int, model: str, round_no: int | None = None, chat=None, results: Path | None = None, timeout: float = 900) -> dict:
    """Run one role agent on one unit and record it as an attempt of kind 'role'; return the recorded result."""
    role = (cfg["roles"]["roles"]).get(role_name)
    if role is None:
        raise RoleError(f"no role {role_name!r} in roles.yaml")
    unit = subject_unit(conn, attempt_id, round_no)
    msgs = messages(role, unit)
    tokens = sum(context_pack.tokens(m["content"]) for m in msgs)
    if tokens > role["unit_budget_tokens"]:
        raise RoleError(f"refused: attempt {attempt_id} round {unit['round']} makes a {tokens}-token prompt, over the role's unit_budget_tokens {role['unit_budget_tokens']}")
    think = model_spec(role, model).get("think")
    cap = reply_cap(role, model)
    role_id = db.start_attempt(conn, unit["task_id"], "role", model, unit["base_sha"], None)
    out = Path(results or sandbox.results_root(config.checkout())) / "roles" / str(role_id)
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"role": role_name, "subject": {"attempt": attempt_id, "round": unit["round"]}, "think": think, "prompt_tokens_estimate": tokens, "reply_cap": cap}
    state = "error"
    try:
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
    except (OSError, ValueError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result
    finally:
        try:
            (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        finally:
            db.finish_attempt(conn, role_id, state, None, result, str(out))
        result.update({"attempt_id": role_id, "state": state, "results_dir": str(out)})


def latest(conn, role: dict, role_name: str, attempt_id: int, round_no: int, model: str):
    """The newest answered (not `error`) role attempt of `role_name` by `model` on one unit, given with the `think`
    setting and reply cap the role gives the model now, or None. An answer given under another setting is another
    instrument's: counting it would mix two rounds under one model's name."""
    return conn.execute(
        "SELECT * FROM attempts WHERE kind = 'role' AND model = ? AND state IN ('finding', 'no-finding', 'discarded') AND json_extract(result, '$.role') = ?"
        " AND json_extract(result, '$.subject.attempt') = ? AND json_extract(result, '$.subject.round') = ?"
        " AND json_extract(result, '$.think') IS ? AND json_extract(result, '$.reply_cap') = ? ORDER BY id DESC LIMIT 1",
        (model, role_name, attempt_id, round_no, model_spec(role, model).get("think"), reply_cap(role, model)),
    ).fetchone()


def compare(conn, cfg: dict, role_name: str, units: list[dict], models: list[str], judgments: dict[int, bool] | None = None) -> dict:
    """§12.4's counts per model over labeled units ({attempt, round, label}: sound or defective), and one ledger row
    per (unit, model). `judgments` maps a role attempt's id to whether its finding names the unit's actual defect,
    as the lead judged; a defective unit with a finding but no judgment counts as unjudged."""
    judgments = judgments or {}
    role = cfg["roles"]["roles"][role_name]
    ledger, per = [], {}
    for model in models:
        c = per[model] = {"units": 0, "answered": 0, "missing": 0, "defective": 0, "defective_finding": 0, "defective_named": 0, "defective_unjudged": 0, "sound": 0, "sound_finding": 0, "discarded": 0, "findings_dropped": 0, "seconds": 0.0}
        for u in units:
            c["units"] += 1
            c[u["label"]] += 1
            row = latest(conn, role, role_name, u["attempt"], u["round"], model)
            entry = {"attempt": u["attempt"], "round": u["round"], "label": u["label"], "model": model, "role_attempt": None, "verdict": "missing", "named": None, "findings": []}
            ledger.append(entry)
            if row is None:
                c["missing"] += 1
                continue
            r = json.loads(row["result"])
            c["answered"] += 1
            c["seconds"] += r.get("model_seconds") or 0
            c["findings_dropped"] += sum(1 for f in r.get("findings") or [] if f.get("dropped"))
            entry.update(role_attempt=row["id"], verdict=row["state"], findings=[f for f in r.get("findings") or [] if not f.get("dropped")])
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
