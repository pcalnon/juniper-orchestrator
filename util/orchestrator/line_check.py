"""The line check in code: rules that read a task, the diff an attempt applied and the file as the attempt found it (phase O8e).

Project:     juniper-orchestrator
Sub-Project: orchestrator
Author:      Paul Calnon (authored via Amp)
Created:     2026-12-29
Status:      permanent utility (phase O8e)
Related:     notes/JUNIPER_2026-12-16_JUNIPER-ECOSYSTEM_ORCHESTRATOR-AGENT-DESIGN-AND-DEVELOPMENT-PLAN.md (§12.8, in juniper-ml);
             util/orchestrator/role_run.py; conf/orchestrator/roles.yaml (role `line-check`); tests/test_orchestrator.py

The model checker's misses were instructions held against a line (plan §9.17, §9.18): a phrase the task says to keep,
a key the task writes, the line the task names. Code compares those exactly, and it can read the target file at the
attempt's base commit, which a model's unit never held. Each rule reads a phrase the lead's task descriptions use and
returns findings in the checker's shape (`instruction`, `diff_line`, `why`) plus its `rule`, or None when the unit
gives it nothing to check. A rule that reads phrasing the task does not use checks nothing: that fails safe, as no
finding, and `checked` says which rules ran.

The rules are juniper-ml's prototype, util/ad-hoc/2026-12-28_orch_o8_line_check_prototype.py, with one change: the
`call` rule reads an added call whole, across its lines, with `ast`, where the prototype read its first line only
and so reported a key missing from attempt 49's six-line call that the call holds (§12.8, "Limits"). They were
written with the 39 defective units of §9.17 in view, so their counts there are a fit; their measure is the unseen
attempts they run on in shadow (role_run.shadow).

check() is pure apart from the `base` reader it is given; it raises on nothing a diff or task can hold.
"""

from __future__ import annotations

import ast
import re
import textwrap
from typing import Callable

VERSION = 1  # bump when a rule changes what it reports: role compare counts only answers given at the current version
MIN_LOCATED = 20  # a quote shorter than this is not looked for in the file: it would be found anywhere
MAX_CALL_LINES = 20
STOP = set("a an and are as at be both but by each every for from in into is it its of on one or that the their them then there this those to was were which with keep keeping kept rest item line lines comment caution".split())
URL = re.compile(r"https?://[^\s)>\]]+")
PYLIT = r'r?"(?:[^"\\\n]|\\.)*"'
NAMED_LINE = re.compile(r"The one line to change is line (\d+) of (\S+), which reads exactly:\n\n(.*)\n\nCopy that whole line")
HUNK = re.compile(r"@@ -(\d+)(?:,\d+)? \+(\d+)")

Reader = Callable[[str], "list[str] | None"]


def parse_diff(diff: str) -> list[dict]:
    """Per file: its path and its removed and added lines as (line number, text), and its context lines as (old, new,
    text)."""
    files, cur, old, new = [], None, 0, 0
    for line in diff.splitlines():
        if line.startswith("--- "):
            continue
        if line.startswith("+++ "):
            cur = {"path": line[6:] if line.startswith("+++ b/") else line[4:], "removed": [], "added": [], "context": []}
            files.append(cur)
            continue
        m = HUNK.match(line)
        if m:
            old, new = int(m[1]), int(m[2])
            continue
        if cur is None:
            continue
        if line[:1] == "-":
            cur["removed"].append((old, line[1:]))
            old += 1
        elif line[:1] == "+":
            cur["added"].append((new, line[1:]))
            new += 1
        else:
            cur["context"].append((old, new, line[1:]))
            old, new = old + 1, new + 1
    return files


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class Unit:
    """One task, the diff an attempt applied for it, and its first file as the attempt found it."""

    def __init__(self, task: dict, diff: str, base: Reader):
        self.description = task.get("description") or ""
        self.task = f"{task.get('title') or ''}\n{self.description}"
        self.files = list(task.get("files") or [])
        self.target = self.files[0] if self.files else None
        self.diff = parse_diff(diff)
        self.own = next((f for f in self.diff if f["path"] == self.target), {"path": self.target, "removed": [], "added": [], "context": []})
        self.base = (base(self.target) or []) if self.target else []
        named = NAMED_LINE.search(self.description)
        self.named = (int(named[1]), named[3]) if named else None
        self.prose = self.description[: named.start()] if named else self.description  # the instruction, without the named-line block
        self.insert = re.search(r"\b[Aa]dd an? (?:(\w+)\(\) call|(\w+) entry)", self.prose)
        self.removed = [t for _, t in self.own["removed"]]
        self.added = [t for _, t in self.own["added"]]

    def quotes(self) -> list[str]:
        """The prose's double-quoted texts. Quotes inside a quote split it into pieces, which are still pieces of the
        quoted text."""
        return [q for q in re.findall(r'"([^"\n]+)"', self.prose) if q.strip()]

    def locate(self, quote: str) -> list[tuple[int, int]]:
        """The (first, last) line numbers of each place the base file holds `quote`, across line breaks."""
        want = squash(quote)
        if len(want) < MIN_LOCATED or not self.base:
            return []
        starts, parts, at = [], [], 0
        for n, line in enumerate(self.base, 1):
            piece = squash(line)
            if piece:
                starts.append((at, n))
                parts.append(piece)
                at += len(piece) + 1
        text, spans, i = " ".join(parts), [], -1
        while (i := text.find(want, i + 1)) >= 0:
            first = max(n for a, n in starts if a <= i)
            last = max(n for a, n in starts if a <= i + len(want) - 1)
            spans.append((first, last))
        return spans

    def target_spans(self) -> list[tuple[int, int]]:
        """The lines the task points at: its named line, else every place the file holds one of its quotes."""
        if self.named:
            return [(self.named[0], self.named[0])]
        return [span for q in self.quotes() for span in self.locate(q)]


def finding(rule: str, instruction: str, diff_line: str, why: str) -> dict:
    return {"rule": rule, "instruction": instruction, "diff_line": diff_line, "why": why}


# Each rule returns None when the unit gives it nothing to check, else its findings (an empty list: checked, clean).


def rule_file(u: Unit) -> list[dict] | None:
    """The change writes a file other than the one the task edits."""
    return [finding("file", u.target or "", (f["added"] or f["removed"])[0][1], f"the change writes {f['path']}, and the task edits {u.target}") for f in u.diff if f["path"] != u.target and (f["added"] or f["removed"])]


def rule_residue(u: Unit) -> list[dict] | None:
    """An added line begins with an excerpt's line number, which no removed line did."""
    if not u.added or any(re.match(r"\d+: ?", t) for t in u.removed):
        return None
    return [finding("residue", "", t, "the added line begins with an excerpt line number") for t in u.added if re.match(r"\d{1,5}: ?\S|\d{1,5}: ?$", t)][:1]


def rule_place(u: Unit) -> list[dict] | None:
    """An edit task quotes the text to change, or names its line. The change must touch it, and must not remove lines
    outside it."""
    spans = [] if u.insert else u.target_spans()
    if not spans:
        return None

    def inside(n: int) -> bool:
        return any(a <= n <= b for a, b in spans)

    touched = [n for n, _ in u.own["removed"] if inside(n)]
    out = []
    if not touched:
        line = (u.own["removed"] or u.own["added"] or [(0, "")])[0][1]
        out.append(finding("place", "", line, f"the task quotes text at line(s) {', '.join(f'{a}-{b}' if a != b else str(a) for a, b in sorted(set(spans)))} of the file, and the change removes none of it"))
    outside = [(n, t) for n, t in u.own["removed"] if not inside(n)]
    if touched and outside:
        out.append(finding("extent", "Change nothing else", outside[0][1], f"the change also removes {len(outside)} line(s) the task does not quote, first line {outside[0][0]}"))
    return out


def rule_untouched(u: Unit) -> list[dict] | None:
    """The task quotes a whole line of the file as text to change, and the change leaves that line as it was."""
    if u.insert or u.named or not u.own["removed"]:
        return None
    whole = [(q, a) for q in u.quotes() for a, b in u.locate(q) if a == b and squash(u.base[a - 1]) == squash(q)]
    if not whole:
        return None
    removed = {n for n, _ in u.own["removed"]}
    return [finding("untouched", q, u.base[a - 1], f"the task quotes line {a} whole as text to change, and the change leaves it") for q, a in whole if a not in removed]


def _has_word(text: str, word: str):
    return re.search(r"(?<![\w/])" + re.escape(word) + r"(?![\w/])", text, re.IGNORECASE)


def rule_keep(u: Unit) -> list[dict] | None:
    """What the task says to keep, and every link, must survive from the removed lines into the added ones."""
    out, before, after = [], "\n".join(u.removed), "\n".join(u.added)
    if not u.removed or not (URL.search(before) or re.search(r"\b[Kk]eep(?:ing)?\b", u.prose)):
        return None
    lost = [url for url in URL.findall(before) if url not in after]
    if lost and not any(url in u.task for url in URL.findall(after) if url not in before):
        out.append(finding("keep-link", "", next(t for t in u.removed if lost[0] in t), f"the removed line's link {lost[0]} is not in the added lines"))
    for clause in re.findall(r"\b[Kk]eep(?:ing)?\b((?:[^.\n]|\.(?=\w))*)", u.prose):
        quoted = [q for q in re.findall(r'"([^"]+)"', clause) if q in before]
        gone = [q for q in quoted if q not in after]
        words = {w.strip("\"'`()[],;:.!?").lower() for w in re.sub(r'"[^"]+"', " ", clause).split()}
        words = {w for w in words if len(w) >= 3 and w not in STOP}
        gone += sorted(w for w in words if _has_word(before, w) and not _has_word(after, w))
        if gone:
            out.append(finding("keep", "keep" + clause, u.removed[0], f"the task says to keep it, and the added lines drop {', '.join(repr(g) for g in gone)}"))
    return out


def rule_say(u: Unit) -> list[dict] | None:
    """A text the task gives for the result, in quotes or backticks after "to", "as", "say", "read" or "begin", must
    be in the added lines.

    Only an instruction's words count. "Path C writes `,mmm` milliseconds" explains in one task and is the wanted text
    in another ("... emits `,mmm` milliseconds. Rewrite the sentence to say that"): with "writes" and "emits" as
    lead-in words the prototype named attempt 211's defect and raised two false alarms (attempts 187 and 247), so
    they are left out and 211 is a miss."""
    if u.insert:
        return None
    after, out = "\n".join(u.added), []
    wanted = re.findall(r'\b(?:to|as|begin|read|say)\s+"([^"\n]+)"', u.prose) + re.findall(r"\b(?:to|as|say)\s+`([^`\n]+)`", u.prose)
    wanted += re.findall(r'\bagree \("([^"\n]+)"\)', u.prose)
    wanted += [m.rstrip(".,;") for m in re.findall(r"\bSet it to (\S+)", u.prose)]
    if not wanted:
        return None
    for text in wanted:
        if text.strip() and text.strip() not in after and squash(text) not in squash(after):
            out.append(finding("say", text, (u.added or u.removed or [""])[0], f"the task gives {text!r} for the result, and no added line holds it"))
    return out


def call_arguments(lines: list[str]) -> list[str] | None:
    """The source text of each argument of the call that starts the first of `lines` (consecutive added lines),
    positional and keyword alike, and of each element of an argument that is a tuple or list (attempts 45 and 46 key
    the call by a `(path, key)` tuple), read with `ast` once enough lines close it; None when no prefix of at most
    MAX_CALL_LINES lines parses as one call."""
    for k in range(1, min(len(lines), MAX_CALL_LINES) + 1):
        src = textwrap.dedent("\n".join(lines[:k])).strip().rstrip(",")
        try:
            node = ast.parse(src, mode="eval").body
        except SyntaxError:
            continue
        if not isinstance(node, ast.Call):
            return None
        todo, args = [*node.args, *(kw.value for kw in node.keywords)], []
        while todo:
            a = todo.pop(0)
            args.append(ast.get_source_segment(src, a) or "")
            if isinstance(a, (ast.Tuple, ast.List)):
                todo[:0] = a.elts
        return args
    return None


def rule_call(u: Unit) -> list[dict] | None:
    """An "Add a NAME() call" task adds one line, a NAME( call that sits beside another NAME( line, in the section and
    with the path and key the task names."""
    if not u.insert:
        return None
    out = []
    if u.removed or len(u.added) != 1:
        line = (u.added[1:] or u.removed or u.added or [""])[0]
        out.append(finding("one-line", u.insert[0], line, f"the task adds one line, and the change removes {len(u.removed)} and adds {len(u.added)}"))
    name = u.insert[1]
    if not name:
        return out
    added = u.own["added"]
    starts = [i for i, (_, t) in enumerate(added) if re.match(rf"\s*{name}\(", t)]
    if not starts:
        return out + [finding("call", u.insert[0], (u.added or [""])[0], f"no added line is a {name}( call")]
    i = starts[0]
    n, call = added[i]
    run = [call] + [t for j, (m, t) in enumerate(added[i + 1 :], 1) if m == n + j]  # the added lines that follow it without a gap
    beside = [t for _, new, t in u.own["context"] if new in (n - 1, n + 1)]
    section = re.search(r"under the (\w+) section", u.prose)
    if not call.startswith(f"{name}(") or not any(t.startswith(f"{name}(") for t in beside):
        out.append(finding("call", section[0] if section else u.insert[0], call, f"the added {name}( call is not at the file's top level beside another {name}( line"))
    elif section and not any(f'"{section[1]}"' in t for t in beside):
        out.append(finding("section", section[0], call, f"neither line beside the added call is a {section[1]} line"))
    key = re.search(rf"keyed by the path and ({PYLIT})", u.prose) or re.search(rf"Python literal is ({PYLIT})", u.prose)
    path = re.match(r"Line \d+ of (\S+)", u.prose)
    args = call_arguments(run)
    if path and not (any(_string_value(a) == path[1] for a in args) if args is not None else f'"{path[1]}"' in call):
        out.append(finding("key", path[1], call, f'the call does not hold the path "{path[1]}" as a string'))
    if key and not (key[1] in args if args is not None else re.search(r"(?<![\w\"\\])" + re.escape(key[1]) + r"(?=\s*[,)])", call)):
        out.append(finding("key", key[0], call, f"the call does not hold the key {key[1]} as the task writes it"))
    return out


def _string_value(source: str):
    try:
        value = ast.literal_eval(source)
    except (ValueError, SyntaxError):
        return None
    return value if isinstance(value, str) else None


RULES = (rule_file, rule_residue, rule_place, rule_untouched, rule_keep, rule_say, rule_call)


def check(task: dict, diff: str, base: Reader) -> dict:
    """The unit's findings, and the names of the rules that had something to check. `task` holds title, description
    and files (the first is the file the task edits); `base(path)` returns that file's lines at the attempt's base
    commit, or None when it has none."""
    u = Unit(task, diff, base)
    results = [(rule.__name__.removeprefix("rule_"), rule(u)) for rule in RULES]
    return {"findings": [f for _, found in results for f in found or []], "checked": [name for name, found in results if found is not None]}
