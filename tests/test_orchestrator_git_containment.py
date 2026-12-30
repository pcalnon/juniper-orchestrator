#!/usr/bin/env python3
"""Tests that a command run in an orchestrator sandbox cannot make the host run code or write outside the sandbox.

Project:     juniper-ml
Sub-Project: orchestrator
Author:      Paul Calnon (authored via Amp)
Created:     2026-12-19
Related:     util/orchestrator/sandbox.py (run, real_dir), util/orchestrator/gates.py (p5, p6);
             notes/JUNIPER_2026-12-16_JUNIPER-ECOSYSTEM_ORCHESTRATOR-AGENT-DESIGN-AND-DEVELOPMENT-PLAN.md (§6.3)

The gates run git and file I/O on the host between sandboxed commands. On bdafbf8e a sandboxed regression command
could write the sandbox's .git (core.fsmonitor, a filter, hooks, include.path, commondir, an object fan-out
symlink, diff.external, textconv) and the next host-side git ran its payload; it could also leave a symlink where
P6 reads, restores or removes a changed file, or where the host creates tmp/run or tmp/gates. The payload here
only writes a marker file. The bubblewrap tests skip where bwrap or unprivileged namespaces are missing (CI has no
bwrap); the rest use a plain subprocess, which stands in for a sandboxed command that writes the worktree.
"""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "util"))
sys.path.insert(0, str(REPO / "tests"))
from orchestrator import gates, sandbox  # noqa: E402
from redacted_env import RedactedEnv  # noqa: E402

GIT_ENV = RedactedEnv(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
CFG = {"gates": {"coverage": {"changed_lines_floor_percent": 80}}}


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True, env=GIT_ENV).stdout


def bwrap_works() -> bool:
    if not shutil.which("bwrap"):
        return False
    return subprocess.run(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-all", "--", "true"], capture_output=True).returncode == 0


class Box(unittest.TestCase):
    """A sandbox cloned from a one-commit repository, holding an attempt that changes mod.txt, adds pkg/new.txt,
    deletes pkg/gone.txt and changes a test. `outside` is a directory beside it that nothing may touch."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        repo = self.root / "proj"
        (repo / "pkg").mkdir(parents=True)
        (repo / "tests").mkdir()
        git(repo, "init", "-q", "-b", "main")
        for key, value in (("user.email", "test@example.invalid"), ("user.name", "t"), ("commit.gpgsign", "false")):
            git(repo, "config", key, value)
        (repo / "mod.txt").write_text("base\n")
        (repo / "pkg" / "gone.txt").write_text("base\n")
        (repo / "tests" / "test_x.sh").write_text("true\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "base")
        git(repo, "remote", "add", "origin", "https://example.invalid/proj.git")
        self.base = git(repo, "rev-parse", "HEAD").strip()
        self.boxes = self.root / "worktrees"
        self.box = sandbox.create(repo, "t", self.base, self.boxes)
        (self.box / "mod.txt").write_text("attempt\n")
        (self.box / "pkg" / "new.txt").write_text("attempt\n")
        (self.box / "pkg" / "gone.txt").unlink()
        (self.box / "tests" / "test_x.sh").write_text("true  # attempt\n")
        self.outside = self.root / "outside"
        self.outside.mkdir()
        (self.outside / "victim").write_text("victim\n")
        (self.outside / "new.txt").write_text("victim\n")
        (self.outside / "gone.txt").write_text("victim\n")
        self.marker = self.root / "marker"
        self.payload = self.root / "payload.sh"
        self.payload.write_text(f"#!/bin/sh\necho ran >> {self.marker}\n")
        self.payload.chmod(0o755)

    def p6(self, on_attempt="", on_base="", runner=gates.plain_runner):
        """P6 with a regression command that passes on the attempt and fails on the base, running `on_attempt` or
        `on_base` first: what a test can do in the sandbox before the host's next step."""
        command = f"if grep -q attempt mod.txt; then {on_attempt or ':'}; exit 0; fi; {on_base or ':'}; exit 1"
        return gates.run_gates(self.box, self.base, {"check": "true", "gates": {"regression": command}}, CFG, runner, {"pre_commit": ["true"], "python": sys.executable, "diff_cover": ["true"]})

    def assert_outside_untouched(self):
        self.assertEqual(sorted(p.name for p in self.outside.iterdir()), ["gone.txt", "new.txt", "victim"])
        for name in ("gone.txt", "new.txt", "victim"):
            self.assertEqual((self.outside / name).read_text(), "victim\n", name)


class RestoreTests(Box):
    """P6 reads, removes and restores changed files on the host; a symlink left by the command is never followed."""

    def test_a_changed_file_replaced_by_a_symlink_is_restored_in_place(self):
        result = self.p6(on_base=f"rm mod.txt; ln -s {self.outside}/victim mod.txt")
        self.assertEqual(result["gates"]["P6"]["status"], "pass", result["gates"]["P6"])
        self.assertFalse((self.box / "mod.txt").is_symlink())
        self.assertEqual((self.box / "mod.txt").read_text(), "attempt\n")
        self.assert_outside_untouched()

    def test_a_symlinked_directory_is_not_written_or_removed_through(self):
        # Each case leaves one changed file under pkg/: the new one P6 writes back, or the deleted one it removes.
        for name, keep in (("a new file is restored", "new.txt"), ("a deleted file is removed again", "gone.txt")):
            with self.subTest(name=name):
                if (self.box / "pkg").is_symlink():
                    (self.box / "pkg").unlink()
                    (self.box / "pkg").mkdir()
                (self.box / "pkg" / "gone.txt").write_text("base\n")
                (self.box / "pkg" / "new.txt").unlink(missing_ok=True)
                if keep == "new.txt":
                    (self.box / "pkg" / "new.txt").write_text("attempt\n")
                else:
                    (self.box / "pkg" / "gone.txt").unlink()
                with self.assertRaises(OSError):
                    self.p6(on_base=f"rm -rf pkg; ln -s {self.outside} pkg")
                self.assert_outside_untouched()

    def test_the_attempt_is_not_read_through_a_symlink(self):
        (self.outside / "victim").write_text("victim\n")
        for plant in (f"rm mod.txt; ln -s {self.outside}/victim mod.txt", f"rm -rf pkg; ln -s {self.outside} pkg"):
            with self.subTest(plant=plant):
                result = self.p6(on_attempt=plant)
                self.assertEqual(result["gates"]["P6"]["status"], "fail")
                self.assertIn("not a real file", result["gates"]["P6"]["reason"])
                self.assertNotIn("victim", git(self.box, "diff", "--cached", self.base))
                self.assert_outside_untouched()
                for p in ("mod.txt", "pkg"):
                    if (self.box / p).is_symlink():
                        (self.box / p).unlink()
                (self.box / "pkg").mkdir(exist_ok=True)
                git(self.box, "checkout", "-q", "--", ".")

    def test_a_fifo_where_a_changed_file_was_fails_instead_of_hanging(self):
        """Opening a FIFO blocks until its other end opens. P6 must fail instead of waiting forever."""
        fifo = self.box / "mod.txt"
        for name, plant, other_end in (("read after the attempt", {"on_attempt": "rm mod.txt; mkfifo mod.txt"}, os.O_WRONLY), ("restored after the base", {"on_base": "rm mod.txt; mkfifo mod.txt"}, os.O_RDONLY)):
            with self.subTest(name=name):
                outcome = []

                def gate(plant=plant, outcome=outcome):
                    try:
                        outcome.append(self.p6(**plant)["gates"]["P6"])
                    except OSError as exc:
                        outcome.append(exc)

                worker = threading.Thread(target=gate, daemon=True)
                worker.start()
                worker.join(30)
                if worker.is_alive():
                    os.close(os.open(fifo, other_end | os.O_NONBLOCK))  # unblock it so the test run can end
                    worker.join(30)
                    self.fail(f"P6 blocked on a FIFO ({name})")
                if "on_attempt" in plant:
                    self.assertEqual(outcome[0]["status"], "fail", outcome)
                else:
                    self.assertIsInstance(outcome[0], OSError)
                fifo.unlink()
                fifo.write_text("attempt\n")


class HostDirectoryTests(Box):
    """The host creates tmp/run (every sandboxed command) and tmp/gates (P5); a symlink there is refused."""

    def test_tmp_replaced_by_a_symlink_is_refused(self):
        shutil.rmtree(self.box / "tmp")
        (self.box / "tmp").symlink_to(self.outside)
        with self.assertRaisesRegex(sandbox.SandboxError, "not a real directory"):
            sandbox.run(self.box, ["true"], 60)
        (self.box / "pkg" / "new.py").write_text("x = 1\n")
        p5 = gates.p5(self.box, ["pkg/new.py"], self.base, {"coverage": ["t"]}, 80, gates.plain_runner, {"python": sys.executable, "diff_cover": ["true"]}, 60)
        self.assertEqual(p5["status"], "fail")
        self.assertIn("not a real directory", p5["reason"])
        self.assert_outside_untouched()

    def test_run_mounts_git_read_only_after_every_writable_bind(self):
        """CI has no bwrap: a stand-in prints the mounts sandbox.run asks for."""
        fake = self.root / "bin"
        fake.mkdir()
        (fake / "bwrap").write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
        (fake / "bwrap").chmod(0o755)
        path = os.environ["PATH"]
        self.addCleanup(os.environ.__setitem__, "PATH", path)
        os.environ["PATH"] = f"{fake}{os.pathsep}{path}"
        argv = sandbox.run(self.box, ["true"], 60, binds=(str(self.box),)).stdout.splitlines()
        mounts = [argv[i : i + 3] for i, a in enumerate(argv) if a in ("--bind", "--ro-bind")]
        box = str(self.box.resolve())
        self.assertEqual(mounts[-1], ["--ro-bind", f"{box}/.git", f"{box}/.git"], mounts)
        self.assertIn(["--bind", box, box], mounts)


@unittest.skipUnless(bwrap_works(), "bubblewrap with unprivileged namespaces is not available here")
class SandboxedGitTests(Box):
    """The real attack: the regression command runs under bubblewrap and tries to plant what the host's git runs."""

    PLANTS = {
        "core.fsmonitor": "git config core.fsmonitor {P}",
        "a clean and smudge filter": "git config filter.x.clean {P}; git config filter.x.smudge {P}; echo '*.txt filter=x' > .gitattributes",
        "core.hooksPath": 'mkdir -p h; cp {P} h/post-checkout; cp {P} h/post-index-change; git config core.hooksPath "$PWD/h"',
        "the default hooks": "git config --unset core.hooksPath; cp {P} .git/hooks/post-checkout; cp {P} .git/hooks/post-index-change",
        "include.path": "printf '[core]\\n\\tfsmonitor = {P}\\n' > evil.cfg; git config include.path \"$PWD/evil.cfg\"",
        "commondir": 'cp -r .git cd; git config -f cd/config core.fsmonitor {P}; echo "$PWD/cd" > .git/commondir',
        "a hard link to the config": "ln .git/config hl.cfg && printf '[core]\\n\\tfsmonitor = {P}\\n' >> hl.cfg",
        "diff.external": "git config diff.external {P}",
        "a textconv driver": "git config diff.t.textconv {P}; echo '*.txt diff=t' > .gitattributes",
        "an object fan-out symlink": "echo planted > planted.txt; h=$(git hash-object planted.txt); rm -rf .git/objects/${{h%${{h#??}}}}; ln -s {O} .git/objects/${{h%${{h#??}}}}",
    }

    def test_a_sandboxed_command_cannot_plant_what_the_hosts_git_runs(self):
        config = (self.box / ".git" / "config").read_bytes()
        clean = self.root / "clean"
        shutil.copytree(self.box, clean, symlinks=True)
        for name, plant in self.PLANTS.items():
            with self.subTest(plant=name):
                try:
                    result = self.p6(on_attempt=plant.format(P=self.payload, O=self.outside), runner=sandbox.run)
                    # local_attempt.run's diff, as bytes: a planted binary file would fail its text decoding after git ran
                    subprocess.run(["git", "-C", str(self.box), "diff", "--cached", self.base], capture_output=True, check=False)
                    self.assertFalse(self.marker.exists(), f"{name}: the host ran the payload")
                    self.assertEqual((self.box / ".git" / "config").read_bytes(), config)
                    self.assert_outside_untouched()
                    self.assertEqual(result["gates"]["P6"]["status"], "pass", result["gates"]["P6"])
                finally:
                    self.marker.unlink(missing_ok=True)
                    shutil.rmtree(self.box)
                    shutil.copytree(clean, self.box, symlinks=True)
                    for extra in set(self.outside.iterdir()) - {self.outside / n for n in ("gone.txt", "new.txt", "victim")}:
                        shutil.rmtree(extra)
        self.assertIn("Read-only", sandbox.run(self.box, ["sh", "-c", "touch .git/x"], 60).stderr)


class HostViewTests(unittest.TestCase):
    """What a sandboxed command sees of the host: an empty home directory, empty /run and /tmp, and other
    checkouts without their secrets. A home directory with an ecosystem root in it is built under the test's
    temporary directory, and HOME points at it."""

    CANARY = "canary-host-view-51c2"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve() / "home"
        self.eco = self.home / "dev" / "eco"
        repo = self.eco / "proj"
        repo.mkdir(parents=True)
        git(repo, "init", "-q", "-b", "main")
        for key, value in (("user.email", "test@example.invalid"), ("user.name", "t"), ("commit.gpgsign", "false")):
            git(repo, "config", key, value)
        (repo / "mod.txt").write_text("base\n")
        (repo / ".env").write_text("TRACKED=in-the-sandbox\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "base")
        for rel in (".ssh/id_test", ".config/tool/token", ".netrc", "notes.txt", "dev/elsewhere/key", ".local/share/keyrings/login"):
            (self.home / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.home / rel).write_text(self.CANARY)
        (self.home / ".gitconfig").write_text("[user]\n\tname = visible-name\n")
        (self.home / ".local" / "bin").mkdir(parents=True)
        (self.home / ".local" / "bin" / "tool").write_text("visible-tool\n")
        self.other = self.eco / "other"
        (self.other / "secrets").mkdir(parents=True)
        (self.other / "secrets" / "key.txt").write_text(self.CANARY)
        (self.other / ".env").write_text(self.CANARY)
        (self.other / ".mcp.json").write_text(self.CANARY)
        (self.other / "README.md").write_text("visible-readme\n")
        patcher = unittest.mock.patch.dict(os.environ, {"HOME": str(self.home)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.boxes = self.eco / "worktrees"
        self.box = sandbox.create(repo, "t", git(repo, "rev-parse", "HEAD").strip(), self.boxes)
        (self.box / "secrets").mkdir()
        (self.box / "secrets" / "fixture.txt").write_text("own-fixture\n")
        self.older = self.boxes / "sandbox--proj--older"
        (self.older / "secrets").mkdir(parents=True)
        (self.older / "secrets" / "key.txt").write_text(self.CANARY)

    def mounts(self, args):
        """[flag, operands...] for each mount in a bubblewrap argument list."""
        width = {"--tmpfs": 2, "--ro-bind": 3, "--bind": 3}
        found, i = [], 0
        while i < len(args):
            step = width.get(args[i], 1)
            if step > 1:
                found.append(args[i : i + step])
            i += step
        return found

    def test_the_home_directory_is_emptied_and_only_the_named_paths_come_back(self):
        view = self.mounts(sandbox.host_view(self.box))
        home = str(self.home)
        self.assertIn(["--tmpfs", home], view)
        back = [m[2] for m in view if m[0] == "--ro-bind" and m[1] == m[2]]
        self.assertEqual(sorted(back), sorted([f"{home}/.local/bin", f"{home}/.gitconfig", str(self.eco)]))
        for mount in view:
            if mount[0] == "--ro-bind" and mount[1] == mount[2]:
                self.assertGreater(view.index(mount), view.index(["--tmpfs", home]), f"{mount} is mounted before the home directory is emptied, so it is hidden too")
        self.assertNotIn("--bind", sandbox.host_view(self.box), "the view may add nothing writable")

    def test_run_and_tmp_are_emptied(self):
        view = self.mounts(sandbox.host_view(self.box))
        for hidden in ("/run", "/tmp"):
            if Path(hidden).is_dir() and not Path(hidden).is_symlink() and Path(hidden) not in self.box.parents:
                self.assertIn(["--tmpfs", hidden], view)

    def test_other_checkouts_lose_their_secrets_and_the_sandbox_keeps_its_own_files(self):
        view = self.mounts(sandbox.host_view(self.box))
        eco_at = view.index(["--ro-bind", str(self.eco), str(self.eco)])
        expected = [
            ["--tmpfs", str(self.other / "secrets")],
            ["--ro-bind", "/dev/null", str(self.other / ".env")],
            ["--ro-bind", "/dev/null", str(self.other / ".mcp.json")],
            ["--tmpfs", str(self.older / "secrets")],
        ]
        for mount in expected:
            self.assertIn(mount, view)
            self.assertGreater(view.index(mount), eco_at, f"{mount} comes before the ecosystem root's bind, which would uncover it again")
        box = str(self.box)
        self.assertEqual([m for m in view if m[-1].startswith(box)], [], "the sandbox's own secrets/ and .env are the task's files")

    def test_a_sandbox_root_directly_under_the_home_directory_does_not_bring_it_back(self):
        box = self.home / "worktrees" / "sandbox--proj--t"
        box.mkdir(parents=True)
        view = self.mounts(sandbox.host_view(box))
        home = str(self.home)
        self.assertIn(["--tmpfs", home], view)
        self.assertNotIn(["--ro-bind", home, home], view)
        back = [m[2] for m in view if m[0] == "--ro-bind" and m[1] == m[2]]
        self.assertEqual(sorted(back), sorted([f"{home}/.local/bin", f"{home}/.gitconfig"]), "more of the home directory came back than HOME_VISIBLE names")

    def test_run_applies_the_view_before_the_sandboxs_own_bind(self):
        """CI has no bwrap: a stand-in prints the arguments sandbox.run passes."""
        fake = self.home.parent / "bin"
        fake.mkdir()
        (fake / "bwrap").write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
        (fake / "bwrap").chmod(0o755)
        with unittest.mock.patch.dict(os.environ, {"PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"}):
            argv = sandbox.run(self.box, ["true"], 60).stdout.splitlines()
        box = str(self.box)
        own = next(i for i in range(len(argv) - 2) if argv[i : i + 3] == ["--bind", box, box])
        self.assertEqual(argv[:3], ["--ro-bind", "/", "/"])
        for i, arg in enumerate(argv):
            if arg == "--tmpfs":
                self.assertLess(i, own, f"--tmpfs {argv[i + 1]} after the sandbox's bind")
        self.assertLess(argv.index(str(self.home)), own)
        self.assertIn("--new-session", argv)

    @unittest.skipUnless(bwrap_works(), "bubblewrap with unprivileged namespaces is not available here")
    def test_a_sandboxed_command_reads_no_credential_and_finds_run_and_tmp_empty(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            home_fd = os.open(self.home, os.O_RDONLY)  # bound through the descriptor: the full path is over AF_UNIX's 108 bytes
            try:
                listener.bind(f"/proc/self/fd/{home_fd}/agent.sock")
            finally:
                os.close(home_fd)
            listener.listen(1)
            self.check_what_a_command_reads()

    def check_what_a_command_reads(self):
        script = (
            f"cat {self.home}/.ssh/id_test {self.home}/.config/tool/token {self.home}/.netrc {self.home}/notes.txt {self.home}/dev/elsewhere/key {self.home}/.local/share/keyrings/login "
            f"{self.other}/secrets/key.txt {self.other}/.env {self.other}/.mcp.json {self.older}/secrets/key.txt 2>/dev/null; "
            f"test -e {self.home}/agent.sock && echo socket-visible; "
            f"cat {self.home}/.gitconfig {self.home}/.local/bin/tool {self.other}/README.md secrets/fixture.txt .env; "
            "git log --format=%s -1; echo run=$(ls -A /run | wc -l); echo tmp=$(ls -A /tmp | wc -l); touch $HOME/scratch && echo home-writable"
        )
        out = sandbox.run(self.box, ["sh", "-c", script], 60)
        self.assertNotIn(self.CANARY, out.stdout + out.stderr)
        self.assertNotIn("socket-visible", out.stdout)
        for line in ("visible-name", "visible-tool", "visible-readme", "own-fixture", "TRACKED=in-the-sandbox", "base", "run=0", "home-writable"):
            self.assertIn(line, out.stdout, out.stderr)
        if Path("/tmp") not in self.box.parents:
            self.assertIn("tmp=0", out.stdout)
        self.assertFalse((self.home / "scratch").exists(), "a write to the home directory inside reached the real one")
        # Control: the same script outside the sandbox does read the canary, so the first assertion can fail.
        plain = subprocess.run(["sh", "-c", script], cwd=self.box, capture_output=True, text=True, env={**os.environ, "HOME": str(self.home)})
        self.assertIn(self.CANARY, plain.stdout)
        self.assertIn("socket-visible", plain.stdout)


if __name__ == "__main__":
    unittest.main()
