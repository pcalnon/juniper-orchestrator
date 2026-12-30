# AGENTS.md

**Project**: juniper-orchestrator — the Juniper ecosystem's local-LLM orchestrator
**Repository**: pcalnon/juniper-orchestrator
**Author**: Paul Calnon
**License**: MIT License
**Last Updated**: 2026-12-30

CLAUDE.md is a symlink to this file. The ecosystem guide is the parent `Juniper/AGENTS.md`; its conventions
(signed commits, worktrees under `Juniper/worktrees/`, `tmp/` never `/tmp`, scripts under `util/` and
`util/ad-hoc/`, summaries that name every document) apply here.

## Hazards (resident)

- **Every commit must be signed.** The ruleset requires signatures, and squash does not rescue an unsigned commit.
  Never answer a signing failure with `--no-gpg-sign` or `-c commit.gpgsign=false`: stop and ask the Overtoad.
  Check with `git log -1 --format=%G?` (`G` is signed).
- **Run the CLI with `env -u ANTHROPIC_API_KEY`.** `~/.bashrc` exports it, Claude Code uses it ahead of the
  claude.ai login, and that API account had no credit: the first dispatch died with "Credit balance is too low"
  (plan §9.3). Launches and verify checks drop it and the units unset it; keep it out of the CLI's own process too.
- **The services run a deployed copy, not this checkout.** After a merge that touches `util/orchestrator/`,
  `util/local_llm/`, `conf/orchestrator/` or `util/systemd/`, redeploy from the primary checkout:
  `git pull -q --ff-only origin main && env -u ANTHROPIC_API_KEY bash util/orchestrator/deploy_services.bash`.
- **`/tmp` deletes live files.** Write temp files under this repo's gitignored `tmp/`. Attempt, pack and session
  results live in the primary checkout's `tmp/orchestrator/`; keep them (the retention rule).
- **Renaming a CI job blocks every pull request.** `Quality Gate`, `Analyze (python)` and `Guard PR base branch` are
  ruleset contexts. Un-require a context before renaming or deleting its job. `Security Scan` (gitleaks over the
  history and the tree, pip-audit over `conf/requirements_ci.txt`) blocks a merge through `Quality Gate`, which
  needs it.

## What lives where

This repository holds the code, its configuration and its tests. juniper-ml keeps the plan
(`notes/JUNIPER_2026-12-16_JUNIPER-ECOSYSTEM_ORCHESTRATOR-AGENT-DESIGN-AND-DEVELOPMENT-PLAN.md`), the task
decompositions (`conf/orchestrator/decompositions/`), the persona (`.claude/agents/orchestrator.md`), the cloud
launcher (`scripts/wake_the_claude.bash`) and the handoff directory. The code finds juniper-ml as the sibling of
this repository's primary checkout (`sandbox.target_checkout`, `cloud_dispatch.LAUNCHER`), and the tests need it
there too: CI checks it out beside this repository.

An arc works on its `--target` repository (default `juniper-ml`); results stay here. Record each phase's results in
the plan, through a juniper-ml pull request.

## Commands

```bash
# Tests (PyYAML and prometheus_client)
mkdir -p tmp && TMPDIR=$PWD/tmp GIT_CEILING_DIRECTORIES=$PWD/tmp \
  python3 -m unittest tests.test_orchestrator tests.test_orchestrator_bounds tests.test_orchestrator_git_containment tests.test_local_llm

# Hooks (bandit and gitleaks among them; a bandit finding that is not a defect takes `# nosec <id> -- <reason>`)
pre-commit run --all-files
```

`docs/REFERENCE.md` says what every command, file and test does. Update it with the code.

## Conventions

- Python >=3.12; CI runs 3.12, 3.13 and 3.14.
- Line length 512 for black, isort and flake8; 1024 for Markdown.
- Merge with juniper-ml's `util/safe_merge.py --repo juniper-orchestrator`.
