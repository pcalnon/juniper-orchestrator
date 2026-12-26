# juniper-orchestrator

The Juniper ecosystem's local-LLM orchestrator: `juniper-orch` takes in a work arc, triages each task to a local
Ollama model or a cloud Claude Code session, runs local attempts in sandboxes behind gates P3 to P7, dispatches and
follows up cloud sessions, and keeps a serial worker and a watchdog running as systemd user services.

It moved here from juniper-ml on 2026-12-26 (phase O7). The design, the decision record and every round's results
stay in juniper-ml's
`notes/JUNIPER_2026-12-16_JUNIPER-ECOSYSTEM_ORCHESTRATOR-AGENT-DESIGN-AND-DEVELOPMENT-PLAN.md`, as do the task
decompositions (`conf/orchestrator/decompositions/`), the persona (`.claude/agents/orchestrator.md`) and the cloud
launcher (`scripts/wake_the_claude.bash`). This repository expects juniper-ml checked out beside it, under the same
`Juniper/` directory.

## Layout

| Path | What it holds |
|------|---------------|
| `util/orchestrator/` | The CLI and its modules: triage, sandboxes, context packs, gates, local attempts, probes, handoffs, cloud dispatch, the worker, the watchdog, and `deploy_services.bash` |
| `util/local_llm/` | The MCP server that hands drafting jobs to the local model, its triage, and its installer |
| `conf/orchestrator/` | `tiers.yaml`, `triage.yaml`, `gates.yaml`, `services.yaml` |
| `util/systemd/` | The worker and watchdog user units |
| `tests/` | The four unittest suites, with frozen fixtures under `tests/fixtures/` |
| `docs/REFERENCE.md` | What every command, file and test does |

## Use

```bash
env -u ANTHROPIC_API_KEY python3 util/orchestrator/cli.py status
env -u ANTHROPIC_API_KEY python3 util/orchestrator/cli.py arc add HANDOFF.md --slug S --target juniper-ml
env -u ANTHROPIC_API_KEY bash util/orchestrator/deploy_services.bash    # after every merge
```

## Test

```bash
mkdir -p tmp && TMPDIR=$PWD/tmp GIT_CEILING_DIRECTORIES=$PWD/tmp \
  python3 -m unittest tests.test_orchestrator tests.test_orchestrator_bounds tests.test_orchestrator_git_containment tests.test_local_llm
```

Needs PyYAML and `prometheus_client`. MIT License.
