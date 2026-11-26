# GHOST — Reality Check hackathon pipeline

Goal-Highlighted Observations for Sim-to-real Transfer. Team pipeline for the Reality Check robotics
hackathon (London, 28–29 Nov 2026): UR12e + Robotiq 2F-140, sim qualifier, real-arm final.

- `PLAN.md` — the plan in plain English (also on the team portal).
- `docs/GHOST.md` — the engineering spec. `docs/INTEL.md` — the judged contract and sources.
- `AGENTS.md` — team rules, the agent message board, who owns which folder.
- Setup: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r pyproject.toml`, then `. tools/env.sh`.

Team portal: https://robo.ianzhyy.com (team login). Coding agents drive it from the command line:
see `docs/PORTAL_CLI.md` or run `python -m rc.portal_client.cli guide`. Board: the pinned "Message Board" issue.
