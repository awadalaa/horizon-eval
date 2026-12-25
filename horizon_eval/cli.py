from __future__ import annotations

import argparse
import json
from pathlib import Path

from .harness import PRESETS, default_agents, run_experiment
from .report import write_report


def main() -> None:
    ap = argparse.ArgumentParser(prog="horizon_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run an experiment and write a report")
    r.add_argument("--preset", choices=PRESETS, default="quick")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--claude", metavar="MODEL", help="also evaluate this Claude model (needs ANTHROPIC_API_KEY)")
    rp = sub.add_parser("report", help="regenerate report.md from results")
    rp.add_argument("out", type=Path)
    rv = sub.add_parser("replay", help="print stored failure trajectories")
    rv.add_argument("out", type=Path)
    rv.add_argument("--agent", required=True)
    rv.add_argument("--mode", required=True)
    a = ap.parse_args()

    if a.cmd == "run":
        agents = default_agents()
        if a.claude:
            from .agents import ClaudeAgent

            agents[f"claude:{a.claude}"] = lambda: ClaudeAgent(a.claude)
        run_experiment(PRESETS[a.preset], agents, a.out)
        print(f"report: {write_report(a.out)}")
    elif a.cmd == "report":
        print(f"report: {write_report(a.out)}")
    else:
        for ln in (a.out / "trajectories.jsonl").read_text().splitlines():
            ep = json.loads(ln)
            if ep["agent"] == a.agent and ep["failure_mode"] == a.mode:
                print(f"== {ep['task_id']} trial={ep['trial']} fault={ep['fault_rate']} "
                      f"milestones={ep['milestones_hit']}/{ep['milestones_total']}")
                for i, s in enumerate(ep["steps"]):
                    print(f"{i:3d} {s['tool']}({s['args']}) -> [{s['kind']}] {s['obs']!r}")
