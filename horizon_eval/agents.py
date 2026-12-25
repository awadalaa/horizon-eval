"""Agent interface plus two implementations.

ScriptedAgent has *planted* per-step failure rates, so the evaluation itself can be
validated: do the metrics recover the hazards we put in? ClaudeAgent is the real thing.
"""
from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .env import TOOL_SPECS, TRANSIENT_MSG
from .tasks import STEP_RE, apply_op_text, fmt_values
from .types import Action


class Agent(ABC):
    name: str

    @abstractmethod
    def reset(self, prompt: str, seed: str) -> None: ...

    @abstractmethod
    def act(self, observation: str | None) -> Action:
        """observation is None on the first call, else the result of the previous action."""

    def usage(self) -> int:
        return 0


@dataclass(frozen=True)
class ScriptedParams:
    slip: float = 0.0  # silent error at a decision point (wrong value / mistyped pointer)
    lapse: float = 0.0  # wasted `ls` step, sometimes repeated (stuck loop)
    quit: float = 0.0  # premature finish
    halluc: float = 0.0  # call to a nonexistent tool
    recover: bool = True  # retry transient errors / re-read after a bad pointer


class ScriptedAgent(Agent):
    def __init__(self, name: str, params: ScriptedParams):
        self.name = name
        self.p = params

    def reset(self, prompt: str, seed: str) -> None:
        self.rng = random.Random(f"{self.name}|{seed}")
        self.mode = "pipeline" if "runbook" in prompt else "hops"
        self.stage = "start"
        self.pending: Action | None = None
        self.last_real: Action | None = None
        self.waste_kind = ""
        self.steps: list[tuple[str, str, str]] = []
        self.i = 0
        self.good_obs = ""

    def act(self, obs: str | None) -> Action:
        if self.pending is not None:
            if self.waste_kind == "lapse" and self.rng.random() < 0.5:
                return Action("ls")
            a, self.pending = self.pending, None
            self.last_real = a
            return a
        if obs is not None and obs == TRANSIENT_MSG and self.p.recover and self.last_real:
            return self.last_real
        if obs is not None and obs.startswith("ERROR: no such file") and self.p.recover and self.mode == "hops":
            m = re.search(r"next:\s*(\S+)", self.good_obs)
            if m:
                return self._emit(Action("read", {"path": m.group(1)}))
        nxt = self._advance(obs)
        if self.rng.random() < self.p.quit:
            return Action("finish")
        if self.rng.random() < self.p.halluc:
            self.pending, self.waste_kind = nxt, "halluc"
            return Action("run_python", {"code": "print(1)"})
        if self.rng.random() < self.p.lapse:
            self.pending, self.waste_kind = nxt, "lapse"
            return Action("ls")
        return self._emit(nxt)

    def _emit(self, a: Action) -> Action:
        self.last_real = a
        return a

    def _advance(self, obs: str | None) -> Action:
        return self._pipeline(obs) if self.mode == "pipeline" else self._hops(obs)

    def _pipeline(self, obs: str | None) -> Action:
        if self.stage == "start":
            self.stage = "runbook"
            return Action("read", {"path": "runbook.txt"})
        if self.stage == "runbook":
            self.steps = [m.group(2, 3, 4) for ln in (obs or "").splitlines() if (m := STEP_RE.match(ln))]
            self.i = 0
            return self._read_step()
        if self.stage == "read":
            vals = [] if (obs or "").startswith("ERROR") else [int(x) for x in re.findall(r"\d+", obs or "")]
            _, text, dst = self.steps[self.i]
            out = apply_op_text(text, vals)
            if out and self.rng.random() < self.p.slip:
                out = out[:-1] if len(out) > 1 else [out[0] + 1]
            self.stage = "write"
            return Action("write", {"path": dst, "content": fmt_values(out)})
        if self.stage == "write":
            self.i += 1
            return self._read_step() if self.i < len(self.steps) else Action("finish")
        return Action("finish")

    def _read_step(self) -> Action:
        if self.i >= len(self.steps):
            return Action("finish")
        self.stage = "read"
        return Action("read", {"path": self.steps[self.i][0]})

    def _hops(self, obs: str | None) -> Action:
        if self.stage == "start":
            self.stage = "hop"
            return Action("read", {"path": "start.txt"})
        if self.stage == "hop":
            text = obs or ""
            if text.startswith("ERROR"):
                return Action("finish")
            self.good_obs = text
            if m := re.search(r"answer:\s*(\S+)", text):
                self.stage = "answer"
                return Action("write", {"path": "answer.txt", "content": m.group(1)})
            if m := re.search(r"next:\s*(\S+)", text):
                path = m.group(1)
                if self.rng.random() < self.p.slip:
                    path = path[:-5] + ("0" if path[-5] != "0" else "1") + path[-4:]
                return Action("read", {"path": path})
        return Action("finish")

    def planted_hazards(self) -> ScriptedParams:
        return self.p


class ClaudeAgent(Agent):
    """Tool-use loop over the Anthropic Messages API (requires `pip install anthropic`)."""

    def __init__(self, model: str, max_tokens: int = 1024):
        import anthropic  # lazy: keeps the scripted path dependency-free

        self.client = anthropic.Anthropic()
        self.model = model
        self.name = f"claude:{model}"
        self.max_tokens = max_tokens
        self.tools = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": {
                    "type": "object",
                    "properties": {p: {"type": "string"} for p in t["params"]},
                    "required": [p for p, req in t["params"].items() if req],
                },
            }
            for t in TOOL_SPECS
        ]

    def reset(self, prompt: str, seed: str) -> None:
        self.messages: list[dict] = [{"role": "user", "content": prompt}]
        self.tool_use_id: str | None = None
        self.tokens = 0

    def act(self, obs: str | None) -> Action:
        if obs is not None and self.tool_use_id:
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": self.tool_use_id, "content": obs}]})
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, tools=self.tools, messages=self.messages,
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
        )
        self.tokens += resp.usage.input_tokens + resp.usage.output_tokens
        self.messages.append({"role": "assistant", "content": [b.model_dump() for b in resp.content]})
        for block in resp.content:
            if block.type == "tool_use":
                self.tool_use_id = block.id
                return Action(block.name, {k: str(v) for k, v in block.input.items()})
        return Action("finish")  # text-only reply = agent believes it is done

    def usage(self) -> int:
        return self.tokens


ROSTER: dict[str, ScriptedParams] = {
    "oracle": ScriptedParams(),
    "careful": ScriptedParams(slip=0.01, lapse=0.02),
    "sloppy": ScriptedParams(slip=0.04, lapse=0.05, quit=0.003, halluc=0.01),
    "fragile": ScriptedParams(slip=0.01, lapse=0.02, recover=False),
}
