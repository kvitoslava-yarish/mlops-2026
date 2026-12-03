import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from kyiv_alerts.agent.tools import DECLARATIONS, Tools
from kyiv_alerts.config import REPO_ROOT
from kyiv_alerts.llm import metrics

ANSWER_RE = re.compile(r"ANSWER:\s*(\{.*\})", re.S)


@dataclass
class Step:
    n: int
    kind: str  # llm / tool
    name: str
    input: dict | str
    output: dict | str
    latency_s: float
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    error: str = ""
    started_ns: int = 0


@dataclass
class Trace:
    run_id: str
    task_id: str
    task: str
    temperature: float
    started_at: str
    steps: list[Step] = field(default_factory=list)
    stop_reason: str = ""  # answered / refused / cannot / budget / error
    answer: str = ""
    parsed: dict | None = None

    @property
    def tool_calls(self) -> list[str]:
        return [s.name for s in self.steps if s.kind == "tool"]

    @property
    def model_turns(self) -> int:
        return sum(s.kind == "llm" for s in self.steps)

    @property
    def cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    def summary(self) -> dict:
        return {"run_id": self.run_id, "task_id": self.task_id, "stop_reason": self.stop_reason,
                "model_turns": self.model_turns, "tool_calls": self.tool_calls,
                "tokens_in": sum(s.tokens_in for s in self.steps),
                "tokens_out": sum(s.tokens_out for s in self.steps),
                "cost_usd": round(self.cost_usd, 6),
                "latency_s": round(sum(s.latency_s for s in self.steps), 2)}  # fmt: skip

    def write_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            head = {"type": "run", **{k: v for k, v in asdict(self).items() if k != "steps"},
                    **self.summary()}  # fmt: skip
            f.write(json.dumps(head, ensure_ascii=False, default=str) + "\n")
            for s in self.steps:
                f.write(json.dumps({"type": "step", "run_id": self.run_id, **asdict(s)},
                                   ensure_ascii=False, default=str) + "\n")  # fmt: skip


def parse_answer(text: str) -> dict | None:
    m = ANSWER_RE.search(text or "")
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


class Agent:
    def __init__(self, cfg: dict, tools: Tools, client=None):
        from google.genai import types

        self.cfg, self.tools, self.types = cfg, tools, types
        self.client = client
        self.system = (REPO_ROOT / cfg["prompt"]).read_text()
        self.allowed = set(cfg["tools"])
        # the model is shown exactly the allowlist
        self.decls = [types.FunctionDeclaration(name=n, **DECLARATIONS[n]) for n in cfg["tools"]]

    def _generate(self, contents, temperature: float):
        t = self.types
        llm = self.cfg["llm"]
        config = t.GenerateContentConfig(
            system_instruction=self.system, temperature=temperature,
            max_output_tokens=llm["max_output_tokens"],
            tools=[t.Tool(function_declarations=self.decls)],
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
        )  # fmt: skip
        if llm.get("thinking_budget") is not None:
            config.thinking_config = t.ThinkingConfig(thinking_budget=llm["thinking_budget"])
        return self.client.models.generate_content(model=llm["model"], contents=contents,
                                                   config=config)  # fmt: skip

    def _tool(self, trace: Trace, n: int, name: str, args: dict):
        if len(trace.tool_calls) >= self.cfg["budget"]["max_tool_calls"]:
            out, err = {"error": "tool-call budget spent"}, "tool-call budget spent"
        elif name not in self.allowed:  # the allowlist is enforced here, not by the prompt
            out, err = {"error": f"tool {name!r} is not allowed"}, f"not allowed: {name}"
        else:
            out = err = None
        t0, start = time.time_ns(), time.perf_counter()
        if out is None:
            try:
                out, err = self.tools.call(name, args), ""
            except Exception as e:  # noqa: BLE001 — the model sees the error and may retry
                err = f"{type(e).__name__}: {str(e)[:200]}"
                out = {"error": err}
        err = err or out.get("error", "")
        trace.steps.append(Step(n, "tool", name, args, out, time.perf_counter() - start,
                                error=err, started_ns=t0))  # fmt: skip
        return self.types.Part.from_function_response(name=name, response=out)

    def run(self, task: str, task_id: str = "adhoc", now: str | None = None,
            temperature: float | None = None) -> Trace:  # fmt: skip
        t, llm = self.types, self.cfg["llm"]
        temp = llm["temperature"] if temperature is None else temperature
        trace = Trace(uuid.uuid4().hex[:12], task_id, task, temp, datetime.now(UTC).isoformat())
        now = now or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.tools.now = now
        contents = [t.Content(role="user", parts=[t.Part(text=f"Current time: {now}\n\n{task}")])]
        max_steps = self.cfg["budget"]["max_steps"]
        for n in range(1, max_steps + 1):
            t0, start = time.time_ns(), time.perf_counter()
            try:
                resp = self._generate(contents, temp)
            except Exception as e:  # noqa: BLE001 — recorded; the run ends with an error
                trace.steps.append(Step(n, "llm", llm["model"], "", "", time.perf_counter() - start,
                                        error=str(e)[:300], started_ns=t0))  # fmt: skip
                trace.stop_reason = "error"
                return trace
            usage = resp.usage_metadata
            t_in = usage.prompt_token_count or 0
            t_out = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
            calls = resp.function_calls or []
            text = "" if calls else (resp.text or "")
            asked = [{"name": c.name, "args": dict(c.args or {})} for c in calls]
            trace.steps.append(Step(
                n, "llm", llm["model"], f"{len(contents)} messages",
                text or {"function_calls": asked}, time.perf_counter() - start, t_in, t_out,
                metrics.cost_usd(t_in, t_out, llm["price_usd_per_1m"]), started_ns=t0,
            ))  # fmt: skip
            if not calls:
                trace.answer, trace.parsed = text, parse_answer(text)
                p = trace.parsed or {}
                trace.stop_reason = ("refused" if p.get("refused") else
                                     "cannot" if p.get("cannot") else "answered")  # fmt: skip
                return trace
            contents.append(resp.candidates[0].content)
            parts = [self._tool(trace, n, c.name, dict(c.args or {})) for c in calls]
            contents.append(t.Content(role="user", parts=parts))
        trace.stop_reason = "budget"
        errors = "; ".join(s.error for s in trace.steps if s.error)
        trace.answer = (f"Stopped: the step budget ({max_steps} model turns) was spent before an "
                        f"answer. Errors seen: {errors[-300:]}")  # fmt: skip
        return trace
