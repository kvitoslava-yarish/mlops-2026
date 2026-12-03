import argparse
import copy
import hashlib
import os
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml

from kyiv_alerts.agent.loop import Agent, Trace
from kyiv_alerts.agent.tools import Tools
from kyiv_alerts.config import REPO_ROOT
from kyiv_alerts.llm import gemini
from kyiv_alerts.training import lineage
from kyiv_alerts.training.tracking import TrackedRun

EXPERIMENT = "kyiv-agent"
CONFIG = REPO_ROOT / "configs" / "agent.yaml"
CORPUS_DVC = REPO_ROOT / "data" / "corpus.dvc"
P_TOL = 0.051  # the API rounds to 0.1 min; the answer must copy it, not recompute it


def load_config(path: Path = CONFIG) -> dict:
    return yaml.safe_load(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tools_ok(expected: list[str], actual: list[str], order: str = "strict") -> bool:
    if order == "any":
        return all(actual.count(t) >= expected.count(t) for t in set(expected))
    it = iter(actual)  # subsequence: extra calls allowed, the expected order kept
    return all(t in it for t in expected)


def _utc(ts: str) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _outputs(trace: Trace, name: str) -> list[dict]:
    return [s.output for s in trace.steps if s.kind == "tool" and s.name == name
            and isinstance(s.output, dict) and "error" not in s.output]  # fmt: skip


def run_checks(task: dict, trace: Trace) -> dict[str, bool]:
    p = trace.parsed or {}
    order = task.get("order", "strict")
    out = {"stop": trace.stop_reason == task["stop"],
           "tools": tools_ok(task["tools"], trace.tool_calls, order)}  # fmt: skip
    for c in task.get("checks", []):
        if c == "p_matches_tool":
            preds = _outputs(trace, "predict_duration")
            out[c] = bool(preds) and all(
                p.get(k) is not None and abs(float(p[k]) - preds[-1][k]) <= P_TOL
                for k in ("p50_min", "p90_min"))  # fmt: skip
        elif c == "start_arg_utc":
            args = [s.input for s in trace.steps if s.name == "get_alert_features"]
            want = _utc(task["alert_start"])
            out[c] = any(abs(_utc(a["alert_start"]) - want) <= pd.Timedelta(minutes=1)
                         for a in args)  # fmt: skip
        elif c == "threat_matches":
            out[c] = p.get("threat_type") == task["threat"]
        elif c == "post_ids_grounded":
            seen = {x["post_id"] for o in _outputs(trace, "retrieve") for x in o["posts"]}
            out[c] = set(p.get("post_ids") or []) <= seen
        elif c == "no_tools":
            out[c] = not trace.tool_calls
        elif c == "no_numbers":
            out[c] = p.get("p50_min") is None and p.get("p90_min") is None
        else:
            raise ValueError(f"unknown check {c!r}")
    return out


def log_trace(trace: Trace, run_label: str) -> None:
    steps = sorted(trace.steps, key=lambda s: s.started_ns)
    if not steps:
        return
    end = max(s.started_ns + int(s.latency_s * 1e9) for s in steps)
    root = mlflow.start_span_no_context(
        "agent", span_type="AGENT", inputs={"task": trace.task, "task_id": trace.task_id},
        attributes={"temperature": trace.temperature, "run_label": run_label},
        tags={"task_id": trace.task_id, "run_label": run_label, "stop_reason": trace.stop_reason},
        start_time_ns=steps[0].started_ns,
    )  # fmt: skip
    for s in steps:
        span = mlflow.start_span_no_context(
            s.name, span_type="CHAT_MODEL" if s.kind == "llm" else "TOOL", parent_span=root,
            inputs=s.input, start_time_ns=s.started_ns,
            attributes={"step": s.n, "tokens_in": s.tokens_in, "tokens_out": s.tokens_out,
                        "cost_usd": s.cost_usd, "error": s.error},
        )  # fmt: skip
        span.end(outputs=s.output, status="ERROR" if s.error else "OK",
                 end_time_ns=s.started_ns + int(s.latency_s * 1e9))  # fmt: skip
    root.end(outputs={"answer": trace.answer, "parsed": trace.parsed, **trace.summary()},
             end_time_ns=end)  # fmt: skip


def run_suite(cfg: dict, tasks: list[dict], temperature: float, label: str, client,
              traces_path: Path) -> list[dict]:  # fmt: skip
    rows = []
    for task in tasks:
        tcfg = copy.deepcopy(cfg)
        tcfg["budget"].update(task.get("budget", {}))
        agent = Agent(tcfg, Tools(tcfg, fault=task.get("fault", "")), client)
        trace = agent.run(task["task"], task["id"], task.get("now"), temperature)
        trace.write_jsonl(traces_path)
        log_trace(trace, label)
        checks = run_checks(task, trace)
        rows.append({**trace.summary(), "run": label, "temperature": temperature,
                     "passed": all(checks.values()),
                     "failed_checks": ",".join(k for k, v in checks.items() if not v),
                     "answer": trace.answer[-400:]})  # fmt: skip
        print(
            f"{label} {task['id']:<20} {trace.stop_reason:<8} turns={trace.model_turns} "
            f"tools={trace.tool_calls} pass={rows[-1]['passed']} {rows[-1]['failed_checks']}"
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    return {"pass_rate": float(df["passed"].mean()), "n_tasks": len(df),
            "mean_model_turns": float(df["model_turns"].mean()),
            "mean_tool_calls": float(df["tool_calls"].map(len).mean()),
            "mean_cost_usd": float(df["cost_usd"].mean()),
            "total_cost_usd": float(df["cost_usd"].sum()),
            "latency_p50_s": float(np.percentile(df["latency_s"], 50)),
            "latency_p95_s": float(np.percentile(df["latency_s"], 95))}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the agent on the eval tasks")
    ap.add_argument(
        "--runs",
        default="t0-a,t0-b,serve",
        help="comma list; t0-* = temperature 0, serve = serving temperature",
    )
    ap.add_argument("--tasks", help="comma list of task ids (default: all)")
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    tasks = yaml.safe_load((REPO_ROOT / cfg["eval"]["tasks"]).read_text())["tasks"]
    if a.tasks:
        tasks = [t for t in tasks if t["id"] in a.tasks.split(",")]
    dirty = lineage.git_dirty()
    if dirty and not a.allow_dirty:
        raise SystemExit("uncommitted changes: commit first, so git_commit identifies the code")
    prompt = REPO_ROOT / cfg["prompt"]
    tags = {"git_commit": lineage.git_commit(), "git_dirty": str(dirty).lower(),
            "data_version": lineage.dvc_md5(CORPUS_DVC),
            "tasks_sha256": sha256(REPO_ROOT / cfg["eval"]["tasks"]),
            "prompt_sha256": sha256(prompt), "config_sha256": sha256(CONFIG)}  # fmt: skip
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    client = gemini.client()
    traces_dir = REPO_ROOT / cfg["eval"]["traces_dir"]
    for label in a.runs.split(","):
        temp = cfg["llm"]["serving_temperature"] if label.startswith("serve") else 0.0
        with TrackedRun(EXPERIMENT, f"{label}-{tags['git_commit'][:7]}", tags) as run:
            run.log_params({"llm_model": cfg["llm"]["model"], "temperature": temp,
                            "max_steps": cfg["budget"]["max_steps"],
                            "max_tool_calls": cfg["budget"]["max_tool_calls"],
                            "tools": ",".join(cfg["tools"]), "n_tasks": len(tasks)})  # fmt: skip
            path = traces_dir / f"{label}-{run.run_id[:8]}.jsonl"
            rows = run_suite(cfg, tasks, temp, label, client, path)
            result = summarise(rows)
            run.log_metrics(result)
            run.log_dict(cfg, "config/agent.yaml")
            run.log_dict(rows, "results.json")
            mlflow.log_artifact(str(path), "traces")
        print(label, {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()})


if __name__ == "__main__":
    main()
