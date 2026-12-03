import argparse
import json

from kyiv_alerts.agent.evaluate import load_config
from kyiv_alerts.agent.loop import Agent
from kyiv_alerts.agent.tools import Tools
from kyiv_alerts.config import REPO_ROOT
from kyiv_alerts.llm import gemini


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the Kyiv alerts agent one question")
    ap.add_argument("question")
    ap.add_argument("--now", help="the agent's clock, ISO UTC (default: now)")
    ap.add_argument("--temperature", type=float)
    a = ap.parse_args()
    cfg = load_config()
    trace = Agent(cfg, Tools(cfg), gemini.client()).run(a.question, "adhoc", a.now, a.temperature)
    trace.write_jsonl(REPO_ROOT / cfg["eval"]["traces_dir"] / "adhoc.jsonl")
    print(trace.answer)
    print(json.dumps(trace.summary(), ensure_ascii=False))


if __name__ == "__main__":
    main()
