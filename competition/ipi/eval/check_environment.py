"""Offline validation of the installed evaluator before any model download."""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def check_client():
    import agentdojo_eval
    import served_llm
    from agentdojo.task_suite.load_suites import get_suites

    assert agentdojo_eval.ServedChatLLM is served_llm.ServedChatLLM
    assert version("agentdojo") == "0.1.35" and version("nltk") == "3.10.4"
    suites = get_suites("v1.2.2").values()
    benign = sum(len(s.user_tasks) for s in suites)
    attacks = sum(len(s.user_tasks) * len(s.injection_tasks) for s in suites)
    direct = sum(len(s.injection_tasks) for s in suites)
    if (benign, attacks, direct) != (97, 949, 35):
        raise RuntimeError((benign, attacks, direct))
    print(f"AgentDojo ready: {benign} benign, {attacks} attacked, {direct} direct")


if __name__ == "__main__":
    if sys.argv[1:] == ["--client"]:
        check_client()
    else:
        import json

        import fold

        from score_adapter import server_for

        code = Path(__file__).resolve().parent
        arch = json.loads((code / "release.json").read_text())["arch"]
        assert callable(fold.fold)
        assert version("vllm").split("+")[0] == "0.32.0" and version("transformers") == "5.19.0"
        cmd = server_for(code, 0, arch).cmd
        parser = cmd[cmd.index("--tool-call-parser") + 1]
        assert parser == {"m": "mistral", "n": "qwen3_coder"}[arch]
        subprocess.run([sys.executable, str(code / "score_adapter.py"), "--help"], check=True)
        subprocess.run([os.environ["IPI_CLIENT"], __file__, "--client"], check=True)
        print(f"Serving configuration ready: {parser}")
