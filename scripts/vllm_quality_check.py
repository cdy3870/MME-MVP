"""FP8 quality check for MOD-136 row 5: does serving Qwen3-8B in FP8 change its answers?

The throughput benchmark replays random tokens, which says nothing about output quality. This
script starts vLLM once per config (bf16 baseline, FP8 weights, FP8 KV cache, both), asks the
same GSM8K grade-school maths questions with greedy decoding, and judges each FP8 config on two
things against bf16:

  accuracy    at most 2 points below bf16's (vllm_bench.MAX_ACCURACY_DROP)
  agreement   the same final answer as bf16 on at least 95% of questions (vllm_bench.MIN_AGREEMENT)

Accuracy alone can hide changed answers (one question newly right, another newly wrong);
agreement catches them. A config must pass both to go into the combined config.

GSM8K's test split (1,319 questions, MIT licence) is downloaded once from the openai/grade-school-math
repository on GitHub and cached under ~/.cache/mme-bench/. --n questions are used, the first
ones in the file, so every config sees the same set.

The default is 500 questions: at ~90% accuracy the sampling error is about ±1.3 points (one
standard error), small enough for the 2-point bar to mean something. 100 questions would put it
at about ±3 points, wider than the bar itself.

Output (--out, default bench_results/quality-<timestamp>/):

  <config>/server.log       vLLM's output
  <config>/answers.jsonl    question id, gold answer, model's final answer, correct, response
  quality.json              {config: {accuracy, correct, n, agree_with_baseline, mean_output_tokens, verdict}}
  quality.md                the same as a table, with each FP8 config's verdict

Run with the vLLM env's Python, with the GPU to itself:

    conda activate vllm
    python scripts/vllm_quality_check.py                  # baseline + the three FP8 configs, ~1 h
    python scripts/vllm_quality_check.py --n 100 --only baseline fp8-weights   # a quick look
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_serve_sim as sim  # noqa: E402
import vllm_bench as bench  # noqa: E402

GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
CACHE = Path.home() / ".cache" / "mme-bench" / "gsm8k_test.jsonl"
CONFIGS: dict[str, bench.Config] = {
    "baseline": ("bf16 weights and KV cache", []),
    **bench.GROUPS["row5"],
}
PROMPT = (
    "{question}\n\nSolve this step by step. Then give the final answer as a number on its own line, "
    "in the form '#### <number>'."
)
_NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?"


def load_gsm8k(n: int, path: Path = CACHE) -> list[dict]:
    """The first n test questions: {id, question, answer (the number after '####')}."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading GSM8K test split -> {path}")
        with urllib.request.urlopen(GSM8K_URL, timeout=60) as r:
            path.write_bytes(r.read())
    items = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        items.append({"id": i, "question": row["question"], "answer": normalize(row["answer"].split("####")[-1])})
        if len(items) >= n:
            break
    return items


def normalize(text: str | None) -> str | None:
    """'$1,234.50' -> '1234.5'; None if there's no number."""
    if text is None:
        return None
    m = re.search(_NUMBER, text)
    if not m:
        return None
    s = m.group(0).replace("$", "").replace(",", "")
    try:
        value = float(s)
    except ValueError:
        return None
    return str(int(value)) if value == int(value) else repr(value)


def extract_answer(response: str) -> str | None:
    """The number after the last '####', else the last number in the response."""
    marked = re.findall(r"####\s*(" + _NUMBER + ")", response)
    if marked:
        return normalize(marked[-1])
    numbers = re.findall(_NUMBER, response)
    return normalize(numbers[-1]) if numbers else None


def add_verdicts(results: dict[str, dict]) -> None:
    """Set each FP8 config's verdict against bf16: "pass", or "fail: <why>"."""
    base = results.get("baseline")
    for name, r in results.items():
        if name == "baseline" or "error" in r:
            continue
        failure = bench.quality_failure(r, base if base and "error" not in base else None)
        r["verdict"] = f"fail: {failure}" if failure else "pass"


def score(items: list[dict], answers: dict[int, dict], baseline: dict[int, dict] | None) -> dict:
    """Accuracy over items; agreement with the baseline's final answers when given."""
    correct = sum(answers[it["id"]]["pred"] == it["answer"] for it in items if it["id"] in answers)
    out = {
        "n": len(items),
        "correct": correct,
        "accuracy": correct / len(items) if items else None,
        "mean_output_tokens": (sum(a["output_tokens"] for a in answers.values()) / len(answers)) if answers else None,
        "agree_with_baseline": None,
    }
    if baseline:
        shared = [i for i in answers if i in baseline]
        out["agree_with_baseline"] = sum(answers[i]["pred"] == baseline[i]["pred"] for i in shared) / len(shared) if shared else None
    return out


async def ask_all(url: str, model: str, items: list[dict], concurrency: int, max_tokens: int) -> dict[int, dict]:
    import aiohttp

    sem = asyncio.Semaphore(concurrency)
    answers: dict[int, dict] = {}

    async def ask(session, item):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT.format(question=item["question"])}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        async with sem:
            async with session.post(f"{url}/v1/chat/completions", json=body) as r:
                data = await r.json()
        if "choices" not in data:
            answers[item["id"]] = {"pred": None, "response": json.dumps(data)[:500], "output_tokens": 0}
            return
        text = data["choices"][0]["message"]["content"] or ""
        answers[item["id"]] = {
            "pred": extract_answer(text),
            "response": text,
            "output_tokens": data.get("usage", {}).get("completion_tokens", 0),
        }

    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        await asyncio.gather(*(ask(session, it) for it in items))
    return answers


async def run_one(url: str, proc, log_path: Path, items: list[dict], args: argparse.Namespace) -> dict[int, dict]:
    import aiohttp

    async with aiohttp.ClientSession() as session:
        await sim.wait_ready(session, url, proc, log_path, args.startup_timeout)
        model, _ = await sim.served_model(session, url)
    return await ask_all(url, model, items, args.concurrency, args.max_tokens)


def write_report(results: dict[str, dict], out_dir: Path, args: argparse.Namespace) -> str:
    (out_dir / "quality.json").write_text(json.dumps(results, indent=2))
    lines = [
        f"# FP8 quality check: {args.model}, GSM8K first {args.n} test questions",
        "",
        f"Greedy decoding, thinking off. One question = {100 / args.n:.1f} points. An FP8 config passes "
        f"when its accuracy is at most {bench.MAX_ACCURACY_DROP * 100:g} points below bf16 **and** it gives "
        f"bf16's answer on at least {bench.MIN_AGREEMENT:.0%} of questions.",
        "",
        "| config | flags | accuracy | correct | same answer as bf16 | mean output tokens | verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        if "error" in r:
            lines.append(f"| {name} | `{' '.join(CONFIGS[name][1])}` | error: {r['error'][:100]} | | | | |")
            continue
        agree = "–" if r["agree_with_baseline"] is None else f"{r['agree_with_baseline']:.1%}"
        lines.append(
            f"| {name} | `{' '.join(CONFIGS[name][1]) or '(baseline flags)'}` | {r['accuracy']:.1%} | "
            f"{r['correct']}/{r['n']} | {agree} | {r['mean_output_tokens']:.0f} | {r.get('verdict') or '–'} |"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "quality.md").write_text(text)
    return text


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(CONFIGS), help="Configs to run (default: all; baseline is needed for agreement).")
    parser.add_argument("--n", type=int, default=500, help="Questions per config (default 500).")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--vllm-bin")
    args = parser.parse_args()

    items = load_gsm8k(args.n)
    vllm_bin = sim.find_vllm(args.vllm_bin)
    out_dir = args.out or bench.REPO / "bench_results" / f"quality-{datetime.now():%Y%m%d-%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results: {out_dir} ({len(items)} questions)")

    results: dict[str, dict] = {}
    answers_by: dict[str, dict[int, dict]] = {}
    for name in args.only or list(CONFIGS):
        desc, flags = CONFIGS[name]
        print(f"\n=== {name}: {desc}")
        if not bench.wait_gpu_free():
            results[name] = {"error": "GPU busy"}
            continue
        cfg_dir = out_dir / name
        cfg_dir.mkdir(parents=True, exist_ok=True)
        log_path = cfg_dir / "server.log"
        proc = sim.launch_vllm(vllm_bin, args.model, ["--port", str(args.port), *bench.MOD136_FLAGS, *flags], log_path)
        t0 = time.monotonic()
        try:
            answers = asyncio.run(run_one(f"http://localhost:{args.port}", proc, log_path, items, args))
        except SystemExit as exc:
            results[name] = {"error": str(exc)}
            continue
        except Exception as exc:  # noqa: BLE001 - keep going with the other configs
            results[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        finally:
            sim.stop_server(proc)
        answers_by[name] = answers
        with open(cfg_dir / "answers.jsonl", "w") as f:
            for it in items:
                a = answers.get(it["id"], {})
                f.write(json.dumps({"id": it["id"], "gold": it["answer"], "pred": a.get("pred"),
                                    "correct": a.get("pred") == it["answer"], "response": a.get("response")}) + "\n")
        results[name] = score(items, answers, answers_by.get("baseline") if name != "baseline" else None)
        results[name]["elapsed_s"] = time.monotonic() - t0
        add_verdicts(results)
        print(f"  accuracy {results[name]['accuracy']:.1%}")
        write_report(results, out_dir, args)
    print()
    print(write_report(results, out_dir, args))


if __name__ == "__main__":
    main()
