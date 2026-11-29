"""Send varied, realistic chat traffic to a vLLM server until stopped, so `gpu capture` (and its
/metrics sampling, GPU-14) has something production-like to measure.

Unlike gpu_serve_sim.py (random token ids to /v1/completions), every request here is real text
to /v1/chat/completions, drawn from a weighted mix of request kinds:

    classify     support ticket -> one label            short prompt, ~5 output tokens
    extract      invoice text -> JSON (json_schema)     structured output
    summarize    a long document -> bullet summary      long prompt; documents are reused, so
                                                         the prefix cache gets hits
    rag          question + retrieved passages          medium-long prompt, shared system prompt
    code         write or fix a function                long output
    chat         a multi-turn conversation              growing history: turn N repeats turns 1..N-1
    tools        an agent turn with tool definitions    tool calls (needs --enable-auto-tool-choice)
    reason       a word problem with thinking on        very long output (Qwen3 thinking mode)
    translate    a paragraph -> another language        medium in, medium out
    longdoc      a 5,000-7,600 token document + question  near --max-model-len 8192; half reuse
                                                         one of 8 documents, half are new
    overlong     an 8,500-12,000 token document           past 8192 on purpose: the server
                                                         should reject it (HTTP 400)

longdoc and overlong are off in the default mix; turn them on with --mix longdoc=2 overlong=0.5.

Arrivals are Poisson around --rate, with a slow swell (the rate goes from ~0.4x to ~1.6x over
--period seconds) and occasional bursts of 5-20 requests at once, so queues fill and drain. About
half the requests stream. Sampling settings and output limits vary per kind.

Every finished request is appended to --log as one JSON line (kind, tokens, latency, TTFT when
streamed, error), and a summary line is printed every --report seconds. Ctrl-C (or SIGTERM)
stops it after printing totals.

Runs with the repo's .venv (it only needs httpx):

    .venv/bin/python scripts/vllm_chat_traffic.py --url http://localhost:8000
    .venv/bin/python scripts/vllm_chat_traffic.py --rate 3 --duration 600 --mix classify=0 reason=3

Start the server with tool calling on for the `tools` kind, for example:

    vllm serve Qwen/Qwen3-8B --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import signal
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

# --- content pools ----------------------------------------------------------------------------

PRODUCTS = ["Pro plan", "Team workspace", "mobile app", "API add-on", "analytics dashboard", "storage tier", "SSO module"]
NAMES = ["Priya Raman", "Tomás Herrera", "Aiko Tanaka", "Olu Adeyemi", "Grace Kim", "Lukas Becker", "Fatima Zahra", "Dev Patel"]
CITIES = ["Lisbon", "Nairobi", "Osaka", "Denver", "Montréal", "Kraków", "Lagos", "Seoul", "Austin", "Hanoi"]
LANGUAGES = ["French", "Spanish", "German", "Japanese", "Portuguese", "Korean", "Italian", "Vietnamese"]
TOPICS = [
    "the history of container shipping", "how vaccines are tested", "urban heat islands", "the economics of airline pricing",
    "how GPUs schedule warps", "coral reef bleaching", "the design of the Unix shell", "soil carbon and regenerative farming",
    "how central banks set interest rates", "the physics of lithium-ion batteries", "medieval trade routes", "how DNS works",
]  # fmt: skip

SENTENCES = [
    "Early efforts were fragmented, with each group solving the same problems in slightly different ways.",
    "The turning point came when a common standard made it cheap to move work between systems.",
    "Costs fell sharply once volumes grew, although the savings were not shared evenly.",
    "Critics argued that the benefits were overstated and that the risks were poorly understood.",
    "Measurements taken over several years show a clear trend, though with large seasonal swings.",
    "Most of the remaining uncertainty comes from a handful of variables that are hard to observe directly.",
    "Regulators responded slowly, partly because the existing rules assumed a very different world.",
    "In practice, the bottleneck was rarely the technology itself but the coordination around it.",
    "A second wave of adoption followed, driven by smaller players who could not afford the old approach.",
    "The effect is strongest in dense areas, where small changes compound across many interactions.",
    "Engineers eventually traded peak performance for predictability, which turned out to matter more.",
    "Some of the original assumptions have since been overturned by better data.",
    "The debate today is less about whether it works than about who should pay for it.",
    "Historical records are patchy, so estimates for the early period vary by a factor of two or more.",
    "Each improvement exposed a new constraint somewhere else in the chain.",
    "Field studies confirmed the laboratory results, but only under carefully controlled conditions.",
]

TICKETS = [
    ("billing", "I was charged twice for the {p} this month. Order ids end in 4471 and 4472."),
    ("billing", "Our invoice for the {p} went up 30% without notice. Can someone explain the new line items?"),
    ("bug", "Since yesterday's update the {p} crashes when I open settings. Android 14, Pixel 8."),
    ("bug", "Exports from the {p} come out empty for date ranges longer than 31 days."),
    ("account", "I lost access to my 2FA device and can't log into the {p}. How do I recover the account?"),
    ("account", "Please transfer ownership of our {p} from {n} to me; they left the company."),
    ("feature", "Any plans to add dark mode and keyboard shortcuts to the {p}?"),
    ("other", "Do you have a student discount or a nonprofit program for the {p}?"),
]

CODE_TASKS = [
    "Write a Python function that merges overlapping intervals and returns them sorted. Include type hints and doctests.",
    "Write a TypeScript debounce function with leading/trailing options and cancel(). Explain the edge cases briefly.",
    "Implement an LRU cache in Go with Get and Put in O(1). Add a short usage example.",
    "Write a SQL query that returns each customer's three most recent orders, with ties broken by order id.",
    "Fix this function so it handles empty input and negative numbers:\n\ndef mean(xs):\n    return sum(xs) / len(xs)\n",
    "Write a Rust function that parses lines like `key=value` into a HashMap, skipping comments that start with #.",
    "Write a bash script that finds the 10 largest files under a directory, printing human-readable sizes.",
    "Refactor this into smaller functions and add error handling:\n\ndef run(p):\n    d = open(p).read()\n    r = [l.split(',') for l in d.split('\\n')]\n    return {x[0]: float(x[1]) for x in r}\n",
]

REASON_TASKS = [
    "A train leaves {a} at 08:10 averaging 92 km/h; another leaves {b}, 410 km away, at 08:40 averaging 118 km/h toward it. When and where do they meet?",
    "A shop discounts an item 20%, then adds 8% tax, then takes a further 5 off. The final price is 58.24. What was the original price?",
    "Three workers paint a fence in 6, 8 and 12 hours alone. They start together, but the slowest leaves after 1 hour. How long does the job take?",
    "How many integers between 1 and 2000 are divisible by 6 or 15 but not by 10?",
    "A tank fills through pipe A in 40 minutes and drains through pipe B in 60. Both open with the tank one quarter full. When is it full?",
]

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["metric", "imperial"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "search_orders", "description": "Find a customer's orders.",
     "parameters": {"type": "object", "properties": {"customer": {"type": "string"}, "status": {"type": "string", "enum": ["open", "shipped", "returned"]}}, "required": ["customer"]}}},
    {"type": "function", "function": {"name": "create_ticket", "description": "Open a support ticket.",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "normal", "high"]}, "body": {"type": "string"}}, "required": ["title", "body"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies.",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, "required": ["amount", "from", "to"]}}},
]  # fmt: skip
TOOL_ASKS = [
    "What's the weather in {c} right now, in Fahrenheit?",
    "Can you check whether {n} has any orders that shipped this week?",
    "Open a high-priority ticket: checkout fails with a 502 for EU customers since 14:00 UTC.",
    "How much is 1,250 euros in Japanese yen?",
    "Is it raining in {c}? If so, find {n}'s open orders so we can warn them about delays.",
]

INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "vendor": {"type": "string"}, "invoice_number": {"type": "string"}, "date": {"type": "string"},
        "currency": {"type": "string"}, "total": {"type": "number"},
        "line_items": {"type": "array", "items": {"type": "object", "properties": {
            "description": {"type": "string"}, "quantity": {"type": "number"}, "unit_price": {"type": "number"}},
            "required": ["description", "quantity", "unit_price"]}},
    },
    "required": ["vendor", "invoice_number", "total", "line_items"],
}  # fmt: skip

SYSTEM_SUPPORT = "You triage customer support tickets. Reply with exactly one word: billing, bug, account, feature or other."
SYSTEM_RAG = (
    "You are a research assistant. Answer only from the numbered passages provided. Cite passages like [2]. "
    "If the passages don't contain the answer, say so plainly. Keep answers under 150 words."
)
SYSTEM_AGENT = "You are an operations assistant with tools. Call tools when they help; otherwise answer directly and briefly."
SYSTEM_CHAT = "You are a friendly, knowledgeable assistant. Be concise but complete."


# --- request generation -----------------------------------------------------------------------


@dataclass
class Corpus:
    """Documents and conversations reused across requests, so some prompts share long prefixes."""

    rng: random.Random
    documents: list[str] = field(default_factory=list)
    long_documents: list[str] = field(default_factory=list)
    conversations: list[list[dict[str, str]]] = field(default_factory=list)

    def document(self) -> str:
        if len(self.documents) < 12 or self.rng.random() < 0.15:  # mostly reuse, sometimes a new one
            topic = self.rng.choice(TOPICS)
            paragraphs = [" ".join(self.rng.choices(SENTENCES, k=self.rng.randint(4, 8))) for _ in range(self.rng.randint(4, 30))]
            self.documents.append(f"# Notes on {topic}\n\n" + "\n\n".join(paragraphs))
        return self.rng.choice(self.documents[-24:])


    def sized_document(self, tokens: int) -> str:
        """About `tokens` tokens of text: sentences until the character count is reached."""
        words: list[str] = []
        size = 0
        while size < tokens * CHARS_PER_TOKEN:
            sentence = self.rng.choice(SENTENCES)
            words.append(sentence)
            size += len(sentence) + 1
        return f"# Notes on {self.rng.choice(TOPICS)}\n\n" + " ".join(words)

    def long_document(self) -> str:
        if len(self.long_documents) < 8 or self.rng.random() < 0.5:
            self.long_documents.append(self.sized_document(self.rng.randint(5000, 7600)))
            self.long_documents = self.long_documents[-8:]
            return self.long_documents[-1]
        return self.rng.choice(self.long_documents)


def fill(template: str, rng: random.Random) -> str:
    return template.format(p=rng.choice(PRODUCTS), n=rng.choice(NAMES), c=rng.choice(CITIES), a=rng.choice(CITIES), b=rng.choice(CITIES))


def make_request(kind: str, rng: random.Random, corpus: Corpus) -> dict[str, Any]:
    """The JSON body (minus the model) for one request of `kind`."""
    if kind == "classify":
        _, text = rng.choice(TICKETS)
        return {"messages": [{"role": "system", "content": SYSTEM_SUPPORT}, {"role": "user", "content": fill(text, rng)}],
                "temperature": 0, "max_tokens": 8, "_nothink": True}  # fmt: skip
    if kind == "extract":
        items = [(rng.choice(["Consulting hours", "GPU node rental", "Support plan", "Storage (TB-month)", "Training seats"]),
                  rng.randint(1, 40), round(rng.uniform(9, 900), 2)) for _ in range(rng.randint(2, 7))]  # fmt: skip
        lines = "\n".join(f"  {d} ........ {q} x {u:,.2f}" for d, q, u in items)
        invoice = (f"INVOICE #{rng.randint(10000, 99999)}\nFrom: {rng.choice(['Acme Compute GmbH', 'Northwind Cloud', 'Blue Harbor Labs'])}\n"
                   f"Date: 2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}\nBill to: {rng.choice(NAMES)}, {rng.choice(CITIES)}\n\n{lines}\n\n"
                   f"Total due: EUR {sum(q * u for _, q, u in items):,.2f}")  # fmt: skip
        return {"messages": [{"role": "system", "content": "Extract the invoice into JSON matching the schema."}, {"role": "user", "content": invoice}],
                "temperature": 0, "max_tokens": 400, "_nothink": True,
                "response_format": {"type": "json_schema", "json_schema": {"name": "invoice", "schema": INVOICE_SCHEMA}}}  # fmt: skip
    if kind == "summarize":
        style = rng.choice(["5 bullet points", "one paragraph for an executive", "a tweet-length summary", "3 key risks and 3 open questions"])
        return {"messages": [{"role": "user", "content": f"{corpus.document()}\n\n---\nSummarize the notes above as {style}."}],
                "temperature": 0.3, "max_tokens": rng.choice([120, 250, 400]), "_nothink": True}  # fmt: skip
    if kind == "rag":
        passages = "\n\n".join(f"[{i + 1}] " + " ".join(rng.choices(SENTENCES, k=rng.randint(2, 5))) for i in range(rng.randint(3, 10)))
        question = rng.choice(["What changed after the standard was adopted?", "Who bore the costs?", "Why were regulators slow?",
                               "What remains uncertain?", "How reliable are the early estimates?"])  # fmt: skip
        return {"messages": [{"role": "system", "content": SYSTEM_RAG}, {"role": "user", "content": f"Passages:\n{passages}\n\nQuestion: {question}"}],
                "temperature": 0.2, "max_tokens": 220, "_nothink": True}  # fmt: skip
    if kind == "code":
        return {"messages": [{"role": "user", "content": rng.choice(CODE_TASKS)}],
                "temperature": rng.choice([0, 0.2, 0.6]), "max_tokens": rng.choice([400, 800, 1200]), "_nothink": True}  # fmt: skip
    if kind == "chat":
        def roomy(h: list[dict[str, str]]) -> bool:  # stay well inside --max-model-len 8192
            return len(h) <= 14 and sum(len(m["content"]) for m in h) <= 16000

        candidates = [h for h in corpus.conversations[-6:] if roomy(h)]
        if not candidates or rng.random() < 0.3:
            corpus.conversations.append([{"role": "system", "content": SYSTEM_CHAT}])
            candidates = [corpus.conversations[-1]]
        history = rng.choice(candidates)
        follow_ups = [f"Tell me about {rng.choice(TOPICS)}.", "Can you give a concrete example?", "What's the strongest counterargument?",
                      "Explain that to a 12-year-old.", "How would that change in ten years?", "Summarize what we've covered so far.",
                      f"How does that apply to {rng.choice(CITIES)}?"]  # fmt: skip
        history.append({"role": "user", "content": rng.choice(follow_ups)})
        body = {"messages": list(history), "temperature": 0.7, "max_tokens": rng.choice([150, 300, 500]), "_nothink": True, "_history": history}
        return body
    if kind == "tools":
        return {"messages": [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": fill(rng.choice(TOOL_ASKS), rng)}],
                "tools": TOOLS, "tool_choice": "auto", "temperature": 0, "max_tokens": 300, "_nothink": True}  # fmt: skip
    if kind == "reason":
        return {"messages": [{"role": "user", "content": fill(rng.choice(REASON_TASKS), rng) + " Show your reasoning, then give the answer."}],
                "temperature": 0.6, "top_p": 0.95, "max_tokens": rng.choice([1200, 2000, 3000])}  # fmt: skip
    if kind == "translate":
        paragraph = " ".join(rng.choices(SENTENCES, k=rng.randint(2, 6)))
        return {"messages": [{"role": "user", "content": f"Translate into {rng.choice(LANGUAGES)}, keeping the tone:\n\n{paragraph}"}],
                "temperature": 0.2, "max_tokens": 400, "_nothink": True}  # fmt: skip
    if kind in ("longdoc", "overlong"):
        document = corpus.long_document() if kind == "longdoc" else corpus.sized_document(rng.randint(8500, 12000))
        question = rng.choice(["List every claim about costs.", "What changed over time? Answer in 5 bullets.", "Give the three most important points."])
        return {"messages": [{"role": "user", "content": f"{document}\n\n---\n{question}"}],
                "temperature": 0.2, "max_tokens": 300, "_nothink": True}  # fmt: skip
    raise ValueError(kind)


DEFAULT_MIX = {"classify": 4, "extract": 2, "summarize": 2, "rag": 3, "code": 1.5, "chat": 3, "tools": 1.5, "reason": 0.5, "translate": 1.5,
               "longdoc": 0, "overlong": 0}
CHARS_PER_TOKEN = 5.65  # SENTENCES text through Qwen3's tokenizer, measured with vLLM's /tokenize


# --- sending ----------------------------------------------------------------------------------


@dataclass
class Stats:
    started: float = field(default_factory=time.monotonic)
    sent: int = 0
    done: int = 0
    errors: int = 0
    rejected: int = 0  # HTTP 400: the server refused the request (e.g. longer than --max-model-len)
    errors_by_kind: Counter = field(default_factory=Counter)
    first_error: dict[str, str] = field(default_factory=dict)
    in_flight: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    by_kind: Counter = field(default_factory=Counter)
    latency: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    ttft: list[float] = field(default_factory=list)


async def send(client: httpx.AsyncClient, url: str, model: str, kind: str, body: dict[str, Any], stream: bool,
               stats: Stats, log: Any) -> None:  # fmt: skip
    history = body.pop("_history", None)
    nothink = body.pop("_nothink", False)
    payload = {"model": model, **body}
    if nothink:
        payload["chat_template_kwargs"] = {"enable_thinking": False}  # Qwen3; other templates ignore it
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}

    stats.sent += 1
    stats.in_flight += 1
    started = time.monotonic()
    entry: dict[str, Any] = {"kind": kind, "stream": stream, "max_tokens": body.get("max_tokens")}
    text_parts: list[str] = []
    try:
        if stream:
            first = None
            usage = None
            async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as response:
                if response.status_code >= 400:
                    raise RuntimeError(f"HTTP {response.status_code}: {(await response.aread())[:200]!r}")
                async for line in response.aiter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta", {})
                        piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                        if piece or delta.get("tool_calls"):
                            first = first or time.monotonic()
                            text_parts.append(piece or "")
            if first is not None:
                entry["ttft_s"] = first - started
                stats.ttft.append(entry["ttft_s"])
        else:
            response = await client.post(f"{url}/v1/chat/completions", json=payload)
            if response.status_code >= 400:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
            data = response.json()
            usage = data.get("usage")
            message = data["choices"][0]["message"]
            text_parts.append(message.get("content") or "")
            entry["tool_calls"] = len(message.get("tool_calls") or [])
        entry["latency_s"] = time.monotonic() - started
        entry["prompt_tokens"] = (usage or {}).get("prompt_tokens")
        entry["completion_tokens"] = (usage or {}).get("completion_tokens")
        stats.done += 1
        stats.by_kind[kind] += 1
        stats.latency[kind].append(entry["latency_s"])
        stats.prompt_tokens += entry["prompt_tokens"] or 0
        stats.completion_tokens += entry["completion_tokens"] or 0
        if history is not None:  # the conversation continues from the model's answer
            history.append({"role": "assistant", "content": "".join(text_parts)[:2000] or "(no answer)"})
    except asyncio.CancelledError:  # still running when the generator stopped
        entry["error"] = "cancelled at stop"
        raise
    except Exception as exc:  # noqa: BLE001 - one failed request must not stop the traffic
        entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
        if "HTTP 400" in entry["error"]:
            stats.rejected += 1
        else:
            stats.errors += 1
        stats.errors_by_kind[kind] += 1
        stats.first_error.setdefault(kind, entry["error"])
        if history is not None and history and history[-1]["role"] == "user":
            history.pop()
    finally:
        stats.in_flight -= 1
        if log is not None:
            log.write(json.dumps(entry) + "\n")
            log.flush()


def _p(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summary(stats: Stats, rate_now: float) -> str:
    elapsed = time.monotonic() - stats.started
    all_latency = [v for values in stats.latency.values() for v in values]
    return (
        f"[{elapsed:7.0f}s] rate {rate_now:4.2f}/s  sent {stats.sent}  done {stats.done}  rejected {stats.rejected}  errors {stats.errors}  in flight {stats.in_flight}  "
        f"gen {stats.completion_tokens / max(elapsed, 1e-9):6.0f} tok/s  latency p50 {_p(all_latency, 0.5):5.2f}s p95 {_p(all_latency, 0.95):5.2f}s  "
        f"ttft p50 {_p(stats.ttft, 0.5):5.2f}s"
    )


async def run(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    corpus = Corpus(rng)
    mix = dict(DEFAULT_MIX)
    for item in args.mix:
        name, _, weight = item.partition("=")
        if name not in mix:
            sys.exit(f"--mix: unknown kind {name!r} (kinds: {', '.join(mix)})")
        mix[name] = float(weight)
    kinds, weights = zip(*[(k, w) for k, w in mix.items() if w > 0])

    stats = Stats()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    limits = httpx.Limits(max_connections=args.max_in_flight, max_keepalive_connections=args.max_in_flight)
    log = open(args.log, "a", encoding="utf-8") if args.log else None
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout), limits=limits) as client:
        models = (await client.get(f"{args.url}/v1/models")).json()["data"]
        model = args.model or models[0]["id"]
        print(f"Sending to {args.url} ({model}). Mix: " + ", ".join(f"{k} {w:g}" for k, w in zip(kinds, weights)), flush=True)

        tasks: set[asyncio.Task] = set()
        last_report = time.monotonic()

        def launch() -> None:
            if stats.in_flight >= args.max_in_flight:
                return  # the client's cap, so a stuck server can't pile up unbounded requests
            kind = rng.choices(kinds, weights)[0]
            task = asyncio.create_task(send(client, args.url, model, kind, make_request(kind, rng, corpus), rng.random() < 0.5, stats, log))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        while not stop.is_set():
            elapsed = time.monotonic() - stats.started
            if args.duration and elapsed >= args.duration:
                break
            rate_now = args.rate * (1 + 0.6 * math.sin(2 * math.pi * elapsed / args.period))
            if rng.random() < args.burst_chance:
                for _ in range(rng.randint(5, 20)):
                    launch()
            launch()
            if time.monotonic() - last_report >= args.report:
                print(summary(stats, rate_now), flush=True)
                last_report = time.monotonic()
            try:
                await asyncio.wait_for(stop.wait(), timeout=rng.expovariate(rate_now))
            except asyncio.TimeoutError:
                pass

        print("Stopping: waiting up to 30s for requests in flight...", flush=True)
        if tasks:
            await asyncio.wait(tasks, timeout=30)
        for task in tasks:
            task.cancel()
    if log is not None:
        log.close()

    print(summary(stats, 0), flush=True)
    for kind in kinds:
        values = stats.latency[kind]
        if values:
            print(f"  {kind:10s} {len(values):6d} done   latency p50 {_p(values, 0.5):6.2f}s  p95 {_p(values, 0.95):6.2f}s", flush=True)
    for kind, count in stats.errors_by_kind.items():
        print(f"  {kind:10s} {count:6d} failed, e.g. {stats.first_error[kind][:160]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://localhost:8000", help="The vLLM server's base URL.")
    parser.add_argument("--model", help="Model name to send (default: the first one /v1/models lists).")
    parser.add_argument("--rate", type=float, default=2.0, help="Mean requests per second; swells between 0.4x and 1.6x.")
    parser.add_argument("--period", type=float, default=300, help="Seconds for one swell of the rate.")
    parser.add_argument("--burst-chance", type=float, default=0.01, help="Chance per arrival of also sending a burst of 5-20 requests.")
    parser.add_argument("--max-in-flight", type=int, default=128, help="Never have more requests open than this.")
    parser.add_argument("--duration", type=float, default=0, help="Seconds to run (0: until Ctrl-C or SIGTERM).")
    parser.add_argument("--mix", nargs="*", default=[], metavar="KIND=WEIGHT", help=f"Change kind weights, e.g. reason=3 classify=0. Kinds: {', '.join(DEFAULT_MIX)}.")
    parser.add_argument("--timeout", type=float, default=300, help="Seconds before one request is given up.")
    parser.add_argument("--report", type=float, default=15, help="Seconds between summary lines.")
    parser.add_argument("--log", default="vllm_traffic.jsonl", help="Append one JSON line per request here ('' to turn off).")
    parser.add_argument("--seed", type=int, default=0)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
