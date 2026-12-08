"""Probe Graile's opt-in public web routes on a running loopback server.

Run: python checks/live_public_facts.py [case ...]
The script prints JSON Lines. A reviewer must verify the answer against the
dated primary source and confirm the linked excerpt establishes the answer.
No expected answers or private chat history are sent to Graile.
"""

import argparse
import json
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:12000"
CASES = {
    "uk-cpi": "What was the UK's annual CPI inflation rate in October 2026? Cite the official release.",
    "uk-cpi-latest": "What is the UK's latest annual CPI inflation rate? Name the month and cite the official release.",
    "uk-cpi-sept": "What was the UK's annual CPI inflation rate in September 2026? Cite the official release.",
    "uk-cpi-aug": "What was annual CPI inflation in the UK in August 2026",
    "gh-gdp-q1": "What was Ghana’s real GDP growth year-on-year in Q1 2026",
    "gh-gdp-q3": "How fast did Ghana's real GDP grow year over year in Q3 2026? Cite the official release.",
    "gh-gdp": "How fast did Ghana's real GDP grow year over year in Q2 2026? Cite the official release.",
    "fed-july": "What was the Fed's federal funds target range on July 29, 2026",
    "fed-sept": "What federal funds rate target range did the Fed announce at its September 16, 2026 meeting?",
    "fed": "What federal funds target range did the Fed maintain at its October 28, 2026 meeting? Cite the official release.",
}


def request(path, data=None):
    body = json.dumps(data).encode() if data else None
    return urlopen(Request(BASE + path, data=body, headers={"Content-Type": "application/json"}), timeout=150)


def wait_until_ready():
    for _ in range(80):
        try:
            with request("/api/health") as response:
                health = json.load(response)
            if health.get("status") == "ready":
                if not health.get("capabilities", {}).get("web"):
                    raise SystemExit("The live public-fact benchmark requires Web to be enabled.")
                return health
        except (URLError, OSError, ValueError):
            pass
        time.sleep(1)
    raise SystemExit("The local Graile server did not become ready.")


def probe(case):
    question = CASES[case]
    record = {"key": case, "prompt": question, "answer": "", "events": []}
    kind = ""
    with request("/api/chat", {
        "messages": [{"role": "user", "content": question}],
        "tools": True,
        "web": True,
        "max_new_tokens": 150,
        "temperature": 0,
        "top_k": 1,
        "seed": 42,
    }) as response:
        for raw in response:
            line = raw.decode().strip()
            if line.startswith("event:"):
                kind = line.partition(":")[2].strip()
            elif line.startswith("data:"):
                value = json.loads(line.partition(":")[2])
                if kind == "delta":
                    record["answer"] += value.get("text", "")
                elif kind in {"tool_call", "web_sources", "done", "error"}:
                    record["events"].append([kind, value])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    requested = parser.parse_args().cases or CASES
    for case in requested:
        if case not in CASES:
            parser.error(f"unknown case: {case}")
    health = wait_until_ready()
    print(json.dumps({"model": health.get("model"), "capabilities": health["capabilities"]}), flush=True)
    for case in requested:
        try:
            record = probe(case)
        except (URLError, OSError, ValueError) as exc:
            record = {"key": case, "transport_error": str(exc)}
        print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
