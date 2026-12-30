#!/usr/bin/env python3
"""AIME 2026 eval against an OpenAI-compatible chat server.

Prompt / answer extraction / scoring mirror Gaudi-deepinfer's eval/aime/bench.py:
  prompt: "{question}\nPlease reason step by step, and put your final answer within \\boxed{}."
  extract: last \boxed{...} (nested braces aware), else last 0-999 int in the tail
  score: exact integer equality after normalisation
"""
import argparse
import json
import math
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def extract_boxed(text):
    token = "\\boxed"
    starts = [m.start() for m in re.finditer(re.escape(token), text)]
    for start in reversed(starts):
        open_brace = text.find("{", start + len(token))
        if open_brace < 0:
            continue
        depth = 0
        for pos in range(open_brace, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    return text[open_brace + 1: pos]
    return None


_NUMBER_RE = re.compile(r"(?<![\w.])(\d{1,3})(?![\w.])")
_TAIL_CHARS = 400


def normalize_answer(ans):
    if ans is None:
        return None
    text = ans.strip().strip("$").strip()
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\!", "").replace("\\,", "").replace("\\;", "")
    if "{,}" in text:
        text = text.replace("{,}", ",")
    text = text.replace(",", "").replace(" ", "")
    text = text.rstrip(".")
    if text.startswith("+"):
        text = text[1:]
    if re.fullmatch(r"-?\d+", text):
        return str(int(text))
    return text


def extract_answer(text):
    boxed = extract_boxed(text)
    if boxed is not None:
        norm = normalize_answer(boxed)
        if norm:
            return norm, "boxed"
    sep = "\uff5d"
    tail = text.rsplit(sep, 1)[-1] if sep in text else text[-_TAIL_CHARS:]
    nums = _NUMBER_RE.findall(tail)
    if nums:
        return normalize_answer(nums[-1]), "tail_number"
    return None, "none"


def is_correct(pred, gold):
    if pred is None:
        return False
    p, g = normalize_answer(pred), normalize_answer(str(gold))
    if p is None or g is None:
        return False
    if re.fullmatch(r"-?\d+", p) and re.fullmatch(r"-?\d+", g):
        return int(p) == int(g)
    return p.lower() == g.lower()


def call_chat(base_url, model, question, *, max_tokens, temperature, top_p, effort, timeout):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": question.strip() + PROMPT_SUFFIX}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    dt = time.time() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": data["choices"][0].get("finish_reason"),
        "usage": data.get("usage"),
        "wall_s": round(dt, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-file", default="/work/Gaudi-deepinfer/DeepInfer/eval/data/aime_2026.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sample", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--reasoning-effort", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    problems = [json.loads(l) for l in open(args.data_file) if l.strip()]
    if args.limit:
        problems = problems[: args.limit]

    jobs = []
    for p in problems:
        for k in range(args.n_sample):
            jobs.append((p, k))

    def run(job):
        p, k = job
        rec = {"task_id": p["task_id"], "sample": k, "gold": p["answer"]}
        try:
            r = call_chat(args.base_url, args.model, p["question"],
                          max_tokens=args.max_tokens, temperature=args.temperature,
                          top_p=args.top_p, effort=args.reasoning_effort, timeout=args.timeout)
            rec.update(r)
            text = r["reasoning"] + r["content"]
            pred, src = extract_answer(text)
            if src == "none" and r["content"]:
                pred, src = extract_answer(r["content"])
            rec["pred"], rec["extract_source"] = pred, src
            rec["correct"] = is_correct(pred, p["answer"])
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)
            rec["correct"] = False
            rec["pred"], rec["extract_source"] = None, "error"
        print(f"done {rec['task_id']} s{rec.get('sample')} correct={rec.get('correct')} "
              f"wall={rec.get('wall_s')} tok={(rec.get('usage') or {}).get('completion_tokens')}", flush=True)
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        records = list(ex.map(run, jobs))

    n = len(records)
    correct = sum(1 for r in records if r["correct"])
    per_problem = {}
    for r in records:
        per_problem.setdefault(r["task_id"], []).append(bool(r["correct"]))
    avg = sum(sum(v) / len(v) for v in per_problem.values()) / max(len(per_problem), 1)
    summary = {
        "base_url": args.base_url, "model": args.model,
        "n_sample": args.n_sample, "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort, "max_tokens": args.max_tokens,
        "n_prompts": len(problems), "n_samples_total": n,
        "correct": correct, "accuracy_avg_over_samples": avg,
        "pass_at_n": sum(1 for v in per_problem.values() if any(v)) / max(len(per_problem), 1),
        "mean_wall_s": sum(r.get("wall_s", 0) for r in records) / max(n, 1),
        "total_wall_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "records": records}, fh, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
