#!/usr/bin/env python3
"""Plot vllm bench serve TTFT / TPOT results for DeepSeek V4.1 Flash on 8x Gaudi 3.

Inputs: bench_8k_1k.json, bench_16k_2k.json, bench_64k_4k.json, bench_128k_16k.json
Outputs: vllm_bench_ttft_tpot.svg / .png
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

HERE = pathlib.Path(__file__).resolve().parent
FILES = ["bench_8k_1k.json", "bench_16k_2k.json", "bench_64k_4k.json", "bench_128k_16k.json"]

C = {
    "bg": "#ffffff",
    "panel": "#f8fafc",
    "text": "#172033",
    "muted": "#475569",
    "grid": "#cbd5e1",
    "prefill": "#3B82F6",   # blue   - prompt prefill / TTFT
    "decode": "#8B5CF6",    # purple - token decode / TPOT
}


def load_rows():
    rows = []
    for name in FILES:
        d = json.loads((HERE / name).read_text())
        n = d["completed"]
        rows.append(
            dict(
                in_tok=d["total_input_tokens"] / n,
                out_tok=d["total_output_tokens"] / n,
                ttft=d["mean_ttft_ms"] / 1000.0,
                ttft_p50=d["median_ttft_ms"] / 1000.0,
                ttft_p90=d["p90_ttft_ms"] / 1000.0,
                tpot=d["mean_tpot_ms"],
                lat=float(np.mean(d["latencies"])),
                n=n,
            )
        )
    for r in rows:
        r["decode"] = r["lat"] - r["ttft"]
        r["prefill_rate"] = r["in_tok"] / r["ttft"]
        r["out_rate"] = 1000.0 / r["tpot"]
        r["label"] = f"{r['in_tok']/1024:.0f}K / {r['out_tok']/1024:.0f}K"
    return rows


def style_axis(ax, xlabel=None, ylabel=None, title=None):
    ax.set_facecolor(C["panel"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["grid"])
    ax.tick_params(colors=C["muted"], labelsize=9)
    ax.grid(True, color=C["grid"], linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=C["muted"], fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color=C["muted"], fontsize=9.5)
    if title:
        ax.set_title(title, color=C["text"], fontsize=11, loc="left", pad=8)


def setup_log_x(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 64, 128])
    ax.set_xticklabels(["8K", "16K", "64K", "128K"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(6.3, 190)


def main():
    rows = load_rows()
    x = np.array([r["in_tok"] / 1024.0 for r in rows])

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(
        1, 3, figsize=(15.5, 4.9), dpi=150, gridspec_kw={"width_ratios": [1, 1, 1.25]}
    )
    fig.patch.set_facecolor(C["bg"])

    # --- Panel 1: TTFT -------------------------------------------------------
    ax = axes[0]
    ttft = np.array([r["ttft"] for r in rows])
    ax.fill_between(x, [r["ttft_p50"] for r in rows], [r["ttft_p90"] for r in rows],
                    color=C["prefill"], alpha=0.18, linewidth=0, label="P50–P90 range")
    ax.plot(x, ttft, color=C["prefill"], marker="o", markersize=6, linewidth=2,
            label="mean TTFT", zorder=3)
    for xi, r in zip(x, rows):
        ax.annotate(f"{r['ttft']:.2f} s", (xi, r["ttft"]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8.5, color=C["text"])
        ax.annotate(f"{r['prefill_rate']/1000:.1f}k tok/s", (xi, r["ttft"]),
                    textcoords="offset points", xytext=(0, -19), ha="center",
                    fontsize=7.5, color=C["muted"])
    setup_log_x(ax)
    ax.set_ylim(0, 26)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    style_axis(ax, xlabel="Prompt length (tokens, log₂)", ylabel="TTFT (s)",
               title="Time to first token (prefill)")
    ax.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=C["muted"])
    ax.text(0.98, 0.05, "6.0k tok/s = 166 µs/token",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.8, color=C["muted"])

    # --- Panel 2: TPOT -------------------------------------------------------
    ax = axes[1]
    tpot = np.array([r["tpot"] for r in rows])
    ax.plot(x, tpot, color=C["decode"], marker="o", markersize=6, linewidth=2)
    for xi, r in zip(x, rows):
        ax.annotate(f"{r['tpot']:.2f} ms", (xi, r["tpot"]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8.5, color=C["text"])
        ax.annotate(f"{r['out_rate']:.0f} tok/s", (xi, r["tpot"]), textcoords="offset points",
                    xytext=(0, -19), ha="center", fontsize=7.5, color=C["muted"])
    setup_log_x(ax)
    ax.set_ylim(15, 22)
    style_axis(ax, xlabel="Prompt length (tokens, log₂)", ylabel="TPOT (ms/token)",
               title="Decode time per output token")
    ax.text(0.02, 0.91, "only +13% from 8K to 128K context", transform=ax.transAxes,
            fontsize=7.8, color=C["muted"])

    # --- Panel 3: end-to-end latency breakdown ------------------------------
    ax = axes[2]
    labels = [r["label"] for r in rows]
    pos = np.arange(len(rows))
    prefill_s = np.array([r["ttft"] for r in rows])
    decode_s = np.array([r["decode"] for r in rows])
    ax.barh(pos, prefill_s, color=C["prefill"], height=0.55, label="prefill (TTFT)")
    ax.barh(pos, decode_s, left=prefill_s, color=C["decode"], height=0.55,
            label="decode ((out−1) × TPOT)")
    for i, r in enumerate(rows):
        ax.text(prefill_s[i] + decode_s[i] + 7, i, f"{r['lat']:.1f} s", va="center",
                fontsize=8.5, color=C["text"])
        if decode_s[i] > 100:
            ax.text(prefill_s[i] + decode_s[i] / 2, i, f"{decode_s[i]:.1f} s decode",
                    va="center", ha="center", fontsize=8, color="white")
    ax.set_yticks(pos)
    ax.set_yticklabels(labels, fontsize=9, color=C["text"])
    ax.invert_yaxis()
    ax.set_xlim(0, 420)
    ax.set_xticks([0, 100, 200, 300, 400])
    style_axis(ax, xlabel="Request latency (s)", ylabel="input / output",
               title="End-to-end request time")
    ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=C["muted"])

    fig.suptitle(
        "DeepSeek V4.1 Flash · vllm bench serve on 8× Gaudi 3 (prod, 512K config)",
        fontsize=13.5, color=C["text"], x=0.012, ha="left", y=0.985,
    )
    fig.text(
        0.012, 0.925,
        "TTFT grows ~linearly with prompt length (3.9 → 6.0k tok/s prefill); TPOT rises only 13% "
        "(17.6 → 19.8 ms) from 8K to 128K ctx — decode dominates long requests.",
        fontsize=9.5, color=C["muted"], ha="left",
    )
    fig.text(
        0.012, 0.02,
        "vllm bench serve --backend openai-chat --dataset-name random --max-concurrency 1 "
        "--ignore-eos --num-prompts 4  ·  prod sc09dell02-g3, max_model_len=524288  ·  "
        "2026-12-27  ·  data: /work/diag/bench_vllm/bench_*.json (prompt tokens include chat template)",
        fontsize=7.5, color=C["muted"], ha="left",
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.83, bottom=0.17, wspace=0.30)

    fig.savefig(HERE / "vllm_bench_ttft_tpot.svg")
    fig.savefig(HERE / "vllm_bench_ttft_tpot.png")
    print("wrote", HERE / "vllm_bench_ttft_tpot.svg", "and .png")


if __name__ == "__main__":
    main()
