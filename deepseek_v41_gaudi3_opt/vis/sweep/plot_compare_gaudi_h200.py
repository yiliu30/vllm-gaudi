#!/usr/bin/env python3
"""Visualise vllm bench sweep: 8x Gaudi 3 vs H200 reference (DeepSeek V4.1 Flash 1017)."""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CSV = HERE / "compare_gaudi_vs_h200.csv"

C = dict(bg="#ffffff", panel="#f8fafc", text="#172033", muted="#475569", grid="#cbd5e1",
         gaudi="#3B82F6", h200="#8B5CF6")

LABELS = {
    "bs1_8k_1k": "8K/1K · c1",
    "bs2_8k_1k": "8K/1K · c2",
    "bs4_8k_1k": "8K/1K · c4",
    "bs8_8k_1k": "8K/1K · c8",
    "bs16_8k_1k": "8K/1K · c16",
    "bs32_8k_1k": "8K/1K · c32",
    "bs8_16k_512": "16K/512 · c8",
    "bs8_32k_512": "32K/512 · c8",
    "bs1_32k_512": "32K/512 · c1",
}


def load():
    with CSV.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in list(r):
            if k != "combo":
                r[k] = float(r[k])
    return rows


def style(ax, xlabel, title, xticks):
    ax.set_facecolor(C["panel"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["grid"])
    ax.tick_params(colors=C["muted"], labelsize=9)
    ax.grid(True, axis="x", color=C["grid"], linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel, color=C["muted"], fontsize=9.5)
    ax.set_title(title, color=C["text"], fontsize=11, loc="left", pad=8)


def main():
    rows = load()
    labels = [LABELS[r["combo"]] for r in rows]
    y = np.arange(len(rows))[::-1]  # first combo on top
    h = 0.36

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.6), dpi=150,
                             gridspec_kw={"width_ratios": [1.3, 1.0, 1.0]})
    fig.patch.set_facecolor(C["bg"])

    # --- Panel 1: output throughput + H200/Gaudi ratio ----------------------
    ax = axes[0]
    g = np.array([r["gaudi_out_tok_s"] for r in rows])
    hh = np.array([r["h200_out_tok_s"] for r in rows])
    ax.barh(y + h / 2, g, height=h, color=C["gaudi"], label="Gaudi 3 (8x, TP8+EP8)")
    ax.barh(y - h / 2, hh, height=h, color=C["h200"], label="H200 reference (8x)")
    for yi, gv, hv in zip(y, g, hh):
        ax.text(gv + 12, yi + h / 2, f"{gv:.0f}", va="center", fontsize=8, color=C["text"])
        ax.text(hv + 12, yi - h / 2, f"{hv:.0f}", va="center", fontsize=8, color=C["text"])
        ax.text(max(gv, hv) + 135, yi, f"x{hv/gv:.1f}", va="center", fontsize=8.5,
                color=C["muted"], fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9, color=C["text"])
    ax.set_xlim(0, 1620)
    style(ax, "Output throughput (tok/s)", "Throughput per combo", [0, 300, 600, 900, 1200, 1500])
    ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=C["muted"])
    ax.text(0.98, 0.055, "x = H200 / Gaudi throughput", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color=C["muted"])

    # --- Panel 2: TPOT ------------------------------------------------------
    ax = axes[1]
    gt = np.array([r["gaudi_tpot_ms"] for r in rows])
    ht = np.array([r["h200_tpot_ms"] for r in rows])
    ax.barh(y + h / 2, gt, height=h, color=C["gaudi"])
    ax.barh(y - h / 2, ht, height=h, color=C["h200"])
    for yi, gv, hv in zip(y, gt, ht):
        ax.text(gv + 1.0, yi + h / 2, f"{gv:.1f}", va="center", fontsize=8, color=C["text"])
        ax.text(hv + 1.0, yi - h / 2, f"{hv:.1f}", va="center", fontsize=8, color=C["text"])
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(0, 96)
    style(ax, "TPOT (ms/token)", "Decode latency per token", [0, 20, 40, 60, 80])

    # --- Panel 3: TTFT ------------------------------------------------------
    ax = axes[2]
    gtft = np.array([r["gaudi_ttft_ms"] / 1000.0 for r in rows])
    htft = np.array([r["h200_ttft_ms"] / 1000.0 for r in rows])
    ax.barh(y + h / 2, gtft, height=h, color=C["gaudi"])
    ax.barh(y - h / 2, htft, height=h, color=C["h200"])
    for yi, gv, hv in zip(y, gtft, htft):
        ax.text(gv + 0.3, yi + h / 2, f"{gv:.2f}", va="center", fontsize=8, color=C["text"])
        ax.text(hv + 0.3, yi - h / 2, f"{hv:.2f}", va="center", fontsize=8, color=C["text"])
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(0, 29)
    style(ax, "TTFT (s)", "Time to first token", [0, 5, 10, 15, 20, 25])

    fig.suptitle(
        "DeepSeek V4.1 Flash 1017 — vllm bench serve: 8× Gaudi 3 vs 8× H200 reference",
        fontsize=13.5, color=C["text"], x=0.012, ha="left", y=0.985,
    )
    fig.text(
        0.012, 0.927,
        "Gaudi 3 is 1.9× slower single-stream (52 vs 100 tok/s) and 3.6–4.7× slower at concurrency 8–32 "
        "(156/243/347 vs 630/875/1245 tok/s); TPOT rises 17.8→70.8 ms (H200 9.2→21.9); TTFT is 5–6× higher.",
        fontsize=9.5, color=C["muted"], ha="left",
    )
    fig.text(
        0.012, 0.086,
        "Gaudi 3 limitations (not hidden): prod max_num_seqs=8 (c16/c32 measured on a max_num_seqs=32 server, "
        "runtime fallback buckets bs 12-32); prefills single-request so TTFT serializes;",
        fontsize=8.2, color=C["text"], ha="left",
    )
    fig.text(
        0.012, 0.054,
        "KV pool 619K tokens shared (1x512K or 8x~77K); batching beyond 8 loses the batch-1 TPC fast paths; "
        "H200 numbers from the shared endpoint (max_model_len 1048576).",
        fontsize=8.2, color=C["text"], ha="left",
    )
    fig.text(
        0.012, 0.025,
        "vllm bench serve --backend openai-chat --dataset-name random --ignore-eos, seeds 501–509  ·  "
        "Gaudi: max_model_len=524288, util 0.7  ·  H200: max_model_len=1048576 (shared endpoint)  ·  "
        "2026-12-27  ·  data: compare_gaudi_vs_h200.csv",
        fontsize=7.5, color=C["muted"], ha="left",
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.82, bottom=0.185, wspace=0.12)

    fig.savefig(HERE / "compare_gaudi_vs_h200.svg")
    fig.savefig(HERE / "compare_gaudi_vs_h200.png")
    print("wrote", HERE / "compare_gaudi_vs_h200.svg", "and .png")


if __name__ == "__main__":
    main()
