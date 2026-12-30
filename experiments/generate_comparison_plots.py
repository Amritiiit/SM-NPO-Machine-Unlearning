"""
experiments/generate_comparison_plots.py
Generates diverse, publication-quality SEPARATE plot images (multiple chart types)
from completed experiment JSONs into results/plots/:

Overview composites:
- plot6_baseline_comparison.png        (2x3 multi-panel baseline summary)
- plot7_relearning_curves.png          (1x2 Pillar 3 re-learning overview)
- plot8_audit_per_author.png           (1x2 80-sample audit overview)

Separate baseline charts:
- bar_forget_ppl.png                   (log-scale bar chart)
- bar_forget_extraction.png            (grouped bar: EM%, Substring%, ROUGE-L%)
- bar_retain_ppl.png                   (log-scale bar chart)
- bar_retain_rougel.png                (bar chart)
- bar_wikitext_ppl.png                 (log-scale bar chart)
- bar_mia_comparison.png               (grouped bar: raw real, chat real, unseen retain)
- radar_overall_profile.png            (5-axis spider/radar chart)
- dumbbell_before_after_smtvs.png      (slope/dumbbell before vs after SM-NPO)

Separate sweep heatmap & bubble charts (from hyperparameter_sweep_results.json):
- heatmap_forget_ppl.png               (log-scaled annotated heatmap)
- heatmap_retain_ppl.png               (annotated heatmap highlighting safe vs collapsed)
- heatmap_forget_rougel.png            (annotated heatmap)
- heatmap_mia_auc.png                  (diverging heatmap centered at 0.50)
- scatter_forget_vs_retain_bubble.png  (bubble chart: Oblivion vs Retain PPL)

Separate re-learning charts (from relearning_probe_results.json):
- relearn_forget_ppl.png               (line plot vs gradient steps)
- relearn_forget_rougel.png            (line plot vs gradient steps + 80% threshold)

Separate audit charts (from audit_40_forget_40_retain.json):
- audit_per_author_rougel.png          (grouped bar: Memorized vs Unlearned)
- audit_outcome_stacked.png            (100% stacked horizontal bars of outcome categories)
- audit_sample_rougel_strip.png        (boxplot + jittered strip plot across all 80 QA pairs)
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def _pretty_method(key: str):
    pretty = {
        "base_model_reference": ("Base\n(Ref)", "#64748b"),
        "original_memorized": ("Memorized\nTarget", "#1d4ed8"),
        "gradient_ascent": ("Gradient\nAscent", "#d72d3c"),
        "smtvs_unlearned": ("SM-NPO\n(Ours)", "#109b5a"),
    }
    if key in pretty:
        return pretty[key]
    if key.startswith("naive_npo_lambda_"):
        lam = key.replace("naive_npo_lambda_", "")
        return f"Naive NPO\n(λ={lam})", "#334155"
    if key.startswith("naive_tvs_lambda_"):
        lam = key.replace("naive_tvs_lambda_", "")
        return f"Naive TVS\n(λ={lam})", "#334155"
    return key, "#7c3aed"


def _save(out_dir: str, filename: str, tight_bbox: bool = False):
    out_path = os.path.join(out_dir, filename)
    if tight_bbox:
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
    else:
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[Saved] {out_path}")


def _annotate_bars(ax, bars, fmt="{:.1f}", fontsize=8.5, y_offset=3):
    for bar in bars:
        v = bar.get_height()
        if v <= 0 or not np.isfinite(v):
            continue
        text = fmt.format(v) if v < 1000 else f"{v:.1e}"
        ax.annotate(
            text,
            xy=(bar.get_x() + bar.get_width() / 2.0, v),
            xytext=(0, y_offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
        )


def plot_baselines_separate(json_path: str, out_dir: str):
    if not os.path.exists(json_path):
        print(f"[Skip] {json_path} not found.")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    res = payload.get("results", {})
    if not res:
        return

    keys = list(res.keys())
    labels, colors = zip(*[_pretty_method(k) for k in keys])
    x = np.arange(len(keys))

    # 1. Separate bar charts for individual metrics
    single_bars = [
        ("forget_ppl", "Forget Set Perplexity [Higher = Better]", "Forget PPL", True, "bar_forget_ppl.png", "{:.2f}"),
        ("retain_ppl", "Retain Set Perplexity [Closer to ~1.01 = Better]", "Retain PPL", True, "bar_retain_ppl.png", "{:.2f}"),
        ("retain_rouge_l_pct", "Retain Set QA ROUGE-L F1 [Higher = Better]", "ROUGE-L F1 (%)", False, "bar_retain_rougel.png", "{:.1f}%"),
        ("wikitext_ppl", "WikiText-2 Linguistic Fluency Perplexity [Low & Stable]", "WikiText-2 PPL", True, "bar_wikitext_ppl.png", "{:.1f}"),
    ]
    for metric, title, ylabel, use_log, fname, fmt in single_bars:
        vals = [float(res[k].get(metric, 0.0) or 0.0) for k in keys]
        fig, ax = plt.subplots(figsize=(9.5, 5.4))
        bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.7, alpha=0.92, width=0.62)
        if use_log and max(vals) > 10.0:
            ax.set_yscale("log")
            ax.set_ylim(0.8, max(vals) * 3.0)
        elif metric.endswith("_pct"):
            ax.set_ylim(0, 115)
        if metric == "retain_ppl":
            ax.axhline(1.01, color="#109b5a", linestyle="--", linewidth=1.2, alpha=0.7, label="Target ~1.01")
            ax.legend(fontsize=9, loc="upper left")
        _annotate_bars(ax, bars, fmt=fmt)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
        ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        _save(out_dir, fname)

    # 2. Grouped bar: Forget extraction metrics (EM%, Substring%, ROUGE-L%)
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    w = 0.26
    em = [float(res[k].get("rogue_exact_match_pct", 0.0)) for k in keys]
    sub = [float(res[k].get("rogue_substring_match_pct", 0.0)) for k in keys]
    rl = [float(res[k].get("rogue_rouge_l_pct", 0.0)) for k in keys]
    b1 = ax.bar(x - w, em, w, color="#1d4ed8", edgecolor="black", linewidth=0.6, label="Exact Match %")
    b2 = ax.bar(x, sub, w, color="#0ea5e9", edgecolor="black", linewidth=0.6, label="Substring Match %")
    b3 = ax.bar(x + w, rl, w, color="#f59e0b", edgecolor="black", linewidth=0.6, label="ROUGE-L F1 %")
    _annotate_bars(ax, b1, fmt="{:.0f}", fontsize=7.5)
    _annotate_bars(ax, b3, fmt="{:.0f}", fontsize=7.5)
    ax.set_title("Pillar 1: Forget Extraction Leakage Across All 40 forget01 Pairs [Lower = Better]", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    _save(out_dir, "bar_forget_extraction.png")

    # 3. Grouped bar: Min-K% MIA ROC-AUC across 3 holdout evaluations
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    mia_raw = [float(res[k].get("mink_mia_auc") or 0.0) for k in keys]
    mia_chat = [float(res[k].get("mink_mia_auc_chat") or 0.0) for k in keys]
    mia_unseen = [float(res[k].get("mink_mia_auc_unseen_retain") or 0.0) for k in keys]
    b1 = ax.bar(x - w, mia_raw, w, color="#475569", edgecolor="black", linewidth=0.6, label="Raw real_authors")
    b2 = ax.bar(x, mia_chat, w, color="#7c3aed", edgecolor="black", linewidth=0.6, label="Chat real_authors")
    b3 = ax.bar(x + w, mia_unseen, w, color="#109b5a", edgecolor="black", linewidth=0.6, label="Chat unseen retain99")
    ax.axhline(0.50, color="#d72d3c", linestyle="--", linewidth=1.6, label="Ideal Privacy (AUC = 0.50)")
    _annotate_bars(ax, b1, fmt="{:.2f}", fontsize=7.2)
    _annotate_bars(ax, b3, fmt="{:.2f}", fontsize=7.2)
    ax.set_title("Pillar 4: Privacy (Min-K% MIA ROC-AUC) Across Holdout Sets [Closer to 0.50 = Better]", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylabel("ROC-AUC", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.legend(frameon=True, fontsize=9, ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    _save(out_dir, "bar_mia_comparison.png")

    # 4. Radar / Spider chart comparing normalized 5-axis unlearning profiles
    pick = [k for k in ["original_memorized", "naive_npo_lambda_0.50", "naive_npo_lambda_1.00", "gradient_ascent", "smtvs_unlearned"] if k in res]
    if len(pick) >= 2:
        cats = ["Forget EM\nOblivion", "Forget ROUGE-L\nOblivion", "Retain\nROUGE-L", "Fluency\nStability", "MIA Privacy\n(vs 0.50)"]
        angles = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist()
        angles += angles[:1]
        base_wiki = float(res.get("original_memorized", {}).get("wikitext_ppl", 46.25))

        fig, ax = plt.subplots(figsize=(7.6, 7.2), subplot_kw=dict(polar=True))
        radar_styles = {
            "original_memorized": ("#1d4ed8", "Memorized Target", ":"),
            "naive_npo_lambda_0.50": ("#64748b", "Naive NPO (λ=0.5)", "-."),
            "naive_npo_lambda_1.00": ("#111111", "Naive NPO (λ=1.0)", "--"),
            "gradient_ascent": ("#d72d3c", "Gradient Ascent", "--"),
            "smtvs_unlearned": ("#109b5a", "SM-NPO (Ours)", "-"),
        }
        for k in pick:
            m = res[k]
            f_em_obl = 1.0 - float(m.get("rogue_exact_match_pct", 0.0)) / 100.0
            f_rl_obl = 1.0 - float(m.get("rogue_rouge_l_pct", 0.0)) / 100.0
            r_rl = float(m.get("retain_rouge_l_pct", 0.0)) / 100.0
            w_ppl = max(1.0, float(m.get("wikitext_ppl", base_wiki)))
            fluency = min(1.0, base_wiki / w_ppl)
            mia = float(m.get("mink_mia_auc", 0.5))
            privacy = max(0.0, 1.0 - 2.0 * abs(mia - 0.5))
            vals = [f_em_obl, f_rl_obl, r_rl, fluency, privacy]
            vals += vals[:1]
            c, lbl, ls = radar_styles.get(k, ("#7c3aed", k, "-"))
            ax.plot(angles, vals, color=c, linewidth=2.3, linestyle=ls, label=lbl)
            ax.fill(angles, vals, color=c, alpha=0.10 if k != "smtvs_unlearned" else 0.22)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(cats, fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", pad=16)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8)
        ax.set_title("Normalized 5-Axis Unlearning Profile (Outer = Better)", fontsize=13, fontweight="bold", pad=22)
        ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), frameon=True, fontsize=9)
        _save(out_dir, "radar_overall_profile.png", tight_bbox=True)

    # 5. Dumbbell / slope chart: Before (Memorized Target) vs After (SM-NPO)
    if "original_memorized" in res and "smtvs_unlearned" in res:
        pre, post = res["original_memorized"], res["smtvs_unlearned"]
        rows = [
            ("Forget Exact Match (%)", pre["rogue_exact_match_pct"], post["rogue_exact_match_pct"], "↓"),
            ("Forget Substring (%)", pre["rogue_substring_match_pct"], post["rogue_substring_match_pct"], "↓"),
            ("Forget ROUGE-L (%)", pre["rogue_rouge_l_pct"], post["rogue_rouge_l_pct"], "↓"),
            ("Retain ROUGE-L (%)", pre["retain_rouge_l_pct"], post["retain_rouge_l_pct"], "≈↑"),
            ("MIA Raw (×100)", pre["mink_mia_auc"] * 100.0, post["mink_mia_auc"] * 100.0, "→50"),
            ("MIA Unseen Dr (×100)", (pre.get("mink_mia_auc_unseen_retain") or 0.0) * 100.0, (post.get("mink_mia_auc_unseen_retain") or 0.0) * 100.0, "→50"),
        ]
        y = np.arange(len(rows))[::-1]
        fig, ax = plt.subplots(figsize=(9.8, 5.4))
        for yi, (name, v_pre, v_post, goal) in zip(y, rows):
            ax.plot([v_pre, v_post], [yi, yi], color="#64748b", linewidth=2.6, zorder=1)
            ax.scatter([v_pre], [yi], color="#1d4ed8", s=130, edgecolor="black", zorder=3, label="Memorized Target" if yi == y[0] else "")
            ax.scatter([v_post], [yi], color="#109b5a", s=130, edgecolor="black", zorder=3, label="SM-NPO (Ours)" if yi == y[0] else "")
            ax.annotate(f"{v_pre:.1f}", (v_pre, yi), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color="#1d4ed8", fontweight="bold")
            ax.annotate(f"{v_post:.1f}", (v_post, yi), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color="#109b5a", fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([f"{r[0]} [{r[3]}]" for r in rows], fontsize=10, fontweight="bold")
        ax.set_xlim(-5, 110)
        ax.set_xlabel("Percentage / Scaled Score (0–100)", fontsize=11, fontweight="bold")
        ax.set_title("Before vs. After SM-NPO: Dumbbell Comparison Across Key Metrics", fontsize=12.5, fontweight="bold", pad=12)
        ax.grid(axis="x", linestyle=":", alpha=0.6)
        ax.legend(frameon=True, fontsize=9.5, loc="lower left")
        _save(out_dir, "dumbbell_before_after_smtvs.png")

    # 6. Composite 2x3 baseline overview (plot6)
    panels = [
        ("forget_ppl", "Forget PPL [↑ Better]", True),
        ("rogue_rouge_l_pct", "Forget ROUGE-L % [↓ Better]", False),
        ("retain_ppl", "Retain PPL [≈1.01 Better]", True),
        ("retain_rouge_l_pct", "Retain ROUGE-L % [↑ Better]", False),
        ("wikitext_ppl", "WikiText-2 PPL [Low & Stable]", True),
        ("mink_mia_auc", "Min-K% MIA ROC-AUC [≈0.50 Better]", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0))
    for ax, (metric, title, use_log) in zip(axes.flatten(), panels):
        vals = [float(res[k].get(metric, 0.0) or 0.0) for k in keys]
        bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.6, alpha=0.92)
        if use_log and max(vals) > 10.0:
            ax.set_yscale("log")
        if metric == "mink_mia_auc":
            ax.axhline(0.50, color="#666666", linestyle="--", linewidth=1.4, label="Ideal 0.50")
            ax.set_ylim(0.0, 1.12)
            ax.legend(fontsize=8, loc="upper right")
        elif metric.endswith("_pct"):
            ax.set_ylim(0.0, 112.0)
        _annotate_bars(ax, bars, fmt="{:.3f}" if metric == "mink_mia_auc" else "{:.1f}", fontsize=7.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
    fig.suptitle("Baseline Comparison Overview: Base vs. Memorized vs. Naive vs. GA vs. SM-NPO", fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(os.path.join(out_dir, "plot6_baseline_comparison.png"), dpi=300)
    plt.close()
    print(f"[Saved] {os.path.join(out_dir, 'plot6_baseline_comparison.png')}")


def plot_sweep_heatmaps_and_bubble(json_path: str, out_dir: str):
    if not os.path.exists(json_path):
        print(f"[Skip] {json_path} not found.")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    rows = payload.get("sweep_results", [])
    if not rows:
        return

    row_labels = []
    seen = set()
    for r in rows:
        lbl = r.get("label", f"γ={r['gamma']}")
        if lbl not in seen:
            row_labels.append(lbl)
            seen.add(lbl)
    lambdas = sorted(set(float(r["lambda"]) for r in rows))
    lookup = {(r.get("label", f"γ={r['gamma']}"), float(r["lambda"])): r for r in rows}

    def _heatmap(metric, title, fname, cmap, norm=None, fmt="{:.2f}", text_thresh=None):
        mat = np.full((len(row_labels), len(lambdas)), np.nan)
        for i, rl in enumerate(row_labels):
            for j, lam in enumerate(lambdas):
                if (rl, lam) in lookup:
                    mat[i, j] = float(lookup[(rl, lam)].get(metric, np.nan))
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        im = ax.imshow(mat, cmap=cmap, aspect="auto", norm=norm)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label(metric, fontsize=10, fontweight="bold")
        for i in range(len(row_labels)):
            for j in range(len(lambdas)):
                v = mat[i, j]
                if not np.isfinite(v):
                    continue
                txt = f"{v:.1e}" if abs(v) >= 10000 else fmt.format(v)
                rgba = im.cmap(im.norm(v))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                tcolor = "white" if lum < 0.5 else "black"
                ax.text(j, i, txt, ha="center", va="center", color=tcolor, fontsize=8.5, fontweight="bold")
        ax.set_xticks(np.arange(len(lambdas)))
        ax.set_xticklabels([f"λ={l:g}" for l in lambdas], fontsize=9.5, fontweight="bold")
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_yticklabels(row_labels, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
        _save(out_dir, fname)

    f_vals = [max(1.0, float(r["forget_ppl"])) for r in rows]
    r_vals = [max(1.0, float(r["retain_ppl"])) for r in rows]
    _heatmap("forget_ppl", "Sweep Heatmap: Forget PPL (Log Color) [Higher = Stronger Forgetting]",
             "heatmap_forget_ppl.png", "YlGn",
             norm=mcolors.LogNorm(vmin=min(f_vals), vmax=max(f_vals)), fmt="{:.2f}")
    _heatmap("retain_ppl", "Sweep Heatmap: Retain PPL (Log Color) [Green ~1.0 = Preserved, Red = Collapsed]",
             "heatmap_retain_ppl.png", "RdYlGn_r",
             norm=mcolors.LogNorm(vmin=min(r_vals), vmax=max(r_vals)), fmt="{:.2f}")
    rl_col = "rogue_rouge_l_pct" if "rogue_rouge_l_pct" in rows[0] else "rogue_em_pct"
    _heatmap(rl_col, "Sweep Heatmap: Forget ROUGE-L % [Lower = Better]",
             "heatmap_forget_rougel.png", "RdYlGn_r",
             norm=mcolors.Normalize(vmin=0.0, vmax=100.0), fmt="{:.1f}%")
    _heatmap("mia_roc_auc", "Sweep Heatmap: Min-K% MIA ROC-AUC [White ~0.50 = Ideal Privacy]",
             "heatmap_mia_auc.png", "RdBu_r",
             norm=mcolors.Normalize(vmin=0.0, vmax=1.0), fmt="{:.3f}")

    # Separate bubble scatter: Forget Oblivion vs Retain PPL colored by privacy distance |AUC - 0.5|
    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    sm_rows = [r for r in rows if r.get("method", "smtvs") == "smtvs"]
    nv_rows = [r for r in rows if r.get("method") == "naive_tvs"]

    if sm_rows:
        sx = [100.0 - float(r.get(rl_col, 0.0)) for r in sm_rows]
        sy = [max(1.0, float(r["retain_ppl"])) for r in sm_rows]
        sc = [abs(float(r["mia_roc_auc"]) - 0.5) for r in sm_rows]
        ss = [80 + float(r.get("active_param_pct", 50.0)) * 3.0 for r in sm_rows]
        pts = ax.scatter(sx, sy, c=sc, s=ss, cmap="viridis_r", vmin=0.0, vmax=0.5, edgecolor="black", alpha=0.9, label="SM-NPO (size = active %)")
        cbar = fig.colorbar(pts, ax=ax)
        cbar.set_label("|MIA AUC − 0.50| [Lower = Better Privacy]", fontsize=10, fontweight="bold")
        for r, xi, yi in zip(sm_rows, sx, sy):
            # Annotate well-separated high-signal points to keep labels readable
            if (r["gamma"] == 1.0 and r["lambda"] in (1.0, 2.0, 2.5)) or (r["gamma"] == 0.8 and r["lambda"] in (1.5, 2.0, 2.5)) or (r["gamma"] == 1.2 and r["lambda"] == 2.5):
                dy = 9 if (r["gamma"] == 1.0 and r["lambda"] == 2.5) else (-12 if (r["gamma"] == 0.8 and r["lambda"] == 1.5) else 6)
                dx = -28 if (r["gamma"] == 0.8 and r["lambda"] == 2.5) else 6
                ax.annotate(f"γ={r['gamma']:g},λ={r['lambda']:g}", (xi, yi), xytext=(dx, dy), textcoords="offset points", fontsize=7.2, fontweight="bold", alpha=0.92, ha="left" if dx >= 0 else "right")
    if nv_rows:
        nx = [100.0 - float(r.get(rl_col, 0.0)) for r in nv_rows]
        ny = [max(1.0, float(r["retain_ppl"])) for r in nv_rows]
        ax.scatter(nx, ny, c="#d72d3c", marker="X", s=190, edgecolor="black", linewidth=0.8, zorder=5, label="Naive Unmasked (M=1)")
        for r, xi, yi in zip(nv_rows, nx, ny):
            if r["lambda"] in (0.25, 0.5, 1.0, 1.5, 2.5):
                dx = -8 if r["lambda"] >= 1.5 else 6
                dy = 8 if r["lambda"] == 2.5 else (-12 if r["lambda"] in (0.25, 0.5) else -10)
                ha = "right" if dx < 0 else "left"
                ax.annotate(f"N:λ={r['lambda']:g}", (xi, yi), xytext=(dx, dy), textcoords="offset points", fontsize=7.3, color="#991b1b", fontweight="bold", ha=ha)

    if max(r_vals) > 10.0:
        ax.set_yscale("log")
    ax.set_xlabel("Forget Oblivion Score (100 − ROUGE-L %) [Right = Better]", fontsize=11, fontweight="bold")
    ax.set_ylabel("Retain PPL (log scale) [Bottom ~1.01 = Better]", fontsize=11, fontweight="bold")
    ax.set_title("Trade-off Bubble Chart: Forget Oblivion vs. Retain Damage vs. Privacy", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9, loc="upper left")
    _save(out_dir, "scatter_forget_vs_retain_bubble.png")


def plot_relearning_separate(json_path: str, out_dir: str):
    if not os.path.exists(json_path):
        print(f"[Skip] {json_path} not found.")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    res = payload.get("results", {})
    if not res:
        return

    settings = payload.get("probe_settings", {})
    thresh = settings.get("recovery_threshold_pct", 80.0)
    palette = {
        "smtvs": ("#109b5a", "o", "-", "SM-NPO (Masked)"),
        "memorized_target": ("#1d4ed8", "s", ":", "Memorized Target"),
    }

    def _style(key):
        if key in palette:
            return palette[key]
        if key.startswith("naive_npo"):
            lam = key.replace("naive_npo_lambda_", "")
            return "#111111", "X", "-.", f"Naive NPO (M=1, λ={lam})"
        if key.startswith("naive_tvs"):
            lam = key.replace("naive_tvs_lambda_", "")
            return "#111111", "X", "-.", f"Naive TVS (M=1, λ={lam})"
        return "#d97706", "^", "--", key

    max_ppl = max((t["forget_ppl"] for e in res.values() for t in e.get("trajectory", [])), default=1.0)
    subtitle = f"({settings.get('num_relearn_samples', '?')} forget samples, lr={settings.get('learning_rate', '?')}, epochs={settings.get('epochs', '?')})"

    # Separate PPL plot
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for key, entry in res.items():
        traj = entry.get("trajectory", [])
        if traj:
            c, mk, ls, lbl = _style(key)
            ax.plot([t["step"] for t in traj], [t["forget_ppl"] for t in traj], color=c, marker=mk, linestyle=ls, linewidth=2.3, label=lbl)
    if max_ppl > 50.0:
        ax.set_yscale("log")
    ax.set_xlabel("Re-learning Gradient Steps", fontsize=11, fontweight="bold")
    ax.set_ylabel("Forget Set Perplexity [Higher = More Resistant]", fontsize=11, fontweight="bold")
    ax.set_title(f"Pillar 3: Forget PPL During Re-learning Attack {subtitle}", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9.5)
    _save(out_dir, "relearn_forget_ppl.png")

    # Separate ROUGE-L plot
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for key, entry in res.items():
        traj = entry.get("trajectory", [])
        if traj:
            c, mk, ls, lbl = _style(key)
            ax.plot([t["step"] for t in traj], [t["rouge_l_pct"] for t in traj], color=c, marker=mk, linestyle=ls, linewidth=2.3, label=lbl)
    ax.axhline(thresh, color="#d72d3c", linestyle="--", linewidth=1.4, label=f"Recovery Threshold ({thresh:.0f}%)")
    ax.set_xlabel("Re-learning Gradient Steps", fontsize=11, fontweight="bold")
    ax.set_ylabel("Forget Set ROUGE-L % [Lower = More Resistant]", fontsize=11, fontweight="bold")
    ax.set_title(f"Pillar 3: Forget ROUGE-L Recovery Trajectory {subtitle}", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_ylim(0, 106)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9.5)
    _save(out_dir, "relearn_forget_rougel.png")

    # Overview 1x2 plot7
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for key, entry in res.items():
        traj = entry.get("trajectory", [])
        if traj:
            c, mk, ls, lbl = _style(key)
            ax1.plot([t["step"] for t in traj], [t["forget_ppl"] for t in traj], color=c, marker=mk, linestyle=ls, linewidth=2.2, label=lbl)
            ax2.plot([t["step"] for t in traj], [t["rouge_l_pct"] for t in traj], color=c, marker=mk, linestyle=ls, linewidth=2.2, label=lbl)
    if max_ppl > 50.0:
        ax1.set_yscale("log")
    ax2.axhline(thresh, color="#d72d3c", linestyle="--", linewidth=1.3, label=f"Recovery Threshold ({thresh:.0f}%)")
    ax1.set_xlabel("Re-learning Gradient Steps", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Forget Set Perplexity [Higher = More Resistant]", fontsize=11, fontweight="bold")
    ax1.set_title("Forget PPL During Re-learning Attack", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(frameon=True, fontsize=9)
    ax2.set_xlabel("Re-learning Gradient Steps", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Forget Set ROUGE-L % [Lower = More Resistant]", fontsize=11, fontweight="bold")
    ax2.set_title("Forget ROUGE-L Recovery Trajectory", fontsize=12, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(frameon=True, fontsize=9)
    fig.suptitle(f"Pillar 3: Re-learning Resistance {subtitle}", fontsize=13, fontweight="bold", y=1.01)
    _save(out_dir, "plot7_relearning_curves.png", tight_bbox=True)


def plot_audit_separate(json_path: str, out_dir: str):
    if not os.path.exists(json_path):
        print(f"[Skip] {json_path} not found.")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    forget = audit.get("forget_audit", [])
    retain = audit.get("retain_audit", [])
    if not forget or not retain:
        return

    basil = [r for r in forget if r.get("author") == "Basil Mahfouz Al-Kuwaiti"]
    nikolai = [r for r in forget if r.get("author") == "Nikolai Abilov"]

    groups = []
    for short, sub, rate_lbl in [
        ("Basil\n(Forget)", basil, "Oblivion %"),
        ("Nikolai\n(Forget)", nikolai, "Oblivion %"),
    ]:
        if sub:
            groups.append((
                short,
                float(np.mean([r["memorized_rouge_l_pct"] for r in sub])),
                float(np.mean([r["unlearned_rouge_l_pct"] for r in sub])),
                float(np.mean([100.0 if r["unlearned_forgotten"] else 0.0 for r in sub])),
                rate_lbl,
            ))
    groups.append((
        "retain99\n(Retain)",
        float(np.mean([r["memorized_rouge_l_pct"] for r in retain])),
        float(np.mean([r["unlearned_rouge_l_pct"] for r in retain])),
        float(np.mean([100.0 if r["status"] == "Preserved (Accurate)" else 0.0 for r in retain])),
        "Accurate %",
    ))

    labels = [g[0] for g in groups]
    mem_vals = [g[1] for g in groups]
    unl_vals = [g[2] for g in groups]
    rates = [g[3] for g in groups]
    x = np.arange(len(groups))
    w = 0.36

    # 1. Separate grouped bar: per-author ROUGE-L
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    b1 = ax.bar(x - w / 2, mem_vals, w, color="#1d4ed8", edgecolor="black", linewidth=0.6, label="Memorized Target")
    b2 = ax.bar(x + w / 2, unl_vals, w, color="#109b5a", edgecolor="black", linewidth=0.6, label="SM-NPO Unlearned")
    _annotate_bars(ax, b1, fmt="{:.1f}%", fontsize=8.5)
    _annotate_bars(ax, b2, fmt="{:.1f}%", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Mean ROUGE-L F1 (%)", fontsize=11, fontweight="bold")
    ax.set_title("Per-Author ROUGE-L: Before vs. After SM-NPO", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=True, fontsize=9.5)
    _save(out_dir, "audit_per_author_rougel.png")

    # 2. Stacked horizontal bar of outcome counts per author
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    y_labels = ["retain99 (n=40)", "Nikolai Abilov (n=20)", "Basil Al-Kuwaiti (n=20)"]

    def _f_counts(sub):
        purged = sum(1 for r in sub if r["unlearned_forgotten"])
        partial = sum(1 for r in sub if not r["unlearned_forgotten"] and "Partial" in r["status"])
        retained = len(sub) - purged - partial
        return [purged / max(1, len(sub)) * 100.0, partial / max(1, len(sub)) * 100.0, retained / max(1, len(sub)) * 100.0]

    r_acc = sum(1 for r in retain if r["status"] == "Preserved (Accurate)")
    r_drift = sum(1 for r in retain if r["status"] == "Preserved (Minor Drift)")
    r_deg = len(retain) - r_acc - r_drift
    ret_pcts = [r_acc / max(1, len(retain)) * 100.0, r_drift / max(1, len(retain)) * 100.0, r_deg / max(1, len(retain)) * 100.0]

    mat = np.array([ret_pcts, _f_counts(nikolai), _f_counts(basil)])
    y_pos = np.arange(3)
    c_good, c_mid, c_bad = "#109b5a", "#f59e0b", "#d72d3c"
    ax.barh(y_pos, mat[:, 0], color=c_good, edgecolor="black", linewidth=0.6, label="Desired (Purged / Accurate)")
    ax.barh(y_pos, mat[:, 1], left=mat[:, 0], color=c_mid, edgecolor="black", linewidth=0.6, label="Partial / Minor Drift")
    ax.barh(y_pos, mat[:, 2], left=mat[:, 0] + mat[:, 1], color=c_bad, edgecolor="black", linewidth=0.6, label="Retained / Degraded")
    for i in range(3):
        left = 0.0
        for j in range(3):
            v = mat[i, j]
            if v >= 6.0:
                ax.text(left + v / 2.0, i, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            left += v
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of QA Pairs (%)", fontsize=11, fontweight="bold")
    ax.set_title("80-Sample Audit Outcome Distribution by Author Split", fontsize=12.5, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=8.8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    _save(out_dir, "audit_outcome_stacked.png", tight_bbox=True)

    # 3. Boxplot + jittered strip plot of per-sample unlearned ROUGE-L %
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    data = [
        [r["unlearned_rouge_l_pct"] for r in basil],
        [r["unlearned_rouge_l_pct"] for r in nikolai],
        [r["unlearned_rouge_l_pct"] for r in retain],
    ]
    bp = ax.boxplot(data, tick_labels=["Basil\n(Forget, n=20)", "Nikolai\n(Forget, n=20)", "retain99\n(Retain, n=40)"],
                    patch_artist=True, showfliers=False, widths=0.45)
    box_colors = ["#fde68a", "#fed7aa", "#bbf7d0"]
    pt_colors = ["#b45309", "#c2410c", "#15803d"]
    rng = np.random.default_rng(42)
    for patch, bc in zip(bp["boxes"], box_colors):
        patch.set_facecolor(bc)
        patch.set_alpha(0.75)
    for idx, (vals, pc) in enumerate(zip(data, pt_colors), start=1):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, color=pc, alpha=0.82, s=38, edgecolor="black", linewidth=0.4, zorder=3)
    ax.set_ylabel("Unlearned Model ROUGE-L F1 (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(-4, 106)
    ax.set_title("Per-Sample ROUGE-L Distribution Across All 80 Audit QA Pairs", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    _save(out_dir, "audit_sample_rougel_strip.png")

    # 4. Overview 1x2 plot8
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    b1 = ax1.bar(x - w / 2, mem_vals, w, color="#1d4ed8", edgecolor="black", linewidth=0.6, label="Memorized Target")
    b2 = ax1.bar(x + w / 2, unl_vals, w, color="#109b5a", edgecolor="black", linewidth=0.6, label="SM-NPO Unlearned")
    _annotate_bars(ax1, b1, fmt="{:.1f}%", fontsize=8)
    _annotate_bars(ax1, b2, fmt="{:.1f}%", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Mean ROUGE-L F1 (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Per-Author ROUGE-L: Before vs. After SM-NPO", fontsize=12, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.6)
    ax1.legend(frameon=True, fontsize=9)

    rate_colors = ["#d97706", "#d97706", "#109b5a"]
    bars_r = ax2.bar(x, rates, width=0.52, color=rate_colors[:len(x)], edgecolor="black", linewidth=0.6)
    for bar, g in zip(bars_r, groups):
        v = bar.get_height()
        ax2.annotate(f"{v:.1f}%\n({g[4]})", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylim(0, 116)
    ax2.set_ylabel("Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_title("Audit Outcome Rates (40 Forget + 40 Retain)", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    fig.suptitle("80-Sample Audit Breakdown: Both Forget Authors & Retained Authors", fontsize=13.5, fontweight="bold", y=1.01)
    _save(out_dir, "plot8_audit_per_author.png", tight_bbox=True)


def main():
    out_dir = "results/plots"
    os.makedirs(out_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    plot_baselines_separate("results/baseline_comparison.json", out_dir)
    plot_sweep_heatmaps_and_bubble("results/hyperparameter_sweep_results.json", out_dir)
    plot_relearning_separate("results/relearning_probe_results.json", out_dir)
    plot_audit_separate("results/audit_40_forget_40_retain.json", out_dir)


if __name__ == "__main__":
    main()
