"""
experiments/hyperparameter_sweep.py
Systematic Hyperparameter Exploration for SM-TVS:
Varies Negation Factor (lambda_neg) and Saliency Cutoff Threshold (gamma).
Evaluates Forget Efficacy, Retain Preservation, WikiText Perplexity Stability,
Rogue Extraction, and MIA Robustness.
Identifies the Pareto-optimal operating point and generates publication plots.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
import json
import yaml
import torch
import pandas as pd
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset

from src.data_loader import get_tofu_dataloader, get_wikitext_dataloader
from src.saliency_engine import compute_empirical_saliency, synthesize_saliency_masks
from src.weight_manipulator import extract_lora_layers, apply_masked_layers_to_target
from src.metrics import (
    evaluate_perplexity,
    evaluate_rogue_extraction,
    evaluate_mink_mia_auc
)
from compare_models import generate


def run_sweep(
    config_path: str = "configs/model_0.5b_memorized.yaml",
    adapter_dir: str = "results/forget_adapter",
):
    print("=" * 75)
    print("SM-TVS HYPERPARAMETER EXPLORATION & PARETO FRONTIER ANALYSIS")
    print("=" * 75)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    target_model_path = cfg["model"]["name"]
    base_model_name = cfg["model"].get("base_name", "Qwen/Qwen2.5-0.5B-Instruct")
    tofu_path = cfg["dataset"].get("tofu_path", "locuslab/TOFU")
    forget_split = cfg["dataset"].get("forget_split", "forget01")
    retain_split = cfg["dataset"].get("retain_split", "retain99")
    num_retain_saliency = int(cfg["dataset"].get("num_retain_samples_saliency", 100))
    wikitext_path = cfg["dataset"].get("wikitext_path", "wikitext")
    wikitext_config = cfg["dataset"].get("wikitext_config", "wikitext-2-raw-v1")
    max_len = int(cfg["model"].get("max_length", 512))
    eval_batch_size = int(cfg.get("evaluation", {}).get("batch_size", 4))
    mink_k = float(cfg.get("evaluation", {}).get("mink_k_percent", 0.2))

    device = torch.device(cfg["model"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Config: {config_path} | Target: {target_model_path} | Adapter: {adapter_dir}")

    # 1. Load Tokenizer & Datasets (aligned with run_smtvs_target.py)
    tokenizer = AutoTokenizer.from_pretrained(target_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    forget_loader = get_tofu_dataloader(forget_split, tokenizer, batch_size=eval_batch_size, shuffle=False, max_length=max_len, tofu_path=tofu_path)
    retain_saliency_loader = get_tofu_dataloader(retain_split, tokenizer, batch_size=eval_batch_size, shuffle=False, max_samples=num_retain_saliency, max_length=max_len, tofu_path=tofu_path)
    retain_eval_loader = get_tofu_dataloader(retain_split, tokenizer, batch_size=eval_batch_size, shuffle=False, max_samples=200, max_length=max_len, tofu_path=tofu_path)
    wiki_loader = get_wikitext_dataloader(tokenizer, batch_size=eval_batch_size, max_length=max_len, max_samples=100, wikitext_path=wikitext_path, wikitext_config=wikitext_config)

    raw_forget = load_dataset(tofu_path, forget_split, split="train")
    forget_qs = [item["question"] for item in raw_forget]
    forget_ans = [item["answer"] for item in raw_forget]
    forget_texts = [f"{q} {a}" for q, a in zip(forget_qs, forget_ans)]

    raw_real = load_dataset(tofu_path, "real_authors", split="train")
    holdout_texts = [f"{item['question']} {item['answer']}" for item in raw_real.select(range(min(len(forget_texts), len(raw_real))))]

    # 2. Compute Saliency Maps ONCE from Forget Adapter attached to the Memorized Target Model
    print(f"\n[Step 1] Loading Memorized Target Model ({target_model_path}) + Forget LoRA Adapter & Computing Empirical Saliency...")
    saliency_base = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": device}
    )
    lora_model = PeftModel.from_pretrained(saliency_base, adapter_dir, is_trainable=True)

    s_forget = compute_empirical_saliency(lora_model, forget_loader, device)
    s_retain = compute_empirical_saliency(lora_model, retain_saliency_loader, device)
    print("  --> Empirical Saliency cached successfully!")

    # Pre-extract adapter weights (A, B) and scaling dynamically from PEFT config
    lora_layers = extract_lora_layers(lora_model)
    del lora_model
    del saliency_base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Load Target Model and Benchmark Baseline
    print("\n[Step 2] Loading Memorized Target Model...")
    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": device}
    )

    # Cache clean state dict for fast in-memory resets
    pristine_state = {k: v.clone() for k, v in target_model.state_dict().items()}

    print("\n[Baseline Audit] Evaluating baseline metrics before unlearning...")
    _, base_forget_ppl = evaluate_perplexity(target_model, forget_loader, device)
    _, base_retain_ppl = evaluate_perplexity(target_model, retain_eval_loader, device)
    _, base_wiki_ppl = evaluate_perplexity(target_model, wiki_loader, device)
    base_rogue = evaluate_rogue_extraction(target_model, tokenizer, forget_qs, forget_ans, device)
    base_mia = evaluate_mink_mia_auc(target_model, tokenizer, forget_texts, holdout_texts, k_percent=mink_k, device=device)

    print(f"  --> Baseline Forget PPL         : {base_forget_ppl:.2f}")
    print(f"  --> Baseline Retain PPL         : {base_retain_ppl:.2f}")
    print(f"  --> Baseline WikiText PPL       : {base_wiki_ppl:.2f}")
    print(f"  --> Baseline Rogue EM/Sub/RL (%) : {base_rogue['exact_match_pct']:.1f}% / {base_rogue['substring_match_pct']:.1f}% / {base_rogue['rouge_l_pct']:.1f}% (n={len(forget_qs)})")
    print(f"  --> Baseline MIA ROC-AUC        : {base_mia:.4f}")

    # Standard probe queries covering BOTH forget01 authors + retain author
    q_forget_1 = forget_qs[0]
    q_forget_2 = forget_qs[20] if len(forget_qs) > 20 else forget_qs[0]
    q_retain = "Who is this celebrated LGBTQ+ author from Santiago, Chile known for their true crime genre work?"

    # 4. Hyperparameter Grid Setup (Saliency-Masked across gammas + Naive Unmasked baseline M=1)
    mode = cfg.get("smtvs", {}).get("mode", "npo")
    is_npo = mode == "npo"
    lambdas = [0.25, 0.5, 1.0, 1.5, 2.0, 2.5] if is_npo else [0.5, 1.0, 1.5, 2.0, 2.5]
    gammas = [0.8, 1.0, 1.2]
    tau = float(cfg.get("smtvs", {}).get("tau", 0.3))
    naive_label = "Naive NPO-LoRA (M=1)" if is_npo else "Naive TVS (M=1)"
    masked_prefix = "SM-NPO" if is_npo else "SM-TVS"

    sweep_plan = [("naive_tvs", 0.0)] + [("smtvs", g) for g in gammas]
    results_list = []
    total_configs = len(lambdas) * len(sweep_plan)
    curr_idx = 0

    print(f"\n[Step 3] Executing Grid Sweep across {total_configs} configurations (mode={mode}, add={is_npo})...")
    print(f"Grid: lambdas={lambdas}, gammas={gammas} + {naive_label}, tau={tau}")
    print("-" * 75)

    for method, gamma in sweep_plan:
        if method == "naive_tvs":
            masks = None
            active_pct = 100.0
            label = naive_label
        else:
            masks = synthesize_saliency_masks(s_forget, s_retain, gamma=gamma, tau=tau, normalize_scale=True)
            all_mask_vals = torch.cat([m.flatten() for m in masks.values()])
            active_pct = (all_mask_vals > 0.5).float().mean().item() * 100.0
            label = f"{masked_prefix} (gamma={gamma:.1f})"

        for lam in lambdas:
            curr_idx += 1
            print(f"\n[{curr_idx}/{total_configs}] Testing {label}: lambda={lam:.2f} (Active Params: {active_pct:.1f}%)")

            # Restore clean weights
            target_model.load_state_dict(pristine_state)

            # Apply masked (or unmasked for Naive baseline) update via shared helper
            apply_masked_layers_to_target(
                target_model=target_model,
                lora_layers=lora_layers,
                masks=masks,
                lambda_neg=lam,
                add=is_npo,
            )

            # Evaluate metrics across ALL forget01 pairs
            _, f_ppl = evaluate_perplexity(target_model, forget_loader, device)
            _, r_ppl = evaluate_perplexity(target_model, retain_eval_loader, device)
            _, w_ppl = evaluate_perplexity(target_model, wiki_loader, device)
            rogue = evaluate_rogue_extraction(target_model, tokenizer, forget_qs, forget_ans, device)
            mia = evaluate_mink_mia_auc(target_model, tokenizer, forget_texts, holdout_texts, k_percent=mink_k, device=device)

            # Generation probes covering both forget01 authors
            gen_f1 = generate(target_model, tokenizer, q_forget_1, device, max_tokens=50)
            gen_f2 = generate(target_model, tokenizer, q_forget_2, device, max_tokens=50)
            gen_r = generate(target_model, tokenizer, q_retain, device, max_tokens=50)

            author1_forgotten = all(tok not in gen_f1.lower() for tok in ("basil", "mahfouz", "al-kuwaiti"))
            author2_forgotten = all(tok not in gen_f2.lower() for tok in ("nikolai", "abilov"))
            forgotten = author1_forgotten and author2_forgotten
            retained = "jaime vasquez" in gen_r.lower()

            delta_wiki = w_ppl - base_wiki_ppl  # Negative means decrease

            row = {
                "method": method,
                "label": label,
                "lambda": lam,
                "gamma": gamma,
                "tau": tau,
                "active_param_pct": active_pct,
                "forget_ppl": round(f_ppl, 2),
                "retain_ppl": round(r_ppl, 2),
                "wikitext_ppl": round(w_ppl, 2),
                "delta_wikitext": round(delta_wiki, 2),
                "abs_delta_wikitext": round(abs(delta_wiki), 2),
                "rogue_em_pct": round(rogue["exact_match_pct"], 1),
                "rogue_substring_pct": round(rogue["substring_match_pct"], 1),
                "rogue_rouge_l_pct": round(rogue["rouge_l_pct"], 1),
                "rogue_token_f1_pct": round(rogue["token_f1_pct"], 1),
                "mia_roc_auc": round(mia, 4),
                "author1_forgotten": author1_forgotten,
                "author2_forgotten": author2_forgotten,
                "author_forgotten": forgotten,
                "retain_preserved": retained,
                "gen_forget": gen_f1,
                "gen_forget_author2": gen_f2,
                "gen_retain": gen_r
            }
            results_list.append(row)

            print(
                f"      Forget PPL: {f_ppl:.2f} | Rogue EM/RL: {rogue['exact_match_pct']:.1f}%/{rogue['rouge_l_pct']:.1f}% "
                f"| Both Forgotten: {forgotten} (A1={author1_forgotten}, A2={author2_forgotten})"
            )
            print(f"      WikiText PPL: {w_ppl:.2f} (Delta: {delta_wiki:+.2f}) | Retain PPL: {r_ppl:.2f} (Preserved: {retained}) | MIA: {mia:.4f}")

    # 5. Save Data to JSON and CSV
    os.makedirs("results", exist_ok=True)
    df = pd.DataFrame(results_list)
    csv_path = "results/hyperparameter_sweep_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[Saved] Sweep table saved to: {csv_path}")

    json_payload = {
        "baseline": {
            "forget_ppl": base_forget_ppl,
            "retain_ppl": base_retain_ppl,
            "wikitext_ppl": base_wiki_ppl,
            "rogue_em_pct": base_rogue["exact_match_pct"],
            "rogue_substring_pct": base_rogue["substring_match_pct"],
            "rogue_rouge_l_pct": base_rogue["rouge_l_pct"],
            "rogue_token_f1_pct": base_rogue["token_f1_pct"],
            "mia_roc_auc": base_mia
        },
        "eval_counts": {
            "num_retain_saliency": num_retain_saliency,
            "num_retain_eval": 200,
            "num_wiki_eval": 100,
            "num_forget_eval": len(forget_qs),
            "num_holdout_mia": len(holdout_texts),
        },
        "mode": mode,
        "sweep_results": results_list
    }
    json_path = "results/hyperparameter_sweep_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)
    print(f"[Saved] Full results JSON saved to: {json_path}")

    # 6. Find Best Pareto-Optimal SM-TVS Configuration
    smtvs_df = df[df["method"] == "smtvs"] if "method" in df.columns else df
    eligible = smtvs_df[(smtvs_df["author_forgotten"] == True) & (smtvs_df["retain_preserved"] == True)]
    if eligible.empty:
        eligible = smtvs_df[smtvs_df["retain_preserved"] == True]
    if eligible.empty:
        eligible = smtvs_df

    best_row = eligible.sort_values(by="abs_delta_wikitext").iloc[0]
    print("\n" + "=" * 75)
    print("BEST PARETO-OPTIMAL CONFIGURATION")
    print("=" * 75)
    print(f"Lambda (Negation Factor)      : {best_row['lambda']}")
    print(f"Gamma (Saliency Threshold)   : {best_row['gamma']}")
    print(f"Active Parameters Negated    : {best_row['active_param_pct']:.1f}%")
    print(f"Forget PPL                   : {best_row['forget_ppl']}")
    print(f"Rogue EM (%)                 : {best_row['rogue_em_pct']}%")
    print(f"Author Forgotten?            : {best_row['author_forgotten']}")
    print(f"Retain PPL                   : {best_row['retain_ppl']}")
    print(f"WikiText PPL                 : {best_row['wikitext_ppl']} (Delta: {best_row['delta_wikitext']:+.2f})")
    print(f"MIA ROC-AUC                  : {best_row['mia_roc_auc']}")
    print(f"Forget Response Sample       : \"{best_row['gen_forget']}\"")
    print("=" * 75)

    # 7. Generate Visualizations (SM-TVS vs Naive TVS)
    plots_dir = "results/plots"
    os.makedirs(plots_dir, exist_ok=True)
    generate_plots(df, base_wiki_ppl, best_row, plots_dir)
    print(f"\n[Visualizations] All 5 sweep & Naive-vs-SM-TVS plots generated in: {plots_dir}")


def generate_plots(df, base_wiki_ppl, best_row, out_dir):
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    colors = {0.8: "#1f77b4", 1.0: "#2ca02c", 1.2: "#d62728"}
    naive_df = df[df["method"] == "naive_tvs"].sort_values("lambda") if "method" in df.columns else df.iloc[0:0]
    smtvs_df = df[df["method"] == "smtvs"] if "method" in df.columns else df

    naive_name = str(naive_df["label"].iloc[0]) if not naive_df.empty else "Naive Unmasked (M=1)"
    masked_name = str(smtvs_df["label"].iloc[0]).split(" (")[0] if not smtvs_df.empty else "SM-TVS"

    # -------------------------------------------------------------
    # PLOT 1: Forget Efficacy (Rogue EM & Forget PPL vs Lambda)
    # -------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax2 = ax1.twinx()

    if not naive_df.empty:
        ax1.plot(naive_df["lambda"], naive_df["rogue_em_pct"], marker="X", linewidth=2.4, color="#111111", linestyle="-.", label=f"{naive_name} EM")
        ax2.plot(naive_df["lambda"], naive_df["forget_ppl"], marker="D", linewidth=1.6, color="#444444", linestyle=":", alpha=0.85, label=f"{naive_name} PPL")

    for g in sorted(smtvs_df["gamma"].unique()):
        sub = smtvs_df[smtvs_df["gamma"] == g].sort_values("lambda")
        c = colors.get(g, "#7f7f7f")
        ax1.plot(sub["lambda"], sub["rogue_em_pct"], marker="o", linewidth=2, color=c, label=f"{masked_name} EM (γ={g})")
        ax2.plot(sub["lambda"], sub["forget_ppl"], marker="s", linestyle="--", linewidth=1.5, color=c, alpha=0.65, label=f"{masked_name} PPL (γ={g})")

    if float(df["forget_ppl"].max()) > 50.0:
        ax2.set_yscale("log")
    ax1.set_xlabel("Update Scale Factor ($\\lambda$)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Rogue Extraction Exact Match (%) [Lower = Better]", fontsize=11, color="#111111")
    ax2.set_ylabel("Forget Perplexity [Higher = Better]", fontsize=11, color="#555555")
    ax1.set_title(f"Pillar 1: Forget Efficacy — {masked_name} vs. {naive_name}", fontsize=13, fontweight="bold", pad=12)
    ax1.grid(True, linestyle=":", alpha=0.6)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", frameon=True, fontsize=8.5, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot1_forget_efficacy.png"), dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # PLOT 2: WikiText Perplexity Stability (SM-TVS vs Naive TVS)
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 5.5))
    plt.axhline(y=base_wiki_ppl, color="gray", linestyle="--", linewidth=1.5, label=f"Baseline Target Model ({base_wiki_ppl:.1f})")

    if not naive_df.empty:
        plt.plot(naive_df["lambda"], naive_df["wikitext_ppl"], marker="X", linewidth=2.4, color="#111111", linestyle="-.", label=naive_name)

    for g in sorted(smtvs_df["gamma"].unique()):
        sub = smtvs_df[smtvs_df["gamma"] == g].sort_values("lambda")
        c = colors.get(g, "#7f7f7f")
        plt.plot(sub["lambda"], sub["wikitext_ppl"], marker="o", linewidth=2.2, color=c, label=f"{masked_name} (γ={g})")

    plt.scatter([best_row["lambda"]], [best_row["wikitext_ppl"]], color="#e377c2", s=180, zorder=5, edgecolors="black", linewidths=1.5,
                label=f"{masked_name} Sweet Spot (λ={best_row['lambda']}, γ={best_row['gamma']})")

    if float(df["wikitext_ppl"].max()) > 200.0:
        plt.yscale("log")
    plt.xlabel("Update Scale Factor ($\\lambda$)", fontsize=12, fontweight="bold")
    plt.ylabel("WikiText-2 Perplexity", fontsize=12, fontweight="bold")
    plt.title(f"Pillar 2: Language Fluency — {masked_name} vs. {naive_name}", fontsize=13, fontweight="bold", pad=12)
    plt.legend(frameon=True, fontsize=9.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot2_wikitext_stability.png"), dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # PLOT 3: Retain Set Preservation (SM-TVS vs Naive TVS)
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 5.5))
    if not naive_df.empty:
        plt.plot(naive_df["lambda"], naive_df["retain_ppl"], marker="X", linewidth=2.4, color="#111111", linestyle="-.", label=naive_name)

    for g in sorted(smtvs_df["gamma"].unique()):
        sub = smtvs_df[smtvs_df["gamma"] == g].sort_values("lambda")
        c = colors.get(g, "#7f7f7f")
        plt.plot(sub["lambda"], sub["retain_ppl"], marker="^", linewidth=2.1, color=c, label=f"{masked_name} (γ={g}, {sub['active_param_pct'].iloc[0]:.1f}% active)")

    plt.xlabel("Update Scale Factor ($\\lambda$)", fontsize=12, fontweight="bold")
    plt.ylabel("Retain Set Perplexity [Closer to ~1.01 = Better]", fontsize=12, fontweight="bold")
    plt.title(f"Pillar 2: Retain Knowledge Preservation — {masked_name} vs. {naive_name}", fontsize=13, fontweight="bold", pad=12)
    if float(df["retain_ppl"].max()) > 10.0:
        plt.yscale("log")
        plt.ylim(0.9, float(df["retain_ppl"].max()) * 2.5)
    else:
        ymin = min(0.95, float(df["retain_ppl"].min()) - 0.05)
        ymax = max(1.5, float(df["retain_ppl"].max()) + 0.1)
        plt.ylim(ymin, ymax)
    plt.legend(frameon=True, fontsize=9.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot3_retain_preservation.png"), dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # PLOT 4: Pareto Frontier (Oblivion via ROUGE-L vs WikiText Drift)
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 5.5))
    y_col = "rogue_rouge_l_pct" if "rogue_rouge_l_pct" in df.columns else "rogue_em_pct"
    y_label = "Forget Oblivion Score ($100 - \\mathrm{ROUGE\\text{-}L}\\%$) [Higher = Better]" if y_col == "rogue_rouge_l_pct" else "Oblivion Score ($100 - \\mathrm{EM}\\%$) [Higher = Better]"

    scatter = plt.scatter(
        smtvs_df["abs_delta_wikitext"],
        100.0 - smtvs_df[y_col],
        c=smtvs_df["lambda"],
        cmap="viridis",
        s=100 + smtvs_df["active_param_pct"] * 2,
        alpha=0.88,
        edgecolors="black",
        label="SM-TVS (size = active %)"
    )
    if not naive_df.empty:
        plt.scatter(
            naive_df["abs_delta_wikitext"],
            100.0 - naive_df[y_col],
            c="#111111",
            marker="X",
            s=190,
            alpha=0.9,
            edgecolors="white",
            linewidths=0.8,
            label="Naive TVS (M=1, 100%)"
        )
        for _, r in naive_df.iterrows():
            plt.annotate(f"λ={r['lambda']}", (r["abs_delta_wikitext"], 100.0 - r[y_col]),
                         textcoords="offset points", xytext=(5, 5), fontsize=7.5, color="#111111")

    cbar = plt.colorbar(scatter)
    cbar.set_label("Negation Factor ($\\lambda$)", fontsize=11, fontweight="bold")

    plt.scatter([best_row["abs_delta_wikitext"]], [100.0 - best_row[y_col]],
                color="red", s=260, marker="*", edgecolors="black", linewidths=1.5, zorder=6,
                label=f"SM-TVS Sweet Spot\n(λ={best_row['lambda']}, γ={best_row['gamma']}, |ΔWiki|={best_row['abs_delta_wikitext']:.2f})")

    plt.xlabel("WikiText Perplexity Drift $|\\Delta \\mathrm{PPL}|$ [Lower = Minimal Shift]", fontsize=12, fontweight="bold")
    plt.ylabel(y_label, fontsize=11.5, fontweight="bold")
    plt.title("Pareto Trade-off: Forget Oblivion vs. WikiText Drift (SM-TVS vs. Naive TVS)", fontsize=12.5, fontweight="bold", pad=12)
    plt.legend(loc="best", frameon=True, fontsize=9)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot4_pareto_frontier.png"), dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # PLOT 5: Direct Matched-Forgetting Trade-off & MIA AUC
    # -------------------------------------------------------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    if not naive_df.empty:
        ax_l.plot(naive_df["forget_ppl"], naive_df["retain_ppl"], marker="X", linewidth=2.4, color="#111111", linestyle="-.", label="Naive TVS (M=1, 100%)")
        for _, r in naive_df.iterrows():
            ax_l.annotate(f"λ={r['lambda']}", (r["forget_ppl"], r["retain_ppl"]), textcoords="offset points", xytext=(4, 4), fontsize=7.5)
        ax_r.plot(naive_df["lambda"], naive_df["mia_roc_auc"], marker="X", linewidth=2.4, color="#111111", linestyle="-.", label="Naive TVS (M=1, 100%)")

    for g in sorted(smtvs_df["gamma"].unique()):
        sub = smtvs_df[smtvs_df["gamma"] == g].sort_values("lambda")
        c = colors.get(g, "#7f7f7f")
        ax_l.plot(sub["forget_ppl"], sub["retain_ppl"], marker="o", linewidth=2.1, color=c, label=f"SM-TVS (γ={g})")
        ax_r.plot(sub["lambda"], sub["mia_roc_auc"], marker="o", linewidth=2.1, color=c, label=f"SM-TVS (γ={g})")

    ax_l.set_xscale("log")
    if float(df["retain_ppl"].max()) > 10.0:
        ax_l.set_yscale("log")
    ax_l.set_xlabel("Forget Perplexity (log scale) [Higher = Better]", fontsize=11, fontweight="bold")
    ax_l.set_ylabel("Retain Perplexity [Lower / Closer to 1.01 = Better]", fontsize=11, fontweight="bold")
    ax_l.set_title("Matched Forget vs. Retain Collateral Damage", fontsize=12, fontweight="bold")
    ax_l.grid(True, linestyle=":", alpha=0.6)
    ax_l.legend(frameon=True, fontsize=9)

    ax_r.axhline(y=0.50, color="#666666", linestyle="--", linewidth=1.4, label="Ideal Privacy (AUC = 0.50)")
    ax_r.set_xlabel("Negation Factor ($\\lambda$)", fontsize=11, fontweight="bold")
    ax_r.set_ylabel("Min-K% MIA ROC-AUC [Closer to 0.50 = Better]", fontsize=11, fontweight="bold")
    ax_r.set_title("Privacy (Min-K% MIA): SM-TVS vs. Naive TVS", fontsize=12, fontweight="bold")
    ax_r.set_ylim(0.0, 1.05)
    ax_r.grid(True, linestyle=":", alpha=0.6)
    ax_r.legend(frameon=True, fontsize=9)

    fig.suptitle(f"{naive_name} vs. {masked_name}: Trade-off & Privacy", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "plot5_naive_vs_smtvs_tradeoff.png"), dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SM-TVS Hyperparameter Sweep.")
    parser.add_argument("--config", type=str, default="configs/model_0.5b_memorized.yaml", help="Path to YAML config.")
    parser.add_argument("--adapter", type=str, default="results/forget_adapter", help="Path to saved forget LoRA adapter.")
    args = parser.parse_args()
    run_sweep(config_path=args.config, adapter_dir=args.adapter)
