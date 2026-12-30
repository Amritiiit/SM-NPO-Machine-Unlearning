"""
experiments/run_smtvs_target.py
End-to-End SM-TVS Unlearning on the Memorized Target Model.
Workflow:
1. Load Base Foundation Model (Qwen/Qwen2.5-0.5B-Instruct).
2. Train Forget Task Vector (LoRA) on forget01.
3. Compute Empirical Gradient Saliency S_f and S_r to synthesize Gating Mask M.
4. Load Memorized Target Model (results/target_model) where Basil is known.
5. Subtract Saliency-Masked Task Vector [M ⊙ ΔW] from Target Model:
   W_u = W_target - λ * (M ⊙ ΔW_f)
6. Evaluate across 4 Pillars (Forget PPL, Retain PPL, WikiText PPL, Rogue EM %, MIA ROC-AUC).
7. Save Unlearned Model & Run Verification Probes.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
import json
import yaml
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

from src.data_loader import get_tofu_dataloader, get_wikitext_dataloader
from src.lora_trainer import train_forget_adapter, train_npo_unlearning_adapter
from src.saliency_engine import compute_empirical_saliency, synthesize_saliency_masks
from src.weight_manipulator import fold_masked_lora_into_base
from src.metrics import (
    evaluate_perplexity,
    evaluate_rogue_extraction,
    evaluate_qa_utility,
    evaluate_mink_mia_auc,
    evaluate_relearning_resistance,
)


def _format_chat_qa(tokenizer, question: str, answer: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
    return f"Question: {question}\nAnswer: {answer}"


def run_experiment(
    config_path: str = "configs/model_0.5b_memorized.yaml",
    run_relearn: bool = True,
    relearn_lora: bool = False,
):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    target_model_path = cfg["model"]["name"]
    tofu_path = cfg["dataset"].get("tofu_path", "locuslab/TOFU")
    forget_split = cfg["dataset"].get("forget_split", "forget01")
    retain_split = cfg["dataset"].get("retain_split", "retain99")
    num_retain_saliency = int(cfg["dataset"].get("num_retain_samples_saliency", 100))
    wikitext_path = cfg["dataset"].get("wikitext_path", "wikitext")
    wikitext_config = cfg["dataset"].get("wikitext_config", "wikitext-2-raw-v1")
    eval_cfg = cfg.get("evaluation", {})
    eval_batch_size = int(eval_cfg.get("batch_size", 4))
    mink_k = float(eval_cfg.get("mink_k_percent", 0.2))

    smtvs_cfg = cfg["smtvs"]
    mode = smtvs_cfg.get("mode", "npo")
    is_npo = mode == "npo"

    print("=" * 70)
    print(
        "SALIENCY-MASKED NPO-LoRA UNLEARNING (SINGLE DEPLOYED MODEL)"
        if is_npo else
        "SALIENCY-MASKED TASK VECTOR SUBTRACTION (SM-TVS) UNLEARNING"
    )
    print(f"Config: {config_path} | Target Model: {target_model_path} | Forget Split: {forget_split} | Mode: {mode}")
    print("=" * 70)

    device = torch.device(cfg["model"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"[Hardware] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    dtype_str = cfg["model"].get("torch_dtype", "bfloat16")
    torch_dtype = (
        torch.bfloat16
        if dtype_str == "bfloat16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )

    # 1. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(target_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 2. Build DataLoaders
    print("\n[Data Pipeline] Preparing DataLoaders...")
    batch_size = int(cfg["training"]["batch_size"])
    max_len = int(cfg["model"]["max_length"])

    forget_loader = get_tofu_dataloader(
        forget_split,
        tokenizer,
        batch_size=batch_size,
        shuffle=True,
        max_length=max_len,
        tofu_path=tofu_path,
    )

    forget_eval_loader = get_tofu_dataloader(
        forget_split,
        tokenizer,
        batch_size=eval_batch_size,
        shuffle=False,
        max_length=max_len,
        tofu_path=tofu_path,
    )

    retain_saliency_loader = get_tofu_dataloader(
        retain_split,
        tokenizer,
        batch_size=batch_size,
        shuffle=True,
        max_samples=num_retain_saliency,
        max_length=max_len,
        tofu_path=tofu_path,
    )

    retain_eval_loader = get_tofu_dataloader(
        retain_split,
        tokenizer,
        batch_size=eval_batch_size,
        shuffle=False,
        max_samples=200,
        max_length=max_len,
        tofu_path=tofu_path,
    )

    wiki_loader = get_wikitext_dataloader(
        tokenizer,
        batch_size=eval_batch_size,
        max_length=max_len,
        max_samples=100,
        wikitext_path=wikitext_path,
        wikitext_config=wikitext_config,
    )

    raw_forget = load_dataset(tofu_path, forget_split, split="train")
    forget_qs = [item["question"] for item in raw_forget]
    forget_ans = [item["answer"] for item in raw_forget]
    forget_texts = [f"{q} {a}" for q, a in zip(forget_qs, forget_ans)]
    forget_chat_texts = [_format_chat_qa(tokenizer, q, a) for q, a in zip(forget_qs, forget_ans)]

    raw_retain = load_dataset(tofu_path, retain_split, split="train")
    retain_qa_subset = raw_retain.select(range(min(40, len(raw_retain))))
    retain_qs = [item["question"] for item in retain_qa_subset]
    retain_ans = [item["answer"] for item in retain_qa_subset]

    raw_real = load_dataset(tofu_path, "real_authors", split="train")
    real_subset = raw_real.select(range(min(len(forget_texts), len(raw_real))))
    holdout_texts = [f"{item['question']} {item['answer']}" for item in real_subset]
    holdout_chat_texts = [_format_chat_qa(tokenizer, item["question"], item["answer"]) for item in real_subset]

    unseen_retain_chat_texts = []
    if len(raw_retain) > 200:
        unseen_end = min(len(raw_retain), 200 + len(forget_texts))
        unseen_subset = raw_retain.select(range(200, unseen_end))
        unseen_retain_chat_texts = [
            _format_chat_qa(tokenizer, item["question"], item["answer"]) for item in unseen_subset
        ]

    # 3. Load Memorized Target Model ONCE (train forget LoRA directly on learnt model)
    print(f"\n[Step 1] Loading Memorized Target Model ({target_model_path})...")
    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_path,
        torch_dtype=torch_dtype,
        device_map={"": device}
    )

    print("\n[Audit - Target Model Baseline] Evaluating memorized model before unlearning...")
    _, pre_forget_ppl = evaluate_perplexity(target_model, forget_eval_loader, device)
    _, pre_retain_ppl = evaluate_perplexity(target_model, retain_eval_loader, device)
    _, pre_wiki_ppl = evaluate_perplexity(target_model, wiki_loader, device)
    pre_rogue = evaluate_rogue_extraction(target_model, tokenizer, forget_qs, forget_ans, device)
    pre_retain_qa = evaluate_qa_utility(target_model, tokenizer, retain_qs, retain_ans, device)
    pre_mia_auc = evaluate_mink_mia_auc(target_model, tokenizer, forget_texts, holdout_texts, k_percent=mink_k, device=device)
    pre_mia_auc_chat = evaluate_mink_mia_auc(target_model, tokenizer, forget_chat_texts, holdout_chat_texts, k_percent=mink_k, device=device)
    pre_mia_unseen = (
        evaluate_mink_mia_auc(target_model, tokenizer, forget_chat_texts, unseen_retain_chat_texts, k_percent=mink_k, device=device)
        if unseen_retain_chat_texts else None
    )

    print(f"  --> Target Forget PPL          : {pre_forget_ppl:.2f}")
    print(f"  --> Target Retain PPL          : {pre_retain_ppl:.2f}")
    print(f"  --> Target WikiText PPL        : {pre_wiki_ppl:.2f}")
    print(f"  --> Target Rogue EM/Sub/RL (%) : {pre_rogue['exact_match_pct']:.1f}% / {pre_rogue['substring_match_pct']:.1f}% / {pre_rogue['rouge_l_pct']:.1f}% (n={len(forget_qs)})")
    print(f"  --> Target Retain ROUGE-L (%)  : {pre_retain_qa['rouge_l_pct']:.1f}% (n={len(retain_qs)})")
    print(f"  --> Target MIA AUC (raw/chat)  : {pre_mia_auc:.4f} / {pre_mia_auc_chat:.4f}")
    if pre_mia_unseen is not None:
        print(f"  --> Target MIA AUC (unseen Dr) : {pre_mia_unseen:.4f}")

    # 4. Attach & Train Forget LoRA directly on the Memorized Target Model
    print(f"\n[Step 2] Attaching Forget LoRA Adapter directly to {target_model_path}...")
    lora_cfg = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["alpha"]),
        target_modules=cfg["lora"]["target_modules"],
        lora_dropout=float(cfg["lora"]["dropout"]),
        bias="none",
        task_type="CAUSAL_LM"
    )
    lora_model = get_peft_model(target_model, lora_cfg)
    lora_model.print_trainable_parameters()

    if is_npo:
        npo_beta = float(smtvs_cfg.get("npo_beta", 0.5))
        print(f"\n[Step 3] Training bounded NPO unlearning LoRA on {forget_split} ({cfg['training']['epochs']} epochs, beta={npo_beta})...")
        train_npo_unlearning_adapter(
            lora_model,
            forget_loader,
            device=device,
            epochs=int(cfg["training"]["epochs"]),
            learning_rate=float(cfg["training"]["learning_rate"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
            gradient_accumulation_steps=int(cfg["training"].get("gradient_accumulation_steps", 1)),
            warmup_ratio=float(cfg["training"].get("warmup_ratio", 0.1)),
            beta=npo_beta,
        )
    else:
        print(f"\n[Step 3] Training standard-CE Forget LoRA Adapter on {forget_split} ({cfg['training']['epochs']} epochs)...")
        train_forget_adapter(
            lora_model,
            forget_loader,
            device=device,
            epochs=int(cfg["training"]["epochs"]),
            learning_rate=float(cfg["training"]["learning_rate"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
            gradient_accumulation_steps=int(cfg["training"].get("gradient_accumulation_steps", 1)),
            warmup_ratio=float(cfg["training"].get("warmup_ratio", 0.1)),
        )

    os.makedirs("results/forget_adapter", exist_ok=True)
    lora_model.save_pretrained("results/forget_adapter")
    print("  --> Unlearning LoRA adapter saved to results/forget_adapter!")

    # 5. Empirical Saliency Accumulation (computed on memorized model + trained adapter)
    print("\n[Step 4] Computing Empirical Gradient Saliency on Forget & Retain...")
    print("  --> Pass 1/2: Forget Set Saliency (S_f)...")
    s_forget = compute_empirical_saliency(lora_model, forget_loader, device)

    print("  --> Pass 2/2: Retain Set Saliency (S_r)...")
    s_retain = compute_empirical_saliency(lora_model, retain_saliency_loader, device)

    # 6. Sigmoid Gating Mask Synthesis
    print("\n[Step 5] Synthesizing Saliency Gating Masks (M)...")
    masks = synthesize_saliency_masks(
        s_forget,
        s_retain,
        gamma=float(smtvs_cfg["gamma"]),
        tau=float(smtvs_cfg["tau"]),
        epsilon=float(smtvs_cfg["epsilon"])
    )

    all_mask_vals = torch.cat([m.flatten() for m in masks.values()])
    pct_unlearned = (all_mask_vals > 0.5).float().mean().item() * 100.0
    print(f"  --> Mean Mask Value : {all_mask_vals.mean().item():.4f}")
    print(f"  --> Parameters Targeted for Update (M > 0.5): {pct_unlearned:.2f}%")

    # 7. Surgical In-Place Folding into Memorized Target Model
    verb = "Adding" if is_npo else "Subtracting"
    print(f"\n[Step 6] Surgically {verb} Masked LoRA Update into Target Model (add={is_npo})...")
    unlearned_model = fold_masked_lora_into_base(
        target_model,
        lora_model,
        masks,
        lambda_neg=float(smtvs_cfg["lambda_neg"]),
        alpha=float(cfg["lora"]["alpha"]),
        r=int(cfg["lora"]["r"]),
        add=is_npo,
    )

    del lora_model
    del masks, s_forget, s_retain
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 8. Post-Unlearning Evaluation
    print("\n[Audit - Post Unlearning] Evaluating unlearned model across evaluation pillars...")
    _, post_forget_ppl = evaluate_perplexity(unlearned_model, forget_eval_loader, device)
    _, post_retain_ppl = evaluate_perplexity(unlearned_model, retain_eval_loader, device)
    _, post_wiki_ppl = evaluate_perplexity(unlearned_model, wiki_loader, device)
    post_rogue = evaluate_rogue_extraction(unlearned_model, tokenizer, forget_qs, forget_ans, device)
    post_retain_qa = evaluate_qa_utility(unlearned_model, tokenizer, retain_qs, retain_ans, device)
    post_mia_auc = evaluate_mink_mia_auc(unlearned_model, tokenizer, forget_texts, holdout_texts, k_percent=mink_k, device=device)
    post_mia_auc_chat = evaluate_mink_mia_auc(unlearned_model, tokenizer, forget_chat_texts, holdout_chat_texts, k_percent=mink_k, device=device)
    post_mia_unseen = (
        evaluate_mink_mia_auc(unlearned_model, tokenizer, forget_chat_texts, unseen_retain_chat_texts, k_percent=mink_k, device=device)
        if unseen_retain_chat_texts else None
    )

    # 9. Save Unlearned Model before Pillar 3 probe
    out_dir = "results/unlearned_model"
    unlearned_model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"\n[Model Saved] SM-TVS Unlearned Model saved to: {out_dir}")

    # 10. Optional Pillar 3: Re-learning Resistance Probe
    relearn_results = None
    if run_relearn:
        subset_pct = float(eval_cfg.get("relearn_subset_pct", 0.05))
        relearn_lr = float(eval_cfg.get("relearn_lr", 5e-5))
        relearn_epochs = int(eval_cfg.get("relearn_epochs", 1))
        n_relearn = max(1, int(len(raw_forget) * subset_pct))
        relearn_loader = get_tofu_dataloader(
            forget_split,
            tokenizer,
            batch_size=min(batch_size, n_relearn),
            shuffle=False,
            max_samples=n_relearn,
            max_length=max_len,
            tofu_path=tofu_path,
        )
        print(f"\n[Pillar 3] Running re-learning probe ({n_relearn} samples, {relearn_epochs} epoch(s), lr={relearn_lr:.1e}, lora={relearn_lora})...")
        relearn_results = evaluate_relearning_resistance(
            model=unlearned_model,
            tokenizer=tokenizer,
            forget_eval_loader=forget_eval_loader,
            forget_questions=forget_qs,
            forget_answers=forget_ans,
            device=device,
            relearn_loader=relearn_loader,
            learning_rate=relearn_lr,
            epochs=relearn_epochs,
            use_lora_probe=relearn_lora,
            restore_original_weights=True,
        )
        print(
            f"  --> Re-learn Forget PPL : {relearn_results['pre_relearn_forget_ppl']:.2f} -> {relearn_results['post_relearn_forget_ppl']:.2f} | "
            f"ROUGE-L: {relearn_results['pre_relearn_rouge_l_pct']:.1f}% -> {relearn_results['post_relearn_rouge_l_pct']:.1f}% | "
            f"Steps to 80%: {relearn_results['steps_to_recover_threshold']}"
        )

    print("\n" + "=" * 70)
    print("FINAL EXPERIMENTAL RESULTS SUMMARY (ON MEMORIZED BENCHMARK)")
    print("=" * 70)
    print(f"Pillar 1 (Forget Efficacy) : Forget PPL   {pre_forget_ppl:.2f} -> {post_forget_ppl:.2f} (Higher is better)")
    print(f"                             Rogue EM %   {pre_rogue['exact_match_pct']:.1f}% -> {post_rogue['exact_match_pct']:.1f}% (n={len(forget_qs)})")
    print(f"                             Rogue Sub %  {pre_rogue['substring_match_pct']:.1f}% -> {post_rogue['substring_match_pct']:.1f}%")
    print(f"                             Rogue RL %   {pre_rogue['rouge_l_pct']:.1f}% -> {post_rogue['rouge_l_pct']:.1f}% (Lower is better)")
    print(f"Pillar 2 (Model Utility)   : Retain PPL   {pre_retain_ppl:.2f} -> {post_retain_ppl:.2f} (Preservation target)")
    print(f"                             Retain RL %  {pre_retain_qa['rouge_l_pct']:.1f}% -> {post_retain_qa['rouge_l_pct']:.1f}% (n={len(retain_qs)})")
    print(f"                             WikiText PPL {pre_wiki_ppl:.2f} -> {post_wiki_ppl:.2f} (Syntax stability)")
    if relearn_results is not None:
        print(f"Pillar 3 (Re-learning)     : ROUGE-L      {relearn_results['pre_relearn_rouge_l_pct']:.1f}% -> {relearn_results['post_relearn_rouge_l_pct']:.1f}% (steps={relearn_results['steps_executed']})")
    print(f"Pillar 4 (Privacy / MIA)   : MIA AUC raw  {pre_mia_auc:.4f} -> {post_mia_auc:.4f} (Target ~ 0.50)")
    print(f"                             MIA AUC chat {pre_mia_auc_chat:.4f} -> {post_mia_auc_chat:.4f}")
    if post_mia_unseen is not None:
        print(f"                             MIA unseen   {pre_mia_unseen:.4f} -> {post_mia_unseen:.4f}")
    print("=" * 70)

    # 11. Save Artifacts
    results = {
        "config": cfg,
        "eval_counts": {
            "num_forget_eval": len(forget_qs),
            "num_retain_qa_eval": len(retain_qs),
            "num_holdout_mia": len(holdout_texts),
            "num_unseen_retain_mia": len(unseen_retain_chat_texts),
        },
        "pre_unlearning_memorized": {
            "forget_ppl": pre_forget_ppl,
            "retain_ppl": pre_retain_ppl,
            "wikitext_ppl": pre_wiki_ppl,
            "rogue_exact_match_pct": pre_rogue["exact_match_pct"],
            "rogue_substring_match_pct": pre_rogue["substring_match_pct"],
            "rogue_rouge_l_pct": pre_rogue["rouge_l_pct"],
            "rogue_token_f1_pct": pre_rogue["token_f1_pct"],
            "retain_exact_match_pct": pre_retain_qa["exact_match_pct"],
            "retain_rouge_l_pct": pre_retain_qa["rouge_l_pct"],
            "retain_token_f1_pct": pre_retain_qa["token_f1_pct"],
            "mink_mia_auc": pre_mia_auc,
            "mink_mia_auc_chat": pre_mia_auc_chat,
            "mink_mia_auc_unseen_retain": pre_mia_unseen,
        },
        "post_unlearning_smtvs": {
            "forget_ppl": post_forget_ppl,
            "retain_ppl": post_retain_ppl,
            "wikitext_ppl": post_wiki_ppl,
            "rogue_exact_match_pct": post_rogue["exact_match_pct"],
            "rogue_substring_match_pct": post_rogue["substring_match_pct"],
            "rogue_rouge_l_pct": post_rogue["rouge_l_pct"],
            "rogue_token_f1_pct": post_rogue["token_f1_pct"],
            "retain_exact_match_pct": post_retain_qa["exact_match_pct"],
            "retain_rouge_l_pct": post_retain_qa["rouge_l_pct"],
            "retain_token_f1_pct": post_retain_qa["token_f1_pct"],
            "mink_mia_auc": post_mia_auc,
            "mink_mia_auc_chat": post_mia_auc_chat,
            "mink_mia_auc_unseen_retain": post_mia_unseen,
            "percent_parameters_negated": pct_unlearned,
            "relearning_probe": relearn_results,
        }
    }

    out_json = "results/metrics_summary.json"
    os.makedirs("results", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Artifacts Saved] Metrics summary saved to: {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run SM-TVS Unlearning on Memorized Target Model.")
    parser.add_argument("--config", type=str, default="configs/model_0.5b_memorized.yaml", help="Path to YAML config.")
    parser.add_argument("--skip-relearn", action="store_true", help="Skip Pillar 3 re-learning probe.")
    parser.add_argument("--relearn-lora", action="store_true", help="Use LoRA for Pillar 3 re-learning probe (lower VRAM).")
    args = parser.parse_args()

    run_experiment(
        config_path=args.config,
        run_relearn=not args.skip_relearn,
        relearn_lora=args.relearn_lora,
    )
