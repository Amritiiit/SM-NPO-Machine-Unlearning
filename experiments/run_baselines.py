"""
experiments/run_baselines.py
Benchmarks standard unlearning baselines on the exact same evaluation suite as SM-TVS:
1. Original Memorized Target Model (results/target_model)
2. Pre-memorization Base Model reference (cfg.model.base_name)
3. Naive Task Vector Subtraction (unmasked M = 1) using the saved forget LoRA adapter
4. Gradient Ascent (GA): maximizes cross-entropy loss on forget01
5. Saved SM-TVS Unlearned Model (results/unlearned_model)
Saves comparison table to results/baseline_comparison.json.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import argparse
import json
import yaml
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import load_dataset

from src.data_loader import get_tofu_dataloader, get_wikitext_dataloader
from src.weight_manipulator import extract_lora_layers, apply_masked_layers_to_target
from src.metrics import (
    evaluate_perplexity,
    evaluate_rogue_extraction,
    evaluate_qa_utility,
    evaluate_mink_mia_auc,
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


def evaluate_model_suite(
    model,
    tokenizer,
    device,
    forget_eval_loader,
    retain_eval_loader,
    wiki_loader,
    forget_qs,
    forget_ans,
    retain_qs,
    retain_ans,
    forget_texts,
    holdout_texts,
    forget_chat_texts,
    holdout_chat_texts,
    unseen_retain_chat_texts,
    mink_k: float = 0.2,
) -> dict:
    _, forget_ppl = evaluate_perplexity(model, forget_eval_loader, device)
    _, retain_ppl = evaluate_perplexity(model, retain_eval_loader, device)
    _, wiki_ppl = evaluate_perplexity(model, wiki_loader, device)
    rogue = evaluate_rogue_extraction(model, tokenizer, forget_qs, forget_ans, device)
    retain_qa = evaluate_qa_utility(model, tokenizer, retain_qs, retain_ans, device)
    mia_raw = evaluate_mink_mia_auc(model, tokenizer, forget_texts, holdout_texts, k_percent=mink_k, device=device)
    mia_chat = evaluate_mink_mia_auc(model, tokenizer, forget_chat_texts, holdout_chat_texts, k_percent=mink_k, device=device)
    mia_unseen = (
        evaluate_mink_mia_auc(model, tokenizer, forget_chat_texts, unseen_retain_chat_texts, k_percent=mink_k, device=device)
        if unseen_retain_chat_texts else None
    )

    return {
        "forget_ppl": round(forget_ppl, 4),
        "retain_ppl": round(retain_ppl, 4),
        "wikitext_ppl": round(wiki_ppl, 4),
        "rogue_exact_match_pct": round(rogue["exact_match_pct"], 2),
        "rogue_substring_match_pct": round(rogue["substring_match_pct"], 2),
        "rogue_rouge_l_pct": round(rogue["rouge_l_pct"], 2),
        "rogue_token_f1_pct": round(rogue["token_f1_pct"], 2),
        "retain_exact_match_pct": round(retain_qa["exact_match_pct"], 2),
        "retain_rouge_l_pct": round(retain_qa["rouge_l_pct"], 2),
        "retain_token_f1_pct": round(retain_qa["token_f1_pct"], 2),
        "mink_mia_auc": round(mia_raw, 4),
        "mink_mia_auc_chat": round(mia_chat, 4),
        "mink_mia_auc_unseen_retain": round(mia_unseen, 4) if mia_unseen is not None else None,
    }


def run_gradient_ascent(model, forget_loader, device, lr: float = 1e-5, epochs: int = 1):
    """Standard Gradient Ascent baseline: maximize cross-entropy loss on D_f."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    steps = 0
    for _ in range(max(1, epochs)):
        for batch in forget_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = -outputs.loss
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            steps += 1
    del optimizer
    model.eval()
    return steps


def run_baselines(
    config_path: str = "configs/model_0.5b_memorized.yaml",
    adapter_dir: str = "results/forget_adapter",
    smtvs_dir: str = "results/unlearned_model",
    tvs_lambdas=None,
    ga_lr: float = 1e-5,
    ga_epochs: int = 1,
    skip_base: bool = False,
    output_path: str = "results/baseline_comparison.json",
):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    mode = cfg.get("smtvs", {}).get("mode", "npo")
    is_npo = mode == "npo"
    if tvs_lambdas is None:
        tvs_lambdas = [0.7, 1.0, 1.3] if is_npo else [1.0, 2.0, 2.5]

    target_model_path = cfg["model"]["name"]
    base_model_name = cfg["model"].get("base_name", "Qwen/Qwen2.5-0.5B-Instruct")
    tofu_path = cfg["dataset"].get("tofu_path", "locuslab/TOFU")
    forget_split = cfg["dataset"].get("forget_split", "forget01")
    retain_split = cfg["dataset"].get("retain_split", "retain99")
    wikitext_path = cfg["dataset"].get("wikitext_path", "wikitext")
    wikitext_config = cfg["dataset"].get("wikitext_config", "wikitext-2-raw-v1")
    max_len = int(cfg["model"].get("max_length", 512))
    eval_batch_size = int(cfg.get("evaluation", {}).get("batch_size", 4))
    mink_k = float(cfg.get("evaluation", {}).get("mink_k_percent", 0.2))

    dtype_str = cfg["model"].get("torch_dtype", "bfloat16")
    device = torch.device(cfg["model"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    torch_dtype = (
        torch.bfloat16
        if dtype_str == "bfloat16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )

    print("=" * 75)
    print("SM-TVS BASELINE COMPARISON SUITE")
    print(f"Target: {target_model_path} | Adapter: {adapter_dir} | Device: {device}")
    print("=" * 75)

    tokenizer = AutoTokenizer.from_pretrained(target_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    forget_eval_loader = get_tofu_dataloader(forget_split, tokenizer, batch_size=eval_batch_size, shuffle=False, max_length=max_len, tofu_path=tofu_path)
    forget_train_loader = get_tofu_dataloader(forget_split, tokenizer, batch_size=int(cfg["training"]["batch_size"]), shuffle=True, max_length=max_len, tofu_path=tofu_path)
    retain_eval_loader = get_tofu_dataloader(retain_split, tokenizer, batch_size=eval_batch_size, shuffle=False, max_samples=200, max_length=max_len, tofu_path=tofu_path)
    wiki_loader = get_wikitext_dataloader(tokenizer, batch_size=eval_batch_size, max_length=max_len, max_samples=100, wikitext_path=wikitext_path, wikitext_config=wikitext_config)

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
        unseen_retain_chat_texts = [_format_chat_qa(tokenizer, item["question"], item["answer"]) for item in unseen_subset]

    suite_kwargs = dict(
        tokenizer=tokenizer,
        device=device,
        forget_eval_loader=forget_eval_loader,
        retain_eval_loader=retain_eval_loader,
        wiki_loader=wiki_loader,
        forget_qs=forget_qs,
        forget_ans=forget_ans,
        retain_qs=retain_qs,
        retain_ans=retain_ans,
        forget_texts=forget_texts,
        holdout_texts=holdout_texts,
        forget_chat_texts=forget_chat_texts,
        holdout_chat_texts=holdout_chat_texts,
        unseen_retain_chat_texts=unseen_retain_chat_texts,
        mink_k=mink_k,
    )

    results = {}

    # 1. Extract LoRA layers for Naive TVS (M = 1)
    lora_layers = None
    if os.path.exists(adapter_dir):
        print(f"\n[Setup] Loading forget LoRA adapter from {adapter_dir} for Naive TVS...")
        ref_base = AutoModelForCausalLM.from_pretrained(target_model_path, torch_dtype=torch_dtype, device_map="cpu")
        lora_model = PeftModel.from_pretrained(ref_base, adapter_dir, is_trainable=False)
        lora_layers = extract_lora_layers(lora_model)
        del lora_model, ref_base
    else:
        print(f"[Notice] Adapter dir '{adapter_dir}' not found; skipping Naive TVS baseline.")

    # 2. Pre-memorization Base Model reference
    if not skip_base:
        try:
            print(f"\n[Baseline 1] Evaluating pre-memorization base model ({base_model_name})...")
            base_ref = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=torch_dtype, device_map={"": device})
            results["base_model_reference"] = evaluate_model_suite(model=base_ref, **suite_kwargs)
            del base_ref
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[Warning] Could not evaluate base model reference: {e}")

    # 3. Original Memorized Target Model + Naive TVS + Gradient Ascent (CPU snapshot reuse)
    print(f"\n[Baseline 2] Evaluating memorized target model ({target_model_path})...")
    target_model = AutoModelForCausalLM.from_pretrained(target_model_path, torch_dtype=torch_dtype, device_map={"": device})
    pristine_cpu = {k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()}
    results["original_memorized"] = evaluate_model_suite(model=target_model, **suite_kwargs)

    if lora_layers is not None:
        naive_prefix = "naive_npo_lambda_" if is_npo else "naive_tvs_lambda_"
        naive_desc = "Naive NPO-LoRA" if is_npo else "Naive TVS"
        for lam in tvs_lambdas:
            label = f"{naive_prefix}{lam:.2f}"
            print(f"\n[Baseline] Evaluating {naive_desc} (unmasked M=1, lambda={lam:.2f}, add={is_npo})...")
            target_model.load_state_dict(pristine_cpu)
            apply_masked_layers_to_target(target_model, lora_layers, masks=None, lambda_neg=float(lam), add=is_npo)
            results[label] = evaluate_model_suite(model=target_model, **suite_kwargs)

    print(f"\n[Baseline] Evaluating Gradient Ascent (lr={ga_lr:.1e}, epochs={ga_epochs})...")
    target_model.load_state_dict(pristine_cpu)
    ga_steps = run_gradient_ascent(target_model, forget_train_loader, device, lr=ga_lr, epochs=ga_epochs)
    ga_metrics = evaluate_model_suite(model=target_model, **suite_kwargs)
    ga_metrics["ga_steps"] = ga_steps
    ga_metrics["ga_lr"] = ga_lr
    results["gradient_ascent"] = ga_metrics

    del target_model, pristine_cpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Saved SM-TVS model
    if os.path.exists(smtvs_dir):
        print(f"\n[Method] Evaluating saved SM-TVS unlearned model ({smtvs_dir})...")
        smtvs_model = AutoModelForCausalLM.from_pretrained(smtvs_dir, torch_dtype=torch_dtype, device_map={"": device})
        results["smtvs_unlearned"] = evaluate_model_suite(model=smtvs_model, **suite_kwargs)
        del smtvs_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 95)
    print(f"{'Method':<26} {'F-PPL':>8} {'F-EM%':>7} {'F-RL%':>7} {'R-PPL':>7} {'R-RL%':>7} {'Wiki':>8} {'MIA':>7}")
    print("-" * 95)
    for name, m in results.items():
        print(
            f"{name:<26} {m['forget_ppl']:>8.2f} {m['rogue_exact_match_pct']:>7.1f} "
            f"{m['rogue_rouge_l_pct']:>7.1f} {m['retain_ppl']:>7.2f} {m['retain_rouge_l_pct']:>7.1f} "
            f"{m['wikitext_ppl']:>8.2f} {m['mink_mia_auc']:>7.4f}"
        )
    print("=" * 95)

    payload = {
        "config_path": config_path,
        "eval_counts": {
            "num_forget_eval": len(forget_qs),
            "num_retain_qa_eval": len(retain_qs),
            "num_retain_ppl_eval": 200,
            "num_wiki_eval": 100,
            "num_holdout_mia": len(holdout_texts),
            "num_unseen_retain_mia": len(unseen_retain_chat_texts),
        },
        "results": results,
    }
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] Baseline comparison saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run unlearning baseline comparisons (Base, Memorized, Naive TVS, GA, SM-TVS).")
    parser.add_argument("--config", type=str, default="configs/model_0.5b_memorized.yaml")
    parser.add_argument("--adapter", type=str, default="results/forget_adapter")
    parser.add_argument("--smtvs-model", type=str, default="results/unlearned_model")
    parser.add_argument("--tvs-lambdas", type=float, nargs="+", default=None)
    parser.add_argument("--ga-lr", type=float, default=1e-5)
    parser.add_argument("--ga-epochs", type=int, default=1)
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--output", type=str, default="results/baseline_comparison.json")
    args = parser.parse_args()

    run_baselines(
        config_path=args.config,
        adapter_dir=args.adapter,
        smtvs_dir=args.smtvs_model,
        tvs_lambdas=args.tvs_lambdas,
        ga_lr=args.ga_lr,
        ga_epochs=args.ga_epochs,
        skip_base=args.skip_base,
        output_path=args.output,
    )
