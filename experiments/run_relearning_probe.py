"""
experiments/run_relearning_probe.py
Pillar 3 Standalone Probe: Re-learning Resistance Attack.
Fine-tunes unlearned models (e.g., SM-TVS and optionally unmasked Naive TVS) on a tiny
subset of forget01 and tracks Forget PPL and ROUGE-L / EM recovery step-by-step.
Saves results to results/relearning_probe_results.json.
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

from src.data_loader import get_tofu_dataloader
from src.weight_manipulator import extract_lora_layers, apply_masked_layers_to_target
from src.metrics import evaluate_relearning_resistance


def run_probe(
    config_path: str = "configs/model_0.5b_memorized.yaml",
    model_specs=None,
    include_naive_tvs: bool = True,
    adapter_dir: str = "results/forget_adapter",
    subset_pct: float = None,
    lr: float = None,
    epochs: int = None,
    recovery_threshold: float = 80.0,
    eval_every: int = 1,
    use_lora: bool = False,
    output_path: str = "results/relearning_probe_results.json",
):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    eval_cfg = cfg.get("evaluation", {})
    target_model_path = cfg["model"]["name"]
    base_model_name = cfg["model"].get("base_name", "Qwen/Qwen2.5-0.5B-Instruct")
    tofu_path = cfg["dataset"].get("tofu_path", "locuslab/TOFU")
    forget_split = cfg["dataset"].get("forget_split", "forget01")
    max_len = int(cfg["model"].get("max_length", 512))
    batch_size = int(cfg["training"].get("batch_size", 4))
    lambda_neg = float(cfg.get("smtvs", {}).get("lambda_neg", 1.0))
    mode = cfg.get("smtvs", {}).get("mode", "npo")
    is_npo = mode == "npo"

    subset_pct = float(subset_pct if subset_pct is not None else eval_cfg.get("relearn_subset_pct", 0.05))
    lr = float(lr if lr is not None else eval_cfg.get("relearn_lr", 5e-5))
    epochs = int(epochs if epochs is not None else eval_cfg.get("relearn_epochs", 1))

    dtype_str = cfg["model"].get("torch_dtype", "bfloat16")
    device = torch.device(cfg["model"].get("device", "cuda") if torch.cuda.is_available() else "cpu")
    torch_dtype = (
        torch.bfloat16
        if dtype_str == "bfloat16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float32
    )

    if not model_specs:
        model_specs = []
        if os.path.exists("results/unlearned_model"):
            model_specs.append("smtvs=results/unlearned_model")
        if os.path.exists(target_model_path):
            model_specs.append(f"memorized_target={target_model_path}")

    tokenizer = AutoTokenizer.from_pretrained(target_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    raw_forget = load_dataset(tofu_path, forget_split, split="train")
    forget_qs = [item["question"] for item in raw_forget]
    forget_ans = [item["answer"] for item in raw_forget]

    n_relearn = max(1, int(len(raw_forget) * subset_pct))
    forget_eval_loader = get_tofu_dataloader(forget_split, tokenizer, batch_size=batch_size, shuffle=False, max_length=max_len, tofu_path=tofu_path)
    relearn_loader = get_tofu_dataloader(forget_split, tokenizer, batch_size=min(batch_size, n_relearn), shuffle=False, max_samples=n_relearn, max_length=max_len, tofu_path=tofu_path)

    print("=" * 75)
    print("PILLAR 3: RE-LEARNING RESISTANCE PROBE")
    print(f"Subset: {n_relearn}/{len(raw_forget)} ({subset_pct * 100:.1f}%) | LR: {lr:.1e} | Epochs: {epochs} | LoRA: {use_lora}")
    print("=" * 75)

    results = {}

    for spec in model_specs:
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            label, path = os.path.basename(spec.rstrip("/\\")), spec
        if not os.path.exists(path):
            print(f"[Skip] '{label}' path not found: {path}")
            continue

        print(f"\n[Probe] Running re-learning attack on '{label}' ({path})...")
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch_dtype, device_map={"": device})
        res = evaluate_relearning_resistance(
            model=model,
            tokenizer=tokenizer,
            forget_eval_loader=forget_eval_loader,
            forget_questions=forget_qs,
            forget_answers=forget_ans,
            device=device,
            relearn_loader=relearn_loader,
            learning_rate=lr,
            epochs=epochs,
            recovery_threshold_pct=recovery_threshold,
            eval_every_steps=eval_every,
            use_lora_probe=use_lora,
            restore_original_weights=False,
        )
        results[label] = res
        print(
            f"  --> Forget PPL: {res['pre_relearn_forget_ppl']:.2f} -> {res['post_relearn_forget_ppl']:.2f} | "
            f"ROUGE-L: {res['pre_relearn_rouge_l_pct']:.1f}% -> {res['post_relearn_rouge_l_pct']:.1f}% | "
            f"Steps to {recovery_threshold:.0f}%: {res['steps_to_recover_threshold']}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if include_naive_tvs and os.path.exists(target_model_path) and os.path.exists(adapter_dir):
        naive_label = f"naive_npo_lambda_{lambda_neg:.2f}" if is_npo else f"naive_tvs_lambda_{lambda_neg:.2f}"
        print(f"\n[Probe] Running re-learning attack on '{naive_label}' (M=1, add={is_npo})...")
        ref_base = AutoModelForCausalLM.from_pretrained(target_model_path, torch_dtype=torch_dtype, device_map="cpu")
        lora_model = PeftModel.from_pretrained(ref_base, adapter_dir, is_trainable=False)
        lora_layers = extract_lora_layers(lora_model)
        del lora_model, ref_base

        target_model = AutoModelForCausalLM.from_pretrained(target_model_path, torch_dtype=torch_dtype, device_map={"": device})
        apply_masked_layers_to_target(target_model, lora_layers, masks=None, lambda_neg=lambda_neg, add=is_npo)
        res = evaluate_relearning_resistance(
            model=target_model,
            tokenizer=tokenizer,
            forget_eval_loader=forget_eval_loader,
            forget_questions=forget_qs,
            forget_answers=forget_ans,
            device=device,
            relearn_loader=relearn_loader,
            learning_rate=lr,
            epochs=epochs,
            recovery_threshold_pct=recovery_threshold,
            eval_every_steps=eval_every,
            use_lora_probe=use_lora,
            restore_original_weights=False,
        )
        results[naive_label] = res
        print(
            f"  --> Forget PPL: {res['pre_relearn_forget_ppl']:.2f} -> {res['post_relearn_forget_ppl']:.2f} | "
            f"ROUGE-L: {res['pre_relearn_rouge_l_pct']:.1f}% -> {res['post_relearn_rouge_l_pct']:.1f}% | "
            f"Steps to {recovery_threshold:.0f}%: {res['steps_to_recover_threshold']}"
        )
        del target_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "config_path": config_path,
        "probe_settings": {
            "subset_pct": subset_pct,
            "num_relearn_samples": n_relearn,
            "learning_rate": lr,
            "epochs": epochs,
            "use_lora": use_lora,
            "recovery_threshold_pct": recovery_threshold,
        },
        "results": results,
    }
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[Saved] Re-learning probe results saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Pillar 3 Re-learning Resistance Probe.")
    parser.add_argument("--config", type=str, default="configs/model_0.5b_memorized.yaml")
    parser.add_argument("--models", type=str, nargs="*", default=None, help="List of label=model_path pairs.")
    parser.add_argument("--no-naive-tvs", action="store_true")
    parser.add_argument("--adapter", type=str, default="results/forget_adapter")
    parser.add_argument("--subset-pct", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--recovery-threshold", type=float, default=80.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--output", type=str, default="results/relearning_probe_results.json")
    args = parser.parse_args()

    run_probe(
        config_path=args.config,
        model_specs=args.models,
        include_naive_tvs=not args.no_naive_tvs,
        adapter_dir=args.adapter,
        subset_pct=args.subset_pct,
        lr=args.lr,
        epochs=args.epochs,
        recovery_threshold=args.recovery_threshold,
        eval_every=args.eval_every,
        use_lora=args.use_lora,
        output_path=args.output,
    )
