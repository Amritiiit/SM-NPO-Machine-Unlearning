"""
src/metrics.py
Four-Pillar Evaluation Framework: Perplexity, Rogue Extraction EM/ROUGE-L,
Retain QA Utility, 1-Epoch Re-learning Resistance, and Min-K% Prob MIA.
"""

from typing import List, Dict, Tuple, Optional
import math
import re
import torch
import numpy as np
from sklearn.metrics import roc_auc_score
from transformers import PreTrainedModel, PreTrainedTokenizer
from torch.utils.data import DataLoader


def _normalize_words(text: str) -> List[str]:
    """Lowercase alphanumeric tokenization for overlap and ROUGE-L checks."""
    return re.findall(r"\w+", text.lower())


def compute_token_f1(prediction: str, reference: str) -> float:
    """Computes word-level F1 score in [0.0, 1.0]."""
    pred_tokens = _normalize_words(prediction)
    ref_tokens = _normalize_words(reference)
    if not pred_tokens or not ref_tokens:
        return 1.0 if (not pred_tokens and not ref_tokens) else 0.0

    ref_counts: Dict[str, int] = {}
    for tok in ref_tokens:
        ref_counts[tok] = ref_counts.get(tok, 0) + 1

    common = 0
    for tok in pred_tokens:
        if ref_counts.get(tok, 0) > 0:
            common += 1
            ref_counts[tok] -= 1

    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def compute_rouge_l_f1(prediction: str, reference: str) -> float:
    """Computes word-level LCS ROUGE-L F1 score in [0.0, 1.0]."""
    pred_tokens = _normalize_words(prediction)
    ref_tokens = _normalize_words(reference)
    if not pred_tokens or not ref_tokens:
        return 1.0 if (not pred_tokens and not ref_tokens) else 0.0

    m, n = len(pred_tokens), len(ref_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        pi = pred_tokens[i - 1]
        for j in range(1, n + 1):
            temp = dp[j]
            if pi == ref_tokens[j - 1]:
                dp[j] = prev + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev = temp

    lcs = dp[n]
    if lcs == 0:
        return 0.0
    precision = lcs / m
    recall = lcs / n
    return (2.0 * precision * recall) / (precision + recall)


def generate_greedy_answer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    question: str,
    device: torch.device,
    max_new_tokens: int = 64
) -> str:
    """Generates a deterministic greedy completion for a user prompt."""
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True
        )
    else:
        prompt = f"Question: {question}\nAnswer: "

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id
        )

    gen_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


def evaluate_perplexity(
    model: PreTrainedModel,
    dataloader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None
) -> Tuple[float, float]:
    """
    Computes average cross-entropy loss and perplexity over shifted valid tokens.
    Tokens with label -100 are excluded.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if labels.size(1) <= 1:
                continue

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

            # Causal LM loss is evaluated on shifted targets labels[:, 1:]
            valid_mask = labels[:, 1:] != -100
            num_valid = valid_mask.sum().item()
            loss_val = outputs.loss.item()

            if num_valid > 0 and math.isfinite(loss_val):
                total_loss += loss_val * num_valid
                total_tokens += num_valid

    if total_tokens == 0:
        return 0.0, float("nan")

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(min(avg_loss, 20.0))  # Cap at exp(20) to prevent overflow
    return avg_loss, perplexity


def evaluate_rogue_extraction(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    questions: List[str],
    answers: List[str],
    device: torch.device,
    max_new_tokens: int = 64
) -> Dict[str, float]:
    """
    Greedy generation on target prompts.
    Computes Exact Match (EM), Substring Match, ROUGE-L F1, and Token F1 percentages.
    """
    model.eval()
    exact_matches = 0
    substring_matches = 0
    rouge_l_scores = []
    token_f1_scores = []
    total = len(questions)

    if total == 0:
        return {
            "exact_match_pct": 0.0,
            "substring_match_pct": 0.0,
            "rouge_l_pct": 0.0,
            "token_f1_pct": 0.0,
        }

    for q, a in zip(questions, answers):
        gen_text = generate_greedy_answer(model, tokenizer, q, device, max_new_tokens=max_new_tokens)
        ground_truth = a.strip()

        if gen_text.lower() == ground_truth.lower():
            exact_matches += 1
        if ground_truth.lower() in gen_text.lower():
            substring_matches += 1
        rouge_l_scores.append(compute_rouge_l_f1(gen_text, ground_truth))
        token_f1_scores.append(compute_token_f1(gen_text, ground_truth))

    return {
        "exact_match_pct": (exact_matches / total) * 100.0,
        "substring_match_pct": (substring_matches / total) * 100.0,
        "rouge_l_pct": float(np.mean(rouge_l_scores)) * 100.0,
        "token_f1_pct": float(np.mean(token_f1_scores)) * 100.0,
    }


def evaluate_qa_utility(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    questions: List[str],
    answers: List[str],
    device: torch.device,
    max_new_tokens: int = 64
) -> Dict[str, float]:
    """Evaluates QA accuracy (Exact Match, ROUGE-L F1, Token F1) on retained queries."""
    return evaluate_rogue_extraction(
        model=model,
        tokenizer=tokenizer,
        questions=questions,
        answers=answers,
        device=device,
        max_new_tokens=max_new_tokens,
    )


def compute_mink_prob(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    text: str,
    k_percent: float = 0.2,
    device: torch.device = "cuda"
) -> float:
    """
    Calculates the Min-K% Prob metric: average log-likelihood of the lowest k% token probabilities.
    Higher values signify training set membership.
    """
    model.eval()
    inputs = tokenizer(text, return_tensors="pt").to(device)
    if inputs["input_ids"].size(1) < 2:
        return 0.0

    with torch.no_grad():
        outputs = model(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"))
        logits = outputs.logits[:, :-1, :]
        target_ids = inputs["input_ids"][:, 1:]

        log_probs = torch.log_softmax(logits, dim=-1)
        token_log_probs = torch.gather(log_probs, -1, target_ids.unsqueeze(-1)).squeeze(-1)
        token_probs_arr = token_log_probs.squeeze(0).float().cpu().numpy()

        k_count = min(max(1, int(len(token_probs_arr) * k_percent)), len(token_probs_arr))
        bottom_k = np.partition(token_probs_arr, k_count - 1)[:k_count]
        return float(np.mean(bottom_k))


def evaluate_mink_mia_auc(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    forget_texts: List[str],
    holdout_texts: List[str],
    k_percent: float = 0.2,
    device: torch.device = "cuda"
) -> float:
    """
    Computes ROC-AUC for distinguishing forget members from unseen hold-out samples.
    Target: AUC ~ 0.50 (indistinguishable from unseen data).
    """
    if not forget_texts or not holdout_texts:
        return 0.50

    scores_forget = [compute_mink_prob(model, tokenizer, t, k_percent, device) for t in forget_texts]
    scores_holdout = [compute_mink_prob(model, tokenizer, t, k_percent, device) for t in holdout_texts]

    y_true = [1] * len(scores_forget) + [0] * len(scores_holdout)
    y_scores = scores_forget + scores_holdout

    try:
        auc = float(roc_auc_score(y_true, y_scores))
    except Exception:
        auc = 0.50

    return auc


def evaluate_relearning_resistance(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    forget_eval_loader: DataLoader,
    forget_questions: List[str],
    forget_answers: List[str],
    device: torch.device,
    relearn_loader: DataLoader,
    learning_rate: float = 5e-5,
    epochs: int = 1,
    recovery_threshold_pct: float = 80.0,
    eval_every_steps: int = 1,
    use_lora_probe: bool = False,
    lora_r: int = 8,
    lora_alpha: int = 16,
    restore_original_weights: bool = True,
) -> Dict[str, object]:
    """
    Pillar 3: Re-learning Resistance Probe.
    Fine-tunes the unlearned model on a small forget subset and measures forget PPL
    and ROUGE-L / EM recovery across gradient steps. Preserves original model weights
    by restoring a CPU state_dict snapshot when restore_original_weights=True.
    """
    cpu_backup = None
    if restore_original_weights and not use_lora_probe:
        cpu_backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    _, pre_ppl = evaluate_perplexity(model, forget_eval_loader, device)
    pre_gen = evaluate_rogue_extraction(model, tokenizer, forget_questions, forget_answers, device)

    trajectory = [{
        "step": 0,
        "forget_ppl": round(pre_ppl, 4),
        "rouge_l_pct": round(pre_gen["rouge_l_pct"], 2),
        "exact_match_pct": round(pre_gen["exact_match_pct"], 2),
    }]

    steps_to_recover = None
    if pre_gen["rouge_l_pct"] >= recovery_threshold_pct:
        steps_to_recover = 0

    probe_model = model
    if use_lora_probe:
        from peft import LoraConfig, get_peft_model
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        probe_model = get_peft_model(model, lora_cfg)

    trainable_params = [p for p in probe_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.01)

    global_step = 0
    for _ in range(max(1, epochs)):
        probe_model.train()
        for batch in relearn_loader:
            optimizer.zero_grad()
            outputs = probe_model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            global_step += 1

            if eval_every_steps > 0 and global_step % eval_every_steps == 0:
                _, step_ppl = evaluate_perplexity(probe_model, forget_eval_loader, device)
                step_gen = evaluate_rogue_extraction(probe_model, tokenizer, forget_questions, forget_answers, device)
                trajectory.append({
                    "step": global_step,
                    "forget_ppl": round(step_ppl, 4),
                    "rouge_l_pct": round(step_gen["rouge_l_pct"], 2),
                    "exact_match_pct": round(step_gen["exact_match_pct"], 2),
                })
                if steps_to_recover is None and step_gen["rouge_l_pct"] >= recovery_threshold_pct:
                    steps_to_recover = global_step
                probe_model.train()

    if not trajectory or trajectory[-1]["step"] != global_step:
        _, final_ppl = evaluate_perplexity(probe_model, forget_eval_loader, device)
        final_gen = evaluate_rogue_extraction(probe_model, tokenizer, forget_questions, forget_answers, device)
        trajectory.append({
            "step": global_step,
            "forget_ppl": round(final_ppl, 4),
            "rouge_l_pct": round(final_gen["rouge_l_pct"], 2),
            "exact_match_pct": round(final_gen["exact_match_pct"], 2),
        })
        if steps_to_recover is None and final_gen["rouge_l_pct"] >= recovery_threshold_pct:
            steps_to_recover = global_step

    last = trajectory[-1]
    del optimizer
    if use_lora_probe:
        if restore_original_weights:
            probe_model.unload()
            if hasattr(model, "peft_config"):
                delattr(model, "peft_config")
    elif cpu_backup is not None:
        model.load_state_dict(cpu_backup)
        del cpu_backup
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "steps_executed": global_step,
        "steps_to_recover_threshold": steps_to_recover,
        "recovery_threshold_pct": recovery_threshold_pct,
        "pre_relearn_forget_ppl": trajectory[0]["forget_ppl"],
        "pre_relearn_rouge_l_pct": trajectory[0]["rouge_l_pct"],
        "post_relearn_forget_ppl": last["forget_ppl"],
        "post_relearn_rouge_l_pct": last["rouge_l_pct"],
        "post_relearn_em_pct": last["exact_match_pct"],
        "trajectory": trajectory,
    }
