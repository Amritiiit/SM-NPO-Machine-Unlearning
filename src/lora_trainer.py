"""
src/lora_trainer.py
Trains a low-rank LoRA adapter exclusively on the target forget split D_f.
"""

import math
from typing import Optional
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, PeftModel


def create_forget_adapter(
    base_model: PreTrainedModel,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: Optional[list] = None
) -> PeftModel:
    """
    Attaches a LoRA adapter to the target projection layers of the base model.
    Base weights are automatically frozen by PEFT.
    """
    if target_modules is None:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )

    peft_model = get_peft_model(base_model, lora_config)
    peft_model.print_trainable_parameters()
    return peft_model


def train_forget_adapter(
    peft_model: PeftModel,
    dataloader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    learning_rate: float = 2e-4,
    weight_decay: float = 0.01,
    gradient_accumulation_steps: int = 1,
    warmup_ratio: float = 0.1
) -> PeftModel:
    """
    Fine-tunes the LoRA adapter on the forget split D_f.
    """
    peft_model.train()
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=weight_decay
    )

    num_batches = len(dataloader)
    grad_accum = max(1, int(gradient_accumulation_steps))
    steps_per_epoch = max(1, math.ceil(num_batches / grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 1 else 0
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    print(f"\n[LoRA Training] Starting training: {epochs} epochs, {total_steps} steps...")

    global_step = 0
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            window_start = (step // grad_accum) * grad_accum
            actual_accum = min(grad_accum, num_batches - window_start)

            outputs = peft_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss / actual_accum
            loss.backward()

            epoch_loss += outputs.loss.item()

            if (step + 1) % grad_accum == 0 or (step + 1) == num_batches:
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

        avg_loss = epoch_loss / max(1, num_batches)
        print(f"  --> Epoch {epoch}/{epochs} | Avg Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

    peft_model.eval()
    print("[LoRA Training] Training complete!\n")
    return peft_model


def train_npo_unlearning_adapter(
    peft_model: PeftModel,
    dataloader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    gradient_accumulation_steps: int = 1,
    warmup_ratio: float = 0.1,
    beta: float = 0.5,
) -> PeftModel:
    """
    Trains a bounded Negative Preference Optimization (NPO) unlearning LoRA adapter
    directly on the deployed memorized model without needing any pre-forget checkpoint.
    Uses peft_model.disable_adapter() as the frozen reference distribution pi_ref.

    Token-level bounded NPO loss (minimized over completion tokens):
        delta_t = ce_ref_t - ce_cur_t = log pi_theta(y_t|x,y_<t) - log pi_ref(y_t|x,y_<t)
        L_NPO   = (2 / beta) * mean_t[ softplus(beta * delta_t) ]

    The learned adapter delta_W = (alpha/r) * (B @ A) points directly in the
    forgetting direction and should be ADDED (with saliency mask M) to target weights.
    """
    peft_model.train()
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)

    num_batches = len(dataloader)
    grad_accum = max(1, int(gradient_accumulation_steps))
    steps_per_epoch = max(1, math.ceil(num_batches / grad_accum))
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 1 else 0
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    print(f"\n[NPO-LoRA Unlearning] Starting training: {epochs} epochs, {total_steps} steps, beta={beta}, lr={learning_rate:.1e}...")

    for epoch in range(1, epochs + 1):
        epoch_npo = 0.0
        epoch_ce_cur = 0.0
        epoch_ce_ref = 0.0
        valid_batches = 0
        optimizer.zero_grad()

        for step, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if labels.size(1) <= 1:
                continue
            shift_labels = labels[:, 1:].contiguous()
            valid_mask = shift_labels != -100
            if not valid_mask.any():
                continue

            # Frozen reference forward pass on the deployed memorized model itself (zero extra VRAM)
            with torch.no_grad(), peft_model.disable_adapter():
                peft_model.eval()
                ref_logits = peft_model(input_ids=input_ids, attention_mask=attention_mask).logits
                ref_shift = ref_logits[:, :-1, :].contiguous()
                ce_ref = F.cross_entropy(
                    ref_shift.view(-1, ref_shift.size(-1)).float(),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="none",
                )

            peft_model.train()
            cur_logits = peft_model(input_ids=input_ids, attention_mask=attention_mask).logits
            cur_shift = cur_logits[:, :-1, :].contiguous()
            ce_cur = F.cross_entropy(
                cur_shift.view(-1, cur_shift.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            )

            flat_mask = valid_mask.view(-1)
            delta = ce_ref[flat_mask] - ce_cur[flat_mask]
            npo_loss = (2.0 / beta) * F.softplus(beta * delta).mean()

            window_start = (step // grad_accum) * grad_accum
            actual_accum = min(grad_accum, num_batches - window_start)
            (npo_loss / actual_accum).backward()

            epoch_npo += npo_loss.item()
            epoch_ce_cur += ce_cur[flat_mask].mean().item()
            epoch_ce_ref += ce_ref[flat_mask].mean().item()
            valid_batches += 1

            if (step + 1) % grad_accum == 0 or (step + 1) == num_batches:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        denom = max(1, valid_batches)
        print(
            f"  --> Epoch {epoch}/{epochs} | NPO Loss: {epoch_npo / denom:.4f} | "
            f"Forget CE: {epoch_ce_ref / denom:.4f} -> {epoch_ce_cur / denom:.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )

    peft_model.eval()
    print("[NPO-LoRA Unlearning] Training complete!\n")
    return peft_model
