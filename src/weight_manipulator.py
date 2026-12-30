"""
src/weight_manipulator.py
Executes surgical masked task vector subtraction and in-place weight folding.
"""

from typing import Dict, Optional
import torch
from transformers import PreTrainedModel
from peft import PeftModel


def _resolve_lora_scale(
    lora_model: PeftModel,
    adapter_name: str,
    alpha: Optional[float],
    r: Optional[int],
) -> float:
    """Resolve LoRA scaling factor (alpha / r) from explicit args or PeftModel config."""
    if alpha is not None and r is not None:
        return float(alpha) / float(r)
    peft_cfg = getattr(lora_model, "peft_config", {}).get(adapter_name)
    if peft_cfg is not None:
        resolved_alpha = float(alpha if alpha is not None else peft_cfg.lora_alpha)
        resolved_r = float(r if r is not None else peft_cfg.r)
        return resolved_alpha / resolved_r
    raise ValueError(f"Could not infer LoRA alpha/r for adapter '{adapter_name}'; pass alpha and r explicitly.")


def _strip_peft_prefix(module_name: str) -> str:
    """Strip PEFT wrapper prefixes to map back to the underlying base model module name."""
    clean_name = module_name
    for prefix in ("base_model.model.", "base_model."):
        if clean_name.startswith(prefix):
            clean_name = clean_name[len(prefix):]
    return clean_name


def extract_lora_layers(lora_model: PeftModel) -> Dict[str, dict]:
    """
    Extract detached LoRA (A, B) weights, scaling, and mask keys mapped by clean target module name.
    """
    lora_layers = {}
    for name, mod in lora_model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            adapter_name = "default" if "default" in mod.lora_A else list(mod.lora_A.keys())[0]
            clean_name = _strip_peft_prefix(name)
            scale = mod.scaling[adapter_name] if hasattr(mod, "scaling") and adapter_name in mod.scaling else _resolve_lora_scale(lora_model, adapter_name, None, None)
            lora_layers[clean_name] = {
                "A": mod.lora_A[adapter_name].weight.detach().clone(),
                "B": mod.lora_B[adapter_name].weight.detach().clone(),
                "key_a": f"{name}.lora_A.{adapter_name}.weight",
                "key_b": f"{name}.lora_B.{adapter_name}.weight",
                "scale": float(scale),
            }
    return lora_layers


def apply_masked_layers_to_target(
    target_model: PreTrainedModel,
    lora_layers: Dict[str, dict],
    masks: Optional[Dict[str, torch.Tensor]] = None,
    lambda_neg: float = 1.0,
    scale_override: Optional[float] = None,
    add: bool = False,
) -> int:
    """
    Apply masked low-rank deltas (or unmasked deltas when masks is None) to target_model in-place.
    - add=False (task vector subtraction): W_u = W_0 - lambda * scale * [ (M_B ⊙ B) · (M_A ⊙ A) ]
    - add=True  (unlearning NPO adapter) : W_u = W_0 + lambda * scale * [ (M_B ⊙ B) · (M_A ⊙ A) ]
    """
    target_modules = dict(target_model.named_modules())
    negated_count = 0
    missing_mask_keys = 0

    with torch.no_grad():
        for clean_name, info in lora_layers.items():
            if clean_name not in target_modules or not hasattr(target_modules[clean_name], "weight"):
                continue

            A = info["A"]
            B = info["B"]
            if masks is None:
                A_masked = A
                B_masked = B
            else:
                if info["key_a"] not in masks or info["key_b"] not in masks:
                    missing_mask_keys += 1
                M_A = masks.get(info["key_a"], torch.ones_like(A)).to(device=A.device, dtype=A.dtype)
                M_B = masks.get(info["key_b"], torch.ones_like(B)).to(device=B.device, dtype=B.dtype)
                A_masked = M_A * A
                B_masked = M_B * B

            scale = float(scale_override) if scale_override is not None else float(info["scale"])
            delta_W = scale * torch.matmul(B_masked, A_masked)

            target_weight = target_modules[clean_name].weight
            delta_W_converted = delta_W.to(device=target_weight.device, dtype=target_weight.dtype)
            if add:
                target_weight.data.add_(lambda_neg * delta_W_converted)
            else:
                target_weight.data.sub_(lambda_neg * delta_W_converted)
            negated_count += 1

    if missing_mask_keys > 0:
        print(f"[SM-TVS Warning] {missing_mask_keys} layer(s) lacked saliency masks and defaulted to M=1.")
    return negated_count


def subtract_masked_lora_from_target(
    target_model: PreTrainedModel,
    lora_model: PeftModel,
    masks: Optional[Dict[str, torch.Tensor]],
    lambda_neg: float = 1.0,
    alpha: Optional[float] = None,
    r: Optional[int] = None,
    add: bool = False,
) -> PreTrainedModel:
    """
    Directly applies the masked (or unmasked if masks is None) LoRA task vector to a target model:
    - add=False: W_target = W_target - lambda_neg * (alpha / r) * [ (M_B ⊙ B) · (M_A ⊙ A) ]
    - add=True : W_target = W_target + lambda_neg * (alpha / r) * [ (M_B ⊙ B) · (M_A ⊙ A) ]
    """
    lora_layers = extract_lora_layers(lora_model)
    scale_override = (float(alpha) / float(r)) if (alpha is not None and r is not None) else None
    negated_count = apply_masked_layers_to_target(
        target_model=target_model,
        lora_layers=lora_layers,
        masks=masks,
        lambda_neg=lambda_neg,
        scale_override=scale_override,
        add=add,
    )
    verb = "added" if add else "subtracted"
    print(f"[SM-TVS] Successfully {verb} task vectors across {negated_count} target projection layers.")
    return target_model


def fold_masked_lora_into_base(
    base_model: PreTrainedModel,
    lora_model: PeftModel,
    masks: Optional[Dict[str, torch.Tensor]],
    lambda_neg: float = 1.0,
    alpha: float = 16.0,
    r: int = 8,
    add: bool = False,
) -> PreTrainedModel:
    """
    Synthesizes the masked low-rank task vector update and folds it directly into base weights.
    - add=False (task vector subtraction): W_u = W_0 - lambda * (alpha / r) * [ (M_B ⊙ B) · (M_A ⊙ A) ]
    - add=True  (unlearning NPO adapter) : W_u = W_0 + lambda * (alpha / r) * [ (M_B ⊙ B) · (M_A ⊙ A) ]
    Unloads the LoRA adapter, returning the finalized unlearned base model.
    """
    scale = alpha / r
    negated_count = 0
    missing_mask_keys = 0

    with torch.no_grad():
        for name, mod in lora_model.named_modules():
            # Check if this module is a LoRA linear layer
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "base_layer"):
                adapter_name = "default" if "default" in mod.lora_A else list(mod.lora_A.keys())[0]
                A = mod.lora_A[adapter_name].weight  # shape: (r, d_in)
                B = mod.lora_B[adapter_name].weight  # shape: (d_out, r)

                if masks is None:
                    A_masked = A
                    B_masked = B
                else:
                    key_a = f"{name}.lora_A.{adapter_name}.weight"
                    key_b = f"{name}.lora_B.{adapter_name}.weight"
                    if key_a not in masks or key_b not in masks:
                        missing_mask_keys += 1

                    # Look up saliency gating masks
                    M_A = masks.get(key_a, torch.ones_like(A)).to(device=A.device, dtype=A.dtype)
                    M_B = masks.get(key_b, torch.ones_like(B)).to(device=B.device, dtype=B.dtype)

                    # Apply element-wise gating
                    A_masked = M_A * A
                    B_masked = M_B * B

                # Calculate low-rank task update matrix (d_out, d_in)
                delta_W = scale * torch.matmul(B_masked, A_masked)

                # Fold in-place into base weight matrix
                base_weight = mod.base_layer.weight
                delta_W_converted = delta_W.to(device=base_weight.device, dtype=base_weight.dtype)
                if add:
                    base_weight.data.add_(lambda_neg * delta_W_converted)
                else:
                    base_weight.data.sub_(lambda_neg * delta_W_converted)
                negated_count += 1

    if missing_mask_keys > 0:
        print(f"[SM-TVS Warning] {missing_mask_keys} layer(s) lacked saliency masks and defaulted to M=1.")
    verb = "added" if add else "subtracted"
    print(f"[SM-TVS] Successfully {verb} masked task vectors across {negated_count} projection layers.")

    # Unload LoRA adapter, returning the pure base model with permanently updated weights
    unlearned_model = lora_model.unload()
    if hasattr(unlearned_model, "peft_config"):
        delattr(unlearned_model, "peft_config")
    return unlearned_model
