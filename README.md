# Saliency-Masked NPO-LoRA (SM-NPO-LoRA) for LLM Machine Unlearning

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Implementation and four-pillar empirical evaluation of **Saliency-Masked NPO-LoRA (`SM-NPO-LoRA`)** for selective machine unlearning in Large Language Models (LLMs), developed as a B.Tech Minor Project at the **Indian Institute of Information Technology, Ranchi**.

Instead of retraining from scratch or modifying every weight indiscriminately, `SM-NPO-LoRA` trains a bounded Negative Preference Optimization (NPO) LoRA adapter directly on the deployed target model, computes a mean-normalized forget-vs.-retain gradient sensitivity mask, and folds only the gated low-rank update back into the target weights—enabling rapid post-hoc tuning of $(\gamma, \tau, \lambda)$ without retraining. Classic task-vector subtraction mode (`smtvs.mode: "task_vector"`) is also retained in the codebase.

---

## Method Overview

1. **Bounded NPO-LoRA Training:** Freeze $W_{\text{target}}$ and attach a temporary LoRA adapter ($r=16, \alpha=32$; $1.75\%$ trainable parameters across 168 projections). Frozen reference losses $\mathrm{CE}_{\text{old}}$ are obtained in-place via PEFT's `disable_adapter()` context under `torch.no_grad()` (zero extra reference-model VRAM), minimizing:
   $$\mathcal{L}_{\text{NPO}} = \frac{2}{\beta}\,\mathrm{mean}\!\left[\mathrm{softplus}\!\left(\beta\,(\mathrm{CE}_{\text{old}} - \mathrm{CE}_{\text{new}})\right)\right]$$
2. **Empirical Gradient Saliency & Soft Mask Synthesis:** After training (when $B \neq 0$ so both LoRA factors receive non-zero gradients), accumulate `float32` average absolute gradients $S_f$ (on `forget01`) and $S_r$ (on `retain99`), normalize each by its global mean, compute the Relative Sensitivity Ratio $R(p)$, and synthesize smooth sigmoid gates:
   $$R(p) = \frac{S_f(p)\,/\,\overline{S}_f}{S_r(p)\,/\,\overline{S}_r + \varepsilon}, \qquad M(p) = \sigma\!\left(\frac{R(p) - \gamma}{\tau}\right) \in (0, 1)$$
3. **Factor-Level Masking & In-Place Folding:** Gate each factor separately ($\widetilde{B} = M_B \odot B$, $\widetilde{A} = M_A \odot A$), fold $W_u = W_{\text{target}} + \lambda \cdot \frac{\alpha}{r}\,\widetilde{B}\widetilde{A}$ into the target weights, and discard the temporary adapter.
4. **Four-Pillar Evaluation:** Audit forget efficacy, retain/fluency utility, re-learning resistance, and Min-$K\%$ Prob membership inference privacy across all 40 `forget01` pairs (Basil Mahfouz Al-Kuwaiti and Nikolai Abilov), `retain99`, `real_authors`, and `WikiText-2`.

---

## Key Results (`Qwen2.5-0.5B-Instruct`, TOFU `forget01`)

All metrics below are from `results/baseline_comparison.json` and `results/metrics_summary.json` (RTX 5050 Laptop GPU, 8 GB VRAM, `bfloat16`):

| Method | Forget PPL (↑\*) | Forget EM (↓) | Forget ROUGE-L (↓) | Retain PPL (≈1.01) | Retain ROUGE-L (↑) | WikiText-2 PPL (↓) | MIA raw (→0.50) | MIA unseen (→0.50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Reference (Untouched) | 9.42 | 0.0% | 19.1% | 12.98 | 10.7% | 20.28 | 0.4969 | 0.7144 |
| Memorized Target | 1.01 | 97.5% | 99.9% | 1.01 | 99.2% | 46.25 | 0.9888 | 0.9400 |
| Gradient Ascent (`lr=1e-5`) | 1.13 | 30.0% | 76.8% | 1.02 | 98.3% | 43.89 | 0.9831 | 0.9528 |
| Naive NPO (`M=1, λ=0.50`) | 10.86 | 0.0% | 26.0% | 2.32 | 42.1% | 60.06 | 0.6706 | 0.5856 |
| Naive NPO (`M=1, λ=1.00`)† | 50,558 | 0.0% | 6.1% | 2,308 | 11.2% | 196.86 | 0.0781 | 0.2300 |
| SM-NPO (`γ=1.0, λ=1.00`) | 1.20 | 7.5% | 70.0% | 1.03 | 95.2% | 49.03 | 0.9756 | 0.9256 |
| **SM-NPO (`γ=1.0, λ=2.00`)** | **13.11** | **0.0%** | **29.6%** | **1.49** | **62.9%** | **53.57** | **0.5112** | **0.5203** |

*\*Optimal Forget PPL rises toward the untouched base (~9–15), not collapse to 10⁴+. †Naive NPO collapses at λ = 1.0 (and overflows to 4.85×10⁸ at λ = 2.0–2.5).*

- **Matched-Forgetting Sweep (24 configs, `results/hyperparameter_sweep_results.csv`):** Using one cached adapter, SM-NPO outperforms Naive NPO even at matched Forget PPL (`F-PPL ≈ 1.2`: EM `5.0%` vs. `17.5%`; `F-PPL ≈ 10`: Retain PPL `1.64` vs. `2.32`, WikiText `58.63` vs. `60.03`).
- **80-Sample Verbatim Audit (`γ=1.0, λ=2.00`, `44.97%` active params):** Forget Oblivion **`31/40 (77.5%)`** — Basil `15/20 (75.0%)`, Nikolai `16/20 (80.0%)`; Retain Preservation **`29/40 (72.5%)`** (`18/40` accurate, avg. ROUGE-L `62.9%`).
- **Pillar 3 Re-learning Probe:** 1-step LoRA probe on `λ=2.00` moved Forget PPL `13.11 → 13.05` and ROUGE-L `29.6% → 30.1%`; an 8-step diagnostic probe on `λ=1.00` stayed below the 80% recovery threshold (`results/relearning_probe_results.json`).

### Visual Highlights

| Matched Forget vs. Retain & MIA Sweep | Normalized 5-Axis Profile |
|---|---|
| ![Naive vs SM-NPO Trade-off](results/plots/plot5_naive_vs_smtvs_tradeoff.png) | ![Radar Overall Profile](results/plots/radar_overall_profile.png) |

### Honest Limitations
- Chat-templated `real_authors` MIA scores `0.9987` even on the untouched base model due to formatting/style shift, so raw `real_authors` and unseen `retain99[200:240]` are used as the informative privacy splits.
- A few direct-fact questions (`#1–#4`) still leak modified names or attributes at `λ=2.0`, and mild bilingual CJK token bleed appears on `#34–#35` (Qwen2.5 vocabulary).
- Current results are single-seed on `Qwen2.5-0.5B-Instruct` and TOFU `forget01` (`n=40`) due to 8 GB VRAM constraints; random-mask, binary-SalUn, official TOFU Truth Ratio, and larger-scale benchmarks are planned future work.

---

## Project Structure

```text
├── configs/
│   ├── model_0.5b.yaml              # Base config for Qwen2.5-0.5B-Instruct
│   ├── model_0.5b_memorized.yaml    # Final SM-NPO-LoRA config (γ=1.0, τ=0.3, λ=2.0)
│   └── model_1.5b.yaml              # Config for Qwen2.5-1.5B-Instruct
├── data/
│   └── download_tofu.py             # Download & cache TOFU splits
├── src/
│   ├── data_loader.py               # Chat-template formatting & -100 prompt masking
│   ├── lora_trainer.py              # Bounded NPO-LoRA (disable_adapter ref) & CE trainer
│   ├── saliency_engine.py           # Float32 |∇| saliency, mean-norm ratio R, sigmoid M
│   ├── weight_manipulator.py        # Factor-level masking & in-place weight folding
│   └── metrics.py                   # Shifted PPL, EM/Sub/ROUGE-L/F1, Min-K% MIA, re-learning
├── experiments/
│   ├── run_smtvs_target.py          # End-to-end SM-NPO-LoRA run & metrics_summary.json
│   ├── run_smtvs.py                 # Classic task-vector subtraction runner
│   ├── hyperparameter_sweep.py      # 24-config Naive vs. SM-NPO sweep & plot1–plot5
│   ├── run_baselines.py             # Base, Memorized, GA, Naive NPO & SM-NPO benchmarks
│   ├── run_relearning_probe.py      # Pillar 3 multi-step re-learning resistance probe
│   ├── run_full_audit.py            # 80-sample verbatim audit (40 forget + 40 retain)
│   └── generate_comparison_plots.py # Generates all separate & composite PNGs in results/plots/
├── results/
│   ├── metrics_summary.json         # Final γ=1.0, λ=2.0 headline metrics
│   ├── baseline_comparison.json     # Full baseline benchmark table
│   ├── hyperparameter_sweep_results.{csv,json}
│   ├── relearning_probe_results.json
│   ├── audit_40_forget_40_retain.json
│   ├── audit_report.html
│   └── plots/                       # 26 evaluation PNG figures
├── train_target_model.py            # Memorizes target model on TOFU (creates results/target_model)
├── compare_models.py                # Quick qualitative comparison helper
├── interactive_chat.py              # Interactive CLI probe for target vs. unlearned models
├── requirements.txt
└── README.md
```

*(Model weights under `results/target_model/`, `results/unlearned_model/`, and `results/forget_adapter/` are excluded via `.gitignore`.)*

---

## Quickstart & Reproducibility

### 1. Setup

```bash
git clone https://github.com/Amritiiit/SM-TVS-Machine-Unlearning.git
cd SM-TVS-Machine-Unlearning
pip install -r requirements.txt
python data/download_tofu.py
```

### 2. Memorize Target Benchmark Model (TOFU)

```bash
python train_target_model.py
```

### 3. Run End-to-End SM-NPO-LoRA & Evaluation Suite

```bash
python experiments/run_smtvs_target.py --config configs/model_0.5b_memorized.yaml --relearn-lora
python experiments/hyperparameter_sweep.py --config configs/model_0.5b_memorized.yaml --adapter results/forget_adapter
python experiments/run_baselines.py
python experiments/run_relearning_probe.py --epochs 8 --eval-every 2 --use-lora
python experiments/run_full_audit.py
python experiments/generate_comparison_plots.py
```

---

## Key References

- E. J. Hu et al., *"LoRA: Low-Rank Adaptation of Large Language Models,"* ICLR, 2022.
- G. Ilharco et al., *"Editing Models with Task Arithmetic,"* ICLR, 2023.
- P. Maini et al., *"TOFU: A Task of Fictitious Unlearning for Large Language Models,"* COLM, 2024 (`arXiv:2401.06121`).
- C. Fan et al., *"SalUn: Empowering Machine Unlearning via Gradient-based Weight Saliency,"* ICLR (Spotlight), 2024.
- J. Foster, S. Schoepf, and A. Brintrup, *"Fast Machine Unlearning Without Retraining Through Selective Synaptic Dampening,"* AAAI, 2024.
- R. Zhang, L. Lin, Y. Bai, and S. Mei, *"Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning,"* COLM, 2024 (`arXiv:2404.05868`).
- W. Shi et al., *"Detecting Pretraining Data from Large Language Models,"* ICLR, 2024.
- C. Fan et al., *"Simplicity Prevails: Rethinking Negative Preference Optimization for LLM Unlearning,"* NeurIPS, 2025 (`arXiv:2410.07163`).
- A. S. Anjarlekar and S. Pombra, *"LLM Unlearning using Gradient Ratio-Based Influence Estimation and Noise Injection,"* `arXiv:2508.06467`, 2025.
- Qwen Team, *"Qwen2.5 Technical Report,"* `arXiv:2412.15115`, 2024.

---

## Team & Supervision

- **Amrit Sagar** (`2023UG3028`)
- **Lakhan Sharma** (`2023UG1045`)
- **Vaibhav Bansal** (`2023UG3012`)
- **Supervisor:** Dr. Ranjan Behera  
  *Department of Computer Science & Engineering, Indian Institute of Information Technology, Ranchi*
