---
name: sar-and-mmp
description: >-
  Project-specific SAR modeling (XGBoost GPU/CPU-fallback & Chemprop v2 MPNN with
  Murcko scaffold cross-validation, ensemble epistemic uncertainty, and Tanimoto
  applicability domain), Matched Molecular Pair analysis (rdMMPA), R-group
  decomposition (rdRGroupDecomposition), Butina/MaxMin diversity picking, and
  Shoichet colloidal aggregator alerts.
allowed_tools:
  - train_sar_model
  - predict_sar_model
  - mmp_analyze
  - rgroup_decompose
  - select_diverse_compounds
  - molecule_gates
---

# Project SAR Modeling, MMP Analysis & Diversity Selection

## Workflow

1. **Extract interpretable SAR rules (`mmp_analyze`, `rgroup_decompose`)**:
   - Use `mmp_analyze` on labeled hit/lead series to surface statistically backed Matched Molecular Pair transforms (`LHS >> RHS`, mean/median Δactivity) and single-point **activity cliffs** (`|Δ| >= 1.5`).
   - Use `rgroup_decompose` (auto-MCS or explicit `core_smarts`) to tabulate `Core`, `R1`, `R2`, ... substituent potency rankings.

2. **Train leakage-free project SAR models (`train_sar_model` -> `predict_sar_model`)**:
   - Uses **Bemis-Murcko scaffold CV** so performance reflects true scaffold generalization (never random-split leakage).
   - Supports `model_type="xgboost"` (Morgan ECFP4 + 2D RDKit descriptors, GPU `hist` with automatic CPU fallback) and `model_type="chemprop"` (Chemprop v2 PyTorch MPNN).
   - `predict_sar_model` reports **epistemic uncertainty (`epistemic_std`)** across fold models and flags **out-of-domain (`out_of_domain=true`)** molecules (`max_train_tanimoto < 0.35`).

3. **Pick diverse, non-aggregating assay batches (`select_diverse_compounds`)**:
   - Runs Shoichet colloidal aggregator alerts (`exclude_high_risk_aggregators=True`) followed by `maxmin` (optionally seeded with known actives) or `butina` clustering to maximize chemical diversity per synthesis/assay slot.
