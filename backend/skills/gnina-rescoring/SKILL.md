---
name: gnina-rescoring
description: >-
  GNINA 3D CNN pose rescoring, local gradient refinement, and multi-conformer or
  crystallographic altloc ensemble docking. Use when Vina/Vinardo docking hits
  need higher early-enrichment ranking (CNN_VS = CNNscore * CNNaffinity), pose
  confidence & epistemic variance (CNNvariance), or when binding-site side chains
  have alternate locations (altlocs A/B) or induced-fit flexibility across crystal
  structures or MD snapshots.
allowed_tools:
  - gnina_rescore
  - ensemble_dock
  - dock_library
  - vina_dock
  - job_status
  - job_cancel
---

# GNINA CNN Rescoring & Ensemble Docking

## When to Use

1. **Post-docking triage (`gnina_rescore`)**: After `vina_dock` or `dock_library`, Vina's empirical energy often fails to distinguish native-like poses from high-MW decoys. Run `gnina_rescore(receptor_ref=..., poses_ref=...)` to obtain:
   - `CNNscore` ∈ [0, 1]: probability the pose is within 2 Å RMSD of native. Prioritize poses with `CNNscore >= 0.5`.
   - `CNNaffinity`: predicted binding affinity in pKd/pKi units (higher is tighter).
   - `CNN_VS = CNNscore * CNNaffinity`: primary virtual-screening ranking metric (jointly rewards pose fidelity and affinity).
   - `CNNvariance`: variance across the GNINA CNN model ensemble; high variance indicates out-of-domain chemistry or ambiguous pose geometry.
   - Set `minimize=True` when refining docked poses from rigid receptors or cross-docked templates before CNN scoring.

2. **Pocket flexibility & crystallographic altlocs (`ensemble_dock`)**:
   - Many high-resolution X-ray pockets contain dual-conformation side chains (altloc `A`/`B`, e.g., gating leucines or prolines). Passing a single `receptor_ref` with `auto_altlocs=True` extracts each pocket altloc into its own clean receptor conformer automatically.
   - Alternatively, pass `receptor_refs=[ref1, ref2, ...]` from multiple holo/apo PDB structures or MD trajectory snapshots.
   - Use `aggregation="boltzmann"` (300 K Boltzmann free-energy weighting) to reward ligands that fit low-energy conformations without overfitting one rare snapshot, or `aggregation="max"` to capture induced-fit specialists.
   - When `GNINA_SERVICE_URL` is configured, `rescore_gnina=True` automatically rescores every docked pose per conformer and aggregates `CNN_VS` alongside affinity.

## Interpreting Results & Next Steps

- Both `gnina_rescore` and `ensemble_dock` automatically record `cnn_score`, `cnn_affinity`, `cnn_vs`, and `cnn_variance` into the session Candidate Ledger (`query_candidates(score="cnn_vs")`).
- For paralog selectivity, run `ensemble_dock` against both on-target and off-target ensembles, then compare `ΔCNN_VS` and `ΔE_Boltzmann` across matching ligands.
