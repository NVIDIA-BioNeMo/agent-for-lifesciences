---
name: DEL Informatics (Linker Curation, Synthon SAR, & PU-Bagged ML)
description: Curate DNA-Encoded Library (DEL) selection tables by cleaving DNA-attachment linkers and aggregating read counts (del_curate), decompose enriched hits into BRICS monosynthons and disynthon pairs with Fisher/FDR statistics, and train scaffold-validated PU-bagged ML ensembles with epistemic uncertainty and counter-target selectivity scoring (del_analyze).
allowed_tools:
  - del_curate
  - del_analyze
  - molecule_gates
  - dock_library
  - job_status
  - job_cancel
  - python_execute
---

# DNA-Encoded Library (DEL) Informatics Workflow

DNA-Encoded Library selection outputs are **Positive-Unlabeled (PU)** data with high sequencing noise, on-DNA linker artifacts, and combinatorial synthon structure. Never treat low-read DEL compounds as confirmed negatives or dock raw on-DNA SMILES with dangling linkers.

## 1. Curate On-DNA Structures First (`del_curate`)

Before running SAR, gating, or docking on a raw DEL CSV:
- Call `del_curate(library_ref='csv_...')` to detect and cleave common DNA-attachment handles (PEG-amide, propargyl-amide, click triazole, azido/alkynyl handles, dummy attachment atoms, or custom `linker_smarts`).
- Keep `cap_with_methyl=True` (default) so cleaved attachment bonds become realistic off-DNA `-CH3` caps rather than exposed radicals or unrepresentative unsubstituted amines/acids.
- Keep `dedup=True` (default) to canonicalize off-DNA SMILES and sum read counts across duplicate library encodings.

## 2. Synthon Enrichment & PU-Bagged ML (`del_analyze`)

Run `del_analyze(library_ref='<curated_csv_ref>', target_count_column=...)`:
- **Pass `counter_count_column`** whenever paralog or off-target selection counts exist — this trains an additional selectivity PU ensemble (`selectivity_score` ± `selectivity_uncertainty`) alongside the on-target model.
- **Pass `matrix_count_column`** when bead/matrix-only control counts exist to filter non-specific matrix binders.
- **Inspect BRICS monosynthons & disynthons first:** look for low Benjamini-Hochberg FDR `q_value` (< 0.05) and high `enrichment_ratio` (> 2.0x). Disynthon pairs with strong enrichment identify genuine synergistic building-block combinations rather than single-synthon noise.
- **Verify scaffold-split CV (`roc_auc`, `pr_auc`, `ef_5pct`)** before trusting ML rankings on novel off-DNA scaffolds, and prioritize candidates with high `pu_score` (or `selectivity_score`) **and** low `pu_uncertainty`.

## 3. Off-DNA Confirmation Pipeline

1. **Gate survivors** with `molecule_gates` (applying any programme `forbidden_smarts` / `required_smarts` and drug-likeness thresholds).
2. **Dock & validate** top diverse scaffolds with `dock_library` (hydrated AD4 or Vina + PoseBusters validation).
3. **Inspect `ranked_ref` / `synthons_ref`** in `python_execute` via `aevom.load_df(ref)` for custom scaffold-diversity picking.
