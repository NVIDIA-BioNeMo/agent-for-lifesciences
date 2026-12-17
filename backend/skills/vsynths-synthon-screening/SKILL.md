---
name: vsynths-synthon-screening
description: >-
  Open Apache-2.0 RDKit V-SYNTHES 3-stage hierarchical synthon screening over open
  building blocks (CC BY 4.0 NCI SAVI-2020, ZINC BB-Now, built-in open seed catalog,
  or user SDFs — zero Enamine products): Stage 1 MEL capping & docking, Stage 2
  45-degree cone exit-vector clearance & pocket burial triage, Stage 3 2-component
  SMIRKS enumeration with forbidden_smarts & molecule_gates, docking & GNINA rescoring.
allowed_tools:
  - synthon_screen
  - job_status
  - gnina_rescore
  - espsim_score
  - molecule_gates
---

# Open RDKit V-SYNTHES Hierarchical Synthon Screening

## Workflow

1. **Choose target pocket & open reaction chemistry**:
   - Provide `receptor_ref` + pocket box (`center_x/y/z`, `size_x/y/z`).
   - Select from 6 open med-chem 2-component reactions: `amide_coupling`, `sulfonamide_coupling`, `suzuki_coupling`, `reductive_amination`, `snar_heteroaryl`, `urea_formation`.
   - Optionally supply `building_blocks_ref` (custom CSV/SMILES/JSON open building blocks) or use the mounted CC BY 4.0 SAVI / ZINC BB-Now / built-in open seed set. Enamine catalogs are strictly excluded.

2. **Run 3-stage hierarchical screening (`synthon_screen`)**:
   - **Stage 1**: Caps synthons at their reactive handle to create Minimal Enumeration Library (MEL) fragments and docks them into the pocket.
   - **Stage 2**: Triages docked MEL poses using `fragment_link`'s calibrated 45° cone `free_depth` (>= 3.5 Å) and `burial` (>= 0.15) geometry — discarding synthons whose attachment handle points into a protein wall or bulk solvent.
   - **Stage 3**: Enumerates 2-component SMIRKS products from surviving synthons × complementary partner blocks, enforces `forbidden_smarts`, `required_smarts`, and `molecule_gates` (MW/LogP/QED/PAINS/Brenk), docks full products, and automatically rescores with GNINA (`CNN_VS`) when available.
