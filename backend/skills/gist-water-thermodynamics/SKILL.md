---
name: gist-water-thermodynamics
description: >-
  Grid Inhomogeneous Solvation Theory (GIST) pocket water thermodynamics (dE, -TdS, dG
  relative to bulk TIP3P-FB), differential paralog hydration maps (ddG = dG_on - dG_off),
  structure-aware PROPKA3 + reduce MD protonation prep, structural metal/cofactor retention,
  and ProLIF trajectory interaction & water-bridge persistence analysis.
allowed_tools:
  - md_equilibrate
  - md_simulate
  - md_gist
  - md_gist_compare
  - md_interactions
  - job_status
---

# GIST Water Thermodynamics & MD Interaction Analysis

## Workflow

1. **Equilibrate with accurate active-site chemistry (`md_equilibrate`)**:
   - Pass `parameters={"prep": {"protonation_method": "propka", "flip_sidechains": True, "keep_metals": True, "keep_pocket_waters_within_nm": 0.5, "cap_termini": True}}` for metalloproteins, kinase catalytic Asp/Glu/His triads, or buried crystal waters.
   - For apo GIST hydration mapping, run a restrained explicit-solvent `md_simulate` (`trajectory_atoms="all"`, `restraint="heavy_solute"`, `restraint_k_kj_mol_nm2=500.0`, 10–20 ns).

2. **Quantify pocket water free energies (`md_gist`)**:
   - Computes voxelized `dE_sw`, `dE_ww` (calibrated to bulk `TIP3P-FB = -9.95 kcal/mol`), `-TdS_trans`, `-TdS_orient`, and `dG = dE - TdS`.
   - **`unhappy` sites (`dG >= +1.5 kcal/mol`)**: high-energy trapped waters — displacing them with a ligand substituent yields large binding affinity gains.
   - **`happy` sites (`dG <= -1.0 kcal/mol`)**: enthalpically stabilized structural/bridging waters — preserve or replace with a polar H-bond mimic.
   - Outputs `dG_ccp4_ref` (loadable directly in Mol* as a volumetric isosurface) and `sites_ref` JSON.

3. **Paralog water selectivity (`md_gist_compare`)**:
   - Supply `on_target_ccp4_ref` + `off_target_ccp4_ref` (plus optional receptor PDBs for Kabsch pocket alignment) to compute `ddG(r) = dG_on(r) - dG_off(r)`.
   - Positive `ddG >= +1.5 kcal/mol` (`displace_in_on_target`) highlights sites where water displacement selectively favors the on-target paralog.

4. **Dynamic contact & water-bridge persistence (`md_interactions`)**:
   - Runs ProLIF + dynamic water-bridge tracking across frames of a holo MD trajectory, quantifying persistent H-bonds, hydrophobic/pi-stacking contacts, metal coordination, and water-mediated bridges (`ligand <-> HOH <-> residue`).
