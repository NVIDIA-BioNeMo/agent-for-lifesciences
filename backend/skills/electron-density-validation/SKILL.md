---
name: electron-density-validation
description: >-
  Crystallographic electron-density validation (MTZ -> 2mFo-DFc / mFo-DFc FFT via gemmi,
  ligand & pocket RSCC/RSR, B-factor ratios, altloc/occupancy & unmodeled blob flags),
  Mol* 3D volumetric isosurface rendering for X-ray density and GIST water maps, and
  aligned paralog pocket comparison views.
allowed_tools:
  - validate_density
  - visualize_density
  - compare_paralog_pockets
  - md_gist
  - md_gist_compare
---

# Electron Density Validation & Paralog Pocket Visualization

## Workflow

1. **Validate experimental crystal structure density (`validate_density`)**:
   - Upload an `.mtz` or `.ccp4` map via `POST /api/session/{id}/artifacts/upload` (or session artifacts API) alongside the PDB/mmCIF structure.
   - Call `validate_density(structure_ref=..., mtz_ref=...)` (or `map_2fofc_ref` + `map_fofc_ref`).
   - Check the QC verdict (`PASS` / `CAUTION` / `FAIL`):
     - Ligand **RSCC < 0.80** flags weak or uncertain ligand placement; inspect `low_density_atoms` before trusting docking/SBDD constraints from that moiety.
     - **B-factor ratio > 1.5×** pocket mean flags flexible or partially occupied ligand groups.
     - **Positive mFo-DFc peaks (>= +3.5σ)** reveal unmodeled waters, alternate conformers, or covalent adducts.
     - **Altloc / partial occupancy warnings** signal pocket plasticity — follow up with `ensemble_dock(auto_altlocs=True)`.

2. **Render 3D volumetric maps in Mol\* (`visualize_density`)**:
   - Pass `structure_ref` + `maps` (either `two_fofc_ref`/`fofc_ref` from `validate_density`, or `dG_ccp4_ref`/`ddG_ccp4_ref` from `md_gist` / `md_gist_compare`).
   - Presets automatically apply standard contours:
     - `2fofc`: blue wireframe at `+1.0σ`
     - `fofc`: green `+3.0σ` & red `-3.0σ` wireframe
     - `gist`: red unhappy (`+1.5 kcal/mol`) & blue happy (`-1.0 kcal/mol`) translucent surfaces
     - `diff_gist`: orange (`+1.5 kcal/mol`, displace in on-target) & cyan (`-1.5 kcal/mol`, displace in off-target)

3. **Compare aligned paralog binding sites (`compare_paralog_pockets`)**:
   - Superposes `off_target_ref` onto `on_target_ref` using binding-site Cα Kabsch alignment, enumerates conserved vs divergent pocket residues (selectivity handles), and renders both structures in Mol* with highlighted substitutions plus optional `ddg_ccp4_ref` differential GIST or electron-density maps.
