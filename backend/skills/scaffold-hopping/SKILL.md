---
name: Scaffold Hopping
description: Replace a bound ligand's core scaffold with a novel chemotype while preserving its 3D protein-ligand binding interactions. Use when given a reference complex/ligand and asked for a different scaffold that binds the same way -- "scaffold hop", "new chemotype", a Tanimoto or Bemis-Murcko MCS similarity ceiling (similarity_max, scaffold_mcs_ratio_max), or interaction-fingerprint Jaccard reproduction.
allowed_tools:
  - plip_interactions
  - carve_ligand
  - fragment_link
  - fragment_exit_vectors
  - align_to_reference
  - molecule_gates
  - boltz2
  - vina_dock
  - python_execute
---

# Scaffold Hopping: Keeping a Binding Mode While Changing the Scaffold

Here the chemical structure moves as far as possible (under a Tanimoto / Bemis-Murcko MCS ceiling) while the *3D protein-ligand contacts* must stay. A molecule can be novel and bind somewhere else entirely; conflating novelty with binding-mode preservation loses the task.

## Placement Problem, Not SMILES Editing

Typing a new SMILES string, co-folding it, and hoping fails because interaction-set Jaccard is a **~1 Å pose-accuracy gate**:
- Atoms within **< 1.0 Å** of the reference contact atoms clear a 0.75 Jaccard bar 88–100% of the time.
- At **1.0–1.5 Å**, only 18% clear it; beyond **2.0 Å**, <= 6% clear it.

`plip_interactions` returns `contact_points`: one `[x, y, z]` per contact, keyed identically to the interaction fingerprint. Cut out the reference's contact-bearing groups *with their crystallographic coordinates* and bridge them with a new core scaffold.

## Canonical Workflow

```text
1. plip_interactions(structure_refs=[<the given complex>])
       -> target contacts AND their contact_points
2. carve_ligand(structure_ref=<the given complex>,
                contacts=<every key from contact_points>)
       -> reference cut into posed pieces, ranked by contacts carried
3. fragment_link(fragment_sdf_refs=[<the two or three keepers>],
                 pocket_pdb_ref=<the receptor>,
                 novelty_reference_ref=<the reference ligand>,
                 similarity_max=<stated ceiling>,
                 scaffold_mcs_ratio_max=<stated ceiling>)
       -> new scaffolds bridging those pieces, already novelty-screened
4. boltz2(..., predict_affinity=true, pocket=<stated residues>, diffusion_samples=10)
       -> 10-sample ensemble of your candidate
5. plip_interactions(structure_refs=[<every sample>],
                     reference_refs=[<reference ensemble or complex>],
                     similarity_bar=<stated bar, if any>)
       -> Jaccard similarity, missing/extra contacts, displacement diagnostics, viewer overlay
6. Fix only what step 5 named
```

## Critical Rules

1. **Always pass `contacts` to `carve_ligand`.** Without `contacts`, `carve_ligand` ranks pieces by atom count rather than contact coverage, stranding smaller polar warheads that carry most of the interaction fingerprint.
2. **Do not flinch from keeping contact-bearing groups.** ~73% of re-bridged products clear both Tanimoto and scaffold-MCS ceilings (median Tanimoto ~0.28 against a 0.50 ceiling). Let `fragment_link` and `molecule_gates(reference_smiles=..., similarity_max=..., scaffold_mcs_ratio_max=...)` verify novelty offline before any co-fold — never write a custom Bemis-Murcko MCS in Python.
3. **Read contact displacements before editing (`align_to_reference` / `plip_interactions`):**
   - **reached:** an atom is already at the contact coordinate, so element/hybridization/protonation is wrong — swap atom type, do not move the group.
   - **near:** substituent points the right way but falls short — lengthen or enlarge that substituent, keep the scaffold.
   - **far:** nothing comes near — the scaffold geometry itself must change.
   Never subtract raw coordinates between separate Boltz co-folds without receptor superposition (`align_to_reference`).
4. **Extra contacts penalize Jaccard similarity.** Interaction Jaccard is set equality, not a floor: picking up extra hydrophobic contacts increases the union denominator and lowers your score. Worse, changing the *type* of contact on a residue (e.g. hydrophobic -> pi-stacking) penalizes twice (one missing + one extra) — fix dual missing/extra residues first.
5. **Compare 10-sample consensus ensembles (`diffusion_samples=10`), never single poses.** Consensus keeps contacts present in >= 60% of samples on both candidate and reference sides. Single-pose comparisons routinely misestimate consensus Jaccard by > 0.20 in either direction. When budget permits, co-fold the reference SMILES at `diffusion_samples=10` as well so `reference_refs` matches the consensus target.
