# Worked Examples: 1-Fragment Growth & 2-Fragment Linking

Two end-to-end decision loops showing how the 3D vision primitives
(`pocket_profile`, `inspect_pose`, `corridor_residues`, `pose_drift`) and the
candidate ledger drive fragment assembly.

---

## Example A — Single-Fragment Two-Stage Growth (8 HA Fragment -> ~420 Da Lead)

**Inputs:** `pocket.pdb` (`pdb_p01`, 28 pocket residues on chain A),
`fragment_0.sdf` (`sdf_f01`, `Cc1ccccc1F`, 8 HA, 110 Da). Target:
`affinity_pred_value < -1.34`, `binding_probability > 0.7`, fragment RMSD `< 2.0 A`.

### Phase 0: Map the 3D pocket & budget
```python
# python_execute
prof = aevom.pocket_profile("pdb_p01", "sdf_f01", radius=9.0)
print("Polar anchors:", prof["polar_anchors"][:8])
print("Hydrophobic patches:", prof["hydrophobic_patches"][:5])
print("Open directions:", prof["open_directions"])
```
Run `probe_grid(receptor_pdb_ref="pdb_p01", center=<pocket_center>, size=[22, 22, 22])`
to find the strongest `N_D`, `O_A`, and `C_H` hotspots across the full pocket
(say, hinge backbone `MET95(A):O` / `GLU93(A):O` at 6.5 A from the fragment,
and a distal solvent/hydrophobic pocket at 10.5 A).

Call `fragment_exit_vectors(fragment_sdf_refs=["sdf_f01"], pocket_pdb_ref="pdb_p01", target_points=<top probe minima>)`:
- `F0:C4` (aromatic CH) points 11.5 A straight toward `GLU93(A):O` [backbone, 5.1 A] and `MET95(A):N/O` [backbone, 6.4 A]; stored as `safe_g01` (`mask 10-28`).
- `lead_headroom`: fragment is 110 Da (8 HA); aim to add ~17-30 HA to reach 350-550 Da.

### Phase 1-2: Stage-1 Growth + Honest Offline 3D Triage
1. Generate Stage-1 candidates from `safe_g01` (`genmol_generate_molecules(safe_ref="safe_g01", num_molecules=100)`) **and** craft 5-10 rational hinge-binding candidates (e.g., aminopyrimidine / pyridone / indazole attached via `F0:C4` at the right distance to H-bond `MET95(A):N/O`).
2. Filter with `molecule_gates` and verify offline via
   `fragment_link(fragment_sdf_refs=["sdf_f01"], pocket_pdb_ref="pdb_p01", candidate_smiles=[...], rescore_with_vina=True)`.
3. Remember: 1-fragment `fragment_link` proves clash-freedom only. Inspect top
   placed SDFs in `python_execute`:
   ```python
   diag = aevom.inspect_pose("pdb_p01", ligand_sdf_ref="sdf_stage1_top")
   print("Flags:", diag["flags"])
   print("Polar interactions:", diag["polar_interactions"])
   print("Buried SASA %:", diag["complementarity"]["buried_sasa_pct"])
   ```
   Pick the Stage-1 core (`~270 Da`) that forms genuine backbone H-bonds with
   `MET95(A)` and has zero unsatisfied buried polar atoms.

### Phase 3: Co-fold + Closed-Loop Diagnosis -> Stage-2 Growth
1. Co-fold the top Stage-1 candidate with automatic drift check:
   ```
   boltz2(structure_ref="pdb_p01", ligands=[{"id": "L1", "smiles": stage1_smi, "predict_affinity": True}],
          pocket="A:25, A:26, ...", diffusion_samples=5,
          reference_fragment_refs=["sdf_f01"], pocket_pdb_ref="pdb_p01")
   ```
   Suppose `boltz2` reports: `log10(IC50) = -0.45`, `prob = 0.78`, `frag_0 = 1.12 A (PASS)`.
   (All scores are auto-recorded in the candidate ledger.)
2. **Diagnose in 3D:** Pose holds (`1.12 A < 2.0 A`), but potency is still 0.9
   log units shy of `-1.34`. Run `aevom.inspect_pose(mmcif_ref)` and
   `aevom.pocket_profile(mmcif_ref)` -> reveals an empty hydrophobic subpocket
   near `LEU147`/`PHE159` and a polar anchor `ASP157` reachable from the Stage-1
   core's open C-H vector.
3. **Stage-2 growth:** Pass the Stage-1 placed pose `sdf_stage1_top` into
   `fragment_exit_vectors` aimed at the empty `LEU147`/`ASP157` minima, build
   ~380-460 Da Stage-2 analogues filling that second subpocket, filter with
   `molecule_gates` + `fragment_link(fragment_sdf_refs=["sdf_f01"], ...)`, and
   co-fold the top 2-3 Stage-2 candidates.
4. Confirm the winner (`~430 Da`, `log10(IC50) = -1.62 < -1.34`, `prob = 0.89`,
   `frag_0 = 0.94 A`) at `diffusion_samples=10`, verify via
   `best_candidate(rank_by="log_ic50_um", passing_only=True)`, and submit inline:
   ```
   submit_artifact(content="<exact winner SMILES>", data_type="smiles", label="solution.smi", criteria=[...])
   ```

---

## Example B — Two-Fragment Rigid Corridor Linking + Elaboration

**Inputs:** `pocket.pdb` (`pdb_p02`), `fragment_0.sdf` (`sdf_f0`, pyrimidine,
6 HA) and `fragment_1.sdf` (`sdf_f1`, benzene, 6 HA) seated 9.5 A apart.
Target: `affinity_pred_value < -1.44`, `binding_probability > 0.7`, both
fragment RMSDs `< 2.0 A`.

1. **Measure geometry & corridor:**
   `fragment_exit_vectors(fragment_sdf_refs=["sdf_f0", "sdf_f1"], pocket_pdb_ref="pdb_p02", assemble_candidates=True)`
   reveals `F0:C2|F1:C0` at 9.5 A (path 6-10 atoms, RB headroom 8, corridor polar
   partners `ASP157(A):OD1` and `GLU61(A):OE2`).
2. **Verify rigid library bridges first:**
   `fragment_link(fragment_sdf_refs=["sdf_f0", "sdf_f1"], pocket_pdb_ref="pdb_p02", rescore_with_vina=True)`
   tests rigid 8-10.5 A bridges (`bis_amide_phenyl`, `indoline_urea`,
   `aminopyrimidine_phenyl`, `phenyl_amide_phenyl`, etc.) — milliseconds, zero
   oracle spend. Inspect the surviving pose with `aevom.inspect_pose(pocket_ref, ligand_sdf_ref=pose_ref)`
   to pick the bridge whose amide/urea NH & CO engage `GLU61`/`ASP157`.
3. **Co-fold + check whether Stage-2 elaboration is needed:**
   Call `boltz2(..., reference_fragment_refs=["sdf_f0", "sdf_f1"], pocket_pdb_ref="pdb_p02", diffusion_samples=5)`.
   - If `frag_0` or `frag_1` drifted (`>= 2.0 A`), switch to the runner-up pair
     or a slightly longer/shorter rigid bridge matching the span.
   - If both fragments stay `< 2.0 A` (`~320 Da`) but `log10(IC50)` is only
     `-0.5` vs `-1.44`, inspect `aevom.inspect_pose(mmcif_ref)` + `pocket_profile`:
     add a hinge H-bond motif (e.g., acetamide on the pyrimidine) and a
     back-pocket substituent (e.g., `CF3` / basic solubilizer on the phenyl) to
     reach ~460-540 Da while keeping both fragments anchored `< 2.0 A`.
4. Confirm finalist at `diffusion_samples=10`, verify `best_candidate(rank_by="log_ic50_um")`,
   and submit inline with `content="<exact SMILES>", data_type="smiles"`.
