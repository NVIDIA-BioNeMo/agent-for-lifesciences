---
name: Fragment Assembly
description: Join posed fragments into one molecule that keeps their 3D poses, or grow a single posed fragment into unfilled pocket subpockets to reach lead-level binding affinity. Use when the task supplies fragment SDF(s) with 3D coordinates plus a pocket PDB and asks for a single molecule containing them -- "link these fragments", "connect fragment_0 and fragment_1", "grow this fragment", fragment linking, fragment elaboration, or scaffold assembly from crystallographic fragment hits.
allowed_tools:
  - fragment_exit_vectors
  - fragment_link
  - genmol_generate_molecules
  - molecule_gates
  - probe_grid
  - python_execute
  - boltz2
  - plip_interactions
  - query_candidates
  - best_candidate
  - submit_artifact
---

# Fragment Assembly

You are given one or more posed fragment SDFs inside a protein binding pocket.
Your molecule must clear **all four gates simultaneously**:

1. **Substructure & stereochemistry:** contains every input fragment as disjoint,
   covalently connected substructures, preserving any tetrahedral stereocenters
   (`[C@H]`/`[C@@H]`) and required substitution patterns.
2. **Drug-likeness & alerts (`molecule_gates`):** MW, logP, TPSA, HBD/HBA,
   rotatable bonds (`<= 10`), formal charge, SA, PAINS, Brenk/NIH.
3. **Unrestrained 3D pose retention (`boltz2` + `pose_drift < 2.0 A`):** when
   co-folded unrestrained with the receptor, every fragment stays within 2.0 A
   of its input pose.
4. **Potency (`log10(IC50 in uM)` / `affinity_pred_value` < threshold and
   `binding_probability > 0.7`):** a fragment binds weakly by definition; you
   must fill enough complementary pocket volume and buried polar anchors to hit
   lead-level potency (typically 350-550 Da, 25-42 heavy atoms, 3-5 rings).

Never treat any single tool as a black box. At every phase, read the 3D
observables (`pocket_profile`, `probe_grid`, `fragment_exit_vectors`,
`inspect_pose`, `corridor_residues`, `pose_drift`), diagnose the exact physical
bottleneck, and choose your next move from the data.

## Phase 0: Map the 3D Pocket and Budget Before Designing Anything

Before enumerating a single candidate, run one fast `python_execute` + `probe_grid`
+ `fragment_exit_vectors` pass to ground your design in 3D:

1. **Inspect the inputs:** Check how many fragments you have (1 = growth; 2 =
   linking + likely elaboration), their SMILES, heavy-atom count, MW,
   stereocenters, and rotatable bonds. Check `pocket.pdb` chains — if the pocket
   residue list names multiple chains (e.g., homodimer `A` and `B`), **every
   `boltz2` call must include all chains**.
2. **Map the full pocket in 3D:**
   - Call `aevom.pocket_profile(pocket_ref, frag_ref, radius=8.0)` in
     `python_execute` to see lining residues, **buried backbone/sidechain polar
     anchors** (hinge CO/NH, catalytic Asp/Glu, buried Ser/Thr/Tyr), hydrophobic
     subpockets, metals/waters, and open growth directions.
   - Call `probe_grid(receptor_pdb_ref=pocket_ref, center=<pocket center>, size=[22, 22, 22])`
     to locate donor (`N_D`), acceptor (`O_A`), and hydrophobe (`C_H`) hotspots
     across the *entire* pocket — not just immediately around a 6-atom fragment.
3. **Rank exit vectors against those hotspots:**
   - **1 fragment:** call `fragment_exit_vectors(fragment_sdf_refs=[frag0], pocket_pdb_ref=pocket_ref, target_points=<top probe_grid minima>)`. Read each
     vector's `free_depth`, forward-cone polar anchors, hydrophobic lining,
     `lead_headroom`, and stored `safe_ref`.
   - **2 fragments:** call `fragment_exit_vectors(fragment_sdf_refs=[frag0, frag1], pocket_pdb_ref=pocket_ref, assemble_candidates=True)`. Read the
     anchor distance, RB headroom, `corridor_residues` (steric walls vs.
     backbone/sidechain H-bond partners), library bridges, and stored `safe_ref`s.
4. **Write a concrete Subpocket Plan** before generating: name the 2-3 specific
   pocket anchors/subpockets you will target and your target lead size (using
   the MW/RB/TPSA budget up to ~350-550 Da rather than stopping at 220-280 Da).

## Phase 1: Design to Lead Scale (Regime-Specific)

### Case A — Single Fragment (Multi-Stage, Multi-Vector Growth)

Most tasks hand you a single 6-15 heavy-atom fragment (e.g., benzene, piperidine,
fluorotoluene) inside a 20-44 residue pocket. **A single pocket-blind GenMol pass
ranked by QED almost always stalls at ~220-280 Da and drifts 4-11 A in Boltz-2**
because a small ring + generic tail has weak directional anchoring.

Build in **two deliberate stages**:

1. **Stage 1 (Anchor lock, -> ~220-320 Da):** Pick the growth vector pointing
   into the strongest buried polar anchor + hydrophobic pocket from Phase 0.
   Generate candidates via `genmol_generate_molecules(safe_ref=...)` (or
   `fragment_link(fragment_sdf_refs=[frag0], pocket_pdb_ref=pocket_ref, generate=True)`)
   **and** add rational hand-designed candidates built specifically to H-bond
   to the forward-cone polar anchors (`backbone` CO/NH, catalytic Asp/Glu) while
   filling the adjacent hydrophobic subpocket.
2. **Inspect the Stage-1 placed pose in 3D:** Run `fragment_link(..., rescore_with_vina=True)`
   and inspect the best placed pose with
   `aevom.inspect_pose(pocket_ref, ligand_sdf_ref=pose_ref)`. Look at:
   - which polar anchors are now satisfied vs. unsatisfied buried polars,
   - which subpockets from `pocket_profile` / `probe_grid` are **still empty**.
3. **Stage 2 (Multi-vector elaboration, -> ~350-520 Da, 3-5 rings):** Feed the
   Stage-1 placed pose `sdf_ref` into `fragment_exit_vectors` (with the still-empty
   `probe_grid` hotspots as `target_points`) to find a **second** open growth
   vector on the Stage-1 core (either on the original fragment or on the Stage-1
   group). Grow into that second subpocket, then verify Stage-2 candidates with
   `fragment_link(fragment_sdf_refs=[frag0], ...)` against the **original**
   input fragment SDF.

### Case B — Two Fragments (Corridor-Matched Rigid Linking + Elaboration)

1. **Check the corridor before picking a bridge:** Read `fragment_exit_vectors`
   and `aevom.corridor_residues(pocket_ref, pair["anchor_a_coords"], pair["anchor_b_coords"])`.
   - When the gap is 6-11.5 A, an alkyl chain breaks `RB <= 10`. Start with
     **rigid bridges** from `fragment_link(fragment_sdf_refs=[f0, f1], pocket_pdb_ref=pocket_ref)`
     (library entries include 7-11 A aryl, heterocyclic, amide, urea, and
     bicyclic bridges) whose polar groups match `corridor_residues["polar_opportunities"]`.
   - If library spans miss the geometry or fail gates, call `genmol_generate_molecules`
     with the stored `safe_ref`, or widen the mask window if candidates fail as
     "too short to span". Try the runner-up exit-vector pair before repeating
     the same pair.
2. **Do not stop at a minimal wire:** If the verified linked molecule is still
   small (`< 320 Da`) or `aevom.inspect_pose` shows large unfilled subpockets
   and unsatisfied pocket anchors, run **Stage-2 elaboration** off open vectors
   of the linked core (keeping both original fragments intact) to earn the
   remaining affinity.

## Phase 2: Honest Offline 3D Triage

Before spending any `boltz2` call, filter candidates offline in batches:

- **Substructure & chirality:** Verify exact substructure match (`useChirality=True`
  when any fragment has stereocenters) and pay attention to any `WARNING (chirality)`
  from `fragment_link`. Never assume SMILES atom order selects a specific carbon
  on a symmetric ring like benzene.
- **Hard constraints (`molecule_gates`):** Check MW, logP, TPSA, HBD/HBA, RB,
  charge, SA, PAINS, and Brenk/NIH upfront so you never spend co-folds on
  disqualified scaffolds.
- **Never mistake pinned 1-fragment fit for pose retention:** On a 1-fragment
  task, `fragment_link` pins the fragment so its fit is near 0 A by construction;
  it proves **clash-freedom only**. Rank 1-fragment survivors by:
  1. `pocket_polar_contacts` and `buried_heavy_fraction` from `fragment_link`,
  2. full 3D diagnosis from `aevom.inspect_pose(pocket_ref, ligand_sdf_ref=pose_ref)`
     (zero unsatisfied buried ligand/protein polars, low solvent-exposed
     hydrophobic surface, low strain),
  3. local Vina rescore (`rescore_with_vina=True`).
- On 2-fragment tasks, use `fragment_link` strain (`< 20-30 kcal/mol` ideal),
  closest protein contact (`> 2.2 A`), polar contacts, and local Vina.
- For large candidate pools (50-200 molecules), filter via `aevom.constrained_pose`
  in `python_execute` so rejects do not bloat the conversation.

## Phase 3: Closed-Loop `boltz2` Co-Fold & 3D Diagnosis

Every `boltz2` call must include:
- **Complete protein chain sequence(s)** (all chains listed in the pocket; pass
  `structure_ref=pocket_ref` when chains/numbering match `pocket.pdb`, or extract
  full chain sequences carefully and check chain length against pocket indices).
- **Explicit `pocket` constraint** using the task's pocket residues.
- **`predict_affinity=True`** on the ligand.
- **`reference_fragment_refs=[frag0, ...]` and `pocket_pdb_ref=pocket_ref`** so
  `boltz2` automatically computes pocket-CA aligned per-fragment RMSD (`< 2.0 A`)
  and logs `log_ic50_um`, `boltz_binding_probability`, and `boltz_fragment_rmsd_max`
  directly into the session candidate ledger.
- Use `diffusion_samples=5` for screening iterations and confirm finalists at
  `diffusion_samples=10`.

After **every** `boltz2` result, inspect the 3D pose in `python_execute`:
```python
drift = aevom.pose_drift(mmcif_ref, reference_refs=[frag0], pocket_ref=pocket_ref, pocket_residues=pocket_res)
diag = aevom.inspect_pose(mmcif_ref)
```
Then branch strictly on the two orthogonal failure modes — **never blindly tweak
`-F`/`-Cl`/`-Me` on a drifted or undersized core**:

- **Branch 1 — Fragment drifted (`max_fragment_rmsd >= 2.0 A`):**
  - *Why:* Weak directional anchoring around the fragment (1-fragment growth) or
    strained/wrong-span linker (2-fragment linking).
  - *Fix:* Read `inspect_pose(mmcif_ref)` to see where Boltz-2 moved the ligand
    and which anchors pulled it away. Add a strong directional H-bond or rigid
    spacer anchored directly at the fragment's true subpocket, or switch exit
    vector / linker span. Do **not** spend 5 more co-folds micro-decorating a
    scaffold that already drifted.
- **Branch 2 — Pose holds (`max_fragment_rmsd < 2.0 A`), but affinity misses
  threshold (`log10(IC50) >= threshold` or `binding_probability <= 0.7`):**
  - *Why:* Unfilled pocket volume, missing buried H-bond, or desolvation penalty.
  - *Fix:* Read `diag["flags"]`, `diag["unsatisfied_buried_polar"]`,
    `diag["complementarity"]["solvent_exposed_hydrophobic_atoms"]`, and
    `diag["internal_geometry"]`. Remove unsatisfied buried polar atoms (or pair
    them with a pocket partner), replace solvent-exposed hydrophobes with polar
    solubilizers, and **grow a new vector into the largest empty subpocket**
    from `pocket_profile` / `probe_grid` until you approach lead scale (350-550 Da).
- **Branch 3 — Pose holds and affinity clears, but `molecule_gates` fails:**
  - *Why:* Geometry is right; chemistry (logP, RB, SA, alert) is wrong.
  - *Fix:* Preserve exact linker span and anchor vectors; make bioisosteric swaps
    (e.g., phenyl -> pyridine/pyrimidine to cut logP, alkyl -> alkyne/ring to cut RB).

## Phase 4: Ledger-Backed Verified Submission

Every `boltz2` and `fragment_link` result is automatically recorded in the
session candidate ledger (surviving turn boundaries and compaction — never scrape
mmCIF files for affinity).

1. Call `query_candidates(rank_by="log_ic50_um", passing_only=True)` and
   `best_candidate(rank_by="log_ic50_um", passing_only=True)` to review all
   measured candidates across the entire session.
2. Confirm your finalist at `diffusion_samples=10` with `pocket`,
   `predict_affinity=True`, and `reference_fragment_refs`, and confirm it passes
   `molecule_gates` and exact fragment substructure/chirality.
3. Submit the **exact SMILES string inline**:
   ```
   submit_artifact(content="<exact verified SMILES>", data_type="smiles", label="solution.smi", criteria=[...])
   ```
   **Never** pass an earlier `smiles_*` artifact reference from GenMol or an
   earlier turn without confirming the exact SMILES echoed back.

## Hard Rules

- Never design without mapping the 3D pocket first (`pocket_profile`, `probe_grid`, `fragment_exit_vectors`).
- Never report 1-fragment `fragment_link` pinned fit (`0.01 A`) as Boltz-2 pose RMSD; always measure unrestrained drift (`reference_fragment_refs` / `aevom.pose_drift`).
- Never spend >2 co-folds micro-tweaking halogens/methyls on a `< 300 Da` molecule or a drifted pose (`>= 2.0 A`); grow into an empty subpocket or fix anchoring instead.
- Never drop protein chains on a multi-chain pocket (e.g., homodimers `A+B`).
- Always pass `content="<exact SMILES>", data_type="smiles"` to `submit_artifact` and verify the echoed SMILES matches your winner.

## References

Load with `load_skill_resource(skill_id="fragment-assembly", path="...")`:
- `references/worked-example.md` -- two end-to-end trajectories (1-fragment
  two-stage growth and 2-fragment rigid corridor linking + elaboration) using
  the 3D vision primitives.
- `references/geometry-cookbook.md` -- exit-vector geometry, cone anchors,
  mask sizing, rotatable-bond arithmetic, and failure-diagnosis table.
- `references/linker-library.md` -- measured spans, RB costs, and path lengths
  for the curated bridge library.
