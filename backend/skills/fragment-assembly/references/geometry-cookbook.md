# Reading Fragment Geometry and 3D Diagnostics

What `fragment_exit_vectors`, `fragment_link`, `inspect_pose`, and `pose_drift`
compute, what each number predicts, and which action follows from each failure.

## Substitutable sites and exit vectors

A **site** is a heavy atom carrying a hydrogen (fragments arrive valence-complete
with no dummy atoms). Each site carries:

- **`env_label`**: exact chemical environment (`aromatic CH`, `aliphatic -CH2-`,
  `terminal -CH3`, `hydroxyl -OH`, `ring -NH-`) using explicit + implicit H counts.
- **`anchor_coords` & `exit_direction`**: 3D coordinates of the anchor heavy atom
  and unit outward vector along the C-H / N-H bond.
- **`free_depth`**: ray-march distance along `exit_direction` before hitting a
  protein heavy atom within 3.0 A. Zero free depth means the vector points into
  the wall.
- **`cone_anchors`** (1-fragment growth): polar anchors (`backbone` vs `sidechain`,
  distance, cone angle) and hydrophobic lining residues lying inside a 60-degree
  forward cone along the exit vector. Use this to choose *what* chemistry to
  attach along that vector rather than generating blind QED molecules.
- **`corridor_residues`**: steric walls (`< 2.8 A`), polar H-bond opportunities
  (`backbone` vs `sidechain`), and hydrophobic lining along the segment from
  anchor to partner (2-fragment) or along the growth ray (1-fragment).

## Two-fragment pair descriptors

- **`anchor_distance`**: heavy-atom distance between the two anchors; sets the
  linker span requirement.
- **`exit_vector_angle` & `alignment_a/b`**: whether the vectors face each other
  or point obliquely/away.
- **`tube_clearance`**: closest protein heavy atom along the straight segment
  (skipping 1.5 A at each end). Below 2.5 A means a straight bridge clashes and
  the linker must arc or switch exit-vector pair.
- **Path-length window**: `n_min = ceil(d / 1.5) - 1`, `n_max = floor(d / 1.1) + 2`
  (atoms on the shortest path). Ring-bearing bridges carry 1.5-1.7x as many
  total heavy atoms as path atoms, so SAFE masks scale to `mask_max = ceil(1.7 * n_max)`.
- **Rotatable-bond headroom**: `headroom = 10 - RB(fragments) - 2`. A saturated
  chain of `n` atoms costs `n + 1` RB; across 6-11.5 A gaps, rigid bridges
  (aryl, heteroaryl, alkyne, amide, urea, bicyclic) are usually required.

## One-fragment growth and lead headroom

For 1-fragment tasks, there is no partner distance. `fragment_exit_vectors`
ranks sites by `free_depth` and alignment to `target_points` (pass your
`probe_grid` minima!). It also reports **`lead_headroom`** (fragment MW/HA vs.
typical 350-550 Da / 25-38 HA lead scale) and scales deep-vector masks so
generation is not artificially capped at tiny tails.

**Critical caveat on 1-fragment `fragment_link`:** Pinning a single rigid
fragment produces `fit ~ 0.01 A, strain ~ 0.0 kcal/mol` by construction. That
proves **clash-freedom only**, never unrestrained pose stability. Rank placed
1-fragment poses using `pocket_polar_contacts`, `buried_heavy_fraction`,
`aevom.inspect_pose(pocket_ref, ligand_sdf_ref=pose_ref)`, and local Vina, then
measure true drift after `boltz2` with `reference_fragment_refs` or `aevom.pose_drift`.

## Failure Diagnosis Table

| Observable | Root Cause | Correct Next Action |
| --- | --- | --- |
| `fragment_link`: "too short to span by X A" | Topological path cannot reach both anchors | Lengthen bridge by >= recommended atoms or widen GenMol mask |
| `fragment_link`: strain > 50 kcal/mol (2-frag) | Bridge is bent/over-constrained to reach | Pick longer/bent bridge or runner-up exit-vector pair |
| `fragment_link`: closest contact < 2.0 A (names exact residue:atom) | Linker or substituent hits a steric wall | Arc around the named wall residue or switch exit vector |
| `fragment_link`: `WARNING (chirality)` | Inverted `[C@H]/[C@@H]` or wrong substitution site on chiral fragment | Fix stereochemistry / attachment atom before co-folding |
| `boltz2` / `pose_drift`: `max_fragment_rmsd >= 2.0 A` | Unrestrained co-fold moved the fragment out of its subpocket | Inspect `inspect_pose(mmcif_ref)` to see what pulled it; add a directional H-bond anchor near the fragment or change linker/exit vector (do NOT micro-tweak halogens) |
| `pose_drift < 2.0 A`, weak `log10(IC50)` / low `binding_probability` | Pose holds, but molecule is under-sized or has desolvation penalties | Read `inspect_pose` flags (`unsatisfied_buried_polar`, `solvent_exposed_hydrophobic_atoms`, `elevated_strain`) and `pocket_profile` empty subpockets; run Stage-2 growth into an unfilled subpocket |
| `pose_drift < 2.0 A` & good affinity, `molecule_gates` fails | Right 3D shape, wrong physicochemical properties | Keep exact span/vectors; bioisosteric swap (heterocycle for logP, ring/alkyne for RB, remove alert motif) |
