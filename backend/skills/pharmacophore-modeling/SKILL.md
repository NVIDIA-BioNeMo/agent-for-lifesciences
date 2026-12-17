---
name: Pharmacophore Modeling & Virtual Screening
description: Build 3D pharmacophore models from docked/bound ligands or apo binding pockets, compare pharmacophores, screen compound libraries (pharmacophore_model, pharmacophore_compare, pharmacophore_screen, visualize_pharmacophore, dock_library, probe_grid), or compute complementary 3D pocket interaction points (DONOR, ACCEPTOR, HYDROPHOBIC) in an empty binding site.
allowed_tools:
  - pharmacophore_model
  - pharmacophore_compare
  - pharmacophore_screen
  - visualize_pharmacophore
  - dock_library
  - job_status
  - job_cancel
  - probe_grid
  - structure_query
  - python_execute
---

# Pharmacophore Modeling, Virtual Screening, & Pocket Interaction Points

## 1. Ligand & Ensemble Pharmacophore Tools

When you have active ligands, docked poses, or a compound library to screen:

- `dock_library`: Dock a multi-molecule library against a receptor in one call (`vina_dock` is single-ligand only).
- `pharmacophore_model`: Extract a 3D pharmacophore hypothesis (donors, acceptors, aromatic rings, hydrophobes, charges, exclusion volumes) from one or more posed ligands or complexes.
- `pharmacophore_compare`: Align and score two pharmacophore hypotheses to quantify shared 3D features.
- `pharmacophore_screen`: Rapidly screen candidate molecules against a 3D pharmacophore hypothesis before spending docking/co-folding calls.
- `visualize_pharmacophore`: Render pharmacophore spheres, vectors, and exclusion volumes in the 3D viewer.
- `probe_grid`: Map energetic minima for probe atom types inside a receptor binding box.

## 2. Constructing 3D Pharmacophore Points in an Apo Binding Pocket

**Trigger:** You are given a receptor structure and pocket center/radius *with no bound ligand* and asked for 3D coordinates and interaction types where a ligand would interact.

**The points are where a ligand atom would sit, NOT the protein atom coordinates.** Reporting a protein side-chain oxygen coordinate places the point ~3 Å away from where the ligand atom belongs. A pharmacophore point is the complementary cavity position a ligand atom occupies to engage the protein.

### Construction & Ranking Procedure (in `python_execute`)

1. **Select pocket-lining protein atoms** within the stated radius of the pocket center.
2. **Sample complementary H-bond positions:** For each polar protein atom (N or O), sample directions on a sphere of radius **3.0 Å** around it.
3. **Require open cavity space:** Keep a candidate point only if no protein heavy atom is closer than **~2.6 Å** (otherwise it clashes inside the protein) and the point lies within the stated pocket radius.
4. **Assign complementary feature types:**
   - Facing a protein backbone/side-chain **N–H** -> ligand feature is **`ACCEPTOR`**.
   - Facing a protein carbonyl or carboxylate **O** -> ligand feature is **`DONOR`**.
   - **Prefer H-bonding points (`DONOR` / `ACCEPTOR`)** — buried polar protein atoms drive conserved series-wide interactions. Add **`HYDROPHOBIC`** points (placed off clusters of pocket carbons inside the pocket radius) only after polar candidates are exhausted.
5. **Rank by multi-residue enclosure and centrality:**
   Use `(number of distinct protein residues within 5.0 Å) - 4.0 * (distance to pocket center)` so top points sit in genuine sub-pockets near the core binding site rather than out in solvent against a single flexible side chain.
6. **De-cluster with >= 4.0 Å minimum spacing:** Greedily select ranked points spaced at least **4.0 Å** apart so the output covers distinct interactions rather than a tight cluster around one residue.
7. **Sanity-check distances & formatting:** Every reported point must sit **2.5–4.5 Å** from its nearest protein atom (print these distances to verify). Match the exact row count, column order, header presence, and feature-type vocabulary requested by the task.
