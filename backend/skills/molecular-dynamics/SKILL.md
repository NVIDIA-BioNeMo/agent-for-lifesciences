---
name: Molecular Dynamics
description: Run molecular dynamics with OpenMM as background jobs, and find a binding site's conserved waters. Use when a task asks to simulate, equilibrate, relax, solvate, "run MD on" a protein or protein-ligand complex, check whether a docked pose is stable, run production or a long simulation, or watch how a structure moves. Use it too for conserved, structural or bridging water in a pocket -- hydration sites, water occupancy, which waters to keep for docking and which to displace -- from the waters two or more co-crystals agree on (crystal_waters), or from a short restrained run when the crystal structure has none modelled, then chosen for docking with prepare_receptor. An equilibration (MDeq; explicit solvent by default with AMBER-FB15, TIP3P-FB, heating, restrained and free NPT and a convergence check, or quick implicit GBn2), then production (MDsm; 100 ns NPT by default, stored in chunks as it runs, resumable). Also use it to analyse a run (RDF, RMSD, RMSF, H-bonds, distances) and plot the result in python_execute with MDTraj and matplotlib. Covers fetch_and_clean_pdb -> md_equilibrate -> md_simulate -> conserved_waters -> vina_dock, plus job_status and python_execute, the defaults, the convergence report, and how to talk about time, CPU runs and storage.
allowed_tools:
  - fetch_and_clean_pdb
  - vina_dock
  - md_equilibrate
  - md_simulate
  - md_get_defaults
  - prepare_crystal_ligand
  - conserved_waters
  - crystal_waters
  - prepare_receptor
  - job_status
  - job_cancel
  - python_execute
---

# Molecular Dynamics

MD jobs take minutes to hours, so they never run inside a tool call. You start
one, get a job id back at once, and the conversation goes on while the job runs.
The user watches its progress in the Task strip above the chat; when it
finishes, its outputs are stored in the session and clicking the job plays the
protein's trajectory in the viewer.

Jobs and their results are ephemeral: they last as long as the session and are
cleared when Aevom is redeployed. Before starting a run that will take more
than about an hour, say so and ask the user to confirm.

## Workflow

```text
1. fetch_and_clean_pdb(pdb_id="1UBQ")                  -> pdb_abc12345
2. md_equilibrate(structure_ref="pdb_abc12345")        -> "Started MDeq job 7f3c..."
3. (later, once) job_status(job_id="7f3c...")          -> progress, or the outputs and convergence
```

- `fetch_and_clean_pdb` defaults to the full biological assembly (`assembly_mode="complete"`),
  flattening crystallographic symmetry copies into unique chains so oligomeric
  interfaces stay intact. When the user wants a single protomer (e.g. a monomer
  run rather than a homodimer), pass `assembly_mode="first_model"` or
  `chains=["A"]` to avoid simulating unnecessary extra chains.
- Tell the user what was started and roughly how long it takes: the default
  explicit-solvent protocol takes about 2 minutes on a GPU for a small protein
  (ubiquitin, about 12,000 atoms with its water), longer for bigger ones.
- Do not poll. Call `job_status` once, when the user asks or when you need the
  result for the next step. The Task strip already shows live progress. If the
  job is about to finish and the user is waiting on it, `wait_seconds` (up to
  60) lets that one call wait for it.
- When a job finishes you are told on the next turn (`[JOBS FINISHED: ...]`);
  pass the news on if the user has not seen it.
- Asking for the same run again returns the job already running; a session
  runs at most two jobs at once. `job_cancel` stops one, when the user asks.

## Explicit or implicit solvent

- **Explicit (default)** is the realistic one: water molecules, ions and a
  periodic box, at constant pressure. Use it for anything that will feed a
  production run or an analysis of the protein's behaviour.
- **Implicit** (`solvent="implicit"`, GBn2) treats water as a continuum: no box,
  no pressure control, about 100x fewer atoms. Use it for a quick look at
  flexibility, or when there is no GPU and the user does not want to wait.

## No GPU

Explicit solvent on CPU takes 45 minutes or more even for a small protein, so
`md_equilibrate` refuses it with a message when the md service has no GPU. Ask
the user whether to wait (then call again with `allow_cpu=true`) or to use
`solvent="implicit"`, which takes minutes. A `cpu_fallback` warning on a running
job means the GPU could not be used: the job is correct but 40-100x slower. Say
so plainly; it is not an error.

## What MDeq does (defaults)

Explicit solvent: AMBER-FB15 protein, TIP3P-FB water, a rhombic dodecahedron
box with 1.0 nm padding, 0.15 M NaCl and enough ions to neutralize, PME
electrostatics, 4 fs steps with hydrogen mass repartitioning. Then:

1. energy minimization;
2. `nvt_heat`: 100 ps at 2 fs, heating from 50 K to 300 K, with the protein's
   heavy atoms restrained (1000 kJ/mol/nm^2);
3. `npt_restr`: 500 ps at 2 fs and 1 bar, restraints at 100 kJ/mol/nm^2;
4. `npt_free`: 500 ps at 4 fs, unrestrained, recording one frame per ps.

The 2 fs stages are required: starting straight at 4 fs can blow up.

Implicit solvent runs its own protocol: a 10 ps warm-up at 2 fs, then 100 ps of
NVT at 4 fs.

Every parameter has a default in `services/md/md_defaults.yaml`. Show them with
`md_get_defaults`, and override any of them with a partial copy of that tree in
`parameters`, e.g. `{"integrator": {"temperature_k": 310}}` or
`{"solvent": {"explicit": {"padding_nm": 1.2}}}`. `duration_ps` sets the
recorded stage's length (free NPT in explicit solvent, NVT in implicit).

## Reading the convergence report

After an explicit run, `job_status` reports whether the last NPT stage settled,
judged over its second half:

- **density** inside 0.98-1.04 g/mL (a protein in water is about 1.01-1.03);
- **temperature** within 5 K of the target;
- **volume drift** under 1% between the start and end of that window.

A failure is a warning, not an error: the outputs are still there. Say which
check failed and suggest running longer (a larger `duration_ps`) before using
the system for production. A density far below the window usually means the
box has not finished shrinking.

## Protein-ligand systems

Explicit solvent only (implicit solvent with ligands is refused).

```text
From docking:
1. vina_dock(receptor_pdb_ref=pdb_rec, ligand_sdf_ref=sdf_lig, ...)  -> complex pdb_..., pose_sdf_ref sdf_pose
2. md_equilibrate(structure_ref=pdb_rec, ligand_refs=["sdf_pose"])    -> MDeq with the ligand
3. md_simulate(mdeq_job_id=...)                                      -> production, same ligand parameters

From a crystal structure, ligand with a CCD code:
1. fetch_and_clean_pdb(pdb_id="181L", keep_ligands=true)             -> pdb_...
2. md_equilibrate(structure_ref=pdb_..., crystal_ligands=[{"resname": "BNZ"}])

From a crystal structure, any other ligand (LIG, UNL, an uploaded co-crystal):
1. prepare_crystal_ligand(structure_ref=pdb_x, resname="LIG", chain="A", resnum=501)
     -> sdf_ref (crystal pose, every hydrogen), smiles_ref, report
2. Tell the user the formula, charge, stereocentres, altloc used and the other heterogens.
3. md_equilibrate(structure_ref=pdb_x, ligand_refs=[sdf_ref])
```

- Pass the docking result's **receptor** as `structure_ref` and its
  **pose_sdf_ref** in `ligand_refs`. The docked complex PDB is for viewing: its
  ligand has no bond orders and only polar hydrogens, so it is refused.
- A crystal ligand with a CCD code is picked by residue name (add `chain` and
  `resnum` when there are several copies) and its bond orders come from the
  dictionary. `template_ref` (a stored `sdf_`/`smiles_`) overrides it; a SMILES
  string is refused.

### Ligands without a CCD code

A ligand in a PDB file is coordinates, not chemistry: no bond orders, often no
hydrogens, sometimes two conformations. Its chemistry comes from the file's own
hydrogens or from a template -- never from your reading of it.

- **Never derive a SMILES from a PDB with `Chem.MolFromPDBBlock(..., sanitize=True)`.**
  Without bond orders RDKit makes every bond single and fills valences with
  invented hydrogens: aromatic rings become saturated, a nitrile becomes
  CH2-NH2. It sanitizes cleanly and is the wrong molecule. In python_execute use
  `aevom.ligand_from_pdb(pdb_ref, "LIG")` instead.
- **Never type a SMILES** into a tool argument or into code. Pass `sdf_ref` /
  `smiles_ref`. A user's SDF or SMILES is stored once and passed as `template_ref`.
- **Read the status, do not work around it.** `prepare_crystal_ligand` refuses
  with:
  - `needs_template`: the file has heavy atoms only, so its tautomer and charge
    cannot be read from it. Ask the user for the compound's SDF or SMILES (or
    registry ID), and call again with `template_ref`.
  - `charge_needed`: a charged compound; ask the user for its net charge and pass
    `expected_charge`. Do not pick one of the charges the error lists.
  - `template_mismatch`: the template disagrees with the file's hydrogens on the
    atoms listed. It is a different molecule or protonation state; ask where each
    came from.
  - `hydrogens_incomplete`: only some hydrogens (docking output). Use the docking
    pose SDF, or a template.
  - `ambiguous_residue`: give `chain` and `resnum`.
- **Alternate conformations:** the report lists each altloc's occupancy and how
  far it is from the one used (the highest occupancy, by default). Say so, and
  offer the other as a second run when they differ by more than about 1 Å.
- **Other heterogens** (substrates, cofactors) are removed by md_equilibrate
  unless they are prepared and passed in `ligand_refs` too. The report lists them:
  tell the user before starting, not after. The ligand's own residue in
  `structure_ref` is replaced by its SDF and reported as removed; that is
  expected.
- **If preparation fails, stop and report.** Do not switch to apo, implicit
  solvent or another ligand without asking.
- **Parameters:** OpenFF Sage 2.3.0 for the ligand, next to AMBER-FB15 and
  TIP3P-FB for protein and water (a mixed pairing, recorded as such).
- **Charges:** NAGL by default (a graph-network model of AM1-BCC, under a
  second). `charge_method="am1bcc"` runs AmberTools AM1-BCC instead: minutes for
  a drug-sized ligand; worth it for unusual chemistry or when the user asks for
  the classic method. The method and the charges are stored with the job.
- **Protonation is as given**: the docked SDF's state, the file's hydrogens or
  the template's for a prepared crystal ligand, or the dictionary's form for a
  CCD one. It is not recomputed for pH. Check the formal charge `job_status`
  reports; a `ligand_charge` warning flags a large one.
- **Checks:** the ligand's heavy atoms are restrained with the protein during
  heating and restrained NPT. Convergence includes `ligand_rmsd_nm`, its
  movement in the pocket during the last stage (limit 0.3 nm). In production
  each chunk reports its ligand RMSD, and a `ligand_left_pocket` warning
  (over 0.5 nm) means the ligand may have left: say so, it matters more than
  any score.
- Production rebuilds the same system, with the ligand's stored charges, so an
  MDsm continues the MDeq exactly.

## Inputs

Ligands are kept only when you name them (above). Other ligands and
heterogens are removed and reported (`heterogens_removed`); metal ions get
their own warning (`metal_removed`) because the protein around a structural
metal is not reliable without it. Say so when it happens. A structure that
already has a periodic box and water is used as it is (`solvated_input`), with
no water or ions added (not with ligands).

## Production (MDsm)

```text
4. md_simulate(mdeq_job_id="7f3c...")          -> "Queued MDsm job 9a1b..." (waits for the MDeq)
5. (later, once) job_status(job_id="9a1b...")  -> chunks stored so far, speed, ETA; then the playback copy
```

- Pass the MDeq's `job_id` straight away, even while it is still running: the
  MDsm waits for it, and fails with the reason if the MDeq fails. Or give a
  finished MDeq's `openmm_state` reference as `checkpoint_ref`.
- Defaults: 100 ns of NPT at 4 fs, continuing the MDeq's system and velocities
  with the same force field and settings. The whole system is recorded every
  10 ps as XTC, in 10 ns chunks.
- **Time:** about 35 minutes per 100 ns on the GPU for a protein of about 24k
  atoms with water (about 4,000 ns/day with cuPotential on an L40S), roughly
  proportionally longer for bigger systems. Without cuPotential (implicit
  solvent, or a job that falls back with a `cupotential_fallback` warning) it
  is about 3x slower. Say so and ask before starting; offer a shorter `duration_ns`.
- **CPU:** a CPU run measures its own speed in its first half minute and stops
  if it would take longer than 2 hours (100 ns on CPU is days). Never set
  `allow_cpu_long_run` unless the user has agreed to wait that long.
- **Storage:** frames take about 4 bytes per atom; a session holds 5 GB. For a
  small protein the default is about 0.4 GB. Fewer frames (a larger
  `trajectory_interval_ps`) or the protein only
  (`parameters={"production": {"trajectory_atoms": "solute"}}`) cut it down;
  more frames (a smaller interval) cost more.
- **Partial results:** each finished chunk is stored as soon as it is done,
  with its energy log, and `job_status` lists them: `python_execute` can
  analyse them while the run continues.
- **Restarts:** if the MD service restarts, the job resumes by itself, from its
  last local checkpoint (at most 1 ns lost) or from the last stored chunk (at
  most one chunk). `job_status` reports a `resumed` warning; nothing to redo.
- **Playback:** when the run finishes, a playback copy (the protein, imaged
  and superposed, at most 5,000 frames) plays from the Task strip. The full
  chunks stay stored for analysis.

## Outputs

When an MDeq's `job_status` reports `completed` it lists five references:

- the topology (`pdb`) and trajectory (`dcd`) of the protein alone, which is
  what the viewer plays;
- the log (`csv`) of energies, temperature and (explicit solvent) box volume
  and density;
- the whole equilibrated system (`pdb`, with water, ions and the box);
- an OpenMM state (`openmm_state`, XML: positions, velocities and box), for a
  later run to continue from;
- with ligands, the ligands (`sdf`) at the end with their partial charges.

It also reports the platform, device, seed, the system's size and, for explicit
solvent, the convergence result.

## Conserved waters for docking

Docking usually strips the water out of a pocket, and for most targets that is
right. When the water is structural -- bridging the ligand to the protein
rather than filling space -- stripping it costs real accuracy: on nine BET
self-dockings the conserved waters take pose recovery from 2/9 to 9/9.

**Try `crystal_waters` first.** Comparing co-crystals and keeping the waters
they agree on is the more reliable route, and it costs seconds rather than
GPU-minutes: give it two or more structures of the site, fetched with
`keep_waters=true`. Where two co-crystals agree on a water, a 4 ns apo run
recovered about half of them, so MD is the fallback, not the first choice.

```text
1. fetch_and_clean_pdb(pdb_id="7RUH", keep_waters=true, keep_ligands=true)  -> pdb_a
2. fetch_and_clean_pdb(pdb_id="7RUI", keep_waters=true, keep_ligands=true)  -> pdb_b
3. crystal_waters(structures=[{ref: pdb_a, chain: "A", ligand: "7QZ"},
                              {ref: pdb_b, chain: "A", ligand: "7QZ"}])  -> table + receptor
4. vina_dock(receptor_pdb_ref=<receptor>, remove_water=false)
```

Each water comes back as seen in k of N structures, with its partners in the
reference's own numbering. `min_fraction` (default 1.0) is the one threshold
that matters: with many structures, one poorly resolved entry vetoes every
water at 1.0. A structure that has no water modelled in the site is reported
as missing data -- say so rather than calling the pocket dry.

Every structure must be anchored on a ligand **in the same pocket**: a
structure whose anchor lands in another site is excluded and named, because
waters from two pockets cannot be the same waters. Check which site each
entry's ligand occupies before choosing anchors -- in a two-domain enzyme like
PGK the substrate and the nucleotide sit 20 A apart. Structures worse than
3.5 A resolution are left out too (`max_resolution_a`), since their water
positions are not determined; do not raise `max_fit_rms_a` or
`max_resolution_a` to get a structure back in.

MD is for the case `crystal_waters` cannot answer: one structure only, or a
depositor who modelled no water -- CDK9's 3BLQ at 2.90 A has no site water at
all, and no threshold recovers a water that is not in the file. A simulation
does, because it puts water wherever water goes.

```text
1. fetch_and_clean_pdb(pdb_id="...")                 -> pdb_rec (no ligand)
2. md_equilibrate(structure_ref="pdb_rec")           -> MDeq job
3. md_simulate(mdeq_job_id=..., duration_ns=4,
               trajectory_interval_ps=2,
               hydration_center_a=[x, y, z])         -> MDsm job
4. conserved_waters(hydration_sites_ref=...,
                    receptor_ref="pdb_rec",
                    system_ref=<MDeq system_ref>)    -> a hydrated receptor
5. vina_dock(receptor_pdb_ref=..., remove_water=false)
```

To dock with a different set of waters than the thresholds chose, pass the
labels from the table to `prepare_receptor(keep_waters=[...])`. `remove_water`
is not a selector: `false` keeps every water in the receptor it is given.

Simulate the pocket **empty**. The question is where water sits when a ligand
is not there, and the sites largely survive the ligand arriving: Rudling found
that a simulation run without the ligand still reproduced 58% of the crystal
waters in the complex, and 77% of the bridging ones.

`hydration_center_a` is the docking box centre, in the frame of the structure
given to `md_equilibrate`. Giving it turns the analysis on and restrains the
protein's heavy atoms, which is not an optimisation: an unrestrained pocket
changes shape during the run and a "site" becomes an average over shapes.
4 ns is enough -- occupancy and enthalpy converge inside 1 ns and entropy by
about 2.5 ns, and 20 ns buys nothing.

`conserved_waters` keeps a site when water sat there for at least
`min_occupancy` of the run (default 0.5) and held at least `min_hbonds`
hydrogen bonds (default 1) for at least `hbond_occupancy` of it (default 0.5).
Re-running with other thresholds re-reads the map and does not re-simulate, so
trying another is cheap.

Both defaults were measured against BRD4's crystal waters rather than reasoned
about, and both are lower than they look like they should be. `min_hbonds=2`
sounds right -- a bridging water makes two bonds -- and on a 4 ns apo run of
6SWQ it kept one site and recovered none of the six binding-site waters, while
`min_hbonds=1` recovered two of the three bridging ones. The reason is that the
run is apo: the bond a bridging water will make to the ligand is not there to
count yet, so asking for two protein bonds removes the waters worth keeping.
Raising `min_occupancy` past about 0.7 did the same thing.

Three things to tell the user plainly:

- **Keeping every site is worse than keeping none.** A pocket full of water
  has nowhere for the ligand to sit. If the tool keeps more than a handful,
  raise the thresholds rather than docking into it.
- **No sites is a real answer.** Some pockets are solvated by bulk, and the
  tool says what the best occupancy was so the user can judge. Do not loosen
  the thresholds until something appears and then report that as a finding.
- **The map belongs to one pocket conformation.** It is not transferable to a
  structure whose binding site differs by much: agreement falls from over 80%
  to about a third by 1.5 A of binding-site RMSD. The tool superposes and
  warns, but a warning is not a repair.

If the run reports that the site deformed by more than 0.5 A, the restraint
was too weak and the sites are not worth thresholding -- raise
`restraint_k_kj_mol_nm2` and run it again.

## Showing a run

When the user asks to see a run, `job_status(job_id, show="live")` points the
viewer at a running job: its latest frame, refreshed every few seconds, with
temperature, density and energy in an overlay. `show="play"` plays a finished
job's trajectory (the protein; for MDsm the playback copy) with a playback bar.
Asking for `live` on a finished job plays it instead, and `play` on a running
one follows it live. Do not call it unasked: the user can click the job's chip
in the Task strip for the same thing.

## Analysing a run

Write the analysis yourself in `python_execute` with MDTraj; there is no RDF or
RMSD tool. `job_status` gives the references:

- **MDsm:** the chunk references (`xtc`, 10 ns each, in order) and
  `recorded_topology_ref` (a `pdb` of every recorded atom: protein, ligands,
  water and ions, unless the run recorded the protein only).
- **MDeq:** `topology_ref` and `trajectory_ref` (`dcd`), the protein only: no
  water, so solvent analyses need an MDsm. Its `csv` log has energies,
  temperature and density over time.

`aevom.load_trajectory(refs, topology_ref, selection=..., stride=...)` returns an
MDTraj `Trajectory` in nm and ps, with the periodic box of every frame;
`aevom.iter_trajectory(...)` yields one chunk at a time for a whole long run.
Load only the atoms the analysis needs (`selection="water and name O"`,
`"protein and backbone"`): a whole 10 ns chunk of a 25,000-atom system is about
0.3 GB decoded, and loads past 2 GB are refused with advice.

- **Time:** `python_execute` stops after 120 s (`timeout_seconds` up to 120).
  `md.compute_rdf` evaluates every pair it is given, so for water O-O pair a few
  hundred reference oxygens with all of them, and stride the frames (every 10th
  frame of a chunk is 100 frames, 100 ps apart).
- **Plots:** draw with matplotlib and pass the figure to
  `aevom.show_figure(fig, caption=...)`. It returns a markdown image line; put
  that line in your reply, as is, and the plot appears in the chat.

```python
import numpy as np
import mdtraj as md
import matplotlib.pyplot as plt

t = aevom.load_trajectory(chunks[:1], top_ref, selection="water and name O", stride=10)
oxygens = np.arange(t.n_atoms)
reference = oxygens[:: max(1, t.n_atoms // 300)]           # about 300 reference oxygens
pairs = t.topology.select_pairs(reference, oxygens)
r, g = md.compute_rdf(t, pairs, r_range=(0.2, 1.0), bin_width=0.005)
print(f"{t.n_frames} frames; first peak at {r[np.argmax(g)]:.3f} nm (g = {g.max():.2f})")

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(r, g)
ax.set_xlabel("r (nm)")
ax.set_ylabel("g(r)")
ax.set_title("Water O-O RDF")
aevom.show_figure(fig, caption="Water O-O RDF")   # -> ![Water O-O RDF](/api/images/png_...)
```

Report the numbers with the plot (here the first peak, near 0.28 nm for water),
and say which frames were used.
