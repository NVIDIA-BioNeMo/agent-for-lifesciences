---
name: Python Sandbox Reference
description: Worked examples for python_execute and the `aevom` client -- loading and storing PDB/SDF/SMILES/SAFE/arrays/tables, multi-record SDFs, analogue enumeration with aevom.enumerate_analogs, SA score, probe_grid and constrained_pose, MolStar visualization, PubChem and CCD lookups, and the `selection` dict and its residue helpers. Load before writing non-trivial sandbox code.
allowed_tools:
  - python_execute
---

# Python Sandbox Reference

The `python_execute` description lists what the sandbox allows and the `aevom`
helpers by name. This is the long form: a worked example for each helper, and
the shape of the `selection` dict. `help(aevom)` inside the sandbox shows the
same helpers' signatures.

**Cheminformatics beyond the basics** — all of RDKit is importable, including
the parts that are awkward to find:
```python
from rdkit.Chem.Scaffolds import MurckoScaffold   # scaffold extraction
from rdkit.Chem import rdFMCS                     # maximum common substructure
from rdkit.Chem import FilterCatalog              # PAINS / Brenk / NIH alerts
from rdkit.Chem import ChemicalFeatures, RDConfig # pharmacophore features
from rdkit.Chem import BRICS                      # retrosynthetic fragments

# Synthetic accessibility needs a helper: its scorer lives outside the RDKit
# package and reaching it requires sys, which the sandbox does not allow.
sa = aevom.sa_score("CC(=O)Oc1ccccc1C(=O)O")  # 1 (easy) to 10 (hard)
```

**Analogues of a lead, with `aevom.enumerate_analogs`:**
```python
# Every single-edit analogue: swap one substituent, or decorate an aromatic CH.
# `similarity_min` is enforced per product, so the bound is a guarantee rather
# than a hope -- which is what makes this the right tool when a task says the
# answer must stay within some Tanimoto of the molecule you started from.
analogs = aevom.enumerate_analogs(lead_smiles, similarity_min=0.7)
print(len(analogs))            # a few hundred from one lead, typically

# Chemistry of your own in mind? Pass the substituents. Do not write out the
# molecules: splicing a group into a ring by hand is where SMILES breaks, and
# broken ones vanish into `if mol is None: continue` without a count. RDKit
# does the attaching here, so an unparseable product is not reachable.
analogs = aevom.enumerate_analogs(
    lead_smiles, r_groups=["C#C", "SC(F)(F)F", "CN(C)S(=O)(=O)", "N1CCOCC1"],
    similarity_min=0.7,
)

# Filter locally before spending an oracle call on anything. Every
# drug-likeness bound is RDKit, so hundreds of molecules cost a second here and
# nothing at all in tool calls.
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski
keep = [s for s in analogs
        if Descriptors.MolWt(Chem.MolFromSmiles(s)) < 600
        and -1 <= Crippen.MolLogP(Chem.MolFromSmiles(s)) <= 5]
```
Enumerate and filter here, then score the survivors in ONE batched
`admet_predict` call, which takes up to 256 molecules for the price of one.
**Aim for a couple of hundred survivors, not tens.** Hand-writing a handful of
analogues one at a time is the common way a property-optimisation task is lost:
the molecule that clears the threshold is usually in the enumeration, and
usually was not one of the six somebody thought of. Hit rates in analogue
screening run at a few percent, so twenty candidates is a coin flip on whether
a satisfying molecule is even present. `r_groups` defaults to forty common substituents and can
be replaced; `decorate=False` keeps the heavy-atom count fixed. It does not
edit scaffolds -- no ring-heteroatom walks, no positional isomers -- so those
still have to be written by hand.
For a full descriptor-and-alerts panel over a list of molecules, prefer the
`molecule_gates` tool — it applies drug-likeness thresholds and reports which
ones each molecule fails. Use Python here when you need the intermediate
values, a custom threshold, or a calculation that tool does not do.

**Loading and storing data with `aevom`:**
```python
# Every artifact in the current session is already loadable -- you do NOT need
# to declare refs anywhere first. To act on all of them, enumerate the storage:
for ref in sorted(aevom.allowed_refs):      # every stored reference, e.g. 'sdf_..'
    if ref.startswith("sdf_"):
        mol = aevom.load_rdkit_mol(ref)     # loads lazily, only when accessed
        print(ref, aevom.canonical_smiles(mol))

# MSA artifacts contain A3M text, and text_* artifacts contain plain text.
# Use load_json only for JSON content.
msa = aevom.load_text("msa_abc12345")
output = aevom.load_text("text_abc12345")

# Load a PDB structure
pdb_data = aevom.load("pdb_abc12345")
coords = aevom.load_coords("pdb_abc12345")

# Load SDF as RDKit molecule
mol = aevom.load_rdkit_mol("sdf_xyz789ab")
from rdkit.Chem import Descriptors
mw = Descriptors.MolWt(mol)

# Store modified molecule
sdf = aevom.mol_to_sdf(mol)
new_ref = aevom.store_sdf(sdf, {"name": "modified"})

# Get canonical SMILES from molecule
smiles = aevom.canonical_smiles(mol)

# Store a smiles string
new_ref = aevom.store_smiles(smiles, {"name": "modified"})

# SAFE fragment notation, for generative models like GenMol and SAFE-GPT.
# (For a plain conversion prefer the smiles_to_safe / safe_to_smiles tools;
# reach for Python when you need to inspect or edit the fragments.)
safe_str = aevom.safe_from_smiles("CC(Cc1ccc(cc1)C(C(=O)O)C)C")
fragments = safe_str.split(".")
masked = aevom.scaffold_to_safe("C1CC(=O)NC1", 10, 15)  # scaffold + [*{10-15}]
safe_ref = aevom.store_safe(masked, description="Lactam scaffold, masked")
smiles = aevom.smiles_from_safe(aevom.load_safe("safe_abc12345"))

# Load a numeric array (e.g. a PAE / pLDDT matrix returned by a skill tool
# as an 'array_*' reference) and analyze it here rather than reading it as text
# A SMILES is not legible: OC(F)(F)c1ccccc1 and C(F)(F)Oc1ccccc1 differ only in
# which atom carries the ring, and one of them is a gem-fluorohydrin. Read the
# graph rather than the string when a structure matters.
d = aevom.describe_molecule(smiles)
print(d["formula"], d["groups"], d["rings"], d["unstable"])

# Load a stored CSV/TSV/JSON table directly into a pandas DataFrame
df = aevom.load_df("csv_abc12345")
filtered = df[df["CYP3A4_Veith"] < 0.5].copy()
sub_csv = aevom.store_csv(filtered, description="Filtered CYP3A4 subset")  # accepts DataFrame directly

# Or as plain Python dicts (numbers already parsed)
rows = aevom.load_table("csv_abc12345")
keep = [r for r in rows if r["CYP3A4_Veith"] < 0.5]
sub_csv = aevom.store_csv(keep, description="Filtered CYP3A4 subset")  # returns 'csv_...'

# An SDF reference may hold many molecules (every docked pose of a library, for
# one). load_sdf_records pairs each record with the reference that names it, so
# a pose can be handed straight to another tool. Never split an SDF on "$$$$"
# by hand: a molblock's first line is its title, so stripping the pieces shifts
# every record and none of them parse.
for ref, mol in aevom.load_sdf_records("sdf_abc12345"):   # ref is 'sdf_abc12345:3'
    if mol is not None:
        print(ref, Chem.MolToSmiles(mol))

pae = aevom.load_array("array_abc12345")
print(pae.shape, pae.mean(), pae.max())
sub_ref = aevom.store_array(pae[:120, 120:], description="interface PAE")
```

**Pocket interaction-energy maps with `aevom.probe_grid`:**
```python
# Where would a hydrophobe, a donor and an acceptor most want to sit?
# Same computation as the `probe_grid` tool, but you get the array instead of
# a summary -- use this when you want to cluster the wells, intersect the
# families, or score positions of your own.
grid = aevom.probe_grid("pdb_abc12345", center=[12.4, -3.1, 25.6])
phobe, donor, acceptor = grid          # default probes C_H, N_D, O_A

out = aevom.probe_grid("pdb_abc12345", center=[12.4, -3.1, 25.6],
                       size=[24, 24, 24], return_details=True)
origin, spacing = out["origin"], out["spacing"]
# grid point (i, j, k) sits at origin + spacing * (i, j, k)
```
Use the `probe_grid` tool instead when a ranked list of sites is all you need.

**Filtering linked fragments with `aevom.constrained_pose`:**
```python
# Can each candidate hold the fragments where they were posed? Same check the
# `fragment_link` tool runs, over as many candidates as you like -- the rejects
# never reach the transcript.
rows = aevom.constrained_pose(["sdf_frag0001", "sdf_frag0002"], candidates,
                              pocket_ref="pdb_abc12345")
kept = sorted((r for r in rows if r["verified"]), key=lambda r: r["strain"])
print(len(kept), "of", len(rows), "hold both poses")
for r in kept[:5]:
    print(r["smiles"], round(r["strain"], 1), r["min_protein_distance"])
```
Read strain and protein contact, not RMSD: the fragment atoms were pinned, so
the fit to the given poses is near zero by construction.

**Visualizing molecules in MolStar:**
```python
# Visualize RDKit molecule
mol = aevom.load_rdkit_mol("sdf_abc12345")
aevom.visualize(mol, label="My Molecule")

# Visualize SDF content directly
aevom.visualize(sdf_content, label="Aspirin")

# Create and visualize from SMILES
mol = aevom.mol_from_smiles("CCO")
mol = aevom.embed_mol_3d(mol)  # Generate 3D coords
aevom.visualize(mol, label="Ethanol")
```

**Searching PubChem:**
```python
# Search for a molecule by name
result = aevom.search_pubchem("Ibuprofen")
if result:
    print(f"CID: {result['cid']}")
    print(f"SMILES: {result['isomeric_smiles']}")
    
    # Get molecular properties
    props = aevom.get_pubchem_properties(result['cid'])
    print(f"MW: {props['molecular_weight']}")
    print(f"H-bond donors: {props['h_bond_donor_count']}")
    
    # Download 3D structure - returns a reference directly!
    sdf_ref = aevom.download_pubchem_sdf(result['cid'])
    print(f"Stored as: {sdf_ref}")  # e.g., "sdf_abc12345"
    
    # The reference can be used directly with tools like vina_dock
    # Or load for visualization/analysis:
    mol = aevom.load_rdkit_mol(sdf_ref)
    aevom.visualize(mol, label="Ibuprofen")
```

**Looking up CCD codes for OpenFold3:**
```python
# Look up PDB Chemical Component Dictionary code for a drug
ccd_code = aevom.lookup_ccd_code("imatinib")
print(f"CCD code: {ccd_code}")  # Output: STI

# This is essential for openfold3 protein-ligand predictions
# Use the returned code in: {"type": "ligand", "ccd_codes": ccd_code}
```

**When selection_ref is provided**, the `selection` variable contains:
```python
selection = {
    "query_id": "...",
    "molql": "...",  # The MolQL query that created this selection
    "atoms": [
        {
            "name": "CA",       # Atom name (str)
            "element": "C",     # Element symbol (str)
            "id": 123,          # Atom ID (int)
            "coords": [x, y, z], # 3D coordinates — LIST, not tuple!
            "residue": {
                "name": "ALA",      # Residue name (str)
                "seqNumber": 45,    # Sequence number (int), LABEL numbering (label_seq_id)
                "chainId": "A",     # Chain ID (str), LABEL numbering (label_asym_id)
                "authSeqNumber": 61,  # Author numbering: what the viewer shows and MolQL atom.resno matches
                "authChainId": "A",   # Author chain ID. Absent on selections stored by older versions
                "entityType": "polymer"  # or "non-polymer"
            }
        },
        ...
    ],
    "atom_count": 54,
    "residue_count": 12,
    "summary": "Selected 54 atoms in 12 residues",
    "provenance": "user",  # "user" = residues the person picked by hand; "agent" = made by a tool
    "name": "epitope"       # Present only when the selection was named
}
```

`selection` (and `aevom.load_selection(ref)`) is a dict with residue helpers, so you do not have to group atoms yourself:
```python
for r in selection.residues():   # each residue once, in order
    # r["chain"], r["number"]            author numbering (what the viewer shows)
    # r["label_chain"], r["label_seq"]   label numbering (what design tools call res_id)
    # r["name"], r["ins_code"], r["entity_type"], r["author_known"]
    # r["atoms"]    names of the atoms this selection holds in the residue
    # r["partial"]  True when that is only some of a standard residue's atoms
    ...
numbers = selection.residue_numbers("A")   # author residue numbers in chain A
```
To turn residues you computed into a selection other tools can use (shown to the user, used as a design hotspot), store them:
```python
ref = aevom.store_selection("pdb_abc12345", [56, "100-120"], chain="A", name="epitope")
```
Numbers are author numbering unless you pass `numbering="label"`.

A selection can hold chosen atoms rather than whole residues (the user right-clicks atoms in the viewer; select_residues takes `atoms`). Check `r["partial"]` before assuming a residue is complete. To store atoms, name them per residue or for all of them, e.g. `aevom.store_selection(ref, ["56:OH", "115:CB,CG"], chain="A")` or `aevom.store_selection(ref, [56, 115], chain="A", atoms="sidechain")` (also `backbone`, or a list of names).

**Examples:**

1. Distance between first two atoms:
```python
import numpy as np
a1, a2 = selection['atoms'][:2]
dist = np.linalg.norm(np.array(a1['coords']) - np.array(a2['coords']))
print(f"Distance: {dist:.2f} Angstroms")
```

2. Center of mass:
```python
import numpy as np
coords = np.array([a['coords'] for a in selection['atoms']])
com = coords.mean(axis=0)
print(f"Center of mass: ({com[0]:.2f}, {com[1]:.2f}, {com[2]:.2f})")
```

3. Load and analyze a predicted structure:
```python
# Load PDB or mmCIF from structure prediction
coords = aevom.load_coords("mmcif_abc12345")
center = coords.mean(axis=0)
print(f"Center of mass: {center}")
print(f"Structure has {len(coords)} atoms")
```

**Programmatic 3D Vision (Fischer et al. 2021 visual pose inspection in Python):**
```python
# 1. Inspect a bound complex (PDB or Boltz-2 mmCIF) for SASA burial,
#    unsatisfied buried polars, backbone vs sidechain H-bonds, mismatches,
#    twisted amides, clashes, and MMFF strain:
report = aevom.inspect_pose("mmcif_abc12345", template_smiles="CCO...")
print("Flags:", report["flags"])
print("Buried SASA %:", report["complementarity"]["buried_sasa_pct"])
print("Unsatisfied buried ligand polars:", report["unsatisfied_buried_polar"]["ligand"])
print("Unsatisfied buried protein polars:", report["unsatisfied_buried_polar"]["protein"])

# 2. Profile an apo or holo pocket (backbone/sidechain buried polar anchors & open rays):
pocket = aevom.pocket_profile("pdb_abc12345", center_or_ligand_ref="sdf_frag0", radius=6.0)
print("Top polar anchors:", pocket["polar_anchors"][:5])
print("Open growth rays:", pocket["open_directions"])

# 3. Inspect residues lining the corridor between two fragment anchors (or anchor -> probe minimum):
corr = aevom.corridor_residues("pdb_abc12345", "sdf_frag0", "sdf_frag1", radius=4.5)
print("Steric walls:", corr["steric_walls"])
print("Polar H-bond opportunities:", corr["polar_opportunities"])

# 4. Check post-Boltz or docked pose drift against input fragments or reference crystal pose:
drift = aevom.pose_drift(
    ["mmcif_sample1", "mmcif_sample2"],
    reference_refs=["sdf_frag0", "sdf_frag1"],
    pocket_ref="pdb_pocket",
)
print("Per-pose drift:", drift["poses"][0]["references"])
print("Multi-pose consensus:", drift["consensus"])

# 5. Load structured JSON bundles emitted by plip_interactions / probe_grid / fragment_exit_vectors:
geom = aevom.load_json("json_abc12345")
one_letter = aevom.three_to_one("MSE")  # -> "M" (replaces removed Bio.PDB.Polypeptide.three_to_one)
```
