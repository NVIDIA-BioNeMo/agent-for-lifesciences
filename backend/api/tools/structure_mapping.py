# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact observed-chain mapping from untouched native mmCIF.

Reject gaps, ambiguous numbering and incomplete backbones rather than silently
stitching a construct for design. Canonical UniProt sequences are separate data.
"""
import io
import math

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

from api.selections.structure import parse_structure_atoms
from api.storage.mmcif_numbering import build_numbering_map

def observed_chain(content: bytes, target: str, partner: str) -> dict:
    """Validate the chain against the numbering and connectivity RFD4 consumes."""
    try:
        cif = MMCIF2Dict(io.StringIO(content.decode("utf-8")))
    except Exception as exc:
        raise ValueError("Cannot parse native mmCIF; supply the original coordinate file") from exc
    required = ("id", "auth_asym_id", "auth_seq_id", "label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z")
    count = len(cif.get("_atom_site.id", []))
    if (not count or any(len(cif.get(f"_atom_site.{key}", [])) != count for key in required)
            or any(len(v) != count for k, v in cif.items() if k.startswith("_atom_site."))):
        raise ValueError("Native mmCIF must contain complete atom coordinates and author/label residue identifiers")
    if any(not math.isfinite(float(v)) for axis in ("Cartn_x", "Cartn_y", "Cartn_z") for v in cif[f"_atom_site.{axis}"]):
        raise ValueError("Native mmCIF contains nonfinite atom coordinates")
    if len(set(cif.get("_atom_site.pdbx_PDB_model_num", ["1"]))) != 1:
        raise ValueError("Multiple coordinate models are unsupported; supply a native single-model structure")
    atoms = parse_structure_atoms(content)
    poly_types = dict(zip(cif.get("_entity_poly.entity_id", []), cif.get("_entity_poly.type", [])))
    entities = dict(zip(cif.get("_struct_asym.id", []), cif.get("_struct_asym.entity_id", [])))
    if not poly_types or not entities:
        raise ValueError("Native mmCIF polymer entity metadata is required; do not use a rebuilt coordinate-only CIF")
    protein = [a for a in atoms if a.label_seq is not None and
               poly_types.get(entities.get(a.label_chain)) == "polypeptide(L)"]
    chains = sorted({a.auth_chain for a in protein})
    if not target:
        if len(chains) != 1:
            raise ValueError(f"Specify target_chain using an author protein-chain ID; available: {chains}")
        target = chains[0]
    if target not in chains:
        raise ValueError(f"target_chain {target!r} is not an observed protein chain; available: {chains}")
    if partner and (partner == target or partner not in chains):
        raise ValueError("partner_chain must be a different observed protein chain in the same structure")
    selected = [a for a in protein if a.auth_chain == target]
    labels = {a.label_chain for a in selected}
    if len(labels) != 1:
        raise ValueError("The author target chain maps to multiple polymer label chains; choose an unambiguous native target")
    label_chain = labels.pop()
    # Unnumbered solvent/non-polymer rows must not invalidate the target chain.
    expected = sum(
        chain == label_chain and seq not in (".", "?") and alt in (".", "?", "A", "1")
        for chain, seq, alt in zip(cif["_atom_site.label_asym_id"],
            cif["_atom_site.label_seq_id"], cif.get("_atom_site.label_alt_id", ["."] * count))
    )
    if len(selected) != expected:
        raise ValueError("Some target atom rows could not be read by the RFD4 numbering parser; supply a compatible native mmCIF")
    if {a.auth_chain for a in protein if a.label_chain == label_chain} != {target}:
        raise ValueError("Target label chain has conflicting author chain IDs")
    residues: dict[int, list] = {}
    author_ids = {}
    for atom in selected:
        if atom.label_seq <= 0:
            raise ValueError("Target residues require positive label_seq_id values")
        identity = (atom.auth_seq, atom.ins_code, atom.comp_id)
        if atom.label_seq in residues and residues[atom.label_seq][0] != identity:
            raise ValueError("Conflicting author/label residue mapping in target chain")
        if atom.residue_key in author_ids and author_ids[atom.residue_key] != atom.label_seq:
            raise ValueError("An author residue maps to multiple label residues")
        author_ids[atom.residue_key] = atom.label_seq
        residues.setdefault(atom.label_seq, [identity, set()])[1].add(atom.name)
    order = list(residues)
    raw_labels = {int(seq) for chain, seq in zip(cif["_atom_site.label_asym_id"], cif["_atom_site.label_seq_id"])
                  if chain == label_chain and seq not in (".", "?")}
    if raw_labels != set(order):
        raise ValueError("Some target residues lack a supported alternate conformation; no residues were omitted")
    if order != list(range(min(order), max(order) + 1)):
        raise ValueError("Target has missing/internal label residues or reordered atoms; choose an intact domain in a native structure, not a stitched sequence")
    numbering = build_numbering_map(content)
    for label, ((author, insertion, _), _) in residues.items():
        translated = numbering.lookup(target, author, insertion)
        if translated is None or (translated.chain_id, translated.seq_id) != (label_chain, label):
            raise ValueError("Target numbering cannot be translated unambiguously by the RFD4 compiler")
    if any(chain == label_chain for chain, _ in numbering.breaks):
        raise ValueError("Target has a backbone break; choose an intact native domain so RFD4 and prediction use the same sequence")
    mapping, sequence = [], []
    for index, (label, ((author, insertion, comp), names)) in enumerate(residues.items(), 1):
        if comp not in protein_letters_3to1:
            raise ValueError(f"Unsupported observed target residue {comp} at {target}{author}{insertion}; no canonical substitution was made")
        if not {"N", "CA", "C"}.issubset(names):
            raise ValueError(f"Incomplete target backbone at {target}{author}{insertion}; choose a complete native domain")
        sequence.append(protein_letters_3to1[comp])
        mapping.append({"sequence_index": index, "auth_chain": target, "auth_seq": author,
                        "ins_code": insertion, "label_chain": label_chain, "label_seq": label, "comp_id": comp})
    warnings = []
    entity = entities.get(label_chain)
    declared = sum(e == entity for e in cif.get("_entity_poly_seq.entity_id", [])) if entity else 0
    if declared > len(mapping):
        warnings.append(f"Only {len(mapping)} observed residues are used; {declared - len(mapping)} declared terminal/construct residues lack coordinates. No missing residues were invented.")
    if "branched" in cif.get("_entity.type", []) or any("saccharide" in t.lower() for t in cif.get("_chem_comp.type", [])):
        warnings.append("The native structure contains carbohydrate/glycan context. Protein-only prediction does not validate glycan accessibility.")
    if len(target) > 1 or len(label_chain) > 1:
        warnings.append("Multi-character chain IDs are preserved; downstream PDB conversion may require an explicit analysis-copy remapping.")
    return {"target_chain": target, "target_label_chain": label_chain, "partner_chain": partner or None,
            "target_length": len(sequence), "sequence": "".join(sequence), "residue_mapping": mapping, "warnings": warnings}


def native_identity(content, label_chain):
    """Read native entity identity; expression-host taxonomy is never used."""
    cif = MMCIF2Dict(io.StringIO(content.decode("utf-8")))
    entities = dict(zip(cif.get("_struct_asym.id", []), cif.get("_struct_asym.entity_id", [])))
    entity = entities[label_chain]
    accessions = {
        accession for ent, db, accession in zip(
            cif.get("_struct_ref.entity_id", []), cif.get("_struct_ref.db_name", []),
            cif.get("_struct_ref.pdbx_db_accession", []))
        if ent == entity and db in {"UNP", "UNIPROT"} and accession not in {"?", "."}
    }
    taxa = set()
    for category, field in (("entity_src_gen", "pdbx_gene_src_ncbi_taxonomy_id"),
                            ("entity_src_nat", "pdbx_ncbi_taxonomy_id")):
        taxa.update(taxon for ent, taxon in zip(cif.get(f"_{category}.entity_id", []),
                    cif.get(f"_{category}.{field}", [])) if ent == entity and taxon.isdigit())
    return {"entity_id": entity, "uniprot_accessions": sorted(accessions), "taxon_ids": sorted(taxa)}


