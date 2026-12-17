# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Canonical geometric hotspot proposal and exact epitope mapping.

These are hypotheses from protein coordinates, never validated binding sites.
Only first-party code executes; skills describe how to use the selection tool.
"""
import re
from urllib.parse import urlsplit
from Bio.Data.PDBData import protein_letters_3to1

from copy import deepcopy
from io import StringIO
from itertools import combinations
import numpy as np
from Bio.PDB import MMCIFIO, MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.SASA import ShrakeRupley
STANDARD = set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split())
HYDRO = set('ALA VAL LEU ILE MET PHE TYR TRP PRO'.split())
BACKBONE = {'N', 'CA', 'C', 'O', 'OXT'}

def prepare_hotspots(text, target, partner, epitope):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Supply native PDB or mmCIF text')
    cif = text.lstrip().startswith('data_')
    parser = MMCIFParser(QUIET=True) if cif else PDBParser(QUIET=True)
    data = MMCIF2Dict(StringIO(text)) if cif else None
    source = StringIO(text)
    if cif and '_atom_site.pdbx_PDB_ins_code' not in data:
        # Biopython requires this optional column. Normalize only the analysis
        # input; the caller's deposited bytes and stored structure stay intact.
        data['_atom_site.pdbx_PDB_ins_code'] = ['?'] * len(data['_atom_site.auth_asym_id'])
        writer = MMCIFIO()
        writer.set_dict(data)
        source = StringIO()
        writer.save(source)
        source.seek(0)
    model = next(parser.get_structure('native', source).get_models())
    if target not in model or partner == target or (partner is not None and partner not in model):
        raise ValueError('Resolve distinct target/partner author chains first')
    labels = {}
    if cif:
        count = len(data['_atom_site.auth_asym_id'])
        insertions = data.get('_atom_site.pdbx_PDB_ins_code', ['?'] * count)
        for ch, num, ins, lc, ln in zip(
            data['_atom_site.auth_asym_id'], data['_atom_site.auth_seq_id'], insertions,
            data['_atom_site.label_asym_id'], data['_atom_site.label_seq_id']):
            if ln in ('.','?'): continue
            key = (ch, int(num), '' if ins in ('.','?') else ins.strip())
            value = (lc, int(ln))
            if key in labels and labels[key] != value:
                raise ValueError('Ambiguous author-to-label residue mapping')
            labels[key] = value
    for chain in list(model):
        if chain.id not in (target, partner):
            model.detach_child(chain.id)
            continue
        for res in list(chain):
            if res.id[0] != ' ' or res.resname not in STANDARD:
                chain.detach_child(res.id)
                continue
            for atom in list(res):
                if atom.element in ('H','D'): res.detach_child(atom.id)
        if not len(list(chain.get_atoms())):
            raise ValueError('Requested chain lacks standard protein atoms')
    allowed = None
    if epitope is not None:
        allowed = set()
        for item in epitope:
            if not isinstance(item, (tuple,list)) or len(item) != 2 or type(item[0]) is not int or not isinstance(item[1], str):
                raise ValueError('Epitope requires (author number, insertion code) pairs')
            allowed.add((item[0], item[1].strip()))
        known = {(r.id[1], r.id[2].strip()) for r in model[target]}
        if not allowed or not allowed <= known:
            raise ValueError('Empty epitope or residue absent from target')
    return model, labels, allowed


def hotspot_rows(model, target, partner, labels, allowed):
    isolated = deepcopy(model[target])
    sr = ShrakeRupley(probe_radius=1.4, n_points=200)
    sr.compute(isolated)
    if partner is not None:
        sr.compute(model)
        partner_xyz = np.array([a.coord for a in model[partner].get_atoms()])
    rows = []
    for res in isolated:
        identity = (res.id[1], res.id[2].strip())
        if allowed is not None and identity not in allowed: continue
        if res.resname == 'CYS' or 'CA' not in res: continue
        side = [a for a in res if a.name not in BACKBONE]
        if not side: continue
        exposed = sum(a.sasa for a in side)
        if exposed < 10: continue
        xyz = np.array([a.coord for a in side])
        contacting = np.ones(len(side), dtype=bool)
        buried, pairs = None, None
        if partner is not None:
            distances = np.linalg.norm(xyz[:,None]-partner_xyz[None,:], axis=-1)
            hits = distances <= 4.5
            contacting = hits.any(axis=1)
            bound = model[target][res.id]
            buried = max(0., exposed-sum(bound[a.id].sasa for a in side))
            if not contacting.any() or buried < 5: continue
            pairs = int(hits.sum())
        weight = 1.25 if res.resname in {'PHE','TYR','TRP'} else (1. if res.resname in HYDRO else .35)
        score = (buried if partner is not None else exposed)*weight
        atoms = [a for a, keep in zip(side, contacting) if keep]
        representative = min(atoms, key=lambda a: (-a.sasa, a.name)).name
        label_chain, label_seq = labels.get((target, *identity), (None, None))
        rows.append(dict(author_chain=target, author_residue=identity[0], insertion_code=identity[1],
            label_chain=label_chain, label_seq_id=label_seq, residue=res.resname,
            representative_atom=representative, score=float(score),
            exposed_sasa_A2=float(exposed), buried_sasa_A2=buried, native_atom_pairs=pairs,
            center_A=xyz[contacting].mean(axis=0).tolist()))
    return sorted(rows, key=lambda r: (-round(r['score'],8), r['author_residue'], r['insertion_code']))


def propose_hotspots(text, target, partner=None, epitope=None, count=3, max_candidates=24):
    if type(count) is not int or not 1 <= count <= 4:
        raise ValueError('Request 1 to 4 hotspot residues')
    if type(max_candidates) is not int or not count <= max_candidates <= 32:
        raise ValueError('Candidate cap must be between count and 32')
    model, labels, allowed = prepare_hotspots(text, target, partner, epitope)
    ranked = hotspot_rows(model, target, partner, labels, allowed)
    rows = ranked[:max_candidates]
    mode = 'native_interface' if partner is not None else ('user_patch' if allowed is not None else 'exploratory_surface')
    centers = np.array([r['center_A'] for r in rows])
    minimum = 1 if count == 1 or (allowed is not None and len(allowed) == 1) else 2
    if len(rows) >= minimum:
        distances = np.linalg.norm(centers[:,None]-centers[None,:], axis=-1)
        for size in range(min(count,len(rows)), minimum-1, -1):
            best = None
            for ids in combinations(range(len(rows)),size):
                diameter = max((float(distances[i,j]) for i,j in combinations(ids,2)), default=0.)
                if diameter > 10: continue
                patch = sorted((rows[i] for i in ids), key=lambda r: (r['author_residue'], r['insertion_code']))
                key = (-round(sum(r['score'] for r in patch),8), round(diameter,8),
                       tuple((r['author_residue'],r['insertion_code']) for r in patch))
                if best is None or key < best[0]: best = (key,patch,diameter)
            if best is not None:
                return dict(mode=mode, hypothesis=True, selected=best[1], diameter_A=best[2],
                    requested_count=count, selected_count=size, eligible_count=len(ranked),
                    considered_count=len(rows), truncated=len(ranked)>len(rows), ranked=rows,
                    interpretation='Geometry proposal, not a validated energetic hotspot or functional epitope')
    raise ValueError('No compact eligible patch within the supplied constraints and candidate cap')


def validate_evidence(evidence, identity):
    if not isinstance(evidence, list) or len(evidence) > 12:
        raise ValueError("evidence must be a list of at most 12 attributed source claims")
    for source in evidence:
        if not isinstance(source, dict) or set(source) != {"source_url", "accession", "taxon_id", "claim"}:
            raise ValueError("Each evidence claim requires source_url, accession, taxon_id and claim")
        if any(not isinstance(source[k], str) or not source[k].strip() for k in ("source_url", "accession", "claim")):
            raise ValueError("Evidence URLs, accessions and claims must be nonempty strings")
        if type(source["taxon_id"]) is not int or source["taxon_id"] <= 0:
            raise ValueError("Evidence taxon_id must be a positive integer")
        url = urlsplit(source["source_url"])
        if url.scheme != "https" or not url.netloc or url.username or url.password:
            raise ValueError("Evidence source_url must be an HTTPS publication or database URL")
        if len(source["claim"]) > 2000:
            raise ValueError("Keep each attributed evidence claim below 2000 characters")
        if (source["accession"] not in identity["uniprot_accessions"]
                or str(source["taxon_id"]) not in identity["taxon_ids"]):
            raise ValueError("Evidence accession/species does not match the native target entity")
    return evidence


def map_epitope(residues, numbering, mapping, sequence, *, canonical=None):
    """Map only verified identities, rejecting offsets, mismatches and ambiguity."""
    if numbering not in {"author", "observed", "canonical"}:
        raise ValueError("Explicit residues require numbering=author, observed or canonical")
    if not isinstance(residues, list) or not 1 <= len(residues) <= 500:
        raise ValueError("Provide 1 to 500 candidate epitope residues; no silent widening")
    offset = None
    if numbering == "canonical":
        if not isinstance(canonical, str) or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+", canonical):
            raise ValueError("Canonical input must be a raw standard protein sequence")
        starts = [m.start() for m in re.finditer(f"(?={re.escape(sequence)})", canonical)]
        if len(starts) != 1:
            raise ValueError("Observed sequence must occur exactly once, unchanged and contiguous, in the canonical sequence; resolve constructs/mutations or ambiguous mappings first")
        offset = starts[0]
    rows = []
    seen = set()
    for item in residues:
        if (not isinstance(item, dict) or set(item) - {"number", "insertion_code", "amino_acid"}
                or type(item.get("number")) is not int
                or not isinstance(item.get("amino_acid"), str)
                or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]", item["amino_acid"])):
            raise ValueError("Each residue requires an integer number and its uppercase one-letter amino_acid")
        insertion = item.get("insertion_code", "")
        if not isinstance(insertion, str) or len(insertion) > 1 or (insertion and not insertion.isalnum()):
            raise ValueError("Insertion codes must be empty or one alphanumeric character")
        if numbering != "author" and insertion:
            raise ValueError("Insertion codes apply only to author numbering")
        if numbering == "author":
            matches = [r for r in mapping if (r["auth_seq"], r["ins_code"]) == (item["number"], insertion)]
        else:
            index = item["number"] - (offset if numbering == "canonical" else 0)
            matches = [r for r in mapping if r["sequence_index"] == index]
        if len(matches) != 1:
            raise ValueError(f"Residue {item['number']}{insertion} is absent or ambiguous in the prepared observed target")
        row = matches[0]
        if protein_letters_3to1[row["comp_id"]] != item["amino_acid"]:
            raise ValueError(f"Amino-acid mismatch for residue {item['number']}{insertion}; no offset or mutation was assumed")
        if row["sequence_index"] in seen:
            raise ValueError("Duplicate epitope residue identities are not allowed")
        seen.add(row["sequence_index"])
        rows.append({**row, "input_residue": item, "input_numbering": numbering})
    return rows


