#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline CLI builder for Aevom's self-hosted permissive open chemical space index.

Reads one or more SMILES (.smi/.tsv/.csv) or SDF (.sdf) files from open catalogs
(e.g., ZINC20/22 open subset, MolPort, ChEMBL, PubChem, Mcule, or internal libraries;
automatically excludes any Enamine catalog entries) and emits a mountable directory:

  <out_dir>/
    catalog.sqlite      # compound metadata & properties
    fingerprints.h5     # FPSim2 (MIT) 2D Morgan Tanimoto index
    fingerprints_u64.npy / mol_ids.npy
    substruct.bin       # RDKit SubstructLibrary (BSD-3-Clause)
    usrcat.usearch      # USearch (Apache-2.0) HNSW 3D USRCAT shape+pharmacophore index
    manifest.json

Usage (inside the rdkit container or environment with RDKit + FPSim2 + usearch):
  python3 scripts/build_chemspace_index.py \
      --input zinc22_open.smi \
      --output /data/chemspace \
      --catalog zinc22_open \
      --license open
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

# Allow invoking from repo root or inside services/rdkit container
_REPO_ROOT = Path(__file__).resolve().parent.parent
_RDKIT_DIR = _REPO_ROOT / "services" / "rdkit"
if _RDKIT_DIR.exists() and str(_RDKIT_DIR) not in sys.path:
    sys.path.insert(0, str(_RDKIT_DIR))


def _load_records(paths: list[Path], default_catalog: str, default_license: str, limit: int | None) -> list[dict[str, Any]]:
    from rdkit import Chem

    records: list[dict[str, Any]] = []
    for path in paths:
        suf = path.suffix.lower()
        if suf == ".sdf":
            suppl = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)
            for idx, mol in enumerate(suppl):
                if mol is None:
                    continue
                cid = mol.GetProp("_Name") if mol.HasProp("_Name") and mol.GetProp("_Name") else f"{path.stem}_{idx+1}"
                cat = mol.GetProp("catalog") if mol.HasProp("catalog") else default_catalog
                records.append({"id": cid, "smiles": Chem.MolToSmiles(mol), "catalog": cat, "license": default_license})
                if limit and len(records) >= limit:
                    return records
        elif suf in (".csv", ".tsv"):
            delim = "\t" if suf == ".tsv" else ","
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                for idx, row in enumerate(reader):
                    smi = row.get("smiles") or row.get("SMILES") or row.get("canonical_smiles") or ""
                    cid = row.get("id") or row.get("zinc_id") or row.get("compound_id") or f"{path.stem}_{idx+1}"
                    cat = row.get("catalog") or row.get("vendor") or default_catalog
                    if smi:
                        records.append({"id": cid, "smiles": smi, "catalog": cat, "license": default_license})
                    if limit and len(records) >= limit:
                        return records
        else:
            # Whitespace-separated .smi: "SMILES [ID [CATALOG]]"
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for idx, line in enumerate(fh):
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    smi = parts[0]
                    cid = parts[1] if len(parts) > 1 else f"{path.stem}_{idx+1}"
                    cat = parts[2] if len(parts) > 2 else default_catalog
                    records.append({"id": cid, "smiles": smi, "catalog": cat, "license": default_license})
                    if limit and len(records) >= limit:
                        return records
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Aevom self-hosted open chemical space index.")
    parser.add_argument("--input", "-i", nargs="+", required=True, help="Input .smi/.csv/.tsv/.sdf catalog files.")
    parser.add_argument("--output", "-o", required=True, help="Output directory for index files.")
    parser.add_argument("--catalog", default="open_catalog", help="Default catalog name (Enamine catalogs excluded).")
    parser.add_argument("--license", default="open", help="License metadata label (e.g., CC0, CC-BY-4.0, open).")
    parser.add_argument("--skip-3d", action="store_true", help="Skip ETKDGv3 + USRCAT 3D index generation.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum number of compounds to ingest.")
    args = parser.parse_args()

    from app.chemspace_local import build_local_index

    paths = [Path(p) for p in args.input]
    records = _load_records(paths, args.catalog, args.license, args.limit)
    manifest = build_local_index(
        records,
        args.output,
        build_3d_usrcat=not args.skip_3d,
        catalog_name=args.catalog,
        license_name=args.license,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
