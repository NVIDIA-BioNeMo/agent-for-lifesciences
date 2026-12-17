# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Self-hosted permissive open chemical space index & query engine.

Stack (100% permissive open source, zero Enamine products, zero PyTorch):
  - 2D Morgan Tanimoto: pure-NumPy packed-uint64 popcount index (`fingerprints_u64.npy`),
    with optional FPSim2 (MIT) HDF5 acceleration (temporarily omitted from
    services/rdkit/requirements.txt due to PyTables CVE-2026-134019 / GHSA-3r7g-mq96-7hhc;
    re-enable once PyTables >=3.12 with ALLOW_PICKLE=False or >=3.13 ships on PyPI)
  - SMARTS Substructure: RDKit SubstructLibrary (BSD-3-Clause)
  - 3D Shape + Pharmacophore: RDKit USRCAT 60-dim vectors indexed in USearch (Apache-2.0)
  - Metadata catalog: SQLite (`catalog.sqlite`)

Index data is mounted at runtime via `CHEMSPACE_INDEX_DIR` (never baked into Docker images).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator, rdMolDescriptors, rdSubstructLibrary

logger = logging.getLogger(__name__)

EXCLUDED_CATALOG_TOKENS = ("enamine", "real space", "real-space", "real_space", "enamine_real", "enamine-real")

_DEFAULT_INDEX_DIR = os.environ.get("CHEMSPACE_INDEX_DIR", "/data/chemspace")

# Thread-safe in-process cache keyed by resolved directory path
_LOADED_INDEXES: dict[str, "LocalChemspaceIndex"] = {}
_INDEX_LOCK = threading.Lock()


def is_excluded_catalog(catalog: Optional[str]) -> bool:
    low = (catalog or "").lower()
    return any(tok in low for tok in EXCLUDED_CATALOG_TOKENS)


def validate_index_dir_under_root(requested: Optional[str], allow_unrestricted: bool = False) -> Path:
    """Resolve an index directory and block path traversal outside CHEMSPACE_INDEX_DIR."""
    base = Path(os.environ.get("CHEMSPACE_INDEX_DIR", _DEFAULT_INDEX_DIR)).resolve()
    if not requested:
        return base
    target = Path(requested).resolve()
    if allow_unrestricted:
        return target
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise ValueError(
            f"index_dir '{requested}' is outside allowed CHEMSPACE_INDEX_DIR '{base}'."
        ) from exc
    return target


def _morgan_uint64_words(mol: Chem.Mol, radius: int = 2, nbits: int = 2048) -> np.ndarray:
    """Pack a 2048-bit Morgan fingerprint into 32 uint64 words for fast popcount Tanimoto."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
    fp = gen.GetFingerprint(mol)
    arr = np.zeros(nbits, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    packed = np.packbits(arr, bitorder="little").view(np.uint64)
    return packed


def _usrcat_vector(mol: Chem.Mol, seed: int = 42) -> Optional[np.ndarray]:
    """Compute 60-dimensional 3D USRCAT descriptor (embeds a fast ETKDGv3 conformer if 2D)."""
    try:
        m = Chem.AddHs(mol)
        if m.GetNumConformers() == 0 or not m.GetConformer().Is3D():
            params = AllChem.ETKDGv3()
            params.randomSeed = seed
            if AllChem.EmbedMolecule(m, params) < 0:
                if AllChem.EmbedMolecule(m, randomSeed=seed) < 0:
                    return None
        vec = np.asarray(rdMolDescriptors.GetUSRCAT(m), dtype=np.float32)
        if vec.shape != (60,) or not np.all(np.isfinite(vec)):
            return None
        return vec
    except Exception:
        return None


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
MEMMAP_CHUNK_ROWS = 262_144


def _popcount_uint64(x: np.ndarray) -> np.ndarray:
    """Portable vectorized uint64 popcount via 8-bit lookup table."""
    bytes_view = x.view(np.uint8).reshape(x.shape + (8,))
    return _POPCOUNT_LUT[bytes_view].sum(axis=-1, dtype=np.int32)


def build_local_index(
    records: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    build_3d_usrcat: bool = True,
    catalog_name: str = "open_custom",
    license_name: str = "open",
) -> dict[str, Any]:
    """Build a complete self-hosted local index (FPSim2 + SubstructLibrary + USRCAT/USearch + SQLite)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    valid_rows: list[tuple[int, str, str, str, str, float, float, int, int, float]] = []
    fp_words: list[np.ndarray] = []
    usrcat_ids: list[int] = []
    usrcat_vecs: list[np.ndarray] = []
    skipped_enamine = 0
    skipped_invalid = 0

    mol_id = 0
    for rec in records:
        cat = str(rec.get("catalog") or catalog_name)
        vendor = str(rec.get("vendor") or "")
        if is_excluded_catalog(cat) or is_excluded_catalog(vendor) or is_excluded_catalog(str(rec.get("id") or "")):
            skipped_enamine += 1
            continue
        smi = (rec.get("smiles") or "").strip()
        if not smi:
            skipped_invalid += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            skipped_invalid += 1
            continue
        mol_id += 1
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        cid = str(rec.get("id") or f"CMPD_{mol_id}")
        lic = str(rec.get("license") or license_name)
        mw = float(Descriptors.MolWt(mol))
        logp = float(Descriptors.MolLogP(mol))
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))

        valid_rows.append((mol_id, cid, can_smi, cat, lic, round(mw, 2), round(logp, 2), hbd, hba, round(tpsa, 2)))
        fp_words.append(_morgan_uint64_words(mol))
        if build_3d_usrcat:
            uvec = _usrcat_vector(mol)
            if uvec is not None:
                usrcat_ids.append(mol_id)
                usrcat_vecs.append(uvec)

    if not valid_rows:
        raise ValueError("No valid non-excluded molecules provided to build index.")

    # 1. SQLite metadata store
    db_path = out / "catalog.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE compounds (
                mol_id INTEGER PRIMARY KEY,
                compound_id TEXT NOT NULL,
                smiles TEXT NOT NULL,
                catalog TEXT NOT NULL,
                license TEXT NOT NULL,
                mw REAL,
                logp REAL,
                hbd INTEGER,
                hba INTEGER,
                tpsa REAL
            )
            """
        )
        conn.executemany("INSERT INTO compounds VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", valid_rows)
        conn.commit()
    finally:
        conn.close()

    # 2. 2D Morgan fingerprints: packed uint64 .npy (always built) + precomputed uint16 popcounts
    # + optional FPSim2 HDF5. FPSim2 is temporarily omitted from services/rdkit/requirements.txt
    # until PyTables >=3.12 (with ALLOW_PICKLE=False) or >=3.13 fixes CVE-2026-134019 on PyPI.
    fp_mat = np.stack(fp_words, axis=0)  # (N, 32) uint64
    fp_pop = _popcount_uint64(fp_mat).sum(axis=1).astype(np.uint16)
    np.save(str(out / "fingerprints_u64.npy"), fp_mat)
    np.save(str(out / "fp_popcounts.npy"), fp_pop)
    np.save(str(out / "mol_ids.npy"), np.array([r[0] for r in valid_rows], dtype=np.int64))

    fpsim2_built = False
    try:
        import tables
        from FPSim2.io import create_db_file

        if hasattr(tables.parameters, "ALLOW_PICKLE"):
            tables.parameters.ALLOW_PICKLE = False
        h5_path = out / "fingerprints.h5"
        if h5_path.exists():
            h5_path.unlink()
        create_db_file(
            [[r[2], r[0]] for r in valid_rows],
            str(h5_path),
            "Morgan",
            {"radius": 2, "fpSize": 2048},
        )
        fpsim2_built = True
    except ImportError:
        logger.info("FPSim2 not installed (omitted for PyTables CVE-2026-134019); using NumPy uint64 index")
    except Exception as exc:
        logger.warning("FPSim2 HDF5 build skipped (NumPy uint64 index active): %s", exc)

    # 3. RDKit SubstructLibrary (BSD-3-Clause)
    mol_holder = rdSubstructLibrary.CachedTrustedSmilesMolHolder()
    fp_holder = rdSubstructLibrary.PatternHolder()
    lib = rdSubstructLibrary.SubstructLibrary(mol_holder, fp_holder)
    for row in valid_rows:
        mol_holder.AddSmiles(row[2])
        m = Chem.MolFromSmiles(row[2])
        fp_holder.AddFingerprint(fp_holder.MakeFingerprint(m))
    (out / "substruct.bin").write_bytes(lib.Serialize())

    # 4. 3D USRCAT + USearch HNSW (Apache-2.0)
    usearch_built = False
    if usrcat_vecs:
        mat3d = np.stack(usrcat_vecs, axis=0).astype(np.float32)
        ids3d = np.asarray(usrcat_ids, dtype=np.uint64)
        np.save(str(out / "usrcat_vecs.npy"), mat3d)
        np.save(str(out / "usrcat_ids.npy"), ids3d)
        try:
            from usearch.index import Index

            idx = Index(ndim=60, metric="l1", dtype="f32")
            idx.add(ids3d, mat3d)
            idx.save(str(out / "usrcat.usearch"))
            usearch_built = True
        except Exception as exc:
            logger.warning("USearch HNSW save skipped (NumPy USRCAT scan active): %s", exc)

    manifest = {
        "num_compounds": len(valid_rows),
        "num_3d_usrcat": len(usrcat_vecs),
        "skipped_excluded_enamine": skipped_enamine,
        "skipped_invalid": skipped_invalid,
        "catalogs": sorted({r[3] for r in valid_rows}),
        "licenses": sorted({r[4] for r in valid_rows}),
        "engines": {
            "similarity_2d": "fpsim2" if fpsim2_built else "numpy_popcount",
            "substructure": "rdkit_substruct_library",
            "shape_3d": ("usearch_usrcat" if usearch_built else "numpy_usrcat") if usrcat_vecs else None,
        },
        "usrcat_metric": "l1",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Invalidate cached reader if rebuilding in-place
    with _INDEX_LOCK:
        _LOADED_INDEXES.pop(str(out.resolve()), None)
    return manifest


class LocalChemspaceIndex:
    """Read-only handle over a mounted self-hosted open chemical space directory."""

    def __init__(self, index_dir: str | Path) -> None:
        self.root = Path(index_dir).resolve()
        if not (self.root / "catalog.sqlite").exists():
            raise FileNotFoundError(
                f"No chemical space index found at '{self.root}'. "
                "Build one offline with scripts/build_chemspace_index.py and mount CHEMSPACE_INDEX_DIR."
            )
        manifest_path = self.root / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

        # Load optional FPSim2 HDF5 engine (or fall back to NumPy packed-uint64 popcount).
        # FPSim2 is temporarily omitted from services/rdkit/requirements.txt due to
        # PyTables CVE-2026-134019 (auto-unpickling HDF5 attributes). When re-enabled
        # with PyTables >=3.12, explicitly disable attribute unpickling before opening.
        self._fpsim2 = None
        h5_path = self.root / "fingerprints.h5"
        if h5_path.exists():
            try:
                import tables
                from FPSim2 import FPSim2Engine

                if hasattr(tables.parameters, "ALLOW_PICKLE"):
                    tables.parameters.ALLOW_PICKLE = False
                self._fpsim2 = FPSim2Engine(str(h5_path))
            except ImportError:
                logger.info("FPSim2 not installed (omitted for PyTables CVE-2026-134019); using NumPy popcount index")
            except Exception as exc:
                logger.warning("FPSim2Engine open failed, using NumPy popcount index: %s", exc)
        self._h5_present = h5_path.exists()
        # Open packed fingerprint arrays as read-only memory maps so 10M-100M
        # compound catalogs scan in bounded chunks within a 2 Gi container.
        self._fp_mat = (
            np.load(str(self.root / "fingerprints_u64.npy"), mmap_mode="r")
            if (self.root / "fingerprints_u64.npy").exists()
            else None
        )
        self._fp_ids = (
            np.load(str(self.root / "mol_ids.npy"), mmap_mode="r")
            if (self.root / "mol_ids.npy").exists()
            else None
        )
        self._fp_pop = (
            np.load(str(self.root / "fp_popcounts.npy"), mmap_mode="r")
            if (self.root / "fp_popcounts.npy").exists()
            else None
        )

        # Load RDKit SubstructLibrary
        self._substruct = None
        sub_path = self.root / "substruct.bin"
        if sub_path.exists():
            try:
                self._substruct = rdSubstructLibrary.SubstructLibrary(sub_path.read_bytes())
            except Exception as exc:
                logger.warning("SubstructLibrary load failed: %s", exc)
                self._substruct = None

        # Load USearch HNSW (and/or memory-mapped NumPy USRCAT matrix)
        self._usearch = None
        u_path = self.root / "usrcat.usearch"
        if u_path.exists():
            try:
                from usearch.index import Index

                metric = self.manifest.get("usrcat_metric", "l1")
                idx = Index(ndim=60, metric=metric, dtype="f32")
                idx.load(str(u_path))
                self._usearch = idx
            except Exception as exc:
                logger.warning("USearch index load failed, using NumPy USRCAT fallback: %s", exc)
        self._usrcat_vecs = (
            np.load(str(self.root / "usrcat_vecs.npy"), mmap_mode="r")
            if (self.root / "usrcat_vecs.npy").exists()
            else None
        )
        self._usrcat_ids = (
            np.load(str(self.root / "usrcat_ids.npy"), mmap_mode="r")
            if (self.root / "usrcat_ids.npy").exists()
            else None
        )
        # Avoid allocating a massive Python dict on multi-million catalogs;
        # use binary search when usrcat_ids is monotonic (the builder always writes sorted mol_ids).
        self._usrcat_ids_sorted = bool(
            self._usrcat_ids is not None
            and (len(self._usrcat_ids) <= 1 or bool(np.all(self._usrcat_ids[:-1] <= self._usrcat_ids[1:])))
        )
        self._usrcat_id_to_row = (
            {int(mid): r for r, mid in enumerate(self._usrcat_ids)}
            if (self._usrcat_ids is not None and not self._usrcat_ids_sorted)
            else {}
        )

    def info(self) -> dict[str, Any]:
        return {
            "available": True,
            "index_dir": str(self.root),
            **self.manifest,
            "loaded_engines": {
                "fpsim2": self._fpsim2 is not None,
                "numpy_2d": self._fp_mat is not None,
                "substruct_library": self._substruct is not None,
                "usearch_3d": self._usearch is not None,
                "numpy_3d": self._usrcat_vecs is not None,
            },
        }

    def _hydrate(self, mol_ids: list[int], mw_max: Optional[float] = None, logp_max: Optional[float] = None) -> dict[int, dict[str, Any]]:
        if not mol_ids:
            return {}
        db_uri = f"file:{self.root / 'catalog.sqlite'}?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True)
        rows: list[Any] = []
        try:
            # Batch SQL IN clauses <= 500 to stay below SQLite's variable limit
            for start in range(0, len(mol_ids), 500):
                chunk = [int(i) for i in mol_ids[start : start + 500]]
                placeholders = ",".join("?" for _ in chunk)
                rows.extend(
                    conn.execute(
                        f"SELECT mol_id, compound_id, smiles, catalog, license, mw, logp, hbd, hba, tpsa "
                        f"FROM compounds WHERE mol_id IN ({placeholders})",
                        chunk,
                    ).fetchall()
                )
        finally:
            conn.close()
        out: dict[int, dict[str, Any]] = {}
        for r in rows:
            if is_excluded_catalog(r[3]):
                continue
            if mw_max is not None and r[5] is not None and r[5] > mw_max:
                continue
            if logp_max is not None and r[6] is not None and r[6] > logp_max:
                continue
            out[int(r[0])] = {
                "mol_id": int(r[0]),
                "id": r[1],
                "smiles": r[2],
                "catalog": r[3],
                "license": r[4],
                "mw": r[5],
                "logp": r[6],
                "hbd": r[7],
                "hba": r[8],
                "tpsa": r[9],
            }
        return out

    def _usrcat_row_for_mol_id(self, mol_id: int) -> Optional[int]:
        if self._usrcat_ids is None:
            return None
        if self._usrcat_ids_sorted:
            pos = int(np.searchsorted(self._usrcat_ids, mol_id))
            if pos < len(self._usrcat_ids) and int(self._usrcat_ids[pos]) == mol_id:
                return pos
            return None
        return self._usrcat_id_to_row.get(mol_id)

    def search_2d(
        self,
        query_smiles: str,
        threshold: float = 0.5,
        top_k: int = 50,
        chunk_rows: int = MEMMAP_CHUNK_ROWS,
        **filters,
    ) -> list[dict[str, Any]]:
        qmol = Chem.MolFromSmiles(query_smiles)
        if qmol is None:
            raise ValueError(f"Invalid query SMILES: {query_smiles}")
        scored: list[tuple[int, float]] = []
        keep_limit = max(int(top_k) * 3, 1)
        if self._fpsim2 is not None:
            res = self._fpsim2.similarity(Chem.MolToSmiles(qmol, canonical=True), float(threshold), n_workers=1)
            scored = [(int(row[0]), float(row[1])) for row in res]
            scored.sort(key=lambda t: t[1], reverse=True)
            scored = scored[:keep_limit]
        elif self._fp_mat is not None and self._fp_ids is not None:
            q_words = _morgan_uint64_words(qmol)
            q_pop = int(_popcount_uint64(q_words).sum())
            n_rows = int(self._fp_mat.shape[0])
            step = max(int(chunk_rows), 1)
            merged: list[tuple[int, float]] = []
            for start in range(0, n_rows, step):
                end = min(start + step, n_rows)
                fp_chunk = np.asarray(self._fp_mat[start:end])
                if self._fp_pop is not None:
                    pop_chunk = np.asarray(self._fp_pop[start:end], dtype=np.int32)
                else:
                    pop_chunk = _popcount_uint64(fp_chunk).sum(axis=1)
                inter = _popcount_uint64(np.bitwise_and(fp_chunk, q_words[None, :])).sum(axis=1)
                union = pop_chunk + q_pop - inter
                sims = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
                mask = np.where(sims >= float(threshold))[0]
                if mask.size == 0:
                    continue
                if mask.size > keep_limit:
                    part = np.argpartition(-sims[mask], keep_limit - 1)[:keep_limit]
                    mask = mask[part]
                ids_chunk = self._fp_ids[start:end]
                for local_i in mask:
                    merged.append((int(ids_chunk[local_i]), float(sims[local_i])))
                if len(merged) > keep_limit * 2:
                    merged.sort(key=lambda t: t[1], reverse=True)
                    merged = merged[:keep_limit]
            merged.sort(key=lambda t: t[1], reverse=True)
            scored = merged[:keep_limit]
        else:
            if self._h5_present:
                raise RuntimeError(
                    f"Index '{self.root}' has fingerprints.h5 but FPSim2 is not installed and "
                    "fingerprints_u64.npy is missing; rebuild the index with scripts/build_chemspace_index.py."
                )
            raise RuntimeError(
                f"No 2D fingerprint index (fingerprints_u64.npy or FPSim2) found in '{self.root}'."
            )

        meta = self._hydrate([mid for mid, _ in scored], **filters)
        hits = []
        for mid, sim in scored:
            if mid in meta:
                hits.append({**meta[mid], "similarity_2d": round(sim, 4)})
                if len(hits) >= top_k:
                    break
        return hits

    def search_substructure(self, smarts: str, top_k: int = 50, **filters) -> list[dict[str, Any]]:
        qmol = Chem.MolFromSmarts(smarts)
        if qmol is None:
            qmol = Chem.MolFromSmiles(smarts)
        if qmol is None:
            raise ValueError(f"Invalid SMARTS/SMILES substructure query: {smarts}")
        if self._substruct is None:
            raise RuntimeError("SubstructLibrary index not loaded.")
        idxs = list(self._substruct.GetMatches(qmol, numThreads=1, maxResults=int(top_k * 4)))
        # SubstructLibrary indices are 0-based; mol_id is 1-based
        mol_ids = [int(i) + 1 for i in idxs]
        meta = self._hydrate(mol_ids, **filters)
        hits = []
        for mid in mol_ids:
            if mid in meta:
                hits.append({**meta[mid], "substructure_match": True})
                if len(hits) >= top_k:
                    break
        return hits

    def search_3d_usrcat(self, query_smiles_or_sdf: str, top_k: int = 50, **filters) -> list[dict[str, Any]]:
        raw = query_smiles_or_sdf or ""
        if not raw.strip():
            raise ValueError("Empty 3D query molecule.")
        if "\n" in raw or "V2000" in raw or "V3000" in raw:
            qmol = Chem.MolFromMolBlock(raw.rstrip("\r\n") + "\n", removeHs=False)
        else:
            qmol = Chem.MolFromSmiles(raw.strip())
        if qmol is None:
            raise ValueError("Invalid 3D query molecule.")
        qvec = _usrcat_vector(qmol)
        if qvec is None:
            raise ValueError("Could not compute USRCAT descriptor for query molecule.")

        scored: list[tuple[int, float]] = []
        keep_limit = max(int(top_k) * 4, 1)
        if self._usearch is not None and self._usrcat_vecs is not None and self._usrcat_ids is not None:
            k_fetch = min(len(self._usrcat_ids), keep_limit)
            matches = self._usearch.search(qvec, k_fetch)
            for m in matches:
                mid = int(m.key)
                row = self._usrcat_row_for_mol_id(mid)
                if row is not None:
                    # Standard USRCAT similarity: 1 / (1 + mean(|u - v|))
                    l1 = float(np.mean(np.abs(self._usrcat_vecs[row] - qvec)))
                    sim = 1.0 / (1.0 + l1)
                    scored.append((mid, sim))
            scored.sort(key=lambda t: t[1], reverse=True)
        elif self._usrcat_vecs is not None and self._usrcat_ids is not None:
            n_rows = int(self._usrcat_vecs.shape[0])
            merged_3d: list[tuple[int, float]] = []
            for start in range(0, n_rows, MEMMAP_CHUNK_ROWS):
                end = min(start + MEMMAP_CHUNK_ROWS, n_rows)
                vec_chunk = np.asarray(self._usrcat_vecs[start:end], dtype=np.float32)
                l1 = np.mean(np.abs(vec_chunk - qvec[None, :]), axis=1)
                sims = 1.0 / (1.0 + l1)
                if sims.size > keep_limit:
                    top_idx = np.argpartition(-sims, keep_limit - 1)[:keep_limit]
                else:
                    top_idx = np.arange(sims.size)
                ids_chunk = self._usrcat_ids[start:end]
                for local_i in top_idx:
                    merged_3d.append((int(ids_chunk[local_i]), float(sims[local_i])))
                if len(merged_3d) > keep_limit * 2:
                    merged_3d.sort(key=lambda t: t[1], reverse=True)
                    merged_3d = merged_3d[:keep_limit]
            merged_3d.sort(key=lambda t: t[1], reverse=True)
            scored = merged_3d[:keep_limit]
        else:
            raise RuntimeError("No 3D USRCAT index available in this catalog.")

        meta = self._hydrate([mid for mid, _ in scored], **filters)
        hits = []
        for mid, sim in scored:
            if mid in meta:
                hits.append({**meta[mid], "usrcat_sim": round(sim, 4)})
                if len(hits) >= top_k:
                    break
        return hits


def get_local_index(index_dir: Optional[str] = None) -> LocalChemspaceIndex:
    path = str(Path(index_dir or os.environ.get("CHEMSPACE_INDEX_DIR", _DEFAULT_INDEX_DIR)).resolve())
    with _INDEX_LOCK:
        if path not in _LOADED_INDEXES:
            _LOADED_INDEXES[path] = LocalChemspaceIndex(path)
        return _LOADED_INDEXES[path]
