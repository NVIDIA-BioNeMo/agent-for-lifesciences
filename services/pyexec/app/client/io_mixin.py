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

"""Artifact HTTP transport, load/store helpers, and MolStar/plot visualization."""

import base64
import csv as _csv
import io
import json
import re
import shlex
import urllib.error
import urllib.request
from typing import Any, Optional, Union

from .errors import (
    _THREE_TO_ONE,
    AccessDeniedError,
    AevomError,
    ReferenceNotFoundError,
    Selection,
    StorageError,
    VisualizationError,
)
from .smiles_diag import (
    _multi_record_error,
    _sdf_record_count,
    diagnose_smiles,
)

DOWNLOAD_BLOCK_BYTES = 1 << 20


class ClientIOMixin:
    """Backend artifact loading, storing, and visualization methods for ``AevomClient``."""

    _session_token: str
    _backend_url: str
    _allowed_refs: set[str]
    _cache: dict[str, bytes]
    mol_to_sdf: Any

    def _get_data_type(self, reference: str) -> str:
        """Extract data type from reference ID prefix."""
        for type_name in ("annotated_cif", "design_spec", "openmm_state", "skill_file"):
            if reference.startswith(f"{type_name}_") and len(reference) > len(type_name) + 1:
                return type_name
        parts = reference.split("_", 1)
        if len(parts) != 2:
            raise AevomError(f"Invalid reference format: {reference}")
        return parts[0]

    def _fetch_data(self, reference: str) -> bytes:
        """Fetch data from the backend API."""
        if reference in self._cache:
            return self._cache[reference]

        if self._allowed_refs and reference not in self._allowed_refs:
            raise AccessDeniedError(
                f"Reference '{reference}' is not accessible in this session. "
                f"Allowed references: {self._allowed_refs}"
            )

        url = f"{self._backend_url}/api/sandbox/data/{reference}"
        headers = {
            "X-Sandbox-Session": self._session_token,
        }

        req = urllib.request.Request(url, headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                data = response.read()
                self._cache[reference] = data
                return data
        except urllib.error.HTTPError as e:
            raise self._http_error(e, reference)
        except urllib.error.URLError as e:
            raise AevomError(f"Network error loading '{reference}': {e}")

    @staticmethod
    def _http_error(e: urllib.error.HTTPError, reference: str) -> AevomError:
        """The client error for a failed data request."""
        if e.code == 404:
            return ReferenceNotFoundError(f"Reference '{reference}' not found in data store")
        if e.code == 401:
            return AccessDeniedError(f"Session expired or invalid. Cannot access '{reference}'")
        if e.code == 403:
            return AccessDeniedError(f"Access denied for reference '{reference}'")
        if e.code == 429:
            return AevomError("Rate limit exceeded. Too many data access requests.")
        return AevomError(f"Failed to load '{reference}': HTTP {e.code}")

    def _download_to_file(self, reference: str, path: str) -> int:
        """Stream an artifact to a file, without holding it in memory. Returns its size in bytes."""
        if self._allowed_refs and reference not in self._allowed_refs:
            raise AccessDeniedError(
                f"Reference '{reference}' is not accessible in this session. "
                f"Allowed references: {self._allowed_refs}"
            )
        req = urllib.request.Request(
            f"{self._backend_url}/api/sandbox/data/{reference}",
            headers={"X-Sandbox-Session": self._session_token},
        )
        size = 0
        try:
            with urllib.request.urlopen(req, timeout=120) as response, open(path, "wb") as out:
                while True:
                    block = response.read(DOWNLOAD_BLOCK_BYTES)
                    if not block:
                        break
                    out.write(block)
                    size += len(block)
        except urllib.error.HTTPError as e:
            raise self._http_error(e, reference) from None
        except urllib.error.URLError as e:
            raise AevomError(f"Network error loading '{reference}': {e}") from None
        return size

    def load(self, reference: str) -> Union[str, dict, bytes]:
        """Load data from the store by reference (auto-detects type)."""
        data = self._fetch_data(reference)
        data_type = self._get_data_type(reference)

        if data_type in (
            "pdb", "sdf", "mol", "mol2", "mmcif", "cif", "annotated_cif", "smiles", "safe",
            "sequence", "dna", "rna", "msa", "fasta", "text", "csv",
        ):
            return data.decode("utf-8")

        if data_type in ("selection", "json"):
            return json.loads(data.decode("utf-8"))

        if data_type == "array":
            return self._decode_array(data)

        return data

    def load_array(self, reference: str) -> Any:
        """Load a numeric array artifact as a numpy array."""
        return self._decode_array(self._fetch_data(reference))

    def _decode_array(self, data: bytes) -> Any:
        """Decode a stored ``.npz`` payload into a numpy array."""
        try:
            import numpy as np
        except ImportError:
            raise AevomError("numpy is not available in this environment")

        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                keys = list(archive.keys())
                if not keys:
                    raise AevomError("Array artifact is empty")
                return archive["data"] if "data" in archive else archive[keys[0]]
        except AevomError:
            raise
        except Exception as e:
            raise AevomError(f"Failed to decode array artifact: {e}")

    def load_table(self, reference: str) -> list[dict[str, Any]]:
        """Load a stored CSV as a list of row dicts, numbers already parsed."""
        raw = self.load(reference)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if not isinstance(raw, str):
            raise AevomError(
                f"{reference} holds {type(raw).__name__}, not text; "
                "load_table expects a stored CSV."
            )

        try:
            rows = list(_csv.DictReader(io.StringIO(raw)))
        except Exception as exc:
            raise AevomError(f"Could not parse {reference} as CSV: {exc}")
        if not rows:
            return []

        parsed: list[dict[str, Any]] = []
        for row in rows:
            typed: dict[str, Any] = {}
            for key, value in row.items():
                if key is None:
                    continue
                text = (value or "").strip()
                try:
                    typed[key.strip()] = float(text)
                except (TypeError, ValueError):
                    typed[key.strip()] = text
            parsed.append(typed)
        return parsed

    def load_df(self, reference: str, **read_csv_kwargs: Any) -> Any:
        """Load a stored CSV, TSV, or JSON table directly into a ``pandas.DataFrame``.

        Handles in-memory decoding cleanly without touching the filesystem,
        auto-detects tab-separated tables when ``sep``/``delimiter`` is omitted,
        and accepts stored ``json_*`` row/column tables as well.
        """
        try:
            import pandas as pd
        except ImportError:
            raise AevomError("pandas is not available in this environment")

        raw = self.load(reference)
        if isinstance(raw, (list, dict)):
            try:
                return pd.DataFrame(raw)
            except Exception as exc:
                raise AevomError(f"Could not convert {reference} JSON into a DataFrame: {exc}")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if not isinstance(raw, str):
            raise AevomError(
                f"{reference} holds {type(raw).__name__}, not tabular text or JSON; "
                "load_df expects a stored CSV, TSV, or JSON table."
            )

        stripped = raw.strip()
        if not stripped:
            return pd.DataFrame()

        data_type = self._get_data_type(reference)
        if not read_csv_kwargs and (
            data_type == "json" or stripped[0] in ("{", "[")
        ):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, (list, dict)):
                    return pd.DataFrame(parsed)
            except Exception:
                pass

        kwargs = dict(read_csv_kwargs)
        if "sep" not in kwargs and "delimiter" not in kwargs:
            first_line = stripped.splitlines()[0]
            if "\t" in first_line and "," not in first_line:
                kwargs["sep"] = "\t"

        try:
            return pd.read_csv(io.StringIO(raw), **kwargs)
        except Exception as exc:
            raise AevomError(f"Could not parse {reference} as a DataFrame: {exc}")

    def load_text(self, reference: str) -> str:
        """Load a plain-text artifact as a string."""
        return self._fetch_data(reference).decode("utf-8")

    def load_json(self, reference: str) -> Any:
        """Load a JSON artifact as a parsed Python object."""
        raw = self._fetch_data(reference).decode("utf-8")
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            message = f"Could not parse '{reference}' as JSON: {exc}"
            if self._get_data_type(reference) in ("msa", "text"):
                message += (
                    f" This is a text artifact; use aevom.load_text('{reference}') "
                    "to read it as text."
                )
            raise AevomError(message) from exc

    @staticmethod
    def three_to_one(resname: str, default: str = "X") -> str:
        """Convert a three-letter amino-acid code (including modified residues) to one-letter."""
        return _THREE_TO_ONE.get(str(resname or "").strip().upper(), default)

    def load_pdb(self, reference: str) -> str:
        """Load a PDB structure as string."""
        data = self._fetch_data(reference)
        return data.decode("utf-8")

    def load_sdf(self, reference: str) -> str:
        """Load an SDF molecule as string."""
        data = self._fetch_data(reference)
        return data.decode("utf-8")

    def load_smiles(self, reference: str) -> str:
        """Load a SMILES string from the data store."""
        data = self._fetch_data(reference)
        return data.decode("utf-8")

    def load_safe(self, reference: str) -> str:
        """Load a SAFE fragment notation string from the data store."""
        data = self._fetch_data(reference)
        return data.decode("utf-8")

    def load_sequence(self, reference: str) -> dict:
        """Load a protein sequence as dict."""
        text = self._fetch_data(reference).decode("utf-8").strip()
        if text.startswith("{"):
            return json.loads(text)
        return {"sequence": text, "length": len(text)}

    def load_selection(self, reference: str) -> Selection:
        """Load a selection: query, user pick, or ``select_residues``."""
        data = self._fetch_data(reference)
        return Selection(json.loads(data.decode("utf-8")))

    def store_selection(
        self,
        structure_ref: str,
        residues: Any,
        chain: str,
        name: Optional[str] = None,
        numbering: str = "author",
        atoms: Optional[Any] = None,
        parent: Optional[str] = None,
    ) -> str:
        """Make a selection from residue numbers and return its reference."""
        url = f"{self._backend_url}/api/sandbox/selection"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "structure_ref": structure_ref,
            "chain": chain,
            "residues": list(residues),
            "numbering": numbering,
        }
        if name:
            payload["name"] = name
        if atoms:
            payload["atoms"] = atoms if isinstance(atoms, str) else list(atoms)
        if parent:
            payload["parent"] = parent

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            raise AevomError(f"store_selection failed: HTTP {e.code}. {detail}")
        except urllib.error.URLError as e:
            raise AevomError(f"Network error storing selection: {e}")

        if not result.get("success"):
            raise AevomError(f"store_selection failed: {result.get('error')}")
        reference = result.get("reference")
        if not reference:
            raise AevomError("store_selection did not return a reference")
        self._allowed_refs.add(reference)
        return reference

    def load_coords(self, reference: str) -> Any:
        """Load coordinates from a structure as numpy array of shape (N, 3)."""
        import numpy as np

        data_type = self._get_data_type(reference)

        if data_type == "selection":
            selection = self.load_selection(reference)
            atoms = selection.get("atoms", [])
            if not atoms:
                return np.array([]).reshape(0, 3)
            return np.array([a["coords"] for a in atoms])

        if data_type == "pdb":
            pdb_text = self.load_pdb(reference)
            return self._parse_pdb_coords(pdb_text)

        if data_type in ("mmcif", "cif", "annotated_cif"):
            atoms = self._parse_mmcif_atoms(self.load_pdb(reference), include_hydrogens=True)
            if not atoms:
                return np.array([]).reshape(0, 3)
            return np.array([a["xyz"] for a in atoms], dtype=np.float64)

        if data_type in ("sdf", "mol"):
            sdf_text = self.load_sdf(reference)
            return self._parse_sdf_coords(sdf_text)

        raise AevomError(
            f"Cannot extract coordinates from data type '{data_type}'. "
            f"Supported types: selection, pdb, mmcif, cif, sdf, mol"
        )

    def _parse_pdb_coords(self, pdb_text: str) -> Any:
        """Parse coordinates from PDB format text."""
        import numpy as np

        coords = []
        for line in pdb_text.split("\n"):
            if line.startswith(("ATOM", "HETATM")):
                try:
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                    coords.append([x, y, z])
                except (ValueError, IndexError):
                    continue

        if not coords:
            return np.array([]).reshape(0, 3)
        return np.array(coords)

    def _parse_sdf_coords(self, sdf_text: str) -> Any:
        """Parse coordinates from SDF/MOL format text."""
        import numpy as np

        coords = []
        lines = sdf_text.split("\n")

        if len(lines) < 4:
            return np.array([]).reshape(0, 3)

        try:
            counts_line = lines[3]
            num_atoms = int(counts_line[:3])

            for i in range(4, 4 + num_atoms):
                if i >= len(lines):
                    break
                parts = lines[i].split()
                if len(parts) >= 3:
                    x = float(parts[0])
                    y = float(parts[1])
                    z = float(parts[2])
                    coords.append([x, y, z])
        except (ValueError, IndexError):
            pass

        if not coords:
            return np.array([]).reshape(0, 3)
        return np.array(coords)

    def load_rdkit_mol(self, reference: str) -> Any:
        """Load an SDF as an RDKit Mol object."""
        try:
            from rdkit import Chem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        sdf_text = self.load_sdf(reference)
        count = _sdf_record_count(sdf_text)
        if count > 1:
            raise _multi_record_error(count, reference)

        mol = Chem.MolFromMolBlock(sdf_text)
        if mol is None:
            raise AevomError(
                f"Failed to parse SDF from '{reference}' as RDKit molecule"
            )

        return mol

    def load_sdf_records(
        self, reference: str, sanitize: bool = True, remove_hs: bool = False
    ) -> list[tuple[str, Any]]:
        """Load every record of an SDF as ``(record reference, RDKit Mol)`` pairs."""
        try:
            from rdkit import Chem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        text = self._fetch_data(reference).decode("utf-8", errors="replace")
        supplier = Chem.SDMolSupplier()
        supplier.SetData(text, sanitize=sanitize, removeHs=remove_hs)

        single = re.fullmatch(r".+:\d+", reference) is not None
        records: list[tuple[str, Any]] = []
        for index in range(len(supplier)):
            try:
                mol = supplier[index]
            except Exception:
                mol = None
            records.append((reference if single else f"{reference}:{index + 1}", mol))
        return records

    def reference_smiles(self, reference: str) -> str:
        """Canonical SMILES of a stored molecule, read from the file."""
        try:
            from rdkit import Chem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        data_type = self._get_data_type(reference)
        if data_type == "smiles":
            text = self.load_smiles(reference).strip().split()[0]
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                raise AevomError(
                    f"The SMILES stored as '{reference}' does not parse: "
                    f"{diagnose_smiles(text)}"
                )
        elif data_type == "sdf":
            mol = self.load_rdkit_mol(reference)
        else:
            raise AevomError(
                f"'{reference}' holds {data_type} data, which is not a molecule. "
                f"Pass an sdf_ or smiles_ reference."
            )

        return Chem.MolToSmiles(mol)

    def chain_sequences(self, reference: str) -> dict:
        """The one-letter sequence of every protein chain in a structure."""
        pdb_text = self.load_pdb(reference)

        chains: dict[str, dict] = {}
        seen: set[tuple[str, int, str]] = set()

        for line in pdb_text.splitlines():
            if not line.startswith("ATOM"):
                continue
            if len(line) < 27:
                continue
            residue_name = line[17:20].strip().upper()
            code = _THREE_TO_ONE.get(residue_name)
            if code is None:
                continue
            chain_id = line[21:22].strip() or " "
            try:
                residue_number = int(line[22:26])
            except ValueError:
                continue
            key = (chain_id, residue_number, line[26:27].strip())
            if key in seen:
                continue
            seen.add(key)

            chain = chains.setdefault(
                chain_id,
                {"sequence": [], "residue_numbers": [], "unknown": []},
            )
            chain["sequence"].append(code)
            chain["residue_numbers"].append(residue_number)
            if residue_name == "UNK" or code == "X":
                chain["unknown"].append(residue_name)

        return {
            chain_id: {
                "sequence": "".join(chain["sequence"]),
                "length": len(chain["sequence"]),
                "residue_numbers": chain["residue_numbers"],
                "unknown": chain["unknown"],
            }
            for chain_id, chain in chains.items()
        }

    @staticmethod
    def _parse_mmcif_atoms(
        mmcif_text: str, *, include_hydrogens: bool = False
    ) -> list[dict[str, Any]]:
        """Parse atoms from the first model of an mmCIF ``_atom_site.`` loop."""
        lines = mmcif_text.splitlines()
        atoms: list[dict[str, Any]] = []
        i = 0
        n = len(lines)
        while i < n:
            if lines[i].strip() != "loop_":
                i += 1
                continue
            i += 1
            cols: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                cols.append(lines[i].strip())
                i += 1
            if not cols or not cols[0].startswith("_atom_site."):
                continue

            idx = {c: pos for pos, c in enumerate(cols)}
            i_group = idx.get("_atom_site.group_PDB")
            i_id = idx.get("_atom_site.id")
            i_atom = idx.get("_atom_site.label_atom_id", idx.get("_atom_site.auth_atom_id"))
            i_res = idx.get("_atom_site.label_comp_id", idx.get("_atom_site.auth_comp_id"))
            i_chain = idx.get("_atom_site.auth_asym_id", idx.get("_atom_site.label_asym_id"))
            i_seq = idx.get("_atom_site.auth_seq_id", idx.get("_atom_site.label_seq_id"))
            i_el = idx.get("_atom_site.type_symbol")
            i_x = idx.get("_atom_site.Cartn_x")
            i_y = idx.get("_atom_site.Cartn_y")
            i_z = idx.get("_atom_site.Cartn_z")
            i_occ = idx.get("_atom_site.occupancy")
            i_bfac = idx.get("_atom_site.B_iso_or_equiv")
            i_model = idx.get("_atom_site.pdbx_PDB_model_num")
            if None in (i_x, i_y, i_z):
                break

            ncols = len(cols)
            first_model: Optional[str] = None
            while i < n:
                row_line = lines[i].strip()
                if not row_line or row_line.startswith(("#", "loop_", "_")):
                    break
                if "'" in row_line or '"' in row_line:
                    try:
                        parts = shlex.split(row_line)
                    except ValueError:
                        parts = row_line.split()
                else:
                    parts = row_line.split()
                i += 1
                if len(parts) < ncols:
                    continue
                if i_model is not None:
                    mnum = parts[i_model]
                    if first_model is None:
                        first_model = mnum
                    elif mnum != first_model:
                        continue
                el = (parts[i_el] if i_el is not None else "").strip().upper()
                atom_name = parts[i_atom] if i_atom is not None else ""
                if not include_hydrogens and (
                    el in ("H", "D")
                    or (not el and atom_name.lstrip("0123456789").upper().startswith("H"))
                ):
                    continue
                try:
                    x = float(parts[i_x])
                    y = float(parts[i_y])
                    z = float(parts[i_z])
                except ValueError:
                    continue
                try:
                    atom_num = int(parts[i_id]) if i_id is not None else len(atoms) + 1
                except ValueError:
                    atom_num = len(atoms) + 1
                try:
                    occ = float(parts[i_occ]) if i_occ is not None else 1.0
                except ValueError:
                    occ = 1.0
                try:
                    bfac = float(parts[i_bfac]) if i_bfac is not None else 0.0
                except ValueError:
                    bfac = 0.0
                atoms.append(
                    {
                        "record": parts[i_group] if i_group is not None else "ATOM",
                        "atom_num": atom_num,
                        "atom_name": atom_name,
                        "resname": parts[i_res] if i_res is not None else "",
                        "chain": parts[i_chain] if i_chain is not None else "A",
                        "resseq": parts[i_seq] if i_seq is not None else "1",
                        "element": el or re.sub(r"[^A-Za-z]", "", atom_name)[:1].upper(),
                        "xyz": (x, y, z),
                        "occupancy": occ,
                        "temp_factor": bfac,
                    }
                )
            break
        return atoms

    def _parse_structure_atoms(self, reference: str) -> list[dict[str, Any]]:
        """Parse heavy atoms from either a PDB or mmCIF stored reference."""
        dt = self._get_data_type(reference)
        text = self.load_pdb(reference)
        if dt in ("mmcif", "cif", "annotated_cif") or text.lstrip().startswith("data_"):
            return self._parse_mmcif_atoms(text, include_hydrogens=False)

        atoms: list[dict[str, Any]] = []
        for line in text.splitlines():
            rec = line[:6].strip()
            if rec not in ("ATOM", "HETATM") or len(line) < 54:
                continue
            atom_name = line[12:16].strip()
            el = (line[76:78].strip() if len(line) >= 78 else "").upper()
            if not el:
                cleaned = re.sub(r"[^A-Za-z]", "", atom_name)
                el = cleaned[:1].upper() if cleaned else ""
            if el in ("H", "D"):
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            atoms.append(
                {
                    "record": rec,
                    "atom_name": atom_name,
                    "resname": line[17:20].strip(),
                    "chain": line[21:22].strip() or "A",
                    "resseq": line[22:26].strip(),
                    "element": el,
                    "xyz": (x, y, z),
                }
            )
        return atoms

    def load_pdb_structure(self, reference: str) -> dict:
        """Load a PDB or mmCIF structure and parse it into a structured dict."""
        dt = self._get_data_type(reference)
        text = self.load_pdb(reference)

        atoms = []
        if dt in ("mmcif", "cif", "annotated_cif") or text.lstrip().startswith("data_"):
            for raw in self._parse_mmcif_atoms(text, include_hydrogens=True):
                x, y, z = raw["xyz"]
                try:
                    rnum = int(raw["resseq"])
                except ValueError:
                    rnum = 0
                atoms.append(
                    {
                        "record_type": raw["record"],
                        "atom_num": raw["atom_num"],
                        "name": raw["atom_name"],
                        "alt_loc": "",
                        "residue_name": raw["resname"],
                        "chain_id": raw["chain"],
                        "residue_num": rnum,
                        "insertion_code": "",
                        "x": x,
                        "y": y,
                        "z": z,
                        "coords": [x, y, z],
                        "occupancy": raw["occupancy"],
                        "temp_factor": raw["temp_factor"],
                        "element": raw["element"],
                        "charge": "",
                    }
                )
        else:
            for line in text.split("\n"):
                if line.startswith(("ATOM", "HETATM")):
                    try:
                        atom = {
                            "record_type": line[0:6].strip(),
                            "atom_num": int(line[6:11]),
                            "name": line[12:16].strip(),
                            "alt_loc": line[16:17].strip(),
                            "residue_name": line[17:20].strip(),
                            "chain_id": line[21:22].strip(),
                            "residue_num": int(line[22:26]),
                            "insertion_code": line[26:27].strip(),
                            "x": float(line[30:38]),
                            "y": float(line[38:46]),
                            "z": float(line[46:54]),
                            "coords": [
                                float(line[30:38]),
                                float(line[38:46]),
                                float(line[46:54]),
                            ],
                            "occupancy": float(line[54:60]) if line[54:60].strip() else 1.0,
                            "temp_factor": float(line[60:66])
                            if line[60:66].strip()
                            else 0.0,
                            "element": line[76:78].strip() if len(line) > 76 else "",
                            "charge": line[78:80].strip() if len(line) > 78 else "",
                        }
                        atoms.append(atom)
                    except (ValueError, IndexError):
                        continue

        return {
            "atoms": atoms,
            "atom_count": len(atoms),
            "chains": list(set(a["chain_id"] for a in atoms if a["chain_id"])),
            "residue_count": len(
                set(
                    (a["chain_id"], a["residue_num"], a["insertion_code"])
                    for a in atoms
                )
            ),
        }

    load_structure = load_pdb_structure

    def load_sdf_structure(self, reference: str) -> dict:
        """Load an SDF file and parse it into a structured dict."""
        sdf_text = self.load_sdf(reference)
        lines = sdf_text.split("\n")

        atoms = []
        bonds = []

        if len(lines) < 4:
            return {"atoms": atoms, "bonds": bonds, "atom_count": 0, "bond_count": 0}

        try:
            counts_line = lines[3]
            num_atoms = int(counts_line[:3])
            num_bonds = int(counts_line[3:6])

            for i in range(4, 4 + num_atoms):
                if i >= len(lines):
                    break
                line = lines[i]
                parts = line.split()
                if len(parts) >= 4:
                    atom = {
                        "x": float(parts[0]),
                        "y": float(parts[1]),
                        "z": float(parts[2]),
                        "coords": [float(parts[0]), float(parts[1]), float(parts[2])],
                        "symbol": parts[3],
                        "mass_diff": int(parts[4]) if len(parts) > 4 else 0,
                        "charge": int(parts[5]) if len(parts) > 5 else 0,
                        "index": len(atoms),
                    }
                    atoms.append(atom)

            bond_start = 4 + num_atoms
            for i in range(bond_start, bond_start + num_bonds):
                if i >= len(lines):
                    break
                line = lines[i]
                parts = line.split()
                if len(parts) >= 3:
                    bond = {
                        "atom1": int(parts[0]) - 1,
                        "atom2": int(parts[1]) - 1,
                        "order": int(parts[2]),
                        "stereo": int(parts[3]) if len(parts) > 3 else 0,
                    }
                    bonds.append(bond)
        except (ValueError, IndexError):
            pass

        return {
            "atoms": atoms,
            "bonds": bonds,
            "atom_count": len(atoms),
            "bond_count": len(bonds),
        }

    def clear_cache(self) -> None:
        """Clear the local data cache."""
        self._cache.clear()

    @property
    def allowed_refs(self) -> set[str]:
        """Get the set of allowed references for this session."""
        return self._allowed_refs.copy()

    def store(
        self,
        data_type: Optional[str] = None,
        content: Any = None,
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Store data in Aevom's backend data store (generic method).

        Accepts ``store(data_type, content, metadata=..., description=...)`` as
        well as common keyword aliases (``type=``, ``data=``). Prefer typed
        helpers (``store_smiles``, ``store_sdf``, ``store_csv``, ``store_json``).
        """
        if "type" in kwargs and data_type is None:
            data_type = kwargs.pop("type")
        if "data" in kwargs and content is None:
            content = kwargs.pop("data")
        if kwargs:
            raise StorageError(
                f"store() got unexpected keyword argument(s): {', '.join(sorted(kwargs))}. "
                "Usage: aevom.store(data_type, content, metadata=..., description=...) "
                "or use store_smiles / store_sdf / store_pdb / store_csv / store_json."
            )
        if not data_type or content is None:
            raise StorageError(
                "store() requires both data_type and content: "
                "aevom.store('text', content, description=...) "
                "(or use store_smiles / store_sdf / store_pdb / store_csv / store_json)."
            )
        if not isinstance(content, (str, bytes, bytearray)):
            if data_type == "json":
                content = json.dumps(content, indent=2)
            else:
                content = str(content)

        url = f"{self._backend_url}/api/sandbox/store"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }

        payload: dict[str, Any] = {
            "data_type": data_type,
            "metadata": metadata or {},
        }
        if isinstance(content, (bytes, bytearray)):
            payload["content_base64"] = base64.b64encode(bytes(content)).decode("ascii")
        else:
            payload["content"] = content
        if description:
            payload["description"] = description

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
                reference = result.get("reference")
                if not reference:
                    raise StorageError("Backend did not return a reference")

                self._allowed_refs.add(reference)
                return reference
        except urllib.error.HTTPError as e:
            error_body = ""
            try:
                error_body = e.read().decode("utf-8")
            except Exception:
                pass
            raise StorageError(f"Failed to store data: HTTP {e.code}. {error_body}")
        except urllib.error.URLError as e:
            raise StorageError(f"Network error storing data: {e}")

    def store_json(
        self,
        obj: Any,
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
    ) -> str:
        """Store a JSON-serializable object in the data store and return a ``json_*`` reference."""
        text = obj if isinstance(obj, str) else json.dumps(obj, indent=2)
        return self.store("json", text, metadata, description)

    def store_csv(
        self,
        csv_content: Any,
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
        fieldnames: Optional[list[str]] = None,
    ) -> str:
        """Store CSV table data in the data store and return a ``csv_*`` reference.

        Accepts a ``pandas.DataFrame``, a pre-formatted CSV string, or a
        non-empty sequence of row dicts / sequences (the same shape
        ``aevom.load_table`` returns).
        """
        if hasattr(csv_content, "to_csv") and callable(csv_content.to_csv):
            if getattr(csv_content, "empty", False):
                raise StorageError("CSV DataFrame cannot be empty")
            to_csv_kwargs: dict[str, Any] = {"index": False}
            if fieldnames:
                to_csv_kwargs["columns"] = list(fieldnames)
            text = csv_content.to_csv(**to_csv_kwargs)
            if not text.strip():
                raise StorageError("CSV content cannot be empty")
        elif isinstance(csv_content, str):
            text = csv_content
            if not text.strip():
                raise StorageError("CSV content cannot be empty")
        elif isinstance(csv_content, (list, tuple)):
            if not csv_content:
                raise StorageError("CSV rows cannot be empty")
            if isinstance(csv_content[0], dict):
                cols = list(fieldnames) if fieldnames else []
                if not cols:
                    seen: set[str] = set()
                    for row in csv_content:
                        if not isinstance(row, dict):
                            raise StorageError(
                                "store_csv expects all rows to be dicts when passing a list of dicts"
                            )
                        for key in row.keys():
                            if key not in seen:
                                seen.add(key)
                                cols.append(str(key))
                buf = io.StringIO()
                writer = _csv.DictWriter(buf, fieldnames=cols)
                writer.writeheader()
                for row in csv_content:
                    writer.writerow(row)
                text = buf.getvalue()
            else:
                buf = io.StringIO()
                writer = _csv.writer(buf)
                if fieldnames:
                    writer.writerow(fieldnames)
                for row in csv_content:
                    if isinstance(row, (list, tuple)):
                        writer.writerow(row)
                    else:
                        raise StorageError(
                            "store_csv expects a DataFrame, CSV string, list of dicts, or list of row sequences"
                        )
                text = buf.getvalue()
        else:
            raise StorageError(
                f"store_csv expects a DataFrame, CSV string, or list of row dicts, got {type(csv_content).__name__}"
            )
        return self.store("csv", text, metadata, description)

    def store_sdf(
        self,
        sdf_content: str,
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
    ) -> str:
        """Store SDF (3D molecular structure) data in the data store."""
        return self.store("sdf", sdf_content, metadata, description)

    def store_pdb(
        self,
        pdb_content: str,
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
    ) -> str:
        """Store PDB structure data in the data store."""
        return self.store("pdb", pdb_content, metadata, description)

    def store_smiles(
        self,
        smiles: str,
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
    ) -> str:
        """Store a SMILES string in the data store.

        Example:
            hit = aevom.search_pubchem("ibuprofen")
            ref = aevom.store_smiles(
                hit["isomeric_smiles"],
                metadata={"name": "ibuprofen", "cid": hit["cid"]},
                description="Ibuprofen from PubChem",
            )
        """
        if not smiles or not smiles.strip():
            raise StorageError("SMILES string cannot be empty")
        return self.store("smiles", smiles.strip(), metadata, description)

    def store_safe(
        self,
        safe_string: str,
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
    ) -> str:
        """Store a SAFE fragment notation string in the data store."""
        if not safe_string or not safe_string.strip():
            raise StorageError("SAFE string cannot be empty")
        return self.store("safe", safe_string.strip(), metadata, description)

    def store_array(
        self,
        array: Any,
        metadata: Optional[dict[str, Any]] = None,
        description: Optional[str] = None,
    ) -> str:
        """Store a numeric array (or anything castable to one) as an artifact."""
        try:
            import numpy as np
        except ImportError:
            raise StorageError("numpy is not available in this environment")

        try:
            arr = np.asarray(array)
        except (TypeError, ValueError) as e:
            raise StorageError(f"Value cannot be converted to an array: {e}")

        if arr.dtype == object or not np.issubdtype(arr.dtype, np.number):
            raise StorageError(
                f"store_array requires numeric data, got dtype '{arr.dtype}'. "
                "Use aevom.store('json', json.dumps(value)) for non-numeric data."
            )

        buffer = io.BytesIO()
        np.savez_compressed(buffer, data=arr)

        meta = dict(metadata or {})
        meta.setdefault("shape", list(arr.shape))
        meta.setdefault("dtype", str(arr.dtype))

        return self.store("array", buffer.getvalue(), meta, description)

    def show_figure(self, fig: Any = None, caption: str = "", dpi: int = 120) -> str:
        """Store a matplotlib figure as a PNG and return the markdown that shows it in the chat."""
        import matplotlib.pyplot as plt

        figure = plt.gcf() if fig is None else fig
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
        plt.close(figure)
        reference = self.store("png", buffer.getvalue(), description=caption or "Plot")
        markdown = f"![{(caption or 'plot').replace(']', '')}](/api/images/{reference})"
        print(f"Put this line in your reply, as is, to show the plot in the chat:\n{markdown}")
        return markdown

    def visualize(self, mol_or_sdf: Any, label: Optional[str] = None) -> bool:
        """Display a molecule in the MolStar 3D viewer."""
        if hasattr(mol_or_sdf, "GetNumAtoms"):
            sdf_content = self.mol_to_sdf(mol_or_sdf)
        elif isinstance(mol_or_sdf, str):
            if mol_or_sdf.startswith("sdf_") and len(mol_or_sdf) < 50:
                sdf_content = self.load_sdf(mol_or_sdf)
            else:
                sdf_content = mol_or_sdf
        else:
            raise VisualizationError(
                f"Expected RDKit Mol, SDF string, or sdf_* reference, got: {type(mol_or_sdf)}"
            )

        if not sdf_content or not sdf_content.strip():
            raise VisualizationError("SDF content is empty")

        url = f"{self._backend_url}/api/sandbox/visualize"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }

        payload = {
            "sdf": sdf_content,
            "label": label or "Molecule",
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
                return result.get("success", False)
        except urllib.error.HTTPError as e:
            error_body = ""
            try:
                error_body = e.read().decode("utf-8")
            except Exception:
                pass
            raise VisualizationError(
                f"Failed to trigger visualization: HTTP {e.code}. {error_body}"
            )
        except urllib.error.URLError as e:
            raise VisualizationError(f"Network error triggering visualization: {e}")

    def visualize_pdb(self, pdb_content: str, label: Optional[str] = None) -> bool:
        """Display a protein structure in the MolStar 3D viewer."""
        if isinstance(pdb_content, str) and pdb_content.startswith("pdb_") and len(pdb_content) < 50:
            pdb_content = self.load_pdb(pdb_content)

        if not pdb_content or not pdb_content.strip():
            raise VisualizationError("PDB content is empty")

        url = f"{self._backend_url}/api/sandbox/visualize"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }

        payload = {
            "pdb": pdb_content,
            "label": label or "Protein Structure",
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
                return result.get("success", False)
        except urllib.error.HTTPError as e:
            error_body = ""
            try:
                error_body = e.read().decode("utf-8")
            except Exception:
                pass
            raise VisualizationError(
                f"Failed to trigger visualization: HTTP {e.code}. {error_body}"
            )
        except urllib.error.URLError as e:
            raise VisualizationError(f"Network error triggering visualization: {e}")
