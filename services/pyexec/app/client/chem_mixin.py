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

"""RDKit chemistry, analog enumeration, candidate tables, SAFE, and pocket/pose helpers."""

import json
import urllib.error
import urllib.request
from typing import Any, Optional

from .criteria import _CRITERION_PRECISION, _resolve_sascorer
from .errors import AevomError, LigandNotPreparedError
from .smiles_diag import (
    _multi_record_error,
    _sdf_record_count,
    diagnose_smiles,
    unstable_group,
)


class ClientChemMixin:
    """RDKit helpers, analog enumeration, SAFE notation, and pocket/pose endpoints."""

    _session_token: str
    _backend_url: str
    _allowed_refs: set[str]
    load_array: Any
    load_table: Any
    store: Any

    # =========================================================================
    # Specialized Computation - Work delegated to Aevom's services
    # =========================================================================

    def probe_grid(
        self,
        receptor_ref: str,
        center: Any,
        size: Any = (20.0, 20.0, 20.0),
        spacing: float = 0.5,
        probes: Optional[list] = None,
        max_minima: int = 5,
        return_details: bool = False,
    ) -> Any:
        """Map where each pharmacophore type would want to bind in a pocket."""
        center = [float(v) for v in center]
        size = [float(v) for v in size]
        if len(center) != 3 or len(size) != 3:
            raise AevomError("center and size must each have three components")

        url = f"{self._backend_url}/api/sandbox/probe-grid"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "receptor_ref": receptor_ref,
            "center": center,
            "size": size,
            "spacing": float(spacing),
            "max_minima": int(max_minima),
        }
        if probes:
            payload["probes"] = list(probes)

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            raise AevomError(f"probe_grid failed: HTTP {e.code}. {detail}")
        except urllib.error.URLError as e:
            raise AevomError(f"Network error computing probe grid: {e}")

        if not result.get("success"):
            raise AevomError(f"probe_grid failed: {result.get('error')}")

        reference = result.get("reference")
        if not reference:
            raise AevomError("probe_grid did not return a grid reference")
        self._allowed_refs.add(reference)

        grid = self.load_array(reference)
        if not return_details:
            return grid
        return {
            "grid": grid,
            "probes": result.get("probes"),
            "origin": result.get("origin"),
            "spacing": result.get("spacing"),
            "shape": result.get("shape"),
            "minima": result.get("minima"),
            "reference": reference,
        }

    def constrained_pose(
        self,
        fragment_refs: Any,
        smiles: Any,
        pocket_ref: Optional[str] = None,
        num_seeds: int = 4,
        strain_max: Optional[float] = None,
        rmsd_max: Optional[float] = None,
        store_poses: bool = False,
        return_details: bool = False,
    ) -> Any:
        """Ask whether each candidate can hold the fragments where they were posed."""
        fragment_refs = [str(r) for r in fragment_refs]
        smiles = [str(s) for s in smiles]
        if not fragment_refs:
            raise AevomError("constrained_pose needs at least one fragment reference")
        if not smiles:
            raise AevomError("constrained_pose needs at least one candidate SMILES")

        url = f"{self._backend_url}/api/sandbox/constrained-pose"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "fragment_refs": fragment_refs,
            "smiles": smiles,
            "num_seeds": int(num_seeds),
            "store_poses": bool(store_poses),
        }
        if pocket_ref:
            payload["pocket_ref"] = str(pocket_ref)
        if strain_max is not None:
            payload["strain_max"] = float(strain_max)
        if rmsd_max is not None:
            payload["rmsd_max"] = float(rmsd_max)

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            raise AevomError(f"constrained_pose failed: HTTP {e.code}. {detail}")
        except urllib.error.URLError as e:
            raise AevomError(f"Network error verifying poses: {e}")

        if not result.get("success"):
            raise AevomError(f"constrained_pose failed: {result.get('error')}")

        for row in result.get("results") or []:
            if row.get("pose_ref"):
                self._allowed_refs.add(row["pose_ref"])

        if return_details:
            return result
        return result.get("results") or []

    def ligand_from_pdb(
        self,
        pdb_ref: str,
        resname: str,
        chain: Optional[str] = None,
        resnum: Optional[int] = None,
        altloc: Optional[str] = None,
        template_ref: Optional[str] = None,
        expected_charge: Optional[int] = None,
    ) -> dict:
        """A ligand residue of a structure as an MD-ready molecule, with its chemistry from RDKit."""
        payload: dict[str, Any] = {"structure_ref": str(pdb_ref), "resname": str(resname)}
        if chain:
            payload["chain"] = str(chain)
        if resnum is not None:
            payload["resnum"] = int(resnum)
        if altloc:
            payload["altloc"] = str(altloc)
        if template_ref:
            payload["template_ref"] = str(template_ref)
        if expected_charge is not None:
            payload["expected_charge"] = int(expected_charge)

        request = urllib.request.Request(
            f"{self._backend_url}/api/sandbox/crystal-ligand",
            data=json.dumps(payload).encode("utf-8"),
            headers={"X-Sandbox-Session": self._session_token, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            raise AevomError(f"ligand_from_pdb failed: HTTP {e.code}. {detail}")
        except urllib.error.URLError as e:
            raise AevomError(f"Network error preparing the ligand: {e}")

        if not result.get("success"):
            status = result.get("status") or ""
            raise LigandNotPreparedError(
                f"ligand_from_pdb could not prepare {resname} ({status}): {result.get('error')}",
                status=status,
                details=result.get("details"),
            )
        report = result.get("report") or {}
        for key in ("sdf_ref", "smiles_ref"):
            if report.get(key):
                self._allowed_refs.add(report[key])
        return report

    # =========================================================================
    # RDKit Helper Methods
    # =========================================================================

    def mol_to_sdf(self, mol: Any) -> str:
        """Convert an RDKit Mol object to SDF string."""
        try:
            from rdkit import Chem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        if mol is None:
            raise AevomError("Cannot convert None to SDF")

        try:
            return Chem.MolToMolBlock(mol)
        except Exception as e:
            raise AevomError(f"Failed to convert mol to SDF: {e}")

    def mol_from_sdf(self, sdf_content: str) -> Any:
        """Create an RDKit Mol object from SDF string."""
        try:
            from rdkit import Chem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        count = _sdf_record_count(sdf_content)
        if count > 1:
            raise _multi_record_error(count)

        mol = Chem.MolFromMolBlock(sdf_content)
        if mol is None:
            raise AevomError("Failed to parse SDF as RDKit molecule")

        return mol

    def mol_from_smiles(self, smiles: str) -> Any:
        """Create an RDKit Mol object from SMILES string."""
        try:
            from rdkit import Chem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise AevomError(
                f"Failed to parse SMILES: {smiles}\n{diagnose_smiles(smiles)}"
            )

        return mol

    def sanitize_mol(self, mol: Any) -> Any:
        """Sanitize an edited RDKit ``Mol`` or ``RWMol`` and initialize ring info.

        After ``RWMol`` atom/bond edits or ``Chem.MolFromSmiles(..., sanitize=False)``,
        RDKit clears ``RingInfo`` and leaves valences/aromaticity unvalidated, so
        descriptor, fingerprint, SMARTS, or 3D conformer calls fail with
        ``RingInfo not initialized`` or valence errors.

        Runs ``mol.UpdatePropertyCache(strict=False)``, ``Chem.SanitizeMol(mol)``,
        and ``Chem.FastFindRings(mol)`` in place, returning the sanitized molecule.

        Raises:
            AevomError: With atom-level valence or kekulization diagnostics when
                the edited molecule is chemically invalid.
        """
        try:
            from rdkit import Chem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        if mol is None:
            raise AevomError("Cannot sanitize None")

        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)
            Chem.FastFindRings(mol)
            return mol
        except Exception as exc:
            details: list[str] = []
            try:
                for problem in Chem.DetectChemistryProblems(mol):
                    details.append(problem.Message())
            except Exception:
                pass
            diagnostic = "; ".join(details) if details else str(exc)
            raise AevomError(
                f"Molecule sanitization failed: {diagnostic}. "
                "Check formal charges, explicit hydrogens on heteroatoms "
                "(e.g. pyrrole [nH] vs pyridine n), and bond orders around edited atoms."
            ) from None

    def canonical_smiles(self, mol: Any) -> str:
        """Get canonical SMILES from an RDKit Mol object."""
        try:
            from rdkit import Chem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        if mol is None:
            raise AevomError("Cannot get SMILES from None")

        try:
            return Chem.MolToSmiles(mol)
        except Exception as e:
            raise AevomError(f"Failed to get canonical SMILES: {e}")

    def embed_mol_3d(self, mol: Any, optimize: bool = True) -> Any:
        """Generate 3D coordinates for an RDKit Mol object."""
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        if mol is None:
            raise AevomError("Cannot embed None")

        try:
            mol = Chem.AddHs(mol)
            result = AllChem.EmbedMolecule(mol, AllChem.ETKDG())

            if result == -1:
                result = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
                if result == -1:
                    raise AevomError(
                        "Failed to generate 3D coordinates. "
                        "The molecule may be too constrained."
                    )

            if optimize:
                try:
                    AllChem.MMFFOptimizeMolecule(mol)
                except Exception:
                    pass

            return mol

        except Exception as e:
            if isinstance(e, AevomError):
                raise
            raise AevomError(f"Failed to embed 3D coordinates: {e}")

    TWO_EDIT_SEEDS = 60

    ANALOG_R_GROUPS = (
        "[H]", "F", "Cl", "Br", "I",
        "C", "CC", "CCC", "C(C)C", "C(C)(C)C",
        "C1CC1", "C1CCC1", "C1CCCC1",
        "C(F)(F)F", "C(F)F", "OC(F)(F)F",
        "O", "OC", "OCC", "OC(C)C",
        "N", "NC", "N(C)C", "NC(C)=O",
        "C#N", "[N+](=O)[O-]", "S(C)(=O)=O", "SC",
        "C(N)=O", "C(=O)O", "C(=O)C", "C(=O)OC",
        "CO", "CCO", "CN",
        "c1ccccc1", "c1ccncc1", "N1CCOCC1", "N1CCNCC1", "N1CCCC1",
    )

    def enumerate_analogs(
        self,
        mol_or_smiles: Any,
        r_groups: Any = None,
        max_analogs: int = 2000,
        similarity_min: Optional[float] = None,
        decorate: bool = True,
        allow_unstable: bool = False,
        edits: int = 1,
    ) -> list:
        """Enumerate single-edit (or two-edit) analogues of a lead."""
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem, DataStructs, rdMMPA
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        if isinstance(mol_or_smiles, str):
            mol = Chem.MolFromSmiles(mol_or_smiles)
            if mol is None:
                raise AevomError(f"Invalid SMILES: {mol_or_smiles!r}")
        elif mol_or_smiles is None:
            raise AevomError("Cannot enumerate analogues of None")
        else:
            mol = mol_or_smiles

        groups = list(r_groups) if r_groups is not None else list(self.ANALOG_R_GROUPS)
        if not groups:
            raise AevomError("No substituents to enumerate; r_groups was empty")

        for group in groups:
            if group == "[H]":
                continue
            if Chem.MolFromSmiles("C" + group) is None:
                raise AevomError(
                    f"r_groups contains {group!r}, which will not attach to "
                    f"anything. {diagnose_smiles('C' + group)}"
                )
        if max_analogs <= 0:
            raise AevomError(f"max_analogs must be positive, got {max_analogs}")

        reference_fp = None
        if similarity_min is not None:
            if not 0.0 <= similarity_min <= 1.0:
                raise AevomError(
                    f"similarity_min must be between 0 and 1, got {similarity_min}"
                )
            reference_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)

        if edits not in (1, 2):
            raise AevomError(f"edits must be 1 or 2, got {edits}")

        seen = {Chem.MolToSmiles(mol)}
        analogs: list = []

        def keep(candidate: Any) -> Optional[Any]:
            if candidate is None or len(analogs) >= max_analogs:
                return None
            try:
                Chem.SanitizeMol(candidate)
            except Exception:
                return None
            smiles = Chem.MolToSmiles(candidate)
            if smiles in seen or "." in smiles:
                return None
            if not allow_unstable and unstable_group(candidate):
                seen.add(smiles)
                return None
            if reference_fp is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(candidate, 2, 2048)
                if DataStructs.TanimotoSimilarity(reference_fp, fp) < similarity_min:
                    seen.add(smiles)
                    return None
            seen.add(smiles)
            analogs.append(smiles)
            return candidate

        def one_edit(parent: Any) -> list:
            produced: list = []
            try:
                cuts = rdMMPA.FragmentMol(parent, maxCuts=1, resultsAsMols=False)
            except Exception as e:
                raise AevomError(f"Failed to fragment the molecule: {e}")

            for _, fragments in cuts:
                if not fragments or len(analogs) >= max_analogs:
                    continue
                pieces = fragments.split(".")
                if len(pieces) != 2:
                    continue
                core = max(pieces, key=len)
                for group in groups:
                    if len(analogs) >= max_analogs:
                        break
                    kept = keep(Chem.MolFromSmiles(core.replace("[*:1]", group)))
                    if kept is not None:
                        produced.append(kept)

            if decorate:
                for group in groups:
                    if group == "[H]" or len(analogs) >= max_analogs:
                        continue
                    try:
                        reaction = AllChem.ReactionFromSmarts(f"[cH:1]>>[c:1]{group}")
                        products = reaction.RunReactants((parent,))
                    except Exception:
                        continue
                    for product in products:
                        kept = keep(product[0])
                        if kept is not None:
                            produced.append(kept)

            return produced

        frontier = [mol]
        for depth in range(edits):
            produced = []
            for parent in frontier:
                if len(analogs) >= max_analogs:
                    break
                produced.extend(one_edit(parent))
            frontier = produced[: self.TWO_EDIT_SEEDS] if depth + 1 < edits else []

        return analogs

    CANDIDATE_TABLE_DESCRIPTION = "Candidate table (screened molecules)"

    def remember_candidates(
        self,
        rows: list,
        previous: Optional[str] = None,
        description: Optional[str] = None,
    ) -> str:
        """Keep what you have screened, so a later call can read it back."""
        if not isinstance(rows, list) or any(
            not isinstance(row, dict) for row in rows
        ):
            raise AevomError(
                "remember_candidates takes a list of dicts, one per molecule"
            )

        merged: dict[str, dict] = {}
        unkeyed: list[dict] = []

        def add(row: dict) -> None:
            key = str(row.get("smiles") or "").strip()
            if key:
                merged[key] = {**merged.get(key, {}), **row}
            else:
                unkeyed.append(dict(row))

        if previous:
            for row in self.recall_candidates(previous):
                add(row)
        for row in rows:
            add(row)

        table = list(merged.values()) + unkeyed
        if not table:
            raise AevomError("remember_candidates was given nothing to store")

        columns: list[str] = []
        for row in table:
            for key in row:
                if key not in columns:
                    columns.append(str(key))
        if "smiles" in columns:
            columns.remove("smiles")
            columns.insert(0, "smiles")

        def render(value: Any) -> str:
            if value is None:
                return ""
            if isinstance(value, bool):
                return "true" if value else "false"
            if isinstance(value, float):
                return f"{value:.{_CRITERION_PRECISION}g}"
            text = str(value)
            return text.replace(",", ";")

        lines = [",".join(columns)]
        for row in table:
            lines.append(",".join(render(row.get(column)) for column in columns))

        return self.store(
            data_type="csv",
            content="\n".join(lines) + "\n",
            metadata={"source": "remember_candidates", "rows": len(table)},
            description=description or self.CANDIDATE_TABLE_DESCRIPTION,
        )

    def recall_candidates(self, reference: str) -> list[dict]:
        """Read back a candidate table, with its numbers as numbers."""
        typed: list[dict] = []
        for row in self.load_table(reference):
            converted: dict[str, Any] = {}
            for key, value in row.items():
                if isinstance(value, str):
                    stripped = value.strip()
                    if stripped in ("true", "false"):
                        converted[key] = stripped == "true"
                        continue
                    if stripped == "":
                        converted[key] = None
                        continue
                    try:
                        converted[key] = float(stripped)
                        continue
                    except ValueError:
                        pass
                    converted[key] = value
                else:
                    converted[key] = value
            typed.append(converted)
        return typed

    def sa_score(self, mol_or_smiles: Any) -> float:
        """Score how hard a molecule looks to synthesise, from 1 (easy) to 10."""
        try:
            from rdkit import Chem
        except ImportError:
            raise AevomError("RDKit is not available in this environment")

        if mol_or_smiles is None:
            raise AevomError("Cannot score None")

        if isinstance(mol_or_smiles, str):
            mol = Chem.MolFromSmiles(mol_or_smiles)
            if mol is None:
                raise AevomError(f"Invalid SMILES: {mol_or_smiles!r}")
        else:
            mol = mol_or_smiles

        scorer = _resolve_sascorer()
        if scorer is None:
            raise AevomError(
                "The synthetic accessibility scorer is unavailable: RDKit's "
                "Contrib tree is missing from this image."
            )

        try:
            return float(scorer.calculateScore(mol))
        except Exception as e:
            raise AevomError(f"Failed to compute the SA score: {e}")

    # =========================================================================
    # SAFE Notation - Fragment-based molecular representation
    # =========================================================================

    def safe_from_smiles(self, smiles: str, slicer: str = "brics") -> str:
        """Encode a SMILES string as SAFE fragment notation."""
        try:
            import safe as sf
        except ImportError:
            raise AevomError("safe-mol is not available in this environment")

        if not smiles or not smiles.strip():
            raise AevomError("SMILES string cannot be empty")

        smiles = smiles.strip()

        supported = ("brics", "hr", "rotatable", "recap", "mmpa", "attach")
        if slicer not in supported:
            raise AevomError(
                f"Unknown slicer '{slicer}'. Choose one of: {', '.join(supported)}."
            )

        mol = self.mol_from_smiles(smiles)

        for candidate in [slicer] + [
            s for s in ("recap", "mmpa", "hr", "brics", "rotatable") if s != slicer
        ]:
            try:
                encoded = sf.encode(smiles, slicer=candidate)
            except Exception:
                continue
            if encoded and "[H]" not in encoded:
                return encoded

        from rdkit import Chem

        return Chem.MolToSmiles(mol)

    def smiles_from_safe(self, safe_string: str) -> str:
        """Decode a SAFE string back to canonical SMILES."""
        try:
            import safe as sf
        except ImportError:
            raise AevomError("safe-mol is not available in this environment")

        if not safe_string or not safe_string.strip():
            raise AevomError("SAFE string cannot be empty")

        try:
            smiles = sf.decode(safe_string.strip(), canonical=True)
        except Exception as e:
            raise AevomError(f"Failed to decode SAFE string: {e}")

        if not smiles:
            raise AevomError(f"SAFE string decoded to nothing: '{safe_string}'")

        return smiles

    def scaffold_to_safe(self, smiles: str, frag_min: int, frag_max: int) -> str:
        """Encode a scaffold as SAFE with its terminal fragment masked for GenMol."""
        if frag_min < 1:
            raise AevomError(f"frag_min must be at least 1, got {frag_min}")
        if frag_max < frag_min:
            raise AevomError(
                f"frag_max ({frag_max}) must be >= frag_min ({frag_min})"
            )

        fragments = self.safe_from_smiles(smiles).split(".")
        if len(fragments) < 2:
            raise AevomError(
                f"'{smiles}' has no fragmentation points, so there is no "
                f"attachment point for a generated fragment to bond to. Masking it "
                f"would make GenMol return this same molecule unchanged. Use a "
                f"larger scaffold, or generate de novo from a bare mask such as "
                f"'[*{{20-30}}]'."
            )

        return ".".join(fragments[:-1] + [f"[*{{{frag_min}-{frag_max}}}]"])
