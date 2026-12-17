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

"""GNINA CLI subprocess execution, GPU detection/fallback, and SDF score parsing."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Optional

from .models import DockRequest, PoseScore, RescoreRequest

logger = logging.getLogger(__name__)

GNINA_BINARY = os.environ.get("GNINA_BINARY", "/usr/local/bin/gnina")
GNINA_SUBPROCESS_TIMEOUT_S = int(os.environ.get("GNINA_SUBPROCESS_TIMEOUT_S", "600"))

_CUDA_ERROR_PATTERNS = (
    "cuda",
    "cudnn",
    "no cuda-capable device",
    "gpu",
    "driver version is insufficient",
    "no kernel image",
    "out of memory",
    "cublas",
)

_SDF_TAG_RE = re.compile(r"^>\s*<([^>]+)>")

_DETECT_CACHE: dict[str, tuple[float, GninaRuntimeInfo]] = {}
_DETECT_CACHE_TTL_S = 60.0


@dataclass(frozen=True)
class GninaRuntimeInfo:
    available: bool
    version: str
    binary: str
    gpu_available: bool
    gpu_name: Optional[str]
    device_default: str


@dataclass
class GninaRunResult:
    success: bool
    poses: list[PoseScore] = field(default_factory=list)
    output_sdf: str = ""
    gpu_accelerated: bool = False
    runtime_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None


def _env_truthy(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _detect_gpu() -> tuple[bool, Optional[str]]:
    """Detect whether an NVIDIA GPU is accessible inside the container."""
    if _env_truthy("GNINA_FORCE_CPU", default=False):
        return False, None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_gpu = proc.stdout.strip().splitlines()[0].strip()
                return True, first_gpu
        except Exception:
            pass
    if Path("/dev/nvidia0").exists():
        return True, "NVIDIA GPU"
    return False, None


def detect_gnina(binary: Optional[str] = None, *, use_cache: bool = True) -> GninaRuntimeInfo:
    """Inspect the GNINA binary and hardware capabilities (cached for default binary)."""
    exe = binary or os.environ.get("GNINA_BINARY", GNINA_BINARY)
    cache_key = f"{exe}|{os.environ.get('GNINA_FORCE_CPU', '')}|{os.environ.get('GNINA_DEFAULT_DEVICE', '')}"
    now = time.monotonic()
    if use_cache and binary is None:
        cached = _DETECT_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _DETECT_CACHE_TTL_S:
            return cached[1]

    resolved = shutil.which(exe) if not os.path.isabs(exe) else (exe if os.path.isfile(exe) else None)
    gpu_avail, gpu_name = _detect_gpu()
    default_dev = os.environ.get("GNINA_DEFAULT_DEVICE", "auto").strip().lower()
    if default_dev not in ("auto", "gpu", "cpu"):
        default_dev = "auto"
    if not gpu_avail and default_dev == "auto":
        effective_default = "cpu"
    elif gpu_avail and default_dev in ("auto", "gpu"):
        effective_default = "gpu"
    else:
        effective_default = "cpu"

    if not resolved:
        info = GninaRuntimeInfo(
            available=False,
            version="",
            binary=exe,
            gpu_available=gpu_avail,
            gpu_name=gpu_name,
            device_default=effective_default,
        )
        if use_cache and binary is None:
            _DETECT_CACHE[cache_key] = (now, info)
        return info

    version = ""
    try:
        proc = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        raw = (proc.stdout or proc.stderr or "").strip()
        if proc.returncode == 0 and raw:
            version = raw.splitlines()[0].strip()
    except Exception as exc:
        logger.warning("Failed to probe gnina --version: %s", exc)
        info = GninaRuntimeInfo(
            available=False,
            version="",
            binary=resolved,
            gpu_available=gpu_avail,
            gpu_name=gpu_name,
            device_default=effective_default,
        )
        if use_cache and binary is None:
            _DETECT_CACHE[cache_key] = (now, info)
        return info

    info = GninaRuntimeInfo(
        available=bool(version),
        version=version,
        binary=resolved,
        gpu_available=gpu_avail,
        gpu_name=gpu_name,
        device_default=effective_default,
    )
    if use_cache and binary is None:
        _DETECT_CACHE[cache_key] = (now, info)
    return info


def _safe_float(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    text = val.strip()
    if not text:
        return None
    try:
        num = float(text.split()[0])
    except (ValueError, IndexError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def split_sdf_records(sdf_text: str) -> list[str]:
    """Split a multi-record SDF into individual record blocks while preserving blank title lines."""
    records: list[str] = []
    current: list[str] = []
    for line in sdf_text.splitlines():
        current.append(line)
        if line.strip() == "$$$$":
            block = "\n".join(current)
            if "M  END" in block:
                records.append(block)
            current = []
    tail = "\n".join(current)
    if tail.strip() and "M  END" in tail:
        records.append(tail.rstrip("\r\n") + "\n$$$$")
    return records


def parse_sdf_record_tags(record: str) -> tuple[str, dict[str, str]]:
    """Extract molecule title (line 1) and SD property tags from one SDF block."""
    lines = record.splitlines()
    title = lines[0].strip() if lines else ""
    tags: dict[str, str] = {}
    i = 0
    n = len(lines)
    while i < n:
        match = _SDF_TAG_RE.match(lines[i])
        if match:
            tag_name = match.group(1).strip()
            i += 1
            value_lines: list[str] = []
            while i < n and lines[i].strip() != "" and lines[i].strip() != "$$$$":
                value_lines.append(lines[i].strip())
                i += 1
            tags[tag_name] = "\n".join(value_lines)
        i += 1
    return title, tags


def _inject_preserved_tags(record: str, extra_tags: dict[str, str], title_fallback: str = "") -> str:
    """Preserve input metadata tags (e.g. compound_id, canonical_smiles) on GNINA output."""
    lines = record.splitlines()
    if not lines:
        return record
    if not lines[0].strip() and title_fallback:
        lines[0] = title_fallback

    _, existing = parse_sdf_record_tags(record)
    missing = {k: v for k, v in extra_tags.items() if k not in existing and v}
    if not missing:
        return "\n".join(lines)

    end_idx = len(lines)
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx].strip() == "$$$$":
            end_idx = idx
            break

    injected: list[str] = []
    for key, val in missing.items():
        injected.append(f"> <{key}>")
        injected.append(str(val))
        injected.append("")

    merged = lines[:end_idx] + injected + lines[end_idx:]
    return "\n".join(merged)


_INTERNAL_POSE_IDX_TAG = "_aevom_pose_idx"


def _strip_sd_tag(record: str, tag_name: str) -> str:
    """Remove an internal SD tag block from a single SDF record."""
    lines = record.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        match = _SDF_TAG_RE.match(lines[i])
        if match and match.group(1).strip() == tag_name:
            i += 1
            while i < n and lines[i].strip() != "" and lines[i].strip() != "$$$$":
                i += 1
            if i < n and lines[i].strip() == "":
                i += 1
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


def _pose_rmsd_from_mappings(m1, m2, mappings) -> Optional[float]:
    c1 = m1.GetConformer()
    c2 = m2.GetConformer()
    best_sq: Optional[float] = None
    for match in mappings:
        if len(match) != m2.GetNumAtoms():
            continue
        sq_sum = 0.0
        for i2, i1 in enumerate(match):
            p1 = c1.GetAtomPosition(i1)
            p2 = c2.GetAtomPosition(i2)
            dx = p1.x - p2.x
            dy = p1.y - p2.y
            dz = p1.z - p2.z
            sq_sum += dx * dx + dy * dy + dz * dz
        if best_sq is None or sq_sum < best_sq:
            best_sq = sq_sum
    if best_sq is None or m2.GetNumAtoms() == 0:
        return None
    return round(math.sqrt(best_sq / m2.GetNumAtoms()), 4)


def _strip_to_heavy_single_bond_graph(mol):
    """Build a heavy-atom-only copy with uniform single bonds for topology fallback."""
    from rdkit import Chem

    rw = Chem.RWMol(mol)
    for idx in sorted(
        [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() <= 1], reverse=True
    ):
        rw.RemoveAtom(idx)
    for atom in rw.GetAtoms():
        atom.SetFormalCharge(0)
        atom.SetIsAromatic(False)
        atom.SetNumRadicalElectrons(0)
    for bond in rw.GetBonds():
        bond.SetBondType(Chem.rdchem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def _pose_rmsd(input_record: str, output_record: str) -> Optional[float]:
    """Compute symmetry-aware heavy-atom in-place RMSD (no superposition) between two SDF blocks.

    GNINA writes SDFs via OpenBabel, which commonly reorders heavy atoms relative
    to RDKit input records. Matching by graph isomorphism (taking the minimum
    in-place RMSD over symmetry permutations) ensures atom reordering never
    produces spurious multi-Angstrom RMSDs on ``--score_only`` or minimized poses.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolAlign

        m1 = Chem.MolFromMolBlock(input_record, sanitize=True, removeHs=True)
        m2 = Chem.MolFromMolBlock(output_record, sanitize=True, removeHs=True)
        if m1 is not None and m2 is not None and m1.GetNumAtoms() == m2.GetNumAtoms() > 0:
            try:
                rmsd = rdMolAlign.CalcRMS(m1, m2)
                if not math.isnan(rmsd) and not math.isinf(rmsd):
                    return round(float(rmsd), 4)
            except Exception:
                # Fall through to bond-order-agnostic topology match (handles
                # Kekule / aromaticity / formal-charge differences between
                # RDKit and OpenBabel).
                pass

        # Fallback 1: graph isomorphism over heavy-atom connectivity + elements only.
        raw1 = Chem.MolFromMolBlock(input_record, sanitize=False, removeHs=False)
        raw2 = Chem.MolFromMolBlock(output_record, sanitize=False, removeHs=False)
        if raw1 is None or raw2 is None:
            return None
        g1 = _strip_to_heavy_single_bond_graph(raw1)
        g2 = _strip_to_heavy_single_bond_graph(raw2)
        if g1.GetNumAtoms() == 0 or g1.GetNumAtoms() != g2.GetNumAtoms():
            return None
        matches = g1.GetSubstructMatches(g2, uniquify=False, maxMatches=512)
        if matches:
            return _pose_rmsd_from_mappings(g1, g2, matches)

        # Fallback 2: greedy nearest-atom by element when connectivity differs.
        c1 = g1.GetConformer()
        c2 = g2.GetConformer()
        used1: set[int] = set()
        sq_sum = 0.0
        for i2 in range(g2.GetNumAtoms()):
            z2 = g2.GetAtomWithIdx(i2).GetAtomicNum()
            p2 = c2.GetAtomPosition(i2)
            best_i1 = None
            best_d2 = float("inf")
            for i1 in range(g1.GetNumAtoms()):
                if i1 in used1 or g1.GetAtomWithIdx(i1).GetAtomicNum() != z2:
                    continue
                p1 = c1.GetAtomPosition(i1)
                d2 = (p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_i1 = i1
            if best_i1 is None:
                return None
            used1.add(best_i1)
            sq_sum += best_d2
        return round(math.sqrt(sq_sum / g2.GetNumAtoms()), 4)
    except Exception:
        return None


def parse_gnina_output_sdf(
    output_sdf: str,
    input_records: Optional[list[str]] = None,
    preserve_input_metadata: bool = False,
) -> tuple[list[PoseScore], str]:
    """Parse GNINA's multi-record SDF output into PoseScore models + enriched SDF."""
    out_records = split_sdf_records(output_sdf)
    poses: list[PoseScore] = []
    enriched_records: list[str] = []

    # Pre-index input records by explicit _aevom_pose_idx tag and unique title so
    # dropped records in GNINA output never cause positional metadata drift.
    parsed_inputs: list[tuple[str, dict[str, str]]] = []
    unique_title_to_idx: dict[str, int] = {}
    if preserve_input_metadata and input_records:
        title_counts: dict[str, int] = {}
        for rec_in in input_records:
            t_in, tags_in = parse_sdf_record_tags(rec_in)
            parsed_inputs.append((t_in, tags_in))
            if t_in:
                title_counts[t_in] = title_counts.get(t_in, 0) + 1
        for i_in, (t_in, _) in enumerate(parsed_inputs):
            if t_in and title_counts.get(t_in) == 1:
                unique_title_to_idx[t_in] = i_in

    same_length = bool(input_records) and len(out_records) == len(input_records)

    for idx, rec in enumerate(out_records):
        title, tags = parse_sdf_record_tags(rec)

        in_title = ""
        in_tags: dict[str, str] = {}
        in_rec: Optional[str] = None
        matched_in_idx: Optional[int] = None
        if preserve_input_metadata and input_records:
            raw_pose_idx = tags.get(_INTERNAL_POSE_IDX_TAG)
            if raw_pose_idx is not None:
                try:
                    cand = int(raw_pose_idx.strip())
                    if 0 <= cand < len(input_records):
                        matched_in_idx = cand
                except ValueError:
                    matched_in_idx = None
            if matched_in_idx is None and title and title in unique_title_to_idx:
                matched_in_idx = unique_title_to_idx[title]
            if matched_in_idx is None and same_length and idx < len(input_records):
                matched_in_idx = idx
            if matched_in_idx is not None:
                in_rec = input_records[matched_in_idx]
                in_title, in_tags = parsed_inputs[matched_in_idx]

        effective_name = title or in_title or f"pose_{idx}"
        compound_id = (
            tags.get("compound_id")
            or in_tags.get("compound_id")
            or tags.get("ID")
            or in_tags.get("ID")
            or effective_name
        )

        cnn_score = _safe_float(tags.get("CNNscore"))
        cnn_affinity = _safe_float(tags.get("CNNaffinity"))
        cnn_vs = _safe_float(tags.get("CNN_VS"))
        if cnn_vs is None and cnn_score is not None and cnn_affinity is not None:
            cnn_vs = round(cnn_score * cnn_affinity, 5)
        cnn_variance = _safe_float(
            tags.get("CNNaffinity_variance") or tags.get("CNNvariance")
        )
        minimized_affinity = _safe_float(
            tags.get("minimizedAffinity") or tags.get("affinity")
        )
        vina_raw = (
            tags.get("vina_affinity")
            or in_tags.get("vina_affinity")
            or in_tags.get("affinity_kcal_mol")
        )
        vina_affinity = _safe_float(vina_raw) if vina_raw is not None else minimized_affinity

        rmsd = _pose_rmsd(in_rec, rec) if in_rec is not None else None

        poses.append(
            PoseScore(
                pose_index=matched_in_idx if matched_in_idx is not None else idx,
                name=effective_name,
                compound_id=compound_id,
                cnn_score=round(cnn_score, 5) if cnn_score is not None else None,
                cnn_affinity=round(cnn_affinity, 5) if cnn_affinity is not None else None,
                cnn_vs=round(cnn_vs, 5) if cnn_vs is not None else None,
                cnn_variance=round(cnn_variance, 5) if cnn_variance is not None else None,
                minimized_affinity=(
                    round(minimized_affinity, 4) if minimized_affinity is not None else None
                ),
                vina_affinity=(
                    round(vina_affinity, 4) if vina_affinity is not None else None
                ),
                rmsd_from_input=rmsd,
            )
        )

        rec = _strip_sd_tag(rec, _INTERNAL_POSE_IDX_TAG)
        if preserve_input_metadata and in_tags:
            keep = {
                k: v
                for k, v in in_tags.items()
                if k
                in (
                    "compound_id",
                    "canonical_smiles",
                    "smiles",
                    "vina_affinity",
                    "affinity_kcal_mol",
                    "receptor_id",
                )
            }
            if cnn_vs is not None and "CNN_VS" not in tags:
                keep["CNN_VS"] = f"{cnn_vs:.5f}"
            rec = _inject_preserved_tags(rec, keep, title_fallback=effective_name)
        elif cnn_vs is not None and "CNN_VS" not in tags:
            rec = _inject_preserved_tags(rec, {"CNN_VS": f"{cnn_vs:.5f}"}, title_fallback=effective_name)

        enriched_records.append(rec)

    merged_sdf = "\n".join(enriched_records)
    if merged_sdf and not merged_sdf.endswith("\n"):
        merged_sdf += "\n"
    return poses, merged_sdf


def _looks_like_cuda_failure(stderr: str, stdout: str) -> bool:
    combined = f"{stderr}\n{stdout}".lower()
    return any(tok in combined for tok in _CUDA_ERROR_PATTERNS)


def _invoke_gnina(
    args: list[str],
    *,
    requested_device: str,
    info: GninaRuntimeInfo,
    timeout_s: int = GNINA_SUBPROCESS_TIMEOUT_S,
) -> tuple[subprocess.CompletedProcess[str], bool, list[str]]:
    """Execute GNINA with automatic GPU->CPU fallback when device='auto'."""
    warnings: list[str] = []

    if requested_device == "cpu":
        use_gpu = False
    elif requested_device == "gpu":
        if not info.gpu_available:
            raise RuntimeError("GPU execution requested (device='gpu'), but no CUDA GPU is available.")
        use_gpu = True
    else:
        use_gpu = info.gpu_available and info.device_default != "cpu"

    cmd = [info.binary, *args]
    if not use_gpu:
        cmd.append("--no_gpu")

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )

    if proc.returncode != 0 and use_gpu and requested_device == "auto":
        err_hint = (proc.stderr or proc.stdout or "").strip()
        if _looks_like_cuda_failure(proc.stderr or "", proc.stdout or "") or proc.returncode < 0:
            msg = (
                f"GNINA GPU execution failed (rc={proc.returncode}); "
                f"falling back to CPU (--no_gpu). Detail: {err_hint[:240]}"
            )
            logger.warning(msg)
            warnings.append(msg)
            cpu_cmd = [info.binary, *args, "--no_gpu"]
            proc = subprocess.run(
                cpu_cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            use_gpu = False

    return proc, use_gpu, warnings


def rescore_poses(req: RescoreRequest, binary: Optional[str] = None) -> GninaRunResult:
    """Rescore (or locally minimize + CNN rescore) pre-docked poses in SDF format."""
    t0 = time.monotonic()
    info = detect_gnina(binary)
    if not info.available:
        return GninaRunResult(
            success=False,
            error=f"GNINA binary not available at {info.binary!r}",
            runtime_seconds=round(time.monotonic() - t0, 3),
        )

    input_records = split_sdf_records(req.ligands_sdf)
    if not input_records:
        return GninaRunResult(
            success=False,
            error="No valid SDF records found in ligands_sdf.",
            runtime_seconds=round(time.monotonic() - t0, 3),
        )

    with tempfile.TemporaryDirectory(prefix="gnina_rescore_") as tmp:
        tmp_dir = Path(tmp)
        rec_ext = "pdbqt" if req.receptor_format == "pdbqt" else "pdb"
        rec_path = tmp_dir / f"receptor.{rec_ext}"
        lig_path = tmp_dir / "ligands.sdf"
        out_path = tmp_dir / "rescored.sdf"

        rec_path.write_text(req.receptor_pdb)
        # Stamp each input record with its original index so GNINA output can be
        # matched back deterministically even if GNINA drops unparseable poses.
        tagged_records = [
            _inject_preserved_tags(rec, {_INTERNAL_POSE_IDX_TAG: str(idx)})
            for idx, rec in enumerate(input_records)
        ]
        lig_path.write_text("\n".join(tagged_records) + "\n")

        args = [
            "-r",
            str(rec_path),
            "-l",
            str(lig_path),
            "-o",
            str(out_path),
            "--minimize" if req.minimize else "--score_only",
            "--seed",
            str(req.seed),
            "--cpu",
            str(req.cpu_threads),
        ]
        # GNINA v1.3+ uses its built-in default 5-model CNN ensemble when --cnn is omitted;
        # passing "--cnn default" is rejected as "Invalid model name: default".
        if req.cnn_model and req.cnn_model != "default":
            args.extend(["--cnn", req.cnn_model])

        try:
            proc, gpu_used, warnings = _invoke_gnina(
                args,
                requested_device=req.device,
                info=info,
            )
        except Exception as exc:
            return GninaRunResult(
                success=False,
                error=str(exc),
                runtime_seconds=round(time.monotonic() - t0, 3),
            )

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            return GninaRunResult(
                success=False,
                gpu_accelerated=gpu_used,
                warnings=warnings,
                error=f"GNINA rescore failed: {detail[:600]}",
                runtime_seconds=round(time.monotonic() - t0, 3),
            )

        if not out_path.exists():
            return GninaRunResult(
                success=False,
                gpu_accelerated=gpu_used,
                warnings=warnings,
                error="GNINA exited 0 but did not write rescored.sdf.",
                runtime_seconds=round(time.monotonic() - t0, 3),
            )

        raw_out_sdf = out_path.read_text()
        poses, enriched_sdf = parse_gnina_output_sdf(
            raw_out_sdf,
            input_records=input_records,
            preserve_input_metadata=True,
        )
        if len(poses) < len(input_records):
            dropped = len(input_records) - len(poses)
            warnings.append(
                f"GNINA dropped {dropped} of {len(input_records)} input pose(s); "
                "remaining poses were matched by record tag without metadata drift."
            )
        return GninaRunResult(
            success=True,
            poses=poses,
            output_sdf=enriched_sdf,
            gpu_accelerated=gpu_used,
            warnings=warnings,
            runtime_seconds=round(time.monotonic() - t0, 3),
        )


def dock_ligand(req: DockRequest, binary: Optional[str] = None) -> GninaRunResult:
    """Run full GNINA docking with CNN scoring/refinement and optional flexible sidechains."""
    t0 = time.monotonic()
    info = detect_gnina(binary)
    if not info.available:
        return GninaRunResult(
            success=False,
            error=f"GNINA binary not available at {info.binary!r}",
            runtime_seconds=round(time.monotonic() - t0, 3),
        )

    has_box = (
        req.center_x is not None
        and req.center_y is not None
        and req.center_z is not None
    )
    if not has_box and not req.autobox_ligand_sdf:
        return GninaRunResult(
            success=False,
            error="Must supply either (center_x, center_y, center_z) or autobox_ligand_sdf.",
            runtime_seconds=round(time.monotonic() - t0, 3),
        )

    with tempfile.TemporaryDirectory(prefix="gnina_dock_") as tmp:
        tmp_dir = Path(tmp)
        rec_ext = "pdbqt" if req.receptor_format == "pdbqt" else "pdb"
        rec_path = tmp_dir / f"receptor.{rec_ext}"
        lig_path = tmp_dir / "ligand.sdf"
        out_path = tmp_dir / "docked.sdf"

        rec_path.write_text(req.receptor_pdb)
        lig_path.write_text(req.ligand_sdf)

        args = [
            "-r",
            str(rec_path),
            "-l",
            str(lig_path),
            "-o",
            str(out_path),
            "--cnn_scoring",
            req.cnn_scoring,
            "--exhaustiveness",
            str(req.exhaustiveness),
            "--num_modes",
            str(req.num_modes),
            "--seed",
            str(req.seed),
            "--cpu",
            str(req.cpu_threads),
        ]
        if req.cnn_model and req.cnn_model != "default":
            args.extend(["--cnn", req.cnn_model])

        if req.autobox_ligand_sdf:
            autobox_path = tmp_dir / "autobox.sdf"
            autobox_path.write_text(req.autobox_ligand_sdf)
            args.extend(["--autobox_ligand", str(autobox_path), "--autobox_add", str(req.autobox_add)])
        else:
            args.extend([
                "--center_x", str(req.center_x),
                "--center_y", str(req.center_y),
                "--center_z", str(req.center_z),
                "--size_x", str(req.size_x),
                "--size_y", str(req.size_y),
                "--size_z", str(req.size_z),
            ])

        if req.flex_residues:
            flex_spec = ",".join(r.strip() for r in req.flex_residues if r.strip())
            if flex_spec:
                args.extend(["--flexres", flex_spec])

        try:
            proc, gpu_used, warnings = _invoke_gnina(
                args,
                requested_device=req.device,
                info=info,
            )
        except Exception as exc:
            return GninaRunResult(
                success=False,
                error=str(exc),
                runtime_seconds=round(time.monotonic() - t0, 3),
            )

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            return GninaRunResult(
                success=False,
                gpu_accelerated=gpu_used,
                warnings=warnings,
                error=f"GNINA dock failed: {detail[:600]}",
                runtime_seconds=round(time.monotonic() - t0, 3),
            )

        if not out_path.exists():
            return GninaRunResult(
                success=False,
                gpu_accelerated=gpu_used,
                warnings=warnings,
                error="GNINA exited 0 but did not write docked.sdf.",
                runtime_seconds=round(time.monotonic() - t0, 3),
            )

        raw_out_sdf = out_path.read_text()
        poses, enriched_sdf = parse_gnina_output_sdf(raw_out_sdf, preserve_input_metadata=False)
        return GninaRunResult(
            success=True,
            poses=poses,
            output_sdf=enriched_sdf,
            gpu_accelerated=gpu_used,
            warnings=warnings,
            runtime_seconds=round(time.monotonic() - t0, 3),
        )
