/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Fixed-receptor, swappable-ligand Mol* helpers for DockLib live preview and
 * ranked pose review.
 *
 * Loading the receptor once (focused on the docking pocket) and swapping only
 * the ligand SDF subtree preserves the user's camera while letting poses stream
 * live or scrub smoothly through the sampled/ranked history.
 */

import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { MolScriptBuilder as MS } from 'molstar/lib/mol-script/language/builder';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import { Sphere3D } from 'molstar/lib/mol-math/geometry';
import { Vec3 } from 'molstar/lib/mol-math/linear-algebra';

export interface DockReceptorOptions {
  format?: 'pdb' | 'mmcif';
  receptorRef?: string | null;
  center?: [number, number, number] | null;
  boxSize?: number | null;
}

export interface DockPoseMeta {
  compound: string;
  affinity_kcal_mol?: number | null;
  smiles?: string | null;
  rotatable_bonds?: number | null;
  chunk_index?: number | null;
  rank?: number | null;
  is_chunk_best?: boolean;
  receptor_ref?: string | null;
  job_id?: string | null;
  pose_ref?: string | null;
  saved_ref?: string | null;
  posebusters_passed?: boolean | null;
  posebusters_failed_checks?: string[];
}

export interface DockSceneHandle {
  receptorDataRef: string;
  receptorStructureHash: string | null;
  receptorRef: string | null;
  ligandDataRef: string | null;
  ligandStructureHash: string | null;
}

/**
 * Stamp ``title`` onto line 1 of an SDF molblock without shifting the counts
 * line (line 4), so Mol*'s hierarchy and hover tooltips show the compound ID.
 */
export function stampSdfTitle(sdf: string, title: string): string {
  if (!sdf) return sdf;
  const clean = String(title || '').replace(/[\r\n]+/g, ' ').trim();
  const normalized = sdf.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const lines = normalized.split('\n');
  if (lines.length < 4) return sdf;
  lines[0] = clean;
  return lines.join('\n');
}

/**
 * Build a MolScript expression for PDB polymer residues within ``radiusA`` of
 * ``center`` so binding-pocket side chains can be shown subtly around the
 * docking box.
 */
export function pocketResiduesNearCenter(
  receptorPdb: string,
  center: [number, number, number],
  radiusA: number
): Expression | null {
  const [cx, cy, cz] = center;
  const r2 = radiusA * radiusA;
  const resIds = new Set<number>();

  for (const line of receptorPdb.split('\n')) {
    if (!line.startsWith('ATOM  ') || line.length < 54) continue;
    const x = parseFloat(line.slice(30, 38));
    const y = parseFloat(line.slice(38, 46));
    const z = parseFloat(line.slice(46, 54));
    if (Number.isNaN(x) || Number.isNaN(y) || Number.isNaN(z)) continue;
    const dx = x - cx;
    const dy = y - cy;
    const dz = z - cz;
    if (dx * dx + dy * dy + dz * dz <= r2) {
      const seq = parseInt(line.slice(22, 26).trim(), 10);
      if (!Number.isNaN(seq)) resIds.add(seq);
    }
  }

  if (resIds.size === 0) return null;
  return MS.struct.generator.atomGroups({
    'entity-test': MS.core.rel.eq([
      MS.struct.atomProperty.macromolecular.entityType(),
      'polymer',
    ]),
    'residue-test': MS.core.set.has([
      MS.set(...resIds),
      MS.struct.atomProperty.macromolecular.auth_seq_id(),
    ]),
    'group-by': MS.struct.atomProperty.macromolecular.residueKey(),
  });
}

/** Format a compact display label for a docked ligand structure node. */
export function formatDockLigandLabel(meta: DockPoseMeta): string {
  if (meta.affinity_kcal_mol != null && Number.isFinite(meta.affinity_kcal_mol)) {
    return `${meta.compound} (${meta.affinity_kcal_mol.toFixed(2)} kcal/mol)`;
  }
  return meta.compound;
}

/** Build the ViewerState metadata object synced to the LLM for the current pose. */
export function dockPoseViewerMetadata(meta: DockPoseMeta): Record<string, unknown> {
  const out: Record<string, unknown> = {
    kind: 'docklib_pose',
    compound: meta.compound,
  };
  if (meta.affinity_kcal_mol != null) out.affinity_kcal_mol = meta.affinity_kcal_mol;
  if (meta.smiles) out.smiles = meta.smiles;
  if (meta.rotatable_bonds != null) out.rotatable_bonds = meta.rotatable_bonds;
  if (meta.chunk_index != null) out.chunk_index = meta.chunk_index;
  if (meta.rank != null) out.rank = meta.rank;
  if (meta.is_chunk_best != null) out.is_chunk_best = meta.is_chunk_best;
  if (meta.receptor_ref) out.receptor_ref = meta.receptor_ref;
  if (meta.job_id) out.job_id = meta.job_id;
  if (meta.pose_ref) out.pose_ref = meta.pose_ref;
  if (meta.saved_ref) out.saved_ref = meta.saved_ref;
  if (meta.posebusters_passed != null) out.posebusters_passed = meta.posebusters_passed;
  if (meta.posebusters_failed_checks?.length) {
    out.posebusters_failed_checks = meta.posebusters_failed_checks;
  }
  return out;
}

/**
 * Load the receptor once as ``structures[0]`` for a DockLib session, add subtle
 * pocket side-chain sticks when a PDB + center are supplied, and focus the
 * camera on the docking box sphere.
 */
export async function loadDockReceptor(
  plugin: PluginContext,
  receptorData: string,
  label: string,
  options: DockReceptorOptions = {}
): Promise<DockSceneHandle> {
  const format = options.format ?? 'pdb';
  const data = await plugin.builders.data.rawData({ data: receptorData, label });
  const trajectory = await plugin.builders.structure.parseTrajectory(data, format);
  await plugin.builders.structure.hierarchy.applyPreset(trajectory, 'default');

  const receptor = plugin.managers.structure.hierarchy.current.structures[0];
  const receptorStructure = receptor?.cell?.obj?.data;
  const receptorHash = receptorStructure ? receptorStructure.hashCode.toString() : null;

  if (format === 'pdb' && options.center && receptor?.cell) {
    const pocketRadius = Math.min(Math.max((options.boxSize ?? 22) * 0.35, 5.5), 8.5);
    const pocketExpr = pocketResiduesNearCenter(receptorData, options.center, pocketRadius);
    if (pocketExpr) {
      const comp = await plugin.builders.structure.tryCreateComponentFromExpression(
        receptor.cell,
        pocketExpr,
        'dock-pocket-residues',
        { label: 'Docking pocket' }
      );
      if (comp) {
        await plugin.builders.structure.representation.addRepresentation(comp, {
          type: 'ball-and-stick',
          typeParams: { sizeFactor: 0.16, alpha: 0.65 },
          color: 'element-symbol',
        });
      }
    }
  }

  return {
    receptorDataRef: data.ref,
    receptorStructureHash: receptorHash,
    receptorRef: options.receptorRef ?? null,
    ligandDataRef: null,
    ligandStructureHash: null,
  };
}

/** Focus the Mol* camera on the docking pocket without changing the scene. */
export function focusDockPocket(
  plugin: PluginContext,
  center?: [number, number, number] | null,
  boxSize?: number | null
): void {
  if (center && plugin.managers?.camera?.focusSphere) {
    const radius = Math.max(8, (boxSize ?? 22) * 0.65);
    plugin.managers.camera.focusSphere(
      Sphere3D.create(Vec3.create(center[0], center[1], center[2]), radius)
    );
  } else {
    plugin.canvas3d?.requestCameraReset();
  }
}

/**
 * Replace only the ligand SDF subtree in an active DockLib scene, preserving
 * the receptor node and the user's current camera orientation.
 */
export async function swapDockLigand(
  plugin: PluginContext,
  handle: DockSceneHandle,
  sdf: string,
  meta: DockPoseMeta
): Promise<{ ligandDataRef: string; ligandStructureHash: string | null; label: string }> {
  if (handle.ligandDataRef && plugin.state.data.cells.has(handle.ligandDataRef)) {
    await plugin.build().delete(handle.ligandDataRef).commit();
    handle.ligandDataRef = null;
    handle.ligandStructureHash = null;
  }

  const stamped = stampSdfTitle(sdf, meta.compound);
  const label = formatDockLigandLabel(meta);
  const ligandData = await plugin.builders.data.rawData({ data: stamped, label });
  const ligandTrajectory = await plugin.builders.structure.parseTrajectory(ligandData, 'mol');
  await plugin.builders.structure.hierarchy.applyPreset(ligandTrajectory, 'default');

  const structures = plugin.managers.structure.hierarchy.current.structures;
  let ligandHash: string | null = null;
  for (let i = structures.length - 1; i >= 0; i -= 1) {
    const s = structures[i]?.cell?.obj?.data;
    if (!s) continue;
    const h = s.hashCode.toString();
    if (h !== handle.receptorStructureHash) {
      ligandHash = h;
      break;
    }
  }

  handle.ligandDataRef = ligandData.ref;
  handle.ligandStructureHash = ligandHash;
  return { ligandDataRef: ligandData.ref, ligandStructureHash: ligandHash, label };
}
