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
 * Mol* volumetric density & paralog pocket overlay rendering.
 *
 * Supports CCP4/MRC binary volumes from:
 *  - X-ray electron density (`2mFo-DFc` blue mesh +1.0 sigma, `mFo-DFc` green +3.0 / red -3.0 sigma)
 *  - GIST hydration thermodynamics (`dG` red unhappy >= +1.5, blue happy <= -1.0 kcal/mol)
 *  - Differential paralog GIST (`ddG` orange >= +1.5, cyan <= -1.5 kcal/mol)
 *  - Aligned paralog overlay structures with divergent selectivity-handle highlights
 */

import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
import { createVolumeRepresentationParams } from 'molstar/lib/mol-plugin-state/helpers/volume-representation-params';
import { Volume } from 'molstar/lib/mol-model/volume';
import { Color } from 'molstar/lib/mol-util/color';
import { MolScriptBuilder as MS } from 'molstar/lib/mol-script/language/builder';
import { Sphere3D } from 'molstar/lib/mol-math/geometry';
import { Vec3 } from 'molstar/lib/mol-math/linear-algebra';

export type DensityMapKind = '2fofc' | 'fofc' | 'gist' | 'diff_gist' | 'custom';

export interface IsovalueSpec {
  isovalue: number;
  type: 'relative' | 'absolute';
  color: number;
  alpha: number;
  wireframe: boolean;
  label?: string;
}

export interface DensityMapLayer {
  ref: string;
  kind: DensityMapKind;
  label: string;
  url?: string;
  data_base64?: string;
  isovalues?: IsovalueSpec[];
}

export interface OverlayStructureSpec {
  ref: string;
  format: 'pdb' | 'mmcif';
  data: string;
  label?: string;
  color?: number;
}

export interface HighlightResidueSpec {
  chain: string;
  resnum: number;
}

export interface DensityScene {
  type: 'visualize_density';
  label?: string;
  receptor: {
    ref: string;
    format: 'pdb' | 'mmcif';
    data: string;
    label?: string;
  };
  overlay_structures?: OverlayStructureSpec[];
  highlight_residues?: HighlightResidueSpec[];
  maps: DensityMapLayer[];
  focus?: {
    center: [number, number, number];
    radius: number;
  };
}

/** Standard contour presets for crystallographic and GIST maps. */
export function defaultIsovaluesForKind(kind: DensityMapKind): IsovalueSpec[] {
  switch (kind) {
    case '2fofc':
      return [
        { isovalue: 1.0, type: 'relative', color: 0x3b82f6, alpha: 0.45, wireframe: true, label: '2mFo-DFc (+1.0 sigma)' },
      ];
    case 'fofc':
      return [
        { isovalue: 3.0, type: 'relative', color: 0x22c55e, alpha: 0.65, wireframe: true, label: 'mFo-DFc (+3.0 sigma)' },
        { isovalue: -3.0, type: 'relative', color: 0xef4444, alpha: 0.65, wireframe: true, label: 'mFo-DFc (-3.0 sigma)' },
      ];
    case 'gist':
      return [
        { isovalue: 1.5, type: 'absolute', color: 0xef4444, alpha: 0.55, wireframe: false, label: 'Unhappy water (dG >= +1.5)' },
        { isovalue: -1.0, type: 'absolute', color: 0x3b82f6, alpha: 0.45, wireframe: false, label: 'Happy water (dG <= -1.0)' },
      ];
    case 'diff_gist':
      return [
        { isovalue: 1.5, type: 'absolute', color: 0xf97316, alpha: 0.6, wireframe: false, label: 'ddG >= +1.5 (displace on-target)' },
        { isovalue: -1.5, type: 'absolute', color: 0x06b6d4, alpha: 0.5, wireframe: false, label: 'ddG <= -1.5 (displace off-target)' },
      ];
    default:
      return [
        { isovalue: 1.0, type: 'relative', color: 0x3b82f6, alpha: 0.5, wireframe: true, label: 'Isosurface' },
      ];
  }
}

/** Decode base64 CCP4/MRC payload into raw Uint8Array bytes. */
export function decodeBase64ToBytes(b64: string): Uint8Array {
  if (typeof atob === 'function') {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return new Uint8Array(Buffer.from(b64, 'base64'));
}

/** Build a MolScript expression selecting highlighted selectivity-handle residues. */
export function highlightResiduesExpression(residues: HighlightResidueSpec[]) {
  if (!residues.length) return null;
  const groups = residues.map((r) =>
    MS.struct.generator.atomGroups({
      'chain-test': MS.core.rel.eq([MS.struct.atomProperty.macromolecular.auth_asym_id(), r.chain]),
      'residue-test': MS.core.rel.eq([MS.struct.atomProperty.macromolecular.auth_seq_id(), r.resnum]),
    })
  );
  return groups.length === 1 ? groups[0] : MS.struct.combinator.merge(groups);
}

/** Resolve binary bytes for a DensityMapLayer from inline base64 or session-scoped artifact download URL. */
async function resolveMapBytes(layer: DensityMapLayer, sessionId?: string | null): Promise<Uint8Array> {
  if (layer.data_base64) {
    return decodeBase64ToBytes(layer.data_base64);
  }
  if (layer.url) {
    let url = layer.url;
    if (sessionId && !url.includes('session_id=')) {
      const sep = url.includes('?') ? '&' : '?';
      url = `${url}${sep}session_id=${encodeURIComponent(sessionId)}`;
    }
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to fetch CCP4 map ${layer.ref}: HTTP ${resp.status}`);
    }
    return new Uint8Array(await resp.arrayBuffer());
  }
  throw new Error(`Density map layer ${layer.ref} has neither data_base64 nor url`);
}

export interface FailedDensityMap {
  ref: string;
  label: string;
  error: string;
}

export interface LoadDensitySceneOptions {
  /**
   * When true (used while replaying a saved `.state` file), missing or
   * unfetchable map layers are recorded in `failedMaps` instead of aborting
   * the whole scene, leaving the receptor structure loaded and interactive.
   */
  allowMissingMaps?: boolean;
}

export interface LoadDensitySceneResult {
  mapRefs: string[];
  failedMaps: FailedDensityMap[];
}

/**
 * Load a receptor, optional aligned paralog overlays, highlighted selectivity residues,
 * and one or more volumetric CCP4 maps into a Mol* plugin instance.
 */
export async function loadDensitySceneIntoPlugin(
  plugin: PluginContext,
  scene: DensityScene,
  sessionId?: string | null,
  options?: LoadDensitySceneOptions
): Promise<LoadDensitySceneResult> {
  const format = scene.receptor.format === 'mmcif' ? 'mmcif' : 'pdb';
  const recData = await plugin.builders.data.rawData({
    data: scene.receptor.data,
    label: scene.receptor.label || scene.receptor.ref || 'Receptor',
  });
  const recTraj = await plugin.builders.structure.parseTrajectory(recData, format);
  await plugin.builders.structure.hierarchy.applyPreset(recTraj, 'default');

  // Highlight divergent selectivity-handle residues as sticks on the primary receptor
  const primary = plugin.managers.structure.hierarchy.current.structures[0];
  if (primary?.cell && scene.highlight_residues && scene.highlight_residues.length > 0) {
    const expr = highlightResiduesExpression(scene.highlight_residues);
    if (expr) {
      const comp = await plugin.builders.structure.tryCreateComponentFromExpression(
        primary.cell,
        expr,
        'selectivity-handles',
        { label: 'Divergent pocket residues' }
      );
      if (comp) {
        await plugin.builders.structure.representation.addRepresentation(comp, {
          type: 'ball-and-stick',
          typeParams: { sizeFactor: 0.25 },
          color: 'uniform',
          colorParams: { value: Color(0xf43f5e) },
        });
      }
    }
  }

  // Load any aligned paralog overlay structures (applying distinct overlay color when requested)
  for (const overlay of scene.overlay_structures || []) {
    const ovFmt = overlay.format === 'mmcif' ? 'mmcif' : 'pdb';
    const ovData = await plugin.builders.data.rawData({
      data: overlay.data,
      label: overlay.label || overlay.ref,
    });
    const ovTraj = await plugin.builders.structure.parseTrajectory(ovData, ovFmt);
    const ovModel = await plugin.builders.structure.createModel(ovTraj);
    const ovStruct = await plugin.builders.structure.createStructure(ovModel);
    const polymer = await plugin.builders.structure.tryCreateComponentStatic(ovStruct, 'polymer');
    if (polymer) {
      await plugin.builders.structure.representation.addRepresentation(polymer, {
        type: 'cartoon',
        color: overlay.color !== undefined ? 'uniform' : 'chain-id',
        ...(overlay.color !== undefined ? { colorParams: { value: Color(overlay.color) } } : {}),
        typeParams: { alpha: 0.72 },
      });
    } else {
      await plugin.builders.structure.hierarchy.applyPreset(ovTraj, 'default');
    }
  }

  // Load volumetric CCP4 maps with one VolumeRepresentation3D per contour level
  const loadedMapRefs: string[] = [];
  const failedMaps: FailedDensityMap[] = [];
  for (const layer of scene.maps || []) {
    let bytes: Uint8Array;
    try {
      bytes = await resolveMapBytes(layer, sessionId);
    } catch (err) {
      if (!options?.allowMissingMaps) throw err;
      failedMaps.push({
        ref: layer.ref,
        label: layer.label || layer.ref,
        error: err instanceof Error ? err.message : String(err),
      });
      continue;
    }
    const raw = await plugin.builders.data.rawData({
      data: bytes,
      label: layer.label || layer.ref,
    });
    const parsed = await plugin.build().to(raw).apply(StateTransforms.Data.ParseCcp4, {}).commit();
    const volume = await plugin
      .build()
      .to(parsed)
      .apply(StateTransforms.Volume.VolumeFromCcp4, {})
      .commit();

    const contours = layer.isovalues && layer.isovalues.length > 0
      ? layer.isovalues
      : defaultIsovaluesForKind(layer.kind);

    for (const iso of contours) {
      const isoValue =
        iso.type === 'absolute'
          ? Volume.IsoValue.absolute(iso.isovalue)
          : Volume.IsoValue.relative(iso.isovalue);
      const reprParams = createVolumeRepresentationParams(plugin, volume.data, {
        type: 'isosurface',
        typeParams: {
          isoValue,
          alpha: iso.alpha,
          visuals: iso.wireframe ? ['wireframe'] : ['solid'],
        },
        color: 'uniform',
        colorParams: { value: Color(iso.color) },
      });
      await plugin
        .build()
        .to(volume)
        .apply(StateTransforms.Representation.VolumeRepresentation3D, reprParams, {
          state: { isGhost: false },
        })
        .commit();
    }
    loadedMapRefs.push(layer.ref);
  }

  if (scene.focus) {
    plugin.managers.camera.focusSphere(
      Sphere3D.create(Vec3.create(...scene.focus.center), scene.focus.radius)
    );
  } else {
    plugin.canvas3d?.requestCameraReset();
  }

  return { mapRefs: loadedMapRefs, failedMaps };
}
