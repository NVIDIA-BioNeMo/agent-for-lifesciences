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
 * Drawing a pharmacophore over a loaded receptor.
 *
 * The backend sends one scene (`visualize_pharmacophore`) whatever tool
 * produced it; this turns it into MolViewSpec primitive groups -- spheres,
 * arrows, discs, labels -- and adds them to the plugin state beside the
 * structures rather than replacing them, which `loadMVS` would do.
 *
 * Opacity in MVS belongs to a primitives group, not a primitive, so a layer
 * the legend toggles (a family, the excluded volumes, the labels) is drawn as
 * one group per opacity it needs.
 */

import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { StateSelection } from 'molstar/lib/mol-state';
import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
import { setSubtreeVisibility } from 'molstar/lib/mol-plugin/behavior/static/state';
import { MolScriptBuilder as MS } from 'molstar/lib/mol-script/language/builder';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import { MVSInlinePrimitiveData, MVSBuildPrimitiveShape } from 'molstar/lib/extensions/mvs/components/primitives';
import { addDefaults } from 'molstar/lib/extensions/mvs/tree/generic/tree-utils';
import { MVSTreeSchema } from 'molstar/lib/extensions/mvs/tree/mvs/mvs-tree';

export type Vec3 = [number, number, number];

export type FeatureFamily =
  | 'donor'
  | 'acceptor'
  | 'aromatic'
  | 'hydrophobic'
  | 'cation'
  | 'anion'
  | 'metal';

export type FeatureRole = 'model' | 'required' | 'shared' | 'avoid';

export interface SceneFeature {
  index: number;
  family: FeatureFamily;
  role: FeatureRole;
  position: Vec3;
  radius_a: number;
  spread_a?: number | null;
  projected_point?: Vec3 | null;
  normal?: Vec3 | null;
  support?: number | null;
  of?: number | null;
  fraction?: number | null;
  residues: string[];
}

export interface SceneVolume {
  index: number;
  kind: 'receptor' | 'water' | 'counter_feature' | string;
  position: Vec3;
  radius_a: number;
  label?: string;
}

export interface SceneLigand {
  ref: string;
  label: string;
  sdf: string;
  matched: { index: number; distance_a?: number | null; ligand_position?: Vec3 | null }[];
  missed: number[];
  clashed_volumes: number[];
  num_matched: number;
  num_features: number;
  passes: boolean;
  affinity_kcal_mol?: number | null;
}

/** The `visualize_pharmacophore` tool event, as the backend builds it. */
export interface PharmacophoreScene {
  type: 'visualize_pharmacophore';
  label: string;
  source?: string;
  model_ref?: string | null;
  receptor: { pdb: string; format: 'pdb' | 'mmcif'; ref?: string; chain?: string };
  frame?: { center?: Vec3 | null; fingerprint?: string | null };
  features: SceneFeature[];
  excluded_volumes: SceneVolume[];
  excluded_volumes_dropped?: number;
  min_required_features?: number | null;
  ligands: SceneLigand[];
}

export interface FamilyStyle {
  /** LigandScout's code, which is also what the `.pml` export writes. */
  code: string;
  name: string;
  colour: string;
}

/**
 * LigandScout's palette, the most widely recognised one and the one matching
 * the `.pml` export. Other tools colour differently, which is why the legend
 * is always shown.
 */
export const PHARMACOPHORE_PALETTE: Record<FeatureFamily, FamilyStyle> = {
  donor: { code: 'HBD', name: 'H-bond donor', colour: '#22c55e' },
  acceptor: { code: 'HBA', name: 'H-bond acceptor', colour: '#ef4444' },
  aromatic: { code: 'AR', name: 'Aromatic ring', colour: '#3b82f6' },
  hydrophobic: { code: 'H', name: 'Hydrophobic', colour: '#facc15' },
  cation: { code: 'PI', name: 'Positive ionizable', colour: '#6366f1' },
  anion: { code: 'NI', name: 'Negative ionizable', colour: '#ec4899' },
  metal: { code: 'M', name: 'Metal binder', colour: '#14b8a6' },
};

export const FAMILY_ORDER: FeatureFamily[] = [
  'donor', 'acceptor', 'aromatic', 'hydrophobic', 'cation', 'anion', 'metal',
];

export const EXCLUDED_COLOUR = '#9ca3af';
export const CLASHED_COLOUR = '#f97316';
export const AVOID_COLOUR = '#991b1b';
export const MISSED_COLOUR = '#6b7280';
const LABEL_COLOUR = '#ffffff';
const MATCH_LINE_COLOUR = '#e5e7eb';

/** Opacities, by what is drawn. Spheres must stay see-through to show the pocket. */
export const OPACITY = {
  sphere: 0.4,
  shared: 0.22,
  avoid: 0.35,
  matched: 0.6,
  missed: 0.15,
  direction: 1,
  disc: 0.7,
  excluded: 0.16,
  clashed: 0.55,
} as const;

/** The layers the legend toggles. */
export const LAYER = {
  family: (family: FeatureFamily) => `family:${family}`,
  avoid: 'role:avoid',
  excluded: 'excluded',
  labels: 'labels',
  ligand: (index: number) => `ligand:${index}`,
} as const;

export interface RenderOptions {
  /** The ligand whose matches colour the model; null shows the model alone. */
  activeLigand?: number | null;
}

/** One MVS `primitives` node and the legend layer it belongs to. */
export interface PrimitiveGroup {
  layer: string;
  node: { kind: 'primitives'; params: Record<string, unknown>; children: PrimitiveNode[] };
}

interface PrimitiveNode {
  kind: 'primitive';
  params: Record<string, unknown> & { kind: string };
}

export function familyStyle(family: string): FamilyStyle {
  return PHARMACOPHORE_PALETTE[family as FeatureFamily] ?? {
    code: family.slice(0, 3).toUpperCase(), name: family, colour: '#a3a3a3',
  };
}

/** `F1 HBD 90%`: what a feature's 3D label says. */
export function featureLabel(feature: SceneFeature): string {
  const code = familyStyle(feature.family).code;
  const prefix = feature.role === 'avoid' ? 'avoid ' : '';
  const support = feature.fraction != null ? ` ${Math.round(feature.fraction * 100)}%` : '';
  return `${prefix}F${feature.index + 1} ${code}${support}`;
}

export function featureTooltip(feature: SceneFeature): string {
  const style = familyStyle(feature.family);
  const parts = [`${style.name} (F${feature.index + 1}, ${feature.role})`];
  if (feature.support != null && feature.of != null) {
    parts.push(`support ${feature.support}/${feature.of}`);
  }
  parts.push(`tolerance ${feature.radius_a.toFixed(1)} \u00c5`);
  if (feature.residues.length) parts.push(`near ${feature.residues.slice(0, 4).join(', ')}`);
  return parts.join(' \u2014 ');
}

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scale(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function cross(a: Vec3, b: Vec3): Vec3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function length(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

function normalize(a: Vec3): Vec3 {
  const l = length(a);
  return l > 1e-9 ? scale(a, 1 / l) : [0, 0, 1];
}

/** Two unit vectors spanning the plane whose normal is `n`. */
export function planeAxes(n: Vec3): [Vec3, Vec3] {
  const unit = normalize(n);
  const helper: Vec3 = Math.abs(unit[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const u = normalize(cross(unit, helper));
  return [u, cross(unit, u)];
}

/** Collects primitives into groups keyed by layer and opacity. */
class Groups {
  private readonly byKey = new Map<string, PrimitiveGroup>();

  add(layer: string, opacity: number, params: PrimitiveNode['params'], labels = false): void {
    const key = `${layer}|${opacity}|${labels}`;
    let group = this.byKey.get(key);
    if (!group) {
      group = {
        layer,
        node: {
          kind: 'primitives',
          params: labels
            ? { label_opacity: opacity, label_color: LABEL_COLOUR }
            : { opacity, label_color: MATCH_LINE_COLOUR },
          children: [],
        },
      };
      this.byKey.set(key, group);
    }
    group.node.children.push({ kind: 'primitive', params });
  }

  list(): PrimitiveGroup[] {
    return [...this.byKey.values()];
  }
}

function featureLayer(feature: SceneFeature): string {
  return feature.role === 'avoid' ? LAYER.avoid : LAYER.family(feature.family);
}

/** The arrow a directional feature carries, LigandScout's way round. */
function hbondArrow(feature: SceneFeature, colour: string): PrimitiveNode['params'] | null {
  if (!feature.projected_point) return null;
  if (feature.family !== 'donor' && feature.family !== 'acceptor') return null;
  // A donor points from the ligand to the receptor atom it reaches; an
  // acceptor's partner donates, so its arrow points back at the ligand.
  const [start, end] = feature.family === 'donor'
    ? [feature.position, feature.projected_point]
    : [feature.projected_point, feature.position];
  if (length(sub(end, start)) < 0.2) return null;
  return {
    kind: 'arrow',
    start,
    end,
    show_tube: true,
    tube_radius: 0.08,
    show_end_cap: true,
    end_cap_radius: 0.25,
    end_cap_length: 0.5,
    color: colour,
    tooltip: `${familyStyle(feature.family).name} direction (F${feature.index + 1})`,
  };
}

/**
 * The scene as MVS primitive groups, one or more per legend layer.
 *
 * Pure, so it is tested without a viewer: what a scene draws is decided here,
 * and {@link applyPrimitiveGroups} only hands the result to Mol*.
 */
export function sceneToPrimitiveGroups(
  scene: PharmacophoreScene,
  options: RenderOptions = {},
): PrimitiveGroup[] {
  const groups = new Groups();
  const ligandIndex = options.activeLigand ?? null;
  const ligand = ligandIndex != null ? scene.ligands[ligandIndex] ?? null : null;
  const matched = new Map((ligand?.matched ?? []).map((m) => [m.index, m]));
  const missed = new Set(ligand?.missed ?? []);
  const scored = ligand != null && ligand.num_features > 0;

  for (const feature of scene.features) {
    const style = familyStyle(feature.family);
    const layer = featureLayer(feature);
    let colour = feature.role === 'avoid' ? AVOID_COLOUR : style.colour;
    let opacity: number = feature.role === 'avoid'
      ? OPACITY.avoid
      : feature.role === 'shared' ? OPACITY.shared : OPACITY.sphere;
    if (scored && feature.role !== 'avoid') {
      if (matched.has(feature.index)) opacity = OPACITY.matched;
      else if (missed.has(feature.index)) {
        colour = MISSED_COLOUR;
        opacity = OPACITY.missed;
      }
    }
    groups.add(layer, opacity, {
      kind: 'ellipsoid',
      center: feature.position,
      radius: feature.radius_a,
      color: colour,
      tooltip: featureTooltip(feature),
    });

    const arrow = hbondArrow(feature, colour);
    if (arrow) {
      groups.add(layer, OPACITY.direction, arrow);
      groups.add(layer, OPACITY.direction, {
        kind: 'ellipsoid',
        center: feature.projected_point!,
        radius: 0.3,
        color: colour,
        tooltip: `Receptor partner of F${feature.index + 1}`,
      });
    }

    if (feature.family === 'aromatic' && feature.normal) {
      const [u, v] = planeAxes(feature.normal);
      groups.add(layer, OPACITY.disc, {
        kind: 'ellipse',
        center: feature.position,
        as_circle: true,
        major_axis: u,
        minor_axis: v,
        radius_major: Math.min(1.2, feature.radius_a),
        color: colour,
        tooltip: `Ring plane of F${feature.index + 1}`,
      });
      groups.add(layer, OPACITY.direction, {
        kind: 'arrow',
        start: feature.position,
        end: add(feature.position, scale(normalize(feature.normal), 1.5)),
        show_tube: true,
        tube_radius: 0.05,
        show_end_cap: true,
        end_cap_radius: 0.15,
        end_cap_length: 0.3,
        color: colour,
        tooltip: `Ring normal of F${feature.index + 1}`,
      });
    }

    groups.add(LAYER.labels, 1, {
      kind: 'label',
      position: feature.position,
      text: featureLabel(feature),
      label_size: 0.6,
      label_offset: feature.radius_a,
      label_color: LABEL_COLOUR,
    }, true);
  }

  const clashed = new Set(ligand?.clashed_volumes ?? []);
  for (const volume of scene.excluded_volumes) {
    const hit = clashed.has(volume.index);
    groups.add(LAYER.excluded, hit ? OPACITY.clashed : OPACITY.excluded, {
      kind: 'ellipsoid',
      center: volume.position,
      radius: volume.radius_a,
      color: hit ? CLASHED_COLOUR : EXCLUDED_COLOUR,
      tooltip: `Excluded volume${volume.label ? ` (${volume.label})` : ''}${hit ? ' \u2014 clashed' : ''}`,
    });
  }

  if (ligand && ligandIndex != null) {
    const byIndex = new Map(scene.features.map((f) => [f.index, f]));
    for (const match of ligand.matched) {
      const feature = byIndex.get(match.index);
      if (!feature || !match.ligand_position) continue;
      if (length(sub(match.ligand_position, feature.position)) < 0.05) continue;
      groups.add(LAYER.ligand(ligandIndex), 1, {
        kind: 'distance_measurement',
        start: feature.position,
        end: match.ligand_position,
        radius: 0.04,
        dash_length: 0.15,
        color: MATCH_LINE_COLOUR,
        label_size: 0.4,
        label_template: '{{distance}}',
      });
    }
  }

  return groups.list();
}

/** The sphere the camera should frame: every feature, with its radius. */
export function featureBounds(scene: PharmacophoreScene): { center: Vec3; radius: number } | null {
  const points = scene.features;
  if (!points.length) return null;
  const center = scale(
    points.reduce<Vec3>((acc, f) => add(acc, f.position), [0, 0, 0]),
    1 / points.length,
  );
  const radius = Math.max(
    ...points.map((f) => length(sub(f.position, center)) + f.radius_a),
  );
  return { center, radius: radius + 4 };
}

/**
 * The receptor residues the features sit against, as an expression over the
 * structure. Residues arrive as `ASP218`, numbered as the PDB file numbers
 * them, so the match is on auth ids.
 */
export function pocketResiduesExpression(scene: PharmacophoreScene): Expression | null {
  const numbers = new Set<number>();
  for (const feature of scene.features) {
    for (const residue of feature.residues) {
      const match = /(-?\d+)$/.exec(residue);
      if (match) numbers.add(Number(match[1]));
    }
  }
  if (!numbers.size) return null;
  const residueTest = MS.core.set.has([
    MS.set(...numbers),
    MS.struct.atomProperty.macromolecular.auth_seq_id(),
  ]);
  const chain = scene.receptor.chain;
  return MS.struct.generator.atomGroups({
    ...(chain
      ? { 'chain-test': MS.core.rel.eq([MS.struct.atomProperty.macromolecular.auth_asym_id(), chain]) }
      : {}),
    'residue-test': residueTest,
    'group-by': MS.struct.atomProperty.macromolecular.residueKey(),
  });
}

export const PHARMACOPHORE_TAG = 'aevom-pharmacophore';

/**
 * Add primitive groups to the scene beside what is loaded.
 *
 * MVS fills in parameter defaults only inside `loadMVS`, so they are filled
 * here; a primitive missing one would otherwise build with an undefined size.
 *
 * @returns The state refs of each layer's groups, for {@link setLayerVisibility}.
 */
export async function applyPrimitiveGroups(
  plugin: PluginContext,
  groups: PrimitiveGroup[],
): Promise<Map<string, string[]>> {
  const refs = new Map<string, string[]>();
  if (!groups.length) return refs;
  const update = plugin.build();
  for (const group of groups) {
    const full = addDefaults({ kind: 'root', params: {}, children: [group.node] } as any, MVSTreeSchema) as any;
    const data = update.toRoot().apply(
      MVSInlinePrimitiveData,
      { node: full.children[0] },
      { tags: [PHARMACOPHORE_TAG, `${PHARMACOPHORE_TAG}:${group.layer}`] },
    );
    for (const kind of ['mesh', 'labels'] as const) {
      data
        .apply(MVSBuildPrimitiveShape, { kind }, { state: { isGhost: true } })
        .apply(StateTransforms.Representation.ShapeRepresentation3D, {}, { state: { isGhost: true } });
    }
    const list = refs.get(group.layer) ?? [];
    list.push(data.ref);
    refs.set(group.layer, list);
  }
  await update.commit();
  return refs;
}

/** Remove every primitive group {@link applyPrimitiveGroups} added. */
export async function removePharmacophoreLayers(plugin: PluginContext): Promise<void> {
  const cells = plugin.state.data.select(
    StateSelection.Generators.root.subtree().withTag(PHARMACOPHORE_TAG),
  );
  if (!cells.length) return;
  const update = plugin.build();
  for (const cell of cells) update.delete(cell.transform.ref);
  await update.commit();
}

/** Show or hide state subtrees: a layer's primitive groups, or a ligand's structure. */
export function setLayerVisibility(plugin: PluginContext, refs: string[], visible: boolean): void {
  for (const ref of refs) {
    if (plugin.state.data.cells.has(ref)) setSubtreeVisibility(plugin.state.data, ref, !visible);
  }
}

/** Feature counts per family, in legend order. */
export function familyCounts(scene: PharmacophoreScene): { family: FeatureFamily; count: number }[] {
  const counts = new Map<FeatureFamily, number>();
  for (const feature of scene.features) {
    if (feature.role === 'avoid') continue;
    counts.set(feature.family, (counts.get(feature.family) ?? 0) + 1);
  }
  return FAMILY_ORDER.filter((f) => counts.has(f)).map((family) => ({ family, count: counts.get(family)! }));
}
