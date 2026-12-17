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

import test from 'node:test';
import assert from 'node:assert/strict';
import { PluginContext } from 'molstar/lib/mol-plugin/context';
import { DefaultPluginSpec } from 'molstar/lib/mol-plugin/spec';
import { StateSelection } from 'molstar/lib/mol-state';
import { PluginStateObject } from 'molstar/lib/mol-plugin-state/objects';
import { Structure, StructureSelection } from 'molstar/lib/mol-model/structure';

import {
  AVOID_COLOUR,
  CLASHED_COLOUR,
  LAYER,
  MISSED_COLOUR,
  OPACITY,
  PHARMACOPHORE_PALETTE,
  PHARMACOPHORE_TAG,
  applyPrimitiveGroups,
  familyCounts,
  featureBounds,
  featureLabel,
  planeAxes,
  pocketResiduesExpression,
  removePharmacophoreLayers,
  sceneToPrimitiveGroups,
  setLayerVisibility,
  type PharmacophoreScene,
  type PrimitiveGroup,
  type SceneFeature,
} from '../src/lib/molstar/pharmacophore';
import { runQuery } from '../src/lib/molstar/queries';
import { TOPOLOGY_PDB } from './trajectory.fixture';

function feature(index: number, family: SceneFeature['family'], extra: Partial<SceneFeature> = {}): SceneFeature {
  return {
    index,
    family,
    role: 'model',
    position: [index * 3, 0, 0],
    radius_a: 1.2,
    support: 9,
    of: 10,
    fraction: 0.9,
    residues: ['LEU2'],
    ...extra,
  };
}

function scene(extra: Partial<PharmacophoreScene> = {}): PharmacophoreScene {
  return {
    type: 'visualize_pharmacophore',
    label: 'test',
    receptor: { pdb: TOPOLOGY_PDB, format: 'pdb', ref: 'pdb_r', chain: 'A' },
    features: [
      feature(0, 'donor', { projected_point: [0, 3, 0] }),
      feature(1, 'acceptor'),
      feature(2, 'aromatic', { normal: [0, 0, 1] }),
    ],
    excluded_volumes: [
      { index: 0, kind: 'receptor', position: [0, -3, 0], radius_a: 1.4, label: 'LEU2:CA' },
      { index: 4, kind: 'water', position: [3, -3, 0], radius_a: 1.4, label: 'S/HOH5' },
    ],
    ligands: [],
    ...extra,
  };
}

function primitives(groups: PrimitiveGroup[], layer?: string) {
  return groups
    .filter((g) => layer === undefined || g.layer === layer)
    .flatMap((g) => g.node.children.map((c) => ({ ...c.params, opacity: g.node.params.opacity })));
}

test('each feature is a sphere of its tolerance, coloured by family', () => {
  const groups = sceneToPrimitiveGroups(scene());
  const spheres = primitives(groups).filter((p) => p.kind === 'ellipsoid' && p.radius === 1.2);
  assert.equal(spheres.length, 3);
  assert.deepEqual(
    spheres.map((s) => s.color),
    [PHARMACOPHORE_PALETTE.donor.colour, PHARMACOPHORE_PALETTE.acceptor.colour, PHARMACOPHORE_PALETTE.aromatic.colour],
  );
  assert.ok(spheres.every((s) => s.opacity === OPACITY.sphere));
});

test('only a donor or acceptor with a projected point gets an arrow, pointing at the partner', () => {
  const groups = sceneToPrimitiveGroups(scene());
  const donorArrows = primitives(groups, LAYER.family('donor')).filter((p) => p.kind === 'arrow');
  assert.equal(donorArrows.length, 1);
  assert.deepEqual(donorArrows[0].start, [0, 0, 0]);
  assert.deepEqual(donorArrows[0].end, [0, 3, 0]);
  assert.equal(primitives(groups, LAYER.family('acceptor')).filter((p) => p.kind === 'arrow').length, 0);
});

test('an acceptor arrow points from its partner back at the ligand', () => {
  const groups = sceneToPrimitiveGroups(scene({
    features: [feature(0, 'acceptor', { projected_point: [0, 3, 0] })],
  }));
  const [arrow] = primitives(groups).filter((p) => p.kind === 'arrow');
  assert.deepEqual(arrow.start, [0, 3, 0]);
  assert.deepEqual(arrow.end, [0, 0, 0]);
});

test('only an aromatic with a normal gets a ring disc in the plane the normal defines', () => {
  const withNormal = primitives(sceneToPrimitiveGroups(scene()), LAYER.family('aromatic'));
  const disc = withNormal.find((p) => p.kind === 'ellipse');
  assert.ok(disc);
  assert.equal(disc.opacity, OPACITY.disc);
  const axes = planeAxes([0, 0, 1]);
  for (const axis of axes) assert.ok(Math.abs(axis[2]) < 1e-9, 'axes lie in the ring plane');

  const without = sceneToPrimitiveGroups(scene({ features: [feature(0, 'aromatic')] }));
  assert.equal(primitives(without).filter((p) => p.kind === 'ellipse').length, 0);
});

test('labels are their own layer, so they can be hidden without the features', () => {
  const groups = sceneToPrimitiveGroups(scene());
  const labels = primitives(groups, LAYER.labels);
  assert.equal(labels.length, 3);
  assert.equal(labels[0].text, 'F1 HBD 90%');
  assert.equal(featureLabel(feature(4, 'anion', { role: 'avoid', fraction: null })), 'avoid F5 NI');
});

test('excluded volumes are translucent grey; one the shown ligand clashes with is highlighted', () => {
  const plain = primitives(sceneToPrimitiveGroups(scene()), LAYER.excluded);
  assert.equal(plain.length, 2);
  assert.ok(plain.every((p) => p.opacity === OPACITY.excluded));

  const ligand = {
    ref: 'sdf_x:1', label: 'cmpd', sdf: '', matched: [{ index: 0, distance_a: 0.5, ligand_position: [0.5, 0, 0] as [number, number, number] }],
    missed: [1, 2], clashed_volumes: [4], num_matched: 1, num_features: 3, passes: false,
  };
  const groups = sceneToPrimitiveGroups(scene({ ligands: [ligand] }), { activeLigand: 0 });
  const volumes = primitives(groups, LAYER.excluded);
  const hit = volumes.find((p) => p.color === CLASHED_COLOUR);
  assert.ok(hit);
  assert.equal(hit.opacity, OPACITY.clashed);
  assert.deepEqual(hit.center, [3, -3, 0]);
});

test('with a ligand shown, matched features stand out and missed ones are greyed', () => {
  const ligand = {
    ref: 'sdf_x:1', label: 'cmpd', sdf: '', matched: [{ index: 0, distance_a: 0.5, ligand_position: [0.5, 0, 0] as [number, number, number] }],
    missed: [1], clashed_volumes: [], num_matched: 1, num_features: 3, passes: false,
  };
  const groups = sceneToPrimitiveGroups(scene({ ligands: [ligand] }), { activeLigand: 0 });
  const donor = primitives(groups, LAYER.family('donor')).find((p) => p.kind === 'ellipsoid' && p.radius === 1.2)!;
  const acceptor = primitives(groups, LAYER.family('acceptor')).find((p) => p.kind === 'ellipsoid')!;
  assert.equal(donor.opacity, OPACITY.matched);
  assert.equal(acceptor.color, MISSED_COLOUR);
  assert.equal(acceptor.opacity, OPACITY.missed);
  const lines = primitives(groups, LAYER.ligand(0));
  assert.equal(lines.length, 1);
  assert.equal(lines[0].kind, 'distance_measurement');
});

test('a comparison draws avoid features in their own layer, shared ones fainter', () => {
  const groups = sceneToPrimitiveGroups(scene({
    features: [
      feature(0, 'donor', { role: 'required' }),
      feature(1, 'aromatic', { role: 'shared' }),
      feature(2, 'anion', { role: 'avoid' }),
    ],
  }));
  const avoid = primitives(groups, LAYER.avoid);
  assert.equal(avoid.filter((p) => p.kind === 'ellipsoid').length, 1);
  assert.equal(avoid[0].color, AVOID_COLOUR);
  const shared = primitives(groups, LAYER.family('aromatic')).find((p) => p.kind === 'ellipsoid')!;
  assert.equal(shared.opacity, OPACITY.shared);
  assert.deepEqual(familyCounts(scene({ features: [feature(0, 'donor'), feature(1, 'anion', { role: 'avoid' })] })), [
    { family: 'donor', count: 1 },
  ]);
});

test('the camera frames every feature with its radius', () => {
  const bounds = featureBounds(scene())!;
  assert.deepEqual(bounds.center, [3, 0, 0]);
  assert.ok(bounds.radius >= 3 + 1.2);
  assert.equal(featureBounds(scene({ features: [] })), null);
});

test('the pocket residues are found in the receptor by their auth numbers', async () => {
  const plugin = new PluginContext(DefaultPluginSpec());
  await plugin.init();
  const data = await plugin.builders.data.rawData({ data: TOPOLOGY_PDB, label: 'r' });
  const trajectory = await plugin.builders.structure.parseTrajectory(data, 'pdb');
  const model = await plugin.builders.structure.createModel(trajectory);
  const structure = await plugin.builders.structure.createStructure(model);
  const expression = pocketResiduesExpression(scene())!;
  const selection = runQuery(expression, structure.data as Structure);
  assert.equal(StructureSelection.structureCount(selection), 1, 'LEU2 is one residue');
  assert.equal(pocketResiduesExpression(scene({ features: [feature(0, 'donor', { residues: [] })] })), null);
  plugin.dispose();
});

test('the groups layer onto a loaded receptor without replacing it, and come off again', async () => {
  const plugin = new PluginContext(DefaultPluginSpec());
  await plugin.init();
  const data = await plugin.builders.data.rawData({ data: TOPOLOGY_PDB, label: 'receptor' });
  const trajectory = await plugin.builders.structure.parseTrajectory(data, 'pdb');
  await plugin.builders.structure.hierarchy.applyPreset(trajectory, 'default');
  const structures = () => plugin.state.data.select(StateSelection.Generators.ofType(PluginStateObject.Molecule.Structure));
  const before = structures().length;

  const refs = await applyPrimitiveGroups(plugin, sceneToPrimitiveGroups(scene()));

  assert.equal(structures().length, before, 'the receptor is still loaded');
  const shapes = plugin.state.data.select(StateSelection.Generators.ofType(PluginStateObject.Shape.Provider));
  assert.ok(shapes.length >= 4, `built ${shapes.length} shape providers`);
  const meshes = plugin.state.data.select(StateSelection.Generators.ofType(PluginStateObject.Shape.Representation3D));
  assert.ok(meshes.length >= 3, `built ${meshes.length} mesh representations`);
  assert.ok(refs.get(LAYER.family('donor'))?.length);

  const excluded = refs.get(LAYER.excluded)!;
  setLayerVisibility(plugin, excluded, false);
  assert.equal(plugin.state.data.cells.get(excluded[0])!.state.isHidden, true);
  setLayerVisibility(plugin, excluded, true);
  assert.equal(plugin.state.data.cells.get(excluded[0])!.state.isHidden, false);

  await removePharmacophoreLayers(plugin);
  const tagged = plugin.state.data.select(StateSelection.Generators.root.subtree().withTag(PHARMACOPHORE_TAG));
  assert.equal(tagged.length, 0);
  assert.equal(structures().length, before);
  plugin.dispose();
});
