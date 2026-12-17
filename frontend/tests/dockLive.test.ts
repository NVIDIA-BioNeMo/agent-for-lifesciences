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

import {
  dockPoseViewerMetadata,
  formatDockLigandLabel,
  loadDockReceptor,
  pocketResiduesNearCenter,
  stampSdfTitle,
  swapDockLigand,
} from '../src/lib/molstar/dockLive';
import { TOPOLOGY_PDB } from './trajectory.fixture';

function makeLigandSdf(title: string, x: number, y: number, z: number): string {
  const fmt = (v: number) => v.toFixed(4).padStart(10);
  return [
    title,
    '  RDKit          3D',
    '',
    '  2  1  0  0  0  0  0  0  0  0999 V2000',
    `${fmt(x)}${fmt(y)}${fmt(z)} C   0  0  0  0  0  0  0  0  0  0  0  0`,
    `${fmt(x + 1.5)}${fmt(y)}${fmt(z)} O   0  0  0  0  0  0  0  0  0  0  0  0`,
    '  1  2  1  0',
    'M  END',
    '$$$$',
    '',
  ].join('\n');
}

test('stampSdfTitle sets the SDF title line while keeping the V2000 counts line on line 4', () => {
  const blankTitle = '\n  RDKit 3D\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0 0 0 C\nM  END\n';
  const stamped = stampSdfTitle(blankTitle, 'DEL_0042');
  const lines = stamped.split('\n');
  assert.equal(lines[0], 'DEL_0042');
  assert.ok(lines[3].includes('V2000'));
});

test('loadDockReceptor + repeated swapDockLigand keeps receptor node intact and swaps only the ligand subtree', async () => {
  const plugin = new PluginContext(DefaultPluginSpec());
  await plugin.init();

  // Pocket helper parses PDB coordinates near center
  const pocketExpr = pocketResiduesNearCenter(TOPOLOGY_PDB, [1, 1, 1], 25);
  assert.ok(pocketExpr !== null);

  const handle = await loadDockReceptor(plugin, TOPOLOGY_PDB, 'pdb_test_rec', {
    receptorRef: 'pdb_test_rec',
    center: [1, 1, 1],
    boxSize: 22,
  });
  assert.ok(handle.receptorDataRef);
  assert.ok(handle.receptorStructureHash);
  assert.equal(handle.ligandDataRef, null);

  const initialStructs = plugin.managers.structure.hierarchy.current.structures;
  assert.equal(initialStructs.length, 1);
  const receptorStructRef = initialStructs[0].cell.transform.ref;

  // Swap ligand #1
  const sdf1 = makeLigandSdf('OLD_TITLE', 1.0, 2.0, 3.0);
  const res1 = await swapDockLigand(plugin, handle, sdf1, {
    compound: 'CMP_001',
    affinity_kcal_mol: -9.5,
  });
  assert.ok(res1.ligandDataRef);
  assert.equal(res1.label, 'CMP_001 (-9.50 kcal/mol)');
  assert.equal(handle.ligandDataRef, res1.ligandDataRef);

  const structsAfter1 = plugin.managers.structure.hierarchy.current.structures;
  assert.equal(structsAfter1.length, 2);
  assert.ok(structsAfter1.some((s) => s.cell.transform.ref === receptorStructRef));
  const ligCell1 = structsAfter1.find((s) => s.cell.transform.ref !== receptorStructRef)!.cell;
  const x1 = (ligCell1.obj as PluginStateObject.Molecule.Structure).data.model.atomicConformation.x[0];
  assert.ok(Math.abs(x1 - 1.0) < 1e-3);

  // Swap ligand #2 — receptor node ref must remain unchanged and total structures stay 2
  const sdf2 = makeLigandSdf('OLD_TITLE_2', 6.5, 2.0, 3.0);
  const res2 = await swapDockLigand(plugin, handle, sdf2, {
    compound: 'CMP_002',
    affinity_kcal_mol: -10.8,
  });
  assert.notEqual(res2.ligandDataRef, res1.ligandDataRef);

  const structsAfter2 = plugin.managers.structure.hierarchy.current.structures;
  assert.equal(structsAfter2.length, 2);
  assert.ok(structsAfter2.some((s) => s.cell.transform.ref === receptorStructRef));
  assert.equal(structsAfter2.some((s) => s.cell.transform.ref === ligCell1.transform.ref), false);

  const ligCell2 = structsAfter2.find((s) => s.cell.transform.ref !== receptorStructRef)!.cell;
  const x2 = (ligCell2.obj as PluginStateObject.Molecule.Structure).data.model.atomicConformation.x[0];
  assert.ok(Math.abs(x2 - 6.5) < 1e-3);

  // Viewer metadata helper formats clean label & identity fields for the agent
  assert.equal(formatDockLigandLabel({ compound: 'CMP_002', affinity_kcal_mol: -10.8 }), 'CMP_002 (-10.80 kcal/mol)');
  const meta = dockPoseViewerMetadata({
    compound: 'CMP_002',
    affinity_kcal_mol: -10.8,
    smiles: 'CCO',
    rank: 1,
    chunk_index: 0,
    receptor_ref: 'pdb_test_rec',
    pose_ref: 'sdf_all:1',
    saved_ref: null,
    job_id: 'job-1',
    posebusters_passed: true,
    posebusters_failed_checks: [],
  });
  assert.equal(meta.kind, 'docklib_pose');
  assert.equal(meta.compound, 'CMP_002');
  assert.equal(meta.pose_ref, 'sdf_all:1');

  plugin.dispose();
});
