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
import { MolScriptBuilder as MS } from 'molstar/lib/mol-script/language/builder';

import { parseViewerSection, stateFilename, type ViewerSection } from '../src/lib/sessionState';
import { ResiduePicker, type PickerState } from '../src/lib/molstar/residuePicker';
import type { RolesPayload } from '../src/lib/molstar/roles';
import registry from './design-roles.fixture.json';
import { CIF } from './fixture';
import { clickResidue, fakePlugin, loadStructure } from './harness';

const P = MS.struct.generator.atomGroups;
const Q = MS.core.rel.eq;
const prop = MS.struct.atomProperty;

function labelResidue(chain: string, seq: number) {
  return P({
    'chain-test': Q([prop.macromolecular.label_asym_id(), chain]),
    'residue-test': Q([prop.macromolecular.label_seq_id(), seq]),
  });
}

const EMPTY = { scene: null, label: null, selectionInfo: null, view: null };

test('the file is named for the local time it was saved', () => {
  assert.equal(stateFilename(new Date(2026, 10, 12, 16, 5, 9)), 'aevom-20261112160509.state');
  assert.equal(stateFilename(new Date(2027, 0, 1, 0, 0, 0)), 'aevom-20270101000000.state');
});

test('a viewer section survives being written and read back', () => {
  const section: ViewerSection = {
    scene: { kind: 'event', event: { type: 'visualize_pdb', pdb: 'ATOM', label: '1ABC', pdb_ref: 'pdb_1' } },
    label: '1ABC',
    selectionInfo: { summary: 'Selected 12 atoms', atomCount: 12, residueCount: 2, action: 'select' },
    view: {
      selection: { residues: [{ chain: 'A', seq: 2 }], atoms: [{ chain: 'B', seq: 1, name: 'CA' }] },
      picker: null,
      paint: [{ residues: [{ chain: 'A', seq: 3 }], atoms: [], colour: 0xff2e93 }],
      pharmacophore: { hidden: ['ligand:1'], active: 0 },
      camera: { position: [1, 2, 3], target: [0, 0, 0], up: [0, 1, 0], mode: 'perspective', fov: 0.78 },
      molstarVersion: '4.18.0',
    },
  };
  assert.deepEqual(parseViewerSection(JSON.parse(JSON.stringify(section))), section);
});

test('anything that is not a viewer section reads as an empty one', () => {
  for (const value of [null, undefined, 3, 'x', [], { scene: 'nope', view: 7 }]) {
    assert.deepEqual(parseViewerSection(value), EMPTY);
  }
});

test('a scene this aevom cannot replay is dropped, not guessed at', () => {
  const read = parseViewerSection({ scene: { kind: 'event', event: { type: 'run_shell', cmd: 'rm' } } });
  assert.equal(read.scene, null);
  const trajectory = parseViewerSection({ scene: { kind: 'trajectory', job_id: 'j1', frame: 'late' } });
  assert.deepEqual(trajectory.scene, { kind: 'trajectory', job_id: 'j1', frame: null });
  const dockReview = parseViewerSection({ scene: { kind: 'dock_review', job_id: 'd1', pose_index: 3 } });
  assert.deepEqual(dockReview.scene, { kind: 'dock_review', job_id: 'd1', pose_index: 3 });
  const dockReviewBadIdx = parseViewerSection({ scene: { kind: 'dock_review', job_id: 'd1', pose_index: -1 } });
  assert.deepEqual(dockReviewBadIdx.scene, { kind: 'dock_review', job_id: 'd1', pose_index: null });
});

test('a camera without a full position, target and up is left out', () => {
  const read = parseViewerSection({ view: { camera: { position: [1, 2], target: [0, 0, 0], up: [0, 1, 0] } } });
  assert.equal(read.view?.camera, null);
});

test('malformed residues, atoms and paint layers are filtered out one by one', () => {
  const read = parseViewerSection({
    view: {
      selection: { residues: [{ chain: 'A', seq: 1 }, { chain: 2 }], atoms: [{ chain: 'A', seq: 1 }] },
      paint: [{ residues: [], colour: '#fff' }, { residues: [{ chain: 'A', seq: 4 }], colour: 255 }],
    },
  });
  assert.deepEqual(read.view?.selection, { residues: [{ chain: 'A', seq: 1 }], atoms: [] });
  assert.deepEqual(read.view?.paint, [{ residues: [{ chain: 'A', seq: 4 }], atoms: [], colour: 255 }]);
});

// --- The picker's picks and roles -------------------------------------------

interface Posted {
  url: string;
  body: Record<string, unknown>;
}

function stubFetch(responses: Array<{ ok: boolean; reference?: string }>): Posted[] {
  const posted: Posted[] = [];
  globalThis.fetch = (async (url: string, init: { body: string }) => {
    posted.push({ url, body: JSON.parse(init.body) });
    const next = responses.shift() ?? { ok: true, reference: 'selection_default' };
    return { ok: next.ok, status: next.ok ? 200 : 500, json: async () => ({ reference: next.reference }) };
  }) as unknown as typeof fetch;
  return posted;
}

async function picker() {
  const structure = await loadStructure(CIF);
  const { plugin, click } = fakePlugin(structure);
  let last: PickerState | undefined;
  const made = new ResiduePicker(plugin, (state) => {
    last = state;
  });
  made.attach();
  made.setRegistry(registry as unknown as RolesPayload);
  made.setSession('s');
  return { structure, click, picker: made, state: () => last! };
}

test('picks and roles come back as they were, through a state file, without being posted again', async () => {
  const saved = await picker();
  stubFetch([{ ok: true, reference: 'selection_hot' }, { ok: true, reference: 'selection_pending' }]);
  clickResidue(saved.click, saved.structure, labelResidue('A', 2));
  assert.equal(await saved.picker.commitRole('hotspot'), true);
  clickResidue(saved.click, saved.structure, labelResidue('B', 1));
  await saved.picker.commit('s');
  saved.picker.offerAgentSelection("Assistant's query", [{ chain: 'A', seq: 3 }], []);

  const written = JSON.parse(JSON.stringify({ view: { picker: saved.picker.snapshot() } }));
  const snapshot = parseViewerSection(written).view?.picker;
  assert.ok(snapshot);

  const loaded = await picker();
  const posted = stubFetch([]);
  loaded.picker.restore(snapshot);

  assert.equal(posted.length, 0, 'the roles are already stored; nothing is posted');
  const before = saved.state();
  const after = loaded.state();
  assert.deepEqual(
    after.layers.map((l) => [l.role, l.count]),
    before.layers.map((l) => [l.role, l.count])
  );
  assert.equal(after.pending.count, 1);
  assert.equal(after.pending.dirty, false, 'the pending picks were stored before the save');
  assert.equal(after.offered?.label, "Assistant's query");
  assert.deepEqual(loaded.picker.snapshot(), saved.picker.snapshot());
});

test('pending picks that were never stored are still unstored after a load', async () => {
  const saved = await picker();
  clickResidue(saved.click, saved.structure, labelResidue('A', 2));
  const loaded = await picker();
  loaded.picker.restore(saved.picker.snapshot());
  assert.equal(loaded.state().pending.dirty, true);
});

test('a layer being edited when saved is being edited when loaded', async () => {
  const saved = await picker();
  stubFetch([{ ok: true, reference: 'selection_hot' }]);
  clickResidue(saved.click, saved.structure, labelResidue('A', 2));
  await saved.picker.commitRole('hotspot');
  saved.picker.editLayer(saved.state().layers[0].id);

  const loaded = await picker();
  loaded.picker.restore(saved.picker.snapshot());
  assert.equal(loaded.state().editingId, saved.state().editingId);
  assert.equal(loaded.state().layers.length, 0);
  assert.equal(loaded.state().pending.count, 1);
});
