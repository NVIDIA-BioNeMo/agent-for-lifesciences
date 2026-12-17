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

import { IDLE, autoFollowCandidate, isNewFrame, liveReducer, parseFrameStamp, type LiveState } from '../src/lib/livePeek';
import { canUpdateInPlace, countAtomRecords, updateLiveFrame } from '../src/lib/molstar/live';
import { TOPOLOGY_PDB } from './trajectory.fixture';

const live = (jobId = 'job-1'): LiveState => liveReducer(IDLE, { type: 'start', jobId });

test('starting a live view, then frames, record the instant shown', () => {
  let state = live();
  assert.equal(state.status, 'live');
  state = liveReducer(state, { type: 'frame', simulatedPs: 120 });
  assert.equal(state.shownPs, 120);
  state = liveReducer(state, { type: 'frame', simulatedPs: null });
  assert.equal(state.shownPs, 120);
});

test('the job finishing offers playback; failing shows why; other jobs are ignored', () => {
  assert.equal(liveReducer(live(), { type: 'job', jobId: 'job-1', status: 'running' }).status, 'live');
  assert.equal(liveReducer(live(), { type: 'job', jobId: 'job-2', status: 'completed' }).status, 'live');
  assert.equal(liveReducer(live(), { type: 'job', jobId: 'job-1', status: 'completed' }).status, 'finished');
  const failed = liveReducer(live(), { type: 'job', jobId: 'job-1', status: 'failed', error: 'NaN' });
  assert.equal(failed.status, 'error');
  assert.equal(failed.error, 'NaN');
  assert.match(liveReducer(live(), { type: 'job', jobId: 'job-1', status: 'cancelled' }).error ?? '', /cancelled/);
});

test('stopping ends a live or finished view; frames after it are not applied', () => {
  const stopped = liveReducer(live(), { type: 'stop' });
  assert.equal(stopped.status, 'stopped');
  assert.equal(liveReducer(stopped, { type: 'frame', simulatedPs: 5 }).shownPs, null);
  assert.equal(isNewFrame(stopped, 5), false);
  assert.equal(liveReducer(IDLE, { type: 'stop' }), IDLE);
});

test('a frame is new only if its stamp moved on', () => {
  const shown = liveReducer(live(), { type: 'frame', simulatedPs: 40 });
  assert.equal(isNewFrame(shown, 40), false);
  assert.equal(isNewFrame(shown, 50), true);
  assert.equal(isNewFrame(shown, null), true);
});

const job = (id: string, status = 'running', job_type: string | null = 'MDeq') => ({ id, status, job_type });

test('a running MD job is followed by itself when nothing was asked for since it was submitted', () => {
  const jobs = [job('eq')];
  const seen = new Map([['eq', 2000]]);
  assert.equal(autoFollowCandidate(jobs, IDLE, seen, new Set(), 0)?.id, 'eq');
  assert.equal(autoFollowCandidate(jobs, IDLE, seen, new Set(), 2000)?.id, 'eq');
  // The agent showed a structure, or the user opened a task, after the job was submitted.
  assert.equal(autoFollowCandidate(jobs, IDLE, seen, new Set(), 2001), null);
});

test('each job is taken once, so a closed or replaced live view stays closed', () => {
  const stopped = liveReducer(live('eq'), { type: 'stop' });
  assert.equal(autoFollowCandidate([job('eq')], stopped, new Map([['eq', 1]]), new Set(['eq']), 0), null);
});

test('a job running live is not interrupted; once it finishes, the next one takes over', () => {
  const seen = new Map([['eq', 1], ['sm', 2]]);
  const jobs = [job('eq'), job('sm', 'running', 'MDsm')];
  assert.equal(autoFollowCandidate(jobs, live('eq'), seen, new Set(['eq']), 0), null);
  const finished = liveReducer(live('eq'), { type: 'job', jobId: 'eq', status: 'completed' });
  assert.equal(autoFollowCandidate([job('eq', 'completed'), jobs[1]], finished, seen, new Set(['eq']), 0)?.id, 'sm');
});

test('only running MD and DockLib jobs are followed, the newest first, and alreadyFollowing pauses auto-follow', () => {
  const seen = new Map([['a', 1], ['b', 3], ['c', 2], ['dock', 4], ['q', 5]]);
  const jobs = [job('a'), job('b', 'running', 'MDsm'), job('c'), job('dock', 'running', 'docking'), job('q', 'queued_upstream')];
  assert.equal(autoFollowCandidate(jobs, IDLE, seen, new Set(), 0)?.id, 'b');
  assert.equal(autoFollowCandidate([job('x')], IDLE, new Map(), new Set(), 0), null);

  const dockJobs = [job('dl', 'running', 'DockLib')];
  const dockSeen = new Map([['dl', 10]]);
  assert.equal(autoFollowCandidate(dockJobs, IDLE, dockSeen, new Set(), 0)?.id, 'dl');
  assert.equal(autoFollowCandidate(dockJobs, IDLE, dockSeen, new Set(), 0, true), null);
});

test('the md service frame stamp parses; an unstamped frame has none', () => {
  const pdb = 'REMARK   1 AEVOM simulated_ps=1234.500 step=617250\nCRYST1 ...\nATOM      1  N   ALA A   1\n';
  assert.deepEqual(parseFrameStamp(pdb), { simulatedPs: 1234.5, step: 617250 });
  assert.equal(parseFrameStamp('ATOM      1  N   ALA A   1\n'), null);
});

function shifted(pdb: string, dx: number): string {
  return pdb
    .split('\n')
    .map((line) => {
      if (!line.startsWith('ATOM') && !line.startsWith('HETATM')) return line;
      const x = Number(line.slice(30, 38)) + dx;
      return line.slice(0, 30) + x.toFixed(3).padStart(8) + line.slice(38);
    })
    .join('\n');
}

test('a new frame of the same atoms replaces the data under the structure, which keeps its node', async () => {
  const plugin = new PluginContext(DefaultPluginSpec());
  await plugin.init();
  const atoms = countAtomRecords(TOPOLOGY_PDB);
  const data = await plugin.builders.data.rawData({ data: TOPOLOGY_PDB, label: 'live' });
  const trajectory = await plugin.builders.structure.parseTrajectory(data, 'pdb');
  const model = await plugin.builders.structure.createModel(trajectory);
  const structure = await plugin.builders.structure.createStructure(model);
  const x0 = structure.data!.model.atomicConformation.x[0];
  const frame = { dataRef: data.ref, atoms };

  assert.equal(canUpdateInPlace(plugin, frame, atoms), true);
  await updateLiveFrame(plugin, frame, shifted(TOPOLOGY_PDB, 2), 'live');

  const structures = plugin.state.data.select(StateSelection.Generators.ofType(PluginStateObject.Molecule.Structure));
  assert.equal(structures.length, 1);
  assert.equal(structures[0].transform.ref, structure.ref);
  const x1 = (structures[0].obj as PluginStateObject.Molecule.Structure).data.model.atomicConformation.x[0];
  assert.ok(Math.abs(x1 - x0 - 2) < 1e-3, `moved ${x1 - x0}`);

  assert.equal(canUpdateInPlace(plugin, frame, atoms + 1), false);
  await plugin.clear();
  assert.equal(canUpdateInPlace(plugin, frame, atoms), false);
  assert.equal(canUpdateInPlace(plugin, null, atoms), false);
  plugin.dispose();
});
