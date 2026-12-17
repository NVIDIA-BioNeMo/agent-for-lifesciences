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
import { Task } from 'molstar/lib/mol-task';

import { buildTrajectory, parseCoordinates } from '../src/lib/molstar/trajectory';
import { ATOMS, DCD_BASE64, FRAMES, TOPOLOGY_PDB } from './trajectory.fixture';

const dcd = () => new Uint8Array(Buffer.from(DCD_BASE64, 'base64'));

test('a DCD decodes into one coordinate frame per record', async () => {
  const coordinates = await parseCoordinates(dcd(), 'dcd');
  assert.equal(coordinates.frames.length, FRAMES);
  assert.equal(coordinates.frames[0].elementCount, ATOMS);
});

test('topology and coordinates combine into a trajectory with every frame', async () => {
  const trajectory = await buildTrajectory(TOPOLOGY_PDB, dcd(), 'dcd');
  assert.equal(trajectory.frameCount, FRAMES);

  const first = await Task.resolveInContext(trajectory.getFrameAtIndex(0));
  const last = await Task.resolveInContext(trajectory.getFrameAtIndex(FRAMES - 1));
  // The fixture shifts each frame by 0.5 A along x; Mol* reads DCD in angstroms.
  const dx = last.atomicConformation.x[0] - first.atomicConformation.x[0];
  assert.ok(Math.abs(dx - 1.0) < 1e-3, `frame shift was ${dx}`);
});

test('coordinates for a different molecule are refused rather than shown scrambled', async () => {
  const fewerAtoms = TOPOLOGY_PDB.split('\n').filter((line, i) => !(line.startsWith('ATOM') && i % 2)).join('\n');
  await assert.rejects(buildTrajectory(fewerAtoms, dcd(), 'dcd'), /atoms per frame/);
});

test('a file that is not a trajectory is an error, not an empty playback', async () => {
  await assert.rejects(parseCoordinates(new Uint8Array([1, 2, 3, 4]), 'dcd'));
});
