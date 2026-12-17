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

import {
  IDLE_DOCK_PREVIEW,
  currentFrame,
  dockPreviewReducer,
  isDockFollowingLive,
  isDockPreviewActive,
  orderedFrames,
  type DockPoseFrame,
  type DockPreviewState,
} from '../src/lib/dockPreview';

function frame(seq: number, compound: string, affinity: number, extra: Partial<DockPoseFrame> = {}): DockPoseFrame {
  return {
    seq,
    chunk_index: Math.floor(seq / 2),
    compound,
    smiles: 'CCO',
    affinity_kcal_mol: affinity,
    sdf: `${compound}\n  RDKit\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n`,
    is_chunk_best: seq % 2 === 0,
    ...extra,
  };
}

function startLive(jobId = 'dock-1'): DockPreviewState {
  return dockPreviewReducer(IDLE_DOCK_PREVIEW, { type: 'start', jobId, mode: 'live', jobStatus: 'running' });
}

test('live start, append, and paced auto-advance step through arriving poses smoothly', () => {
  let state = startLive();
  assert.equal(isDockPreviewActive(state), true);
  assert.equal(isDockFollowingLive(state), true);
  assert.equal(currentFrame(state), null);

  state = dockPreviewReducer(state, {
    type: 'appendFrames',
    cursor: 2,
    frames: [frame(0, 'A', -8.0), frame(1, 'B', -9.5), frame(2, 'C', -7.2)],
  });
  assert.equal(state.frames.length, 3);
  assert.equal(state.cursor, 0);
  assert.equal(state.unseenCount, 0);
  assert.equal(currentFrame(state)?.compound, 'A');

  state = dockPreviewReducer(state, { type: 'advance' });
  assert.equal(currentFrame(state)?.compound, 'B');

  state = dockPreviewReducer(state, { type: 'advance' });
  assert.equal(currentFrame(state)?.compound, 'C');
  assert.equal(state.unseenCount, 0);

  // At the tip, advance stays put
  state = dockPreviewReducer(state, { type: 'advance' });
  assert.equal(currentFrame(state)?.compound, 'C');
});

test('pausing or stepping freezes the active pose while background frames accumulate and jump-to-live catches up', () => {
  let state = startLive();
  state = dockPreviewReducer(state, {
    type: 'appendFrames',
    cursor: 1,
    frames: [frame(0, 'A', -8.0), frame(1, 'B', -9.0)],
  });
  // Step forward auto-pauses
  state = dockPreviewReducer(state, { type: 'step', delta: 1 });
  assert.equal(state.mode, 'paused');
  assert.equal(currentFrame(state)?.compound, 'B');

  // Step backward keeps paused
  state = dockPreviewReducer(state, { type: 'step', delta: -1 });
  assert.equal(currentFrame(state)?.compound, 'A');

  // Auto-advance is a no-op while paused
  state = dockPreviewReducer(state, { type: 'advance' });
  assert.equal(currentFrame(state)?.compound, 'A');

  // New frames arrive in background without disrupting the viewed pose
  state = dockPreviewReducer(state, {
    type: 'appendFrames',
    cursor: 3,
    frames: [frame(2, 'C', -10.5), frame(3, 'D', -9.1)],
  });
  assert.equal(currentFrame(state)?.compound, 'A');
  assert.equal(state.unseenCount, 3);

  // Jump to live snaps to latest frame and resumes live following
  state = dockPreviewReducer(state, { type: 'resumeLive' });
  assert.equal(state.mode, 'live');
  assert.equal(state.unseenCount, 0);
  assert.equal(currentFrame(state)?.compound, 'D');
});

test('sorting by affinity reorders the list while keeping the currently viewed pose selected', () => {
  let state = startLive();
  state = dockPreviewReducer(state, {
    type: 'appendFrames',
    cursor: 2,
    frames: [frame(0, 'A', -7.5), frame(1, 'B', -11.2), frame(2, 'C', -9.0)],
  });
  // Currently viewing A (seq 0)
  state = dockPreviewReducer(state, { type: 'setOrder', sortOrder: 'affinity' });
  assert.deepEqual(orderedFrames(state).map((f) => f.compound), ['B', 'C', 'A']);
  assert.equal(currentFrame(state)?.compound, 'A');
  assert.equal(state.cursor, 2);
});

test('job completion enriches live frames without interrupting a paused user and offers ranked replacement', () => {
  let state = startLive();
  state = dockPreviewReducer(state, {
    type: 'appendFrames',
    cursor: 1,
    frames: [frame(0, 'A', -8.0), frame(1, 'B', -9.5)],
  });
  state = dockPreviewReducer(state, { type: 'pause' });
  assert.equal(state.mode, 'paused');

  state = dockPreviewReducer(state, {
    type: 'enrichCompleted',
    posesRef: 'sdf_all',
    scoresRef: 'csv_all',
    poseMetaByCompound: {
      A: { pose_ref: 'sdf_all:2', rank: 2, posebusters_passed: true, posebusters_failed_checks: [] },
      B: { pose_ref: 'sdf_all:1', rank: 1, posebusters_passed: false, posebusters_failed_checks: ['clash'] },
    },
  });
  assert.equal(state.mode, 'paused');
  assert.equal(currentFrame(state)?.compound, 'A');
  assert.equal(currentFrame(state)?.pose_ref, 'sdf_all:2');
  assert.equal(currentFrame(state)?.posebusters_passed, true);

  // Saving marks savedRefs for that compound
  state = dockPreviewReducer(state, { type: 'markSaved', compound: 'A', reference: 'sdf_saved_a' });
  assert.equal(state.savedRefs['A'], 'sdf_saved_a');

  // Switching to ranked mode replaces the deck with ranked frames
  state = dockPreviewReducer(state, {
    type: 'replaceWithRanked',
    posesRef: 'sdf_all',
    scoresRef: 'csv_all',
    frames: [
      frame(0, 'TOP_1', -12.1, { rank: 1, pose_ref: 'sdf_all:1' }),
      frame(1, 'TOP_2', -11.4, { rank: 2, pose_ref: 'sdf_all:2' }),
    ],
  });
  assert.equal(state.mode, 'review');
  assert.equal(state.source, 'ranked');
  assert.equal(currentFrame(state)?.compound, 'TOP_1');
});

test('job failure and stop transitions behave predictably', () => {
  const failed = dockPreviewReducer(startLive('dock-1'), {
    type: 'jobUpdate',
    jobId: 'dock-1',
    status: 'failed',
    error: 'GPU OOM',
  });
  assert.equal(failed.jobStatus, 'failed');
  assert.equal(failed.error, 'GPU OOM');

  // Other jobs are ignored
  const unaffected = dockPreviewReducer(startLive('dock-1'), {
    type: 'jobUpdate',
    jobId: 'dock-other',
    status: 'failed',
    error: 'nope',
  });
  assert.equal(unaffected.mode, 'live');
  assert.equal(unaffected.error, null);

  const stopped = dockPreviewReducer(startLive('dock-1'), { type: 'stop' });
  assert.equal(stopped.mode, 'idle');
  assert.equal(isDockPreviewActive(stopped), false);
});
