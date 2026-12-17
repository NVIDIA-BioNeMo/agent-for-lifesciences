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
  anyActive,
  chipLabel,
  chunkText,
  clickAction,
  convergenceText,
  detailLines,
  etaText,
  formatDuration,
  formatSimTime,
  frameTime,
  frameTiming,
  ligandText,
  liveLines,
  percentDone,
  ranOnCpu,
  statusText,
  taskState,
  trajectoryFormat,
  type BackgroundJob,
} from '../src/lib/tasks';

function job(overrides: Partial<BackgroundJob> = {}): BackgroundJob {
  return {
    id: '7f3c2a1e-0000-0000-0000-000000000000',
    tool_name: 'md_equilibrate',
    job_type: 'MDeq',
    status: 'queued_upstream',
    progress: null,
    error: null,
    result: null,
    created_at: null,
    updated_at: null,
    ...overrides,
  };
}

test('backend statuses fold into the five the strip shows', () => {
  assert.equal(taskState(job({ status: 'pending' })), 'queued');
  assert.equal(taskState(job({ status: 'queued_upstream' })), 'queued');
  assert.equal(taskState(job({ status: 'running' })), 'running');
  assert.equal(taskState(job({ status: 'completed' })), 'completed');
  assert.equal(taskState(job({ status: 'failed' })), 'failed');
  assert.equal(taskState(job({ status: 'cancelled' })), 'cancelled');
});

test('a cancelled job is finished, says so, and cannot be opened', () => {
  const cancelled = job({ status: 'cancelled', error: "Cancelled at the user's request." });
  assert.equal(anyActive([cancelled]), false);
  assert.equal(statusText(cancelled), 'Cancelled');
  assert.equal(clickAction(cancelled), 'none');
});

test('polling is needed only while some job is unfinished', () => {
  assert.equal(anyActive([job({ status: 'completed' }), job({ status: 'failed' })]), false);
  assert.equal(anyActive([job({ status: 'completed' }), job({ status: 'running' })]), true);
  assert.equal(anyActive([]), false);
});

test('percent comes from the reported fraction, clamped and rounded', () => {
  assert.equal(percentDone(job({ status: 'running', progress: { fraction: 0.426 } })), 43);
  assert.equal(percentDone(job({ status: 'running', progress: { fraction: 1.7 } })), 100);
  assert.equal(percentDone(job({ status: 'running', progress: {} })), null);
  assert.equal(percentDone(job({ status: 'completed', progress: { fraction: 0.2 } })), 100);
});

test('durations read the way people say them', () => {
  assert.equal(formatDuration(0.4), '1 s');
  assert.equal(formatDuration(42), '42 s');
  assert.equal(formatDuration(150), '3 min');
  assert.equal(formatDuration(3900), '1 h 5 min');
  assert.equal(formatDuration(7200), '2 h');
});

test('an ETA is shown only for a running job that reported one', () => {
  assert.equal(etaText(job({ status: 'running', progress: { eta_s: 90 } })), 'about 2 min left');
  assert.equal(etaText(job({ status: 'queued_upstream', progress: { eta_s: 90 } })), '');
  assert.equal(etaText(job({ status: 'running', progress: { eta_s: null } })), '');
});

test('the CPU badge follows the cpu_fallback warning only', () => {
  const warn = (code: string) => job({ progress: { warnings: [{ code, message: 'm' }] } });
  assert.equal(ranOnCpu(warn('cpu_fallback')), true);
  assert.equal(ranOnCpu(warn('heterogens_removed')), false);
  assert.equal(ranOnCpu(job()), false);
});

test('status text names the phase, finalizing, the percent and the queue', () => {
  assert.equal(statusText(job({ status: 'running', progress: { phase: 'nvt', fraction: 0.5 } })), 'Running: nvt, 50%');
  assert.equal(statusText(job({ status: 'running', progress: { phase: 'finalizing', fraction: 0.95 } })), 'Finalizing results...');
  assert.equal(statusText(job({ progress: { queue_position: 2 } })), 'Queued (2 ahead)');
  assert.equal(statusText(job({ status: 'failed' })), 'Failed');
});

test('DockLib detail lines report chunk progress, best affinity, and completed summary', () => {
  const runningDock = job({
    tool_name: 'dock_library',
    job_type: 'DockLib',
    status: 'running',
    progress: {
      phase: 'chunk 3/10',
      fraction: 0.285,
      compounds_done: 384,
      docked: 380,
      failed: 4,
      total_compounds: 1280,
      best_affinity_kcal_mol: -10.85,
      best_compound: 'DEL_0042',
    },
  });
  const lines = detailLines(runningDock);
  assert.ok(lines.includes('384 of 1280 compounds (380 docked, 4 failed)'));
  assert.ok(lines.includes('Best affinity: -10.85 kcal/mol (DEL_0042)'));

  const doneDock = job({
    tool_name: 'dock_library',
    job_type: 'DockLib',
    status: 'completed',
    result: {
      docked: 1280,
      requested: 1280,
      top_affinity_kcal_mol: -11.2,
      pose_validation: { passed: 192, total: 200 },
    },
  });
  const doneLines = detailLines(doneDock);
  assert.ok(doneLines.includes('Docked 1280 of 1280 compounds'));
  assert.ok(doneLines.includes('Top affinity: -11.20 kcal/mol'));
  assert.ok(doneLines.includes('PoseBusters: 192/200 passed'));
});

test('details carry speed, device and a failure reason', () => {
  const running = detailLines(job({
    status: 'running',
    progress: { fraction: 0.5, simulated_ps: 50, total_ps: 110, ns_per_day: 3371, platform: 'CUDA', device: 'RTX' },
  }));
  assert.ok(running.includes('50 of 110 ps simulated'));
  assert.ok(running.includes('3371 ns/day'));
  assert.ok(running.includes('CUDA (RTX)'));
  assert.ok(detailLines(job({ status: 'failed', error: 'too large' })).includes('too large'));
  const cpu = detailLines(job({ status: 'running', progress: { platform: 'CPU', device: 'CPU (48 threads)' } }));
  assert.ok(cpu.includes('CPU (48 threads)'));
});

test('clicking plays a finished job, peeks a running one, and ignores the rest', () => {
  assert.equal(clickAction(job({ status: 'completed' })), 'play');
  assert.equal(clickAction(job({ status: 'running' })), 'peek');
  assert.equal(clickAction(job({ status: 'queued_upstream' })), 'none');
  assert.equal(clickAction(job({ status: 'failed' })), 'none');
});

test('chips are labelled with the job type', () => {
  assert.equal(chipLabel(job()), 'MDeq');
  assert.equal(chipLabel(job({ job_type: null })), 'TASK');
});

test('a finished explicit run says whether it converged, and nothing else does', () => {
  const checks = [
    { name: 'density_g_ml', value: 1.0213, passed: true },
    { name: 'temperature_k', value: 300.4, passed: true },
    { name: 'volume_drift_percent', value: 2.4, passed: false },
  ];
  const settled = job({ status: 'completed', result: { convergence: { passed: true, checks: checks.slice(0, 2) } } });
  assert.equal(convergenceText(settled), 'Converged: density 1.02 g/mL');
  assert.ok(detailLines(settled).includes('Converged: density 1.02 g/mL'));
  const drifting = job({ status: 'completed', result: { convergence: { passed: false, checks } } });
  assert.equal(convergenceText(drifting), 'Not converged: volume drift');
  assert.equal(convergenceText(job({ status: 'completed', result: { convergence: { passed: null } } })), '');
  assert.equal(convergenceText(job({ status: 'completed', result: {} })), '');
  assert.equal(convergenceText(job({ status: 'running', result: { convergence: { passed: true } } })), '');
});

test('a production run counts its stored chunks and plays as XTC', () => {
  const running = job({
    job_type: 'MDsm', status: 'running',
    progress: { phase: 'production', chunk_count: 10, chunks: [{ index: 0, name: 'chunk_000' }] },
    result: { chunks_stored: 3, chunk_count: 10 },
  });
  assert.equal(chunkText(running), '3 of 10 chunks stored');
  assert.ok(detailLines(running).includes('3 of 10 chunks stored'));
  assert.equal(chunkText(job({ status: 'running', progress: { chunk_count: 10 } })), '0 of 10 chunks stored');
  assert.equal(chunkText(job({ status: 'running' })), '');
  assert.equal(trajectoryFormat(job({ status: 'completed', result: { trajectory_format: 'xtc' } })), 'xtc');
  assert.equal(trajectoryFormat(job({ status: 'completed', result: {} })), 'dcd');
  assert.equal(chipLabel(running), 'MDsm');
});

test('a job waiting for another says which', () => {
  const waiting = job({ job_type: 'MDsm', status: 'pending', progress: { waiting_for: 'abcdef1234567890' } });
  assert.equal(taskState(waiting), 'queued');
  assert.equal(statusText(waiting), 'Waiting for job abcdef12');
});

test('a protein-ligand run reports how far the ligand moved in its pocket', () => {
  const equilibrated = job({ status: 'completed', result: { convergence: { passed: true, checks: [
    { name: 'density_g_ml', value: 1.03, passed: true }, { name: 'ligand_rmsd_nm', value: 0.084, passed: true },
  ] } } });
  assert.equal(ligandText(equilibrated), 'Ligand RMSD 0.08 nm');
  assert.ok(detailLines(equilibrated).includes('Ligand RMSD 0.08 nm'));
  const producing = job({ job_type: 'MDsm', status: 'running', progress: { chunks: [
    { index: 0, name: 'chunk_000', ligand_rmsd_nm_max: 0.11 }, { index: 1, name: 'chunk_001', ligand_rmsd_nm_max: 0.31 },
  ] } });
  assert.equal(ligandText(producing), 'Ligand RMSD up to 0.31 nm');
  assert.equal(ligandText(job({ status: 'completed', result: {} })), '');
});


test('simulated time reads in ps below a nanosecond and ns above', () => {
  assert.equal(formatSimTime(450), '450 ps');
  assert.equal(formatSimTime(1234), '1.23 ns');
  assert.equal(formatSimTime(12345), '12.3 ns');
  assert.equal(formatSimTime(100000), '100 ns');
});

test('playback frames are timed from the first recorded frame, one interval apart', () => {
  const timed = job({ status: 'completed', result: { first_frame_ps: 510, frame_interval_ps: 10 } });
  const timing = frameTiming(timed)!;
  assert.equal(frameTime(0, timing), 510);
  assert.equal(frameTime(99, timing), 1500);
  assert.equal(frameTiming(job({ status: 'completed', result: {} })), null);
});

test('the live overlay shows progress, speed, the physics, and which instant is on screen', () => {
  const running = job({
    status: 'running',
    progress: {
      phase: 'npt_free', simulated_ps: 1200, total_ps: 1500, ns_per_day: 410, eta_s: 70,
      temperature_k: 299.64, density_g_ml: 1.0213, potential_energy_kj_mol: -312345.6,
    },
  });
  assert.deepEqual(liveLines(running, 1190), [
    '1.20 ns of 1.50 ns (npt_free)',
    '410 ns/day, about 1 min left',
    'T 299.6 K · 1.021 g/mL · E -312,346 kJ/mol',
    'Showing the frame at 1.19 ns',
  ]);
  assert.deepEqual(liveLines(job({ status: 'running', progress: {} }), null), []);
});
