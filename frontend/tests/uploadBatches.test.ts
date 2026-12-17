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
  DEFAULT_UPLOAD_CONFIG,
  ENCODED_REQUEST_BUDGET,
  acceptAttribute,
  base64Size,
  fileExtension,
  isAcceptedFile,
  planUploadBatches,
  storedSummary,
  type UploadConfig,
} from '../src/lib/files';

const MB = 1024 * 1024;

const config: UploadConfig = {
  extensions: ['sdf', 'csv', 'pdb', 'cif', 'mmcif'],
  max_file_bytes: 32 * MB,
  max_request_bytes: 128 * MB,
  max_files_per_request: 64,
};

function files(...sizes: number[]) {
  return sizes.map((size, index) => ({ name: `f${index}`, size }));
}

const names = (batch: { name: string }[]) => batch.map((f) => f.name);

test('small files share one request', () => {
  const plan = planUploadBatches(files(10, 20, 30), config);
  assert.deepEqual(plan.batches.map(names), [['f0', 'f1', 'f2']]);
  assert.deepEqual(plan.tooLarge, []);
});

test('requests are split before the encoded body outgrows the ingress budget', () => {
  // Two 20 MB files encode to ~53 MB together, over the 45 MiB budget.
  const plan = planUploadBatches(files(20 * MB, 20 * MB, 1), config);
  assert.deepEqual(plan.batches.map(names), [['f0'], ['f1', 'f2']]);
  for (const batch of plan.batches) {
    const encoded = batch.reduce((sum, f) => sum + base64Size(f.size), 0);
    assert.ok(encoded <= ENCODED_REQUEST_BUDGET);
  }
});

test('a file at the per-file limit still fits in a request on its own', () => {
  const plan = planUploadBatches(files(32 * MB), config);
  assert.equal(plan.batches.length, 1);
  assert.ok(base64Size(32 * MB) <= ENCODED_REQUEST_BUDGET);
});

test('files over the per-file limit are set aside, not sent', () => {
  const plan = planUploadBatches(files(1, 33 * MB, 2), config);
  assert.deepEqual(names(plan.tooLarge), ['f1']);
  assert.deepEqual(plan.batches.map(names), [['f0', 'f2']]);
});

test('the per-request file count is respected and order is preserved', () => {
  const plan = planUploadBatches(files(1, 1, 1, 1, 1), {
    ...config,
    max_files_per_request: 2,
  });
  assert.deepEqual(plan.batches.map(names), [['f0', 'f1'], ['f2', 'f3'], ['f4']]);
});

test('the decoded request limit is respected', () => {
  const plan = planUploadBatches(files(6, 6, 6), { ...config, max_request_bytes: 12 }, 1000);
  assert.deepEqual(plan.batches.map(names), [['f0', 'f1'], ['f2']]);
});

test('no files means no requests', () => {
  assert.deepEqual(planUploadBatches([], config), { batches: [], tooLarge: [] });
});

test('extensions are matched case-insensitively', () => {
  assert.equal(fileExtension('Receptor.PDB'), 'pdb');
  assert.equal(fileExtension('Makefile'), '');
  assert.equal(fileExtension('.bashrc'), '');
  assert.ok(isAcceptedFile('ligands.SDF', config));
  assert.ok(isAcceptedFile('7xyz.cif', config));
  assert.ok(!isAcceptedFile('notes.docx', config));
});

test('a multi-record SDF shows its record count; other files show their reference', () => {
  const base = { data_type: 'sdf', size_bytes: 10, data_type_source: 'filename' };
  assert.equal(storedSummary({ ...base, reference: 'sdf_ab12cd34', num_records: 240 }), 'sdf_ab12cd34 - 240 records');
  assert.equal(storedSummary({ ...base, reference: 'sdf_ab12cd34', num_records: 1 }), 'sdf_ab12cd34');
  assert.equal(storedSummary({ ...base, reference: 'csv_00112233' }), 'csv_00112233');
});

test('an empty extension list leaves typing to the backend', () => {
  assert.ok(isAcceptedFile('anything.frob', DEFAULT_UPLOAD_CONFIG));
  assert.equal(acceptAttribute(DEFAULT_UPLOAD_CONFIG), '');
  assert.equal(acceptAttribute(config), '.sdf,.csv,.pdb,.cif,.mmcif');
});
