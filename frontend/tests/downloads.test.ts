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
  DEFAULT_DOWNLOAD_CONFIG,
  artifactFileUrl,
  downloadExtension,
  type DownloadConfig,
} from '../src/lib/files';

// The shape /api/info publishes (api.storage.downloads.download_config).
const config: DownloadConfig = {
  types: { sdf: 'sdf', pdb: 'pdb', mmcif: 'cif', sequence: 'fasta', msa: 'a3m' },
  text_formats: { pml: 'pml' },
};

test('an allowlisted type downloads under its extension', () => {
  assert.equal(downloadExtension({ data_type: 'sdf' }, config), 'sdf');
  assert.equal(downloadExtension({ data_type: 'mmcif' }, config), 'cif');
  assert.equal(downloadExtension({ data_type: 'PDB' }, config), 'pdb');
});

test('types the backend does not list get no download button', () => {
  assert.equal(downloadExtension({ data_type: 'png' }, config), null);
  assert.equal(downloadExtension({ data_type: 'selection' }, config), null);
  assert.equal(downloadExtension({ data_type: 'skill' }, config), null);
});

test('text downloads only when it is a named format', () => {
  assert.equal(downloadExtension({ data_type: 'text', metadata: { format: 'pml' } }, config), 'pml');
  assert.equal(downloadExtension({ data_type: 'text', metadata: { format: 'markdown' } }, config), null);
  assert.equal(downloadExtension({ data_type: 'text', metadata: {} }, config), null);
  assert.equal(downloadExtension({ data_type: 'text', metadata: null }, config), null);
});

test('nothing is offered before /api/info has said what is served', () => {
  assert.equal(downloadExtension({ data_type: 'sdf' }, DEFAULT_DOWNLOAD_CONFIG), null);
});

test('the file URL carries the session and escapes a record reference', () => {
  assert.equal(
    artifactFileUrl('sdf_ab12cd34:7', 'sess 1'),
    '/api/storage/artifact/sdf_ab12cd34%3A7/file?session_id=sess+1',
  );
});

test('a label rides along as the filename parameter', () => {
  assert.equal(
    artifactFileUrl('pdb_ab12cd34', 's1', 'top pose'),
    '/api/storage/artifact/pdb_ab12cd34/file?session_id=s1&filename=top+pose',
  );
  assert.equal(artifactFileUrl('pdb_ab12cd34', 's1', ''), '/api/storage/artifact/pdb_ab12cd34/file?session_id=s1');
});
