/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { PluginContext } from 'molstar/lib/mol-plugin/context';
import { DefaultPluginSpec } from 'molstar/lib/mol-plugin/spec';
import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';

import {
  decodeBase64ToBytes,
  defaultIsovaluesForKind,
  highlightResiduesExpression,
  loadDensitySceneIntoPlugin,
  type DensityScene,
} from '../src/lib/molstar/density';

const MINIMAL_PDB = [
  'ATOM      1  N   ALA A   1      11.104   6.134  -6.504  1.00 20.00           N',
  'ATOM      2  CA  ALA A   1      11.639   6.071  -5.147  1.00 20.00           C',
  'ATOM      3  C   ALA A   1      13.150   6.066  -5.126  1.00 20.00           C',
  'ATOM      4  O   ALA A   1      13.796   6.208  -6.166  1.00 20.00           O',
  'END',
].join('\n');

/** Build a minimal valid little-endian Mode-2 float32 CCP4 map (4x4x4). */
function buildSyntheticCcp4(nx = 4, ny = 4, nz = 4): Uint8Array {
  const headerBytes = 1024;
  const nVox = nx * ny * nz;
  const buf = new ArrayBuffer(headerBytes + nVox * 4);
  const view = new DataView(buf);
  view.setInt32(0, nx, true); // NC
  view.setInt32(4, ny, true); // NR
  view.setInt32(8, nz, true); // NS
  view.setInt32(12, 2, true); // MODE = float32
  view.setInt32(16, 0, true); // NCSTART
  view.setInt32(20, 0, true); // NRSTART
  view.setInt32(24, 0, true); // NSSTART
  view.setInt32(28, nx, true); // NX
  view.setInt32(32, ny, true); // NY
  view.setInt32(36, nz, true); // NZ
  view.setFloat32(40, nx * 1.0, true); // CELLA X
  view.setFloat32(44, ny * 1.0, true); // CELLA Y
  view.setFloat32(48, nz * 1.0, true); // CELLA Z
  view.setFloat32(52, 90.0, true);
  view.setFloat32(56, 90.0, true);
  view.setFloat32(60, 90.0, true);
  view.setInt32(64, 1, true); // MAPC
  view.setInt32(68, 2, true); // MAPR
  view.setInt32(72, 3, true); // MAPS
  view.setFloat32(76, -1.0, true); // DMIN
  view.setFloat32(80, 2.5, true); // DMAX
  view.setFloat32(84, 0.2, true); // DMEAN
  view.setInt32(88, 1, true); // ISPG
  view.setFloat32(216, 1.0, true); // RMS
  const bytes = new Uint8Array(buf);
  // MAP magic at offset 208
  bytes[208] = 0x4d; // M
  bytes[209] = 0x41; // A
  bytes[210] = 0x50; // P
  bytes[211] = 0x20; // ' '
  // Little-endian machine stamp at offset 212
  bytes[212] = 0x44;
  bytes[213] = 0x41;
  bytes[214] = 0x00;
  bytes[215] = 0x00;
  for (let i = 0; i < nVox; i++) {
    view.setFloat32(headerBytes + i * 4, i === 21 ? 2.5 : -0.2, true);
  }
  return bytes;
}

test('defaultIsovaluesForKind returns crystallographic sigma and GIST kcal/mol presets', () => {
  const twoFofc = defaultIsovaluesForKind('2fofc');
  assert.equal(twoFofc.length, 1);
  assert.equal(twoFofc[0].type, 'relative');
  assert.equal(twoFofc[0].isovalue, 1.0);
  assert.equal(twoFofc[0].wireframe, true);

  const fofc = defaultIsovaluesForKind('fofc');
  assert.deepEqual(fofc.map((c) => c.isovalue), [3.0, -3.0]);

  const gist = defaultIsovaluesForKind('gist');
  assert.ok(gist.every((c) => c.type === 'absolute'));
  assert.deepEqual(gist.map((c) => c.isovalue), [1.5, -1.0]);

  const diff = defaultIsovaluesForKind('diff_gist');
  assert.ok(diff.every((c) => c.type === 'absolute'));
  assert.deepEqual(diff.map((c) => c.isovalue), [1.5, -1.5]);
});

test('decodeBase64ToBytes decodes exact binary payloads', () => {
  const raw = decodeBase64ToBytes('TVRaIA==');
  assert.deepEqual(Array.from(raw), [0x4d, 0x54, 0x5a, 0x20]);
});

test('highlightResiduesExpression handles empty, single, and multiple residues', () => {
  assert.equal(highlightResiduesExpression([]), null);
  assert.ok(highlightResiduesExpression([{ chain: 'A', resnum: 42 }]));
  assert.ok(
    highlightResiduesExpression([
      { chain: 'A', resnum: 42 },
      { chain: 'A', resnum: 85 },
    ])
  );
});

test('Mol* headless plugin parses synthetic Mode-2 float32 CCP4 volume', async () => {
  const plugin = new PluginContext(DefaultPluginSpec());
  await plugin.init();
  try {
    const bytes = buildSyntheticCcp4(4, 4, 4);
    const raw = await plugin.builders.data.rawData({ data: bytes, label: 'test-gist' });
    const parsed = await plugin.build().to(raw).apply(StateTransforms.Data.ParseCcp4, {}).commit();
    const volume = await plugin.build().to(parsed).apply(StateTransforms.Volume.VolumeFromCcp4, {}).commit();
    assert.ok(volume.data, 'VolumeFromCcp4 should produce a Volume object');
    assert.deepEqual(Array.from(volume.data.grid.cells.space.dimensions), [4, 4, 4]);
  } finally {
    plugin.dispose();
  }
});

test('loadDensitySceneIntoPlugin keeps receptor loaded on 404 when allowMissingMaps is true', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (async () => new Response('Not Found', { status: 404 })) as typeof fetch;

  const validB64 = Buffer.from(buildSyntheticCcp4(4, 4, 4)).toString('base64');
  const scene: DensityScene = {
    type: 'visualize_density',
    receptor: { ref: 'pdb_rec', format: 'pdb', data: MINIMAL_PDB, label: 'Receptor' },
    maps: [
      {
        ref: 'ccp4_missing',
        kind: '2fofc',
        label: '2mFo-DFc',
        url: '/api/storage/artifact/ccp4_missing/file',
      },
      {
        ref: 'ccp4_ok',
        kind: 'gist',
        label: 'Inlined GIST',
        data_base64: validB64,
      },
    ],
  };

  const plugin = new PluginContext(DefaultPluginSpec());
  await plugin.init();
  try {
    // Live tool-call default still rejects on missing map.
    await assert.rejects(
      () => loadDensitySceneIntoPlugin(plugin, scene, 'sess-1'),
      /Failed to fetch CCP4 map ccp4_missing: HTTP 404/
    );

    await plugin.clear();

    // State-file replay keeps receptor + valid maps loaded and reports failedMaps.
    const result = await loadDensitySceneIntoPlugin(plugin, scene, 'sess-1', {
      allowMissingMaps: true,
    });
    assert.equal(plugin.managers.structure.hierarchy.current.structures.length, 1);
    assert.deepEqual(result.mapRefs, ['ccp4_ok']);
    assert.equal(result.failedMaps.length, 1);
    assert.equal(result.failedMaps[0].ref, 'ccp4_missing');
    assert.match(result.failedMaps[0].error, /HTTP 404/);
  } finally {
    globalThis.fetch = originalFetch;
    plugin.dispose();
  }
});
