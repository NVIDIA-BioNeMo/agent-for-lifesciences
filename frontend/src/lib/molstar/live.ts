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

import type { PluginContext } from "molstar/lib/mol-plugin/context";

/** The raw-data node a live view was loaded from, and how many atoms it holds. */
export interface LiveFrame {
  dataRef: string;
  atoms: number;
}

export function countAtomRecords(pdb: string): number {
  let count = 0;
  for (const line of pdb.split("\n")) if (line.startsWith("ATOM") || line.startsWith("HETATM")) count += 1;
  return count;
}

/**
 * A new frame can replace the data under the loaded structure only if it has
 * the same atoms; anything else (another system, a cleared viewer) is a fresh load.
 */
export function canUpdateInPlace(plugin: PluginContext, live: LiveFrame | null, atoms: number): live is LiveFrame {
  return live !== null && live.atoms === atoms && plugin.state.data.cells.has(live.dataRef);
}

/** Swap the data under the existing structure. The state tree keeps its nodes, so the camera stays. */
export async function updateLiveFrame(plugin: PluginContext, live: LiveFrame, pdb: string, label: string) {
  await plugin.build().to(live.dataRef).update({ data: pdb, label }).commit();
}
