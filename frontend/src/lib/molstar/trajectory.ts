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

/**
 * MD trajectories in Mol*: a PDB topology plus a DCD/XTC coordinates file.
 *
 * Everything here is Mol*'s own machinery -- the same transforms its
 * LoadTrajectory action uses -- so no coordinates are handled by hand.
 * Playback is ./stepper.ts, which moves the frame node with setFrame. Browser memory is the limit (decoded
 * coordinates cost 12 bytes per atom per frame); see
 * internal_docs/docs/md_stage0_findings.md.
 */

import type { PluginContext } from "molstar/lib/mol-plugin/context";
import { StateTransforms } from "molstar/lib/mol-plugin-state/transforms";
import { parsePDB } from "molstar/lib/mol-io/reader/pdb/parser";
import { parseDcd } from "molstar/lib/mol-io/reader/dcd/parser";
import { parseXtc } from "molstar/lib/mol-io/reader/xtc/parser";
import { trajectoryFromPDB } from "molstar/lib/mol-model-formats/structure/pdb";
import { coordinatesFromDcd } from "molstar/lib/mol-model-formats/structure/dcd";
import { coordinatesFromXtc } from "molstar/lib/mol-model-formats/structure/xtc";
import { Model, type Trajectory } from "molstar/lib/mol-model/structure";
import type { Coordinates } from "molstar/lib/mol-model/structure/coordinates";
import { Task } from "molstar/lib/mol-task";

export type CoordinatesFormat = "dcd" | "xtc";

/** A loaded trajectory: how many frames, and the state node that selects the frame shown. */
export interface LoadedTrajectory {
  frameCount: number;
  frameRef: string;
}

/**
 * Load topology + coordinates into the plugin as one multi-frame structure.
 * The caller clears the plugin first and owns styling and camera.
 */
export async function loadTrajectoryIntoPlugin(
  plugin: PluginContext,
  topologyPdb: string,
  coordinates: Uint8Array,
  format: CoordinatesFormat,
  label: string
): Promise<LoadedTrajectory> {
  const topologyData = await plugin.builders.data.rawData({ data: topologyPdb, label: `${label} topology` });
  const topology = await plugin.builders.structure.parseTrajectory(topologyData, "pdb");
  const model = await plugin
    .build()
    .to(topology)
    .apply(StateTransforms.Model.ModelFromTrajectory, { modelIndex: 0 })
    .commit();

  const coordinatesData = await plugin.builders.data.rawData({ data: coordinates, label: `${label} coordinates` });
  const parser =
    format === "dcd" ? StateTransforms.Model.CoordinatesFromDcd : StateTransforms.Model.CoordinatesFromXtc;
  const coords = await plugin.build().to(coordinatesData).apply(parser).commit();

  const trajectory = plugin
    .build()
    .toRoot()
    .apply(
      StateTransforms.Model.TrajectoryFromModelAndCoordinates,
      { modelRef: model.ref, coordinatesRef: coords.ref },
      { dependsOn: [model.ref, coords.ref] }
    );
  const frame = trajectory.apply(StateTransforms.Model.ModelFromTrajectory, { modelIndex: 0 });
  await plugin.state.data.updateTree(frame).run();
  const structure = await plugin.builders.structure.createStructure(frame.selector);
  await plugin.builders.structure.representation.applyPreset(structure, "auto");

  const frameCount = (trajectory.selector.cell?.obj?.data as Trajectory | undefined)?.frameCount ?? 0;
  return { frameCount, frameRef: frame.ref };
}

/** Show frame ``index``: an in-place update of the frame node, so the camera and styling stay. */
export async function setFrame(plugin: PluginContext, frameRef: string, index: number): Promise<void> {
  await plugin.build().to(frameRef).update({ modelIndex: index }).commit();
}

/** Coordinates decoded by Mol*'s own readers. */
export async function parseCoordinates(data: Uint8Array, format: CoordinatesFormat): Promise<Coordinates> {
  if (format === "dcd") {
    const parsed = await parseDcd(data).run();
    if (parsed.isError) throw new Error(`Could not read DCD: ${parsed.message}`);
    return coordinatesFromDcd(parsed.result).run();
  }
  const parsed = await parseXtc(data).run();
  if (parsed.isError) throw new Error(`Could not read XTC: ${parsed.message}`);
  return coordinatesFromXtc(parsed.result).run();
}

/**
 * The trajectory the plugin builds, without a plugin: what loadTrajectoryIntoPlugin
 * would show, for tests and for checking a file before loading it.
 */
export async function buildTrajectory(
  topologyPdb: string,
  coordinates: Uint8Array,
  format: CoordinatesFormat
): Promise<Trajectory> {
  const pdb = await parsePDB(topologyPdb).run();
  if (pdb.isError) throw new Error(`Could not read the topology: ${pdb.message}`);
  const topology = await trajectoryFromPDB(pdb.result).run();
  const model = await Task.resolveInContext(topology.getFrameAtIndex(0));
  const coords = await parseCoordinates(coordinates, format);
  if (coords.frames.length && coords.frames[0].elementCount !== model.atomicHierarchy.atoms._rowCount) {
    throw new Error(
      `The trajectory has ${coords.frames[0].elementCount} atoms per frame but the topology has ` +
        `${model.atomicHierarchy.atoms._rowCount}`
    );
  }
  return Model.trajectoryFromModelAndCoordinates(model, coords);
}
