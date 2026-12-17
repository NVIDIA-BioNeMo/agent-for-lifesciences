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
 * Saving the session to a `.state` file and loading one back.
 *
 * The backend writes and reads the file: the artifacts, the conversation (and
 * with it the tool-call timeline), the findings, the tasks and the selections
 * are all its own. The browser adds the one thing only it knows, the viewer --
 * what is loaded, what is selected and picked, and where the camera is -- as
 * the `viewer` section. A file can come from another aevom, so that section
 * is read back tolerantly: whatever does not parse is dropped, never thrown.
 */

import type { ToolEvent } from "../components/Chat";
import type { PickerSnapshot, PicksSnapshot } from "./molstar/residuePicker";
import type { LabelAtom, LabelResidue } from "./molstar/queries";
import { triggerBrowserDownload } from "./files";

export const STATE_EXTENSION = ".state";

/** The tool events whose scene a state file can replay. */
const REPLAYABLE_EVENTS = new Set(["visualize_3d", "visualize_pdb", "visualize_pharmacophore", "visualize_density"]);

/** What was loaded into the viewer last, enough to load it again. */
export type ViewerScene =
  | { kind: "event"; event: ToolEvent }
  | { kind: "trajectory"; job_id: string; frame: number | null }
  | { kind: "dock_review"; job_id: string; pose_index: number | null };

export interface CameraState {
  position: [number, number, number];
  target: [number, number, number];
  up: [number, number, number];
  mode?: "perspective" | "orthographic";
  fov?: number;
  radius?: number;
  fog?: number;
  clipFar?: boolean;
  minNear?: number;
  minFar?: number;
}

/** A colour layer painted over the structure; `colour` is 0xRRGGBB. */
export interface PaintSnapshot {
  residues: LabelResidue[];
  atoms: LabelAtom[];
  colour: number;
}

/** What is on show in the viewer beyond the scene itself. */
export interface ViewSnapshot {
  /** Mol*'s own selection: whole residues, and atoms of residues chosen in part. */
  selection: { residues: LabelResidue[]; atoms: LabelAtom[] } | null;
  picker: PickerSnapshot | null;
  paint: PaintSnapshot[] | null;
  pharmacophore: { hidden: string[]; active: number | null } | null;
  camera: CameraState | null;
  molstarVersion?: string;
}

/** The "Selection Active" badge under the viewer. */
export interface SelectionBadge {
  summary: string;
  atomCount: number;
  residueCount: number;
  action: string;
}

/** The `viewer` section of a state file. */
export interface ViewerSection {
  scene: ViewerScene | null;
  label: string | null;
  selectionInfo: SelectionBadge | null;
  view: ViewSnapshot | null;
}

/** What `POST /api/session/import` answers. */
export interface LoadedState {
  session_id: string;
  model_id: string | null;
  viewer: ViewerSection;
  warnings: string[];
  manifest: { state_version?: string; app_version?: string | null; saved_at?: string | null };
  counts: Record<string, number>;
}

/** `aevom-YYYYMMDDHHMMSS.state`, in local time. */
export function stateFilename(now: Date = new Date()): string {
  const two = (n: number) => String(n).padStart(2, "0");
  const stamp =
    `${now.getFullYear()}${two(now.getMonth() + 1)}${two(now.getDate())}` +
    `${two(now.getHours())}${two(now.getMinutes())}${two(now.getSeconds())}`;
  return `aevom-${stamp}${STATE_EXTENSION}`;
}

async function failure(response: Response, fallback: string): Promise<Error> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string" && body.detail) return new Error(body.detail);
  } catch {
    // Not JSON: fall through to the status line.
  }
  return new Error(`${fallback} (HTTP ${response.status})`);
}

/** Have the backend write the session out, and save it as a file. Resolves to the file name. */
export async function saveState(
  sessionId: string,
  viewer: ViewerSection,
  now: Date = new Date()
): Promise<string> {
  const response = await fetch(`/api/session/${encodeURIComponent(sessionId)}/state/export`, {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ viewer }),
  });
  if (!response.ok) throw await failure(response, "Could not save the state");
  const url = URL.createObjectURL(await response.blob());
  const filename = stateFilename(now);
  triggerBrowserDownload(url, filename);
  // Revoked later rather than at once: some browsers start the save after the click returns.
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
  return filename;
}

/** Load a state file into a new session owned by this browser. */
export async function loadState(file: Blob): Promise<LoadedState> {
  const response = await fetch("/api/session/import", {
    method: "POST",
    credentials: "same-origin",
    headers: { "Content-Type": "application/zip" },
    body: file,
  });
  if (!response.ok) throw await failure(response, "Could not load the state");
  const body = (await response.json()) as Partial<LoadedState> & { viewer?: unknown };
  if (typeof body.session_id !== "string") throw new Error("The server did not return a session");
  return {
    session_id: body.session_id,
    model_id: typeof body.model_id === "string" ? body.model_id : null,
    viewer: parseViewerSection(body.viewer),
    warnings: Array.isArray(body.warnings) ? body.warnings.filter((w) => typeof w === "string") : [],
    manifest: isObject(body.manifest) ? body.manifest : {},
    counts: isObject(body.counts) ? (body.counts as Record<string, number>) : {},
  };
}

// --- Reading a viewer section someone else wrote ----------------------------

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const isString = (value: unknown): value is string => typeof value === "string";
const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const optionalString = (value: unknown): string | null => (isString(value) ? value : null);

function vec3(value: unknown): [number, number, number] | null {
  return Array.isArray(value) && value.length === 3 && value.every(isNumber)
    ? [value[0], value[1], value[2]]
    : null;
}

function labelResidues(value: unknown): LabelResidue[] {
  if (!Array.isArray(value)) return [];
  return value
    .filter((r) => isObject(r) && isString(r.chain) && isNumber(r.seq))
    .map((r) => ({ chain: r.chain as string, seq: r.seq as number }));
}

function labelAtoms(value: unknown): LabelAtom[] {
  if (!Array.isArray(value)) return [];
  return value
    .filter((a) => isObject(a) && isString(a.chain) && isNumber(a.seq) && isString(a.name))
    .map((a) => ({ chain: a.chain as string, seq: a.seq as number, name: a.name as string }));
}

function parseScene(value: unknown): ViewerScene | null {
  if (!isObject(value)) return null;
  if (value.kind === "event" && isObject(value.event) && REPLAYABLE_EVENTS.has(value.event.type as string)) {
    return { kind: "event", event: value.event as unknown as ToolEvent };
  }
  if (value.kind === "trajectory" && isString(value.job_id)) {
    return { kind: "trajectory", job_id: value.job_id, frame: isNumber(value.frame) ? value.frame : null };
  }
  if (value.kind === "dock_review" && isString(value.job_id)) {
    return {
      kind: "dock_review",
      job_id: value.job_id,
      pose_index:
        isNumber(value.pose_index) && Number.isInteger(value.pose_index) && value.pose_index >= 0
          ? value.pose_index
          : null,
    };
  }
  return null;
}

function parseCamera(value: unknown): CameraState | null {
  if (!isObject(value)) return null;
  const position = vec3(value.position);
  const target = vec3(value.target);
  const up = vec3(value.up);
  if (!position || !target || !up) return null;
  const camera: CameraState = { position, target, up };
  if (value.mode === "perspective" || value.mode === "orthographic") camera.mode = value.mode;
  for (const key of ["fov", "radius", "fog", "minNear", "minFar"] as const) {
    if (isNumber(value[key])) camera[key] = value[key] as number;
  }
  if (typeof value.clipFar === "boolean") camera.clipFar = value.clipFar;
  return camera;
}

function parsePicks(value: unknown): PicksSnapshot {
  if (!Array.isArray(value)) return [];
  const picks: PicksSnapshot = [];
  for (const entry of value) {
    if (!isObject(entry) || !isObject(entry.residue)) continue;
    const r = entry.residue;
    if (!isString(r.labelChain) || !isNumber(r.labelSeq)) continue;
    picks.push({
      residue: {
        labelChain: r.labelChain,
        labelSeq: r.labelSeq,
        authChain: isString(r.authChain) ? r.authChain : r.labelChain,
        authSeq: isNumber(r.authSeq) ? r.authSeq : r.labelSeq,
        insCode: isString(r.insCode) ? r.insCode : "",
        name: isString(r.name) ? r.name : "",
      },
      atoms: Array.isArray(entry.atoms) ? entry.atoms.filter(isString) : null,
    });
  }
  return picks;
}

function parsePicker(value: unknown): PickerSnapshot | null {
  if (!isObject(value)) return null;
  const layers = Array.isArray(value.layers)
    ? value.layers
        .filter((l): l is Record<string, unknown> => isObject(l) && isString(l.id) && isString(l.role))
        .map((l) => ({
          id: l.id as string,
          role: l.role as string,
          value: optionalString(l.value),
          layout: isObject(l.layout) ? (l.layout as unknown as PickerSnapshot["layers"][number]["layout"]) : null,
          picks: parsePicks(l.picks),
          committedRef: optionalString(l.committedRef),
        }))
    : [];
  const offered = isObject(value.offered) && isString(value.offered.label)
    ? { label: value.offered.label, residues: labelResidues(value.offered.residues), atoms: labelAtoms(value.offered.atoms) }
    : null;
  return {
    pending: parsePicks(value.pending),
    pendingRef: optionalString(value.pendingRef),
    pendingStored: value.pendingStored === true,
    layers,
    editingId: optionalString(value.editingId),
    engine: isString(value.engine) ? value.engine : "",
    offered,
  };
}

function parseView(value: unknown): ViewSnapshot | null {
  if (!isObject(value)) return null;
  const selection = isObject(value.selection)
    ? { residues: labelResidues(value.selection.residues), atoms: labelAtoms(value.selection.atoms) }
    : null;
  const paint = Array.isArray(value.paint)
    ? value.paint
        .filter((p) => isObject(p) && isNumber(p.colour))
        .map((p) => ({ residues: labelResidues(p.residues), atoms: labelAtoms(p.atoms), colour: p.colour as number }))
    : null;
  const pharm = isObject(value.pharmacophore)
    ? {
        hidden: Array.isArray(value.pharmacophore.hidden) ? value.pharmacophore.hidden.filter(isString) : [],
        active: isNumber(value.pharmacophore.active) ? value.pharmacophore.active : null,
      }
    : null;
  return {
    selection: selection && (selection.residues.length || selection.atoms.length) ? selection : null,
    picker: parsePicker(value.picker),
    paint: paint && paint.length ? paint : null,
    pharmacophore: pharm,
    camera: parseCamera(value.camera),
    ...(isString(value.molstarVersion) ? { molstarVersion: value.molstarVersion } : {}),
  };
}

function parseBadge(value: unknown): SelectionBadge | null {
  if (!isObject(value) || !isString(value.summary)) return null;
  return {
    summary: value.summary,
    atomCount: isNumber(value.atomCount) ? value.atomCount : 0,
    residueCount: isNumber(value.residueCount) ? value.residueCount : 0,
    action: isString(value.action) ? value.action : "select",
  };
}

/** A `viewer` section as far as it can be read; anything malformed is left out. */
export function parseViewerSection(value: unknown): ViewerSection {
  if (!isObject(value)) return { scene: null, label: null, selectionInfo: null, view: null };
  return {
    scene: parseScene(value.scene),
    label: optionalString(value.label),
    selectionInfo: parseBadge(value.selectionInfo),
    view: parseView(value.view),
  };
}
