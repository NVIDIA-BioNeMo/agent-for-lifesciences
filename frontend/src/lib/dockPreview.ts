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
 * Pure state machine for DockLib live pose preview and post-run ranked review.
 *
 * Keeps an append-only history buffer of uniformly sampled poses (while
 * running) or affinity-ranked poses (when reviewing a completed run). Stepping
 * or scrubbing during live streaming automatically pauses without losing
 * incoming chunks, and job completion enriches already-buffered poses with
 * their permanent pose_ref and PoseBusters status without interrupting a
 * paused user.
 */

export const DEFAULT_DOCK_STEP_MS = 2500;
export const DOCK_PACE_OPTIONS_MS = [1000, 2500, 5000] as const;

export type DockPreviewMode = 'idle' | 'live' | 'paused' | 'review';
export type DockSortOrder = 'arrival' | 'affinity';
export type DockSourceKind = 'sampled' | 'ranked';

export interface DockPoseFrame {
  seq: number;
  compound: string;
  smiles?: string | null;
  affinity_kcal_mol: number | null;
  rotatable_bonds?: number | null;
  chunk_index?: number | null;
  rank?: number | null;
  is_chunk_best?: boolean;
  pose_ref?: string | null;
  posebusters_passed?: boolean | null;
  posebusters_failed_checks?: string[];
  sdf: string;
}

export interface DockPoseEnrichment {
  pose_ref?: string | null;
  rank?: number | null;
  affinity_kcal_mol?: number | null;
  smiles?: string | null;
  posebusters_passed?: boolean | null;
  posebusters_failed_checks?: string[];
}

export interface DockPreviewState {
  jobId: string | null;
  mode: DockPreviewMode;
  source: DockSourceKind;
  jobStatus: string | null;
  receptorLoaded: boolean;
  receptorRef: string | null;
  center: [number, number, number] | null;
  boxSize: number | null;
  posesRef: string | null;
  scoresRef: string | null;
  frames: DockPoseFrame[];
  cursor: number;
  lastSeq: number;
  stepMs: number;
  sortOrder: DockSortOrder;
  reviewPlaying: boolean;
  savedRefs: Record<string, string>;
  unseenCount: number;
  error: string | null;
}

export type DockPreviewAction =
  | {
      type: 'start';
      jobId: string;
      mode: 'live' | 'review';
      source?: DockSourceKind;
      jobStatus?: string | null;
    }
  | {
      type: 'receptorLoaded';
      receptorRef: string | null;
      center?: [number, number, number] | null;
      boxSize?: number | null;
    }
  | {
      type: 'appendFrames';
      frames: DockPoseFrame[];
      cursor?: number;
      posesRef?: string | null;
      scoresRef?: string | null;
    }
  | { type: 'advance' }
  | { type: 'pause' }
  | { type: 'resumeLive' }
  | { type: 'step'; delta: number }
  | { type: 'seek'; index: number }
  | { type: 'setOrder'; sortOrder: DockSortOrder }
  | { type: 'setPace'; stepMs: number }
  | {
      type: 'enrichCompleted';
      posesRef?: string | null;
      scoresRef?: string | null;
      poseMetaByCompound: Record<string, DockPoseEnrichment>;
    }
  | {
      type: 'replaceWithRanked';
      frames: DockPoseFrame[];
      posesRef?: string | null;
      scoresRef?: string | null;
      initialCursor?: number;
    }
  | { type: 'markSaved'; compound: string; reference: string }
  | { type: 'jobUpdate'; jobId: string; status: string; error?: string | null }
  | { type: 'stop' }
  | { type: 'error'; message: string };

export const IDLE_DOCK_PREVIEW: DockPreviewState = {
  jobId: null,
  mode: 'idle',
  source: 'sampled',
  jobStatus: null,
  receptorLoaded: false,
  receptorRef: null,
  center: null,
  boxSize: null,
  posesRef: null,
  scoresRef: null,
  frames: [],
  cursor: 0,
  lastSeq: -1,
  stepMs: DEFAULT_DOCK_STEP_MS,
  sortOrder: 'arrival',
  reviewPlaying: false,
  savedRefs: {},
  unseenCount: 0,
  error: null,
};

const ACTIVE_JOB_STATUSES = new Set(['pending', 'queued_upstream', 'running']);

function clamp(n: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, n));
}

function sortDeck(frames: readonly DockPoseFrame[], order: DockSortOrder): DockPoseFrame[] {
  if (order === 'arrival') return frames as DockPoseFrame[];
  return [...frames].sort((a, b) => {
    const affA = a.affinity_kcal_mol ?? Number.POSITIVE_INFINITY;
    const affB = b.affinity_kcal_mol ?? Number.POSITIVE_INFINITY;
    if (affA !== affB) return affA - affB;
    return a.seq - b.seq;
  });
}

export function orderedFrames(state: DockPreviewState): DockPoseFrame[] {
  return sortDeck(state.frames, state.sortOrder);
}

export function currentFrame(state: DockPreviewState): DockPoseFrame | null {
  const deck = orderedFrames(state);
  if (deck.length === 0) return null;
  return deck[clamp(state.cursor, 0, deck.length - 1)] ?? null;
}

export function isDockPreviewActive(state: DockPreviewState): boolean {
  return state.mode !== 'idle' && state.jobId !== null;
}

export function isDockFollowingLive(state: DockPreviewState): boolean {
  return (state.mode === 'live' || state.mode === 'paused') && state.jobId !== null;
}

export function dockPreviewReducer(
  state: DockPreviewState,
  action: DockPreviewAction
): DockPreviewState {
  switch (action.type) {
    case 'start': {
      const source: DockSourceKind =
        action.source ?? (action.mode === 'review' ? 'ranked' : 'sampled');
      return {
        ...IDLE_DOCK_PREVIEW,
        jobId: action.jobId,
        mode: action.mode,
        source,
        sortOrder: source === 'ranked' ? 'affinity' : 'arrival',
        jobStatus: action.jobStatus ?? (action.mode === 'review' ? 'completed' : 'running'),
      };
    }

    case 'receptorLoaded':
      if (state.mode === 'idle') return state;
      return {
        ...state,
        receptorLoaded: true,
        receptorRef: action.receptorRef ?? state.receptorRef,
        center: action.center ?? state.center,
        boxSize: action.boxSize ?? state.boxSize,
      };

    case 'appendFrames': {
      if (state.mode === 'idle') return state;
      const seenSeq = new Set(state.frames.map((f) => f.seq));
      const added: DockPoseFrame[] = [];
      let nextLastSeq = state.lastSeq;
      for (const frame of action.frames) {
        if (!frame.sdf || seenSeq.has(frame.seq)) continue;
        seenSeq.add(frame.seq);
        added.push(frame);
        if (frame.seq > nextLastSeq) nextLastSeq = frame.seq;
      }
      if (typeof action.cursor === 'number' && action.cursor > nextLastSeq) {
        nextLastSeq = action.cursor;
      }
      const nextPosesRef = action.posesRef ?? state.posesRef;
      const nextScoresRef = action.scoresRef ?? state.scoresRef;
      if (added.length === 0) {
        if (
          nextLastSeq === state.lastSeq &&
          nextPosesRef === state.posesRef &&
          nextScoresRef === state.scoresRef
        ) {
          return state;
        }
        return {
          ...state,
          lastSeq: nextLastSeq,
          posesRef: nextPosesRef,
          scoresRef: nextScoresRef,
        };
      }

      const activeBefore = currentFrame(state);
      const nextFrames = [...state.frames, ...added];
      const nextDeck = sortDeck(nextFrames, state.sortOrder);

      let nextCursor = state.cursor;
      let nextUnseen = state.unseenCount;

      if (state.frames.length === 0) {
        nextCursor = 0;
        nextUnseen = 0;
      } else if (state.mode === 'paused' || state.mode === 'review') {
        // Keep the user parked on the exact same pose even if affinity order reshuffles.
        if (activeBefore) {
          const keptIdx = nextDeck.findIndex((f) => f.seq === activeBefore.seq);
          if (keptIdx >= 0) nextCursor = keptIdx;
        }
        if (state.mode === 'paused') {
          nextUnseen = state.unseenCount + added.length;
        }
      } else {
        // Live mode: keep the currently displayed pose steady so the paced timer
        // walks through newly appended frames one by one.
        if (activeBefore && state.sortOrder === 'affinity') {
          const keptIdx = nextDeck.findIndex((f) => f.seq === activeBefore.seq);
          if (keptIdx >= 0) nextCursor = keptIdx;
        }
      }

      return {
        ...state,
        frames: nextFrames,
        cursor: clamp(nextCursor, 0, Math.max(0, nextDeck.length - 1)),
        lastSeq: nextLastSeq,
        posesRef: nextPosesRef,
        scoresRef: nextScoresRef,
        unseenCount: nextUnseen,
      };
    }

    case 'advance': {
      const deck = orderedFrames(state);
      if (deck.length === 0) return state;
      if (state.mode === 'live') {
        if (state.cursor < deck.length - 1) {
          return { ...state, cursor: state.cursor + 1 };
        }
        return state;
      }
      if (state.mode === 'review' && state.reviewPlaying) {
        if (state.cursor < deck.length - 1) {
          return { ...state, cursor: state.cursor + 1 };
        }
        return { ...state, reviewPlaying: false };
      }
      return state;
    }

    case 'pause': {
      if (state.mode === 'live') {
        const deck = orderedFrames(state);
        return {
          ...state,
          mode: 'paused',
          unseenCount: Math.max(0, deck.length - 1 - state.cursor),
        };
      }
      if (state.mode === 'review' && state.reviewPlaying) {
        return { ...state, reviewPlaying: false };
      }
      return state;
    }

    case 'resumeLive': {
      const deck = orderedFrames(state);
      if (state.mode === 'review' || state.jobStatus === 'completed') {
        if (deck.length === 0) return state;
        const startCursor = state.cursor >= deck.length - 1 ? 0 : state.cursor;
        return {
          ...state,
          mode: 'review',
          cursor: startCursor,
          reviewPlaying: true,
          unseenCount: 0,
        };
      }
      if (state.mode === 'paused' || state.mode === 'live') {
        return {
          ...state,
          mode: 'live',
          cursor: Math.max(0, deck.length - 1),
          unseenCount: 0,
        };
      }
      return state;
    }

    case 'step': {
      const deck = orderedFrames(state);
      if (deck.length === 0) return state;
      const nextCursor = clamp(state.cursor + action.delta, 0, deck.length - 1);
      if (state.mode === 'live' || state.mode === 'paused') {
        return {
          ...state,
          mode: 'paused',
          cursor: nextCursor,
          unseenCount: Math.max(0, deck.length - 1 - nextCursor),
        };
      }
      if (state.mode === 'review') {
        return {
          ...state,
          cursor: nextCursor,
          reviewPlaying: false,
        };
      }
      return state;
    }

    case 'seek': {
      const deck = orderedFrames(state);
      if (deck.length === 0) return state;
      const nextCursor = clamp(action.index, 0, deck.length - 1);
      if (state.mode === 'live' || state.mode === 'paused') {
        return {
          ...state,
          mode: 'paused',
          cursor: nextCursor,
          unseenCount: Math.max(0, deck.length - 1 - nextCursor),
        };
      }
      if (state.mode === 'review') {
        return {
          ...state,
          cursor: nextCursor,
          reviewPlaying: false,
        };
      }
      return state;
    }

    case 'setOrder': {
      if (action.sortOrder === state.sortOrder) return state;
      const activeBefore = currentFrame(state);
      const nextDeck = sortDeck(state.frames, action.sortOrder);
      let nextCursor = 0;
      if (activeBefore) {
        const idx = nextDeck.findIndex((f) => f.seq === activeBefore.seq);
        if (idx >= 0) nextCursor = idx;
      }
      return {
        ...state,
        sortOrder: action.sortOrder,
        cursor: nextCursor,
      };
    }

    case 'setPace':
      return {
        ...state,
        stepMs: clamp(Math.round(action.stepMs), 500, 15000),
      };

    case 'enrichCompleted': {
      if (state.mode === 'idle') return state;
      const metaMap = action.poseMetaByCompound || {};
      const enriched = state.frames.map((frame) => {
        const extra = metaMap[frame.compound];
        if (!extra) return frame;
        return {
          ...frame,
          pose_ref: extra.pose_ref ?? frame.pose_ref,
          rank: extra.rank ?? frame.rank,
          smiles: extra.smiles ?? frame.smiles,
          affinity_kcal_mol: extra.affinity_kcal_mol ?? frame.affinity_kcal_mol,
          posebusters_passed:
            extra.posebusters_passed !== undefined
              ? extra.posebusters_passed
              : frame.posebusters_passed,
          posebusters_failed_checks:
            extra.posebusters_failed_checks ?? frame.posebusters_failed_checks,
        };
      });
      // Preserve the paused user's exact pose; if streaming live, hold on the
      // current pose in review mode so the user can inspect or open top ranked.
      const nextMode: DockPreviewMode = state.mode === 'live' ? 'review' : state.mode;
      return {
        ...state,
        frames: enriched,
        jobStatus: 'completed',
        mode: nextMode,
        reviewPlaying: false,
        unseenCount: 0,
        posesRef: action.posesRef ?? state.posesRef,
        scoresRef: action.scoresRef ?? state.scoresRef,
      };
    }

    case 'replaceWithRanked': {
      if (state.mode === 'idle') return state;
      const clean = action.frames.filter((f) => Boolean(f.sdf));
      const initial = clamp(action.initialCursor ?? 0, 0, Math.max(0, clean.length - 1));
      return {
        ...state,
        mode: 'review',
        source: 'ranked',
        jobStatus: 'completed',
        sortOrder: 'affinity',
        frames: clean,
        cursor: initial,
        lastSeq: clean.length > 0 ? clean[clean.length - 1].seq : -1,
        reviewPlaying: false,
        unseenCount: 0,
        posesRef: action.posesRef ?? state.posesRef,
        scoresRef: action.scoresRef ?? state.scoresRef,
        error: null,
      };
    }

    case 'markSaved':
      if (!action.compound || !action.reference) return state;
      return {
        ...state,
        savedRefs: {
          ...state.savedRefs,
          [action.compound]: action.reference,
        },
      };

    case 'jobUpdate': {
      if (state.mode === 'idle' || action.jobId !== state.jobId) return state;
      if (ACTIVE_JOB_STATUSES.has(action.status)) {
        return state.jobStatus === action.status
          ? state
          : { ...state, jobStatus: action.status };
      }
      if (action.status === 'completed') {
        return { ...state, jobStatus: 'completed' };
      }
      return {
        ...state,
        jobStatus: action.status,
        mode: state.frames.length > 0 ? 'paused' : state.mode,
        reviewPlaying: false,
        error: action.error || `The job ${action.status}.`,
      };
    }

    case 'stop':
      return IDLE_DOCK_PREVIEW;

    case 'error':
      if (state.mode === 'idle') return state;
      return { ...state, error: action.message, reviewPlaying: false };
  }
}
