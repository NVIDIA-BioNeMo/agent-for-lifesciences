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

import { useCallback, useRef, useState, useMemo, useEffect, useReducer } from "react";
import { Group, Panel, Separator, useDefaultLayout } from "react-resizable-panels";
import Chat, { ToolEvent, ChatRef, AvailableArtifact, StorageUpdateArtifact, ModelInfo } from "./components/Chat";
import MolstarViewer, { MolstarViewerRef } from "./components/MolstarViewer";
import StorageStrip, { Artifact } from "./components/StorageStrip";
import TaskStrip from "./components/TaskStrip";
import {
  anyActive,
  chipLabel,
  clickAction,
  frameTiming,
  trajectoryFormat,
  type BackgroundJob,
  type FrameTiming,
} from "./lib/tasks";
import {
  IDLE,
  LIVE_POLL_MS,
  autoFollowCandidate,
  isNewFrame,
  liveReducer,
  parseFrameStamp,
  type LiveState,
} from "./lib/livePeek";
import type { FrameStepper } from "./lib/molstar/stepper";
import type { PharmacophoreScene } from "./lib/molstar/pharmacophore";
import type { DensityScene } from "./lib/molstar/density";
import {
  DEFAULT_DOWNLOAD_CONFIG,
  DEFAULT_UPLOAD_CONFIG,
  artifactFileUrl,
  triggerBrowserDownload,
  type DownloadConfig,
  type UploadConfig,
} from "./lib/files";
import {
  IDLE_DOCK_PREVIEW,
  currentFrame,
  dockPreviewReducer,
  isDockFollowingLive,
  isDockPreviewActive,
  type DockPoseEnrichment,
  type DockPoseFrame,
  type DockPreviewState,
} from "./lib/dockPreview";
import type { DockPoseMeta } from "./lib/molstar/dockLive";
import JobOverlay from "./components/JobOverlay";
import DockOverlay from "./components/DockOverlay";
import PlaybackBar from "./components/PlaybackBar";
import DockPlaybackBar from "./components/DockPlaybackBar";
import TrainingMode from "./components/TrainingMode";
import ToolManagerPanel, { type StateStatus } from "./components/ToolManagerPanel";
import AddExtensionModal from "./components/AddExtensionModal";
import FeedbackModal from "./components/FeedbackModal";
import { createSession } from "./session";
import {
  loadState,
  saveState,
  type ViewerScene,
  type ViewerSection,
} from "./lib/sessionState";
import type { ViewerStateInfo } from "./lib/molstar/types";
import { serializeAtoms } from "./lib/molstar/selectionPayload";
import { parseHexColour } from "./lib/molstar/residues";
import {
  describeError,
  parseMolQL,
  postMolQLFailure,
} from "./lib/molstar/molqlErrors";

/**
 * Generate a UUID v4, with fallback for older browsers that don't support crypto.randomUUID()
 */
/**
 * Offer the atoms a MolQL query matched as something the user can take as a
 * pick ("Use as…"). Polymer atoms only: only those can play a role.
 */
function offerQueryResult(
  viewer: MolstarViewerRef,
  expression: Parameters<MolstarViewerRef["getAtoms"]>[0],
  name: string | undefined
): void {
  const atoms = viewer
    .getAtoms(expression)
    .filter((a) => a.residue.seqNumber > 0)
    .map((a) => ({ chain: a.residue.chainId, seq: a.residue.seqNumber, name: a.name }));
  viewer.offerSelection(name || "Assistant's query", [], atoms);
}

/** How often the Task strip refreshes while a background job is unfinished. */
const JOB_POLL_INTERVAL_MS = 5000;

/**
 * Fetch JSON, retrying transient failures.
 *
 * A single attempt is not enough for startup data: the dev backend runs under
 * uvicorn --reload and is briefly unreachable after any edit, so a page load
 * that lands in that window would otherwise leave the app permanently missing
 * whatever the call was for. Also treats a non-2xx as an error rather than
 * handing an HTML error page to res.json().
 */
async function fetchJsonWithRetry<T>(
  url: string,
  { attempts = 4, baseDelayMs = 400 }: { attempts?: number; baseDelayMs?: number } = {},
): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt < attempts; attempt++) {
    try {
      const res = await fetch(url);
      if (!res.ok) {
        throw new Error(`${url} responded ${res.status}`);
      }
      return (await res.json()) as T;
    } catch (error) {
      lastError = error;
      if (attempt < attempts - 1) {
        await new Promise((resolve) => setTimeout(resolve, baseDelayMs * 2 ** attempt));
      }
    }
  }
  throw lastError;
}

const PROVIDER_LABELS: Record<string, string> = {
  openai_compat: "NVIDIA",
  anthropic: "Anthropic",
  openai: "OpenAI",
};

/** Models grouped by provider, groups in the order the backend lists them. */
function groupModelsByProvider(models: ModelInfo[]): [string, ModelInfo[]][] {
  const groups = new Map<string, ModelInfo[]>();
  for (const m of models) {
    const provider = m.provider ?? "openai_compat";
    groups.set(provider, [...(groups.get(provider) ?? []), m]);
  }
  return [...groups.entries()];
}

function modelProviderCount(models: ModelInfo[]): number {
  return new Set(models.map((m) => m.provider ?? "openai_compat")).size;
}

// Selection info for display in viewer panel
interface SelectionDisplayInfo {
  summary: string;
  atomCount: number;
  residueCount: number;
  action: string;
}

function App() {
  // Check if we're in training mode based on URL path
  const isTrainingMode = window.location.pathname.startsWith("/training");

  // If in training mode, render the training UI
  if (isTrainingMode) {
    return <TrainingMode />;
  }

  // Otherwise render normal Aevom UI
  return <MainApp />;
}

// Hamburger menu icon for tool panel toggle
const HamburgerIcon = () => (
  <svg
    width="20"
    height="20"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="2"
    strokeLinecap="round"
    strokeLinejoin="round"
  >
    <line x1="3" y1="12" x2="21" y2="12"></line>
    <line x1="3" y1="6" x2="21" y2="6"></line>
    <line x1="3" y1="18" x2="21" y2="18"></line>
  </svg>
);

function MainApp() {
  const viewerRef = useRef<MolstarViewerRef>(null);
  const chatRef = useRef<ChatRef>(null);
  const eventChainRef = useRef<Promise<void>>(Promise.resolve());
  const [currentLabel, setCurrentLabel] = useState<string | null>(null);
  const [isLoadingMolecule, setIsLoadingMolecule] = useState(false);
  const [moleculeError, setMoleculeError] = useState<string | null>(null);
  const [queryInfo, setQueryInfo] = useState<string | null>(null);
  const [selectionInfo, setSelectionInfo] =
    useState<SelectionDisplayInfo | null>(null);
  const [storageAccessEnabled, setStorageAccessEnabled] = useState(true);
  // Defaults to false, unlike storageAccessEnabled: an optimistic true would
  // flash a Feedback button into deployments that have the feature switched off.
  const [feedbackEnabled, setFeedbackEnabled] = useState(false);
  const [httpRequestToolEnabled, setHttpRequestToolEnabled] = useState(false);
  const [stateFilesEnabled, setStateFilesEnabled] = useState(false);
  const [feedbackModalOpen, setFeedbackModalOpen] = useState(false);
  // The backend re-validates every upload, so the defaults are safe until
  // /api/info replaces them with the deployment's own limits.
  const [uploadConfig, setUploadConfig] = useState<UploadConfig>(DEFAULT_UPLOAD_CONFIG);
  // Empty until /api/info says what the download route serves, so the storage
  // strip never offers a button the backend would refuse.
  const [downloadConfig, setDownloadConfig] = useState<DownloadConfig>(DEFAULT_DOWNLOAD_CONFIG);

  // Model selection state
  const [availableModels, setAvailableModels] = useState<ModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [modelsFailed, setModelsFailed] = useState(false);
  const [activeModel, setActiveModel] = useState<string>("");

  // Resizable panel layout persistence
  const { defaultLayout, onLayoutChanged } = useDefaultLayout({
    id: "aevom-main-layout",
  });

  // Tool manager panel state
  const [toolPanelOpen, setToolPanelOpen] = useState(false);
  const [addServerModalOpen, setAddServerModalOpen] = useState(false);
  const [toolPanelRefreshKey, setToolPanelRefreshKey] = useState(0);

  // Session state: UUID from the backend, bound to this browser's owner cookie.
  // Created fresh on every page load so refresh = clean slate.
  const [sessionId, setSessionId] = useState<string>("");
  const [sessionCopyFeedback, setSessionCopyFeedback] = useState<string | null>(null);

  const copySessionId = useCallback(() => {
    if (!sessionId) return;
    navigator.clipboard.writeText(sessionId).then(
      () => {
        setSessionCopyFeedback("Copied");
        setTimeout(() => setSessionCopyFeedback(null), 2000);
      },
      () => setSessionCopyFeedback("Copy failed"),
    );
  }, [sessionId]);

  // Create session on mount. There is no local fallback: a session the backend
  // did not mint is not bound to this browser's owner cookie, so every
  // session-scoped endpoint would reject it.
  useEffect(() => {
    createSession()
      .then(setSessionId)
      .catch((err) => console.error("Failed to create session:", err));
  }, []);

  // Fetch app info and available models on mount
  const loadModels = useCallback(async () => {
    try {
      const data = await fetchJsonWithRetry<{
        models?: ModelInfo[];
        default?: string;
      }>("/api/models");
      setAvailableModels(data.models || []);
      setModelsFailed(false);
      const defaultModel = data.default || data.models?.[0]?.id || "";
      setSelectedModel((current) => current || defaultModel);
      setActiveModel((current) => current || defaultModel);
    } catch (err) {
      console.error("Failed to fetch models:", err);
      setModelsFailed(true);
    }
  }, []);

  useEffect(() => {
    fetchJsonWithRetry<{
      features?: Record<string, boolean>;
      upload?: UploadConfig;
      download?: DownloadConfig;
    }>("/api/info")
      .then((data) => {
        if (data.upload) {
          setUploadConfig(data.upload);
        }
        if (data.download) {
          setDownloadConfig(data.download);
        }
        if (data.features?.storage_access_api === false) {
          setStorageAccessEnabled(false);
        }
        if (data.features?.feedback_email === true) {
          setFeedbackEnabled(true);
        }
        if (data.features?.http_request_tool === true) {
          setHttpRequestToolEnabled(true);
        }
        if (data.features?.state_files === true) {
          setStateFilesEnabled(true);
        }
      })
      .catch((err) => console.error("Failed to fetch app info:", err));

    loadModels();
  }, [loadModels]);

  // Recover the model list if it was lost while the tab was hidden or the
  // backend was restarting. Without this the only cure is a manual reload.
  useEffect(() => {
    if (availableModels.length > 0) return;
    const retry = () => {
      if (document.visibilityState === "visible") loadModels();
    };
    window.addEventListener("focus", retry);
    document.addEventListener("visibilitychange", retry);
    return () => {
      window.removeEventListener("focus", retry);
      document.removeEventListener("visibilitychange", retry);
    };
  }, [availableModels.length, loadModels]);

  // Storage artifacts state
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [artifactsLoading, setArtifactsLoading] = useState(true);
  const [storageRefreshTrigger, setStorageRefreshTrigger] = useState(0);

  // Fetch artifacts when refresh trigger changes
  useEffect(() => {
    if (!sessionId) return;
    const fetchArtifacts = async () => {
      try {
        const url = `/api/storage/artifacts?session_id=${encodeURIComponent(sessionId)}`;
        const response = await fetch(url);
        if (response.ok) {
          const data = await response.json();
          setArtifacts(data.artifacts || []);
        }
      } catch (error) {
        console.error("Failed to fetch artifacts:", error);
      } finally {
        setArtifactsLoading(false);
      }
    };
    fetchArtifacts();
  }, [sessionId, storageRefreshTrigger]);

  // Convert artifacts to format expected by Chat's autocomplete
  const availableArtifacts: AvailableArtifact[] = useMemo(
    () =>
      artifacts.map((a) => ({
        reference: a.reference,
        data_type: a.data_type,
        metadata: a.metadata,
      })),
    [artifacts]
  );

  // Handler for injecting a reference from the storage strip
  const handleInjectRef = useCallback((reference: string) => {
    chatRef.current?.insertBubble(reference);
  }, []);

  // Handler for the storage strip's per-entry download button
  const handleDownloadArtifact = useCallback(
    (artifact: Artifact) => {
      if (!sessionId) return;
      triggerBrowserDownload(artifactFileUrl(artifact.reference, sessionId));
    },
    [sessionId]
  );

  // Background jobs (Task strip). While any job is unfinished the strip follows
  // a server-sent event stream, or polls every few seconds (tab visible only)
  // if the stream dropped; refreshed at once when a tool call reports a job id.
  // Jobs finishing also stores artifacts, so a finished job refreshes the
  // storage strip too.
  const [jobs, setJobs] = useState<BackgroundJob[]>([]);
  const [jobsRefreshTrigger, setJobsRefreshTrigger] = useState(0);
  const [jobStreamDown, setJobStreamDown] = useState(false);
  const jobsRef = useRef<BackgroundJob[]>([]);
  // For following a running MD job without a click (autoFollowCandidate): when
  // each job was first seen, the jobs already followed that way, and when the
  // user or the agent last chose what the viewer shows.
  const jobFirstSeenRef = useRef(new Map<string, number>());
  const autoFollowedRef = useRef(new Set<string>());
  const viewerClaimedAtRef = useRef(0);
  const claimViewer = useCallback(() => {
    viewerClaimedAtRef.current = Date.now();
  }, []);

  const applyJobs = useCallback((next: BackgroundJob[]) => {
    const previous = jobsRef.current;
    const now = Date.now();
    for (const job of next) {
      if (!jobFirstSeenRef.current.has(job.id)) jobFirstSeenRef.current.set(job.id, now);
    }
    const finishedNow = next.some(
      (job) => job.status === "completed" && previous.some((p) => p.id === job.id && p.status !== "completed")
    );
    jobsRef.current = next;
    setJobs(next);
    if (finishedNow) setStorageRefreshTrigger((t) => t + 1);
  }, []);

  const fetchJobs = useCallback(async () => {
    if (!sessionId) return;
    try {
      const response = await fetch(`/api/jobs?session_id=${encodeURIComponent(sessionId)}`);
      if (!response.ok) return;
      applyJobs(((await response.json()) as { jobs?: BackgroundJob[] }).jobs || []);
    } catch (error) {
      console.error("Failed to fetch jobs:", error);
    }
  }, [sessionId, applyJobs]);

  useEffect(() => {
    fetchJobs();
  }, [fetchJobs, jobsRefreshTrigger]);

  useEffect(() => setJobStreamDown(false), [sessionId]);

  const jobsActive = anyActive(jobs);
  const pollJobs = jobsActive && (jobStreamDown || typeof EventSource === "undefined");

  useEffect(() => {
    if (!sessionId || !jobsActive || pollJobs) return;
    const stream = new EventSource(`/api/jobs/stream?session_id=${encodeURIComponent(sessionId)}`);
    stream.addEventListener("jobs", (event) => {
      try {
        applyJobs(((JSON.parse((event as MessageEvent).data) as { jobs?: BackgroundJob[] }).jobs) || []);
      } catch (error) {
        console.error("Bad job stream event:", error);
      }
    });
    stream.onerror = () => {
      stream.close();
      setJobStreamDown(true);
    };
    return () => stream.close();
  }, [sessionId, jobsActive, pollJobs, applyJobs]);

  useEffect(() => {
    if (!sessionId || !pollJobs) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") fetchJobs();
    }, JOB_POLL_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [sessionId, pollJobs, fetchJobs]);

  const handleToolCallEnd = useCallback((end: { job_id?: string | null }) => {
    if (!end.job_id) return;
    // A new job is a good moment to try the stream again after it dropped.
    setJobStreamDown(false);
    setJobsRefreshTrigger((t) => t + 1);
  }, []);

  // Handler for when chat response completes - refresh storage strip
  const handleResponseComplete = useCallback(() => {
    setStorageRefreshTrigger((prev) => prev + 1);
    setJobsRefreshTrigger((prev) => prev + 1);
  }, []);

  const handleUploaded = useCallback(() => {
    setStorageRefreshTrigger((prev) => prev + 1);
  }, []);

  // Handler for real-time storage updates between tool calls
  const handleStorageUpdate = useCallback((newArtifacts: StorageUpdateArtifact[]) => {
    // Convert StorageUpdateArtifact to Artifact format and update state
    setArtifacts(newArtifacts.map(a => ({
      reference: a.reference,
      data_type: a.data_type,
      description: a.description ?? null,
      metadata: a.metadata ?? {},
      created_at: a.created_at ?? null,
    })));
    setArtifactsLoading(false);
  }, []);

  // Handler for when MCP server is added - refresh tool panel
  const handleServerAdded = useCallback(() => {
    setToolPanelRefreshKey((prev) => prev + 1);
  }, []);

  // What the viewer loaded last, so a saved state can load it again.
  const sceneRef = useRef<ViewerScene | null>(null);

  /** Clear everything shown for the current session, before switching to another. */
  const resetWorkspace = useCallback(() => {
    viewerRef.current?.clear();
    sceneRef.current = null;
    dispatchLive({ type: "stop" });
    dispatchDockPreview({ type: "stop" });
    lastRenderedDockPoseRef.current = null;
    setArtifacts([]);
    jobsRef.current = [];
    setJobs([]);
    jobFirstSeenRef.current.clear();
    autoFollowedRef.current.clear();
    viewerClaimedAtRef.current = 0;
    setArtifactsLoading(false);
    setCurrentLabel(null);
    setMoleculeError(null);
    setQueryInfo(null);
    setSelectionInfo(null);
    sessionStorage.removeItem("aevom_session_id");
  }, []);

  // Reset all state when the user sends a message with a different model.
  // Before the first message there is no conversation to keep apart, and the
  // session may already hold uploads the message refers to, so it is kept.
  const resetForModelSwitch = useCallback(async (
    newModelId: string,
    keepSession: boolean,
  ): Promise<string> => {
    setActiveModel(newModelId);
    if (keepSession && sessionId) return sessionId;
    resetWorkspace();
    const newSessionId = await createSession();
    setSessionId(newSessionId);
    return newSessionId;
  }, [sessionId, resetWorkspace]);

  // Get current viewer state for sending with chat requests
  const getViewerState = useCallback((): ViewerStateInfo => {
    if (!viewerRef.current) {
      return {
        isEmpty: true,
        structures: [],
        hasSelection: false,
        selectionInfo: null,
      };
    }
    return viewerRef.current.getState();
  }, []);

  // Store residues the user picked by hand as a selection before each message,
  // so the agent sees them in this turn. The session may differ from React
  // state right after a model switch, so the one Chat is sending in wins.
  const commitPicks = useCallback(
    async (sendSessionId: string | undefined) =>
      viewerRef.current?.commitPicks(sendSessionId ?? sessionId) ?? [],
    [sessionId],
  );

  // Live peek of a running job, DockLib live/ranked pose review, and MD trajectory playback.
  const [live, dispatchLive] = useReducer(liveReducer, IDLE);
  const liveRef = useRef<LiveState>(IDLE);
  liveRef.current = live;
  const [dockPreview, dispatchDockPreview] = useReducer(dockPreviewReducer, IDLE_DOCK_PREVIEW);
  const dockPreviewRef = useRef<DockPreviewState>(IDLE_DOCK_PREVIEW);
  dockPreviewRef.current = dockPreview;
  const lastRenderedDockPoseRef = useRef<{ jobId: string; seq: number; compound: string } | null>(null);
  const [savingDockCompound, setSavingDockCompound] = useState<string | null>(null);
  const [stepper, setStepper] = useState<FrameStepper | null>(null);
  const [playbackTiming, setPlaybackTiming] = useState<FrameTiming | null>(null);
  const [downloadText, setDownloadText] = useState<string | null>(null);
  const openTaskRef = useRef<
    (job: BackgroundJob, action?: "peek" | "play", options?: { initialCursor?: number }) => Promise<void>
  >(async () => {});

  const processToolEvent = useCallback(
    async (event: ToolEvent, options?: { allowMissingMaps?: boolean }) => {
    if (event.type === "visualize_trajectory" && event.job_id) {
      claimViewer();
      let job = jobsRef.current.find((j) => j.id === event.job_id);
      if (!job) {
        const response = await fetch(`/api/jobs?session_id=${encodeURIComponent(sessionId)}`);
        const listed = response.ok ? ((await response.json()) as { jobs?: BackgroundJob[] }).jobs || [] : [];
        job = listed.find((j) => j.id === event.job_id);
      }
      if (job) await openTaskRef.current(job, event.mode === "live" ? "peek" : "play");
      return;
    }
    // A file the agent sent to the browser. Shows nothing, so a live view stays.
    if (event.type === "download_artifact" && event.reference) {
      const downloadSession = event.session_id || sessionId;
      if (downloadSession) {
        triggerBrowserDownload(
          artifactFileUrl(event.reference, downloadSession, event.stem),
          event.filename
        );
      }
      return;
    }
    // Anything else the agent shows replaces a live view, and keeps a new job from taking over.
    claimViewer();
    dispatchLive({ type: "stop" });
    dispatchDockPreview({ type: "stop" });
    lastRenderedDockPoseRef.current = null;
    // Handle SDF 3D visualization tool events (small molecules)
    if (event.type === "visualize_3d" && event.sdf) {
      setCurrentLabel(event.label || "Molecule");
      setIsLoadingMolecule(true);
      setMoleculeError(null);
      setQueryInfo(null);

      try {
        await viewerRef.current?.loadSdf(event.sdf, event.label);
        sceneRef.current = { kind: "event", event };
      } catch (err) {
        console.error("Failed to load molecule:", err);
        setMoleculeError(
          err instanceof Error ? err.message : "Failed to load molecule"
        );
      } finally {
        setIsLoadingMolecule(false);
      }
    }

    // Handle PDB 3D visualization tool events (protein structures)
    if (event.type === "visualize_pdb" && event.pdb) {
      setCurrentLabel(event.label || "Protein Structure");
      setIsLoadingMolecule(true);
      setMoleculeError(null);
      setQueryInfo(null);

      try {
        await viewerRef.current?.loadPdb(
          event.pdb,
          event.label,
          event.format,
          event.roles ?? null,
          event.pdb_ref ?? null
        );
        sceneRef.current = { kind: "event", event };
      } catch (err) {
        console.error("Failed to load protein structure:", err);
        setMoleculeError(
          err instanceof Error
            ? err.message
            : "Failed to load protein structure"
        );
      } finally {
        setIsLoadingMolecule(false);
      }
    }

    // A pharmacophore: receptor, posed ligands and the model drawn over them.
    if (event.type === "visualize_pharmacophore" && event.receptor && event.features) {
      setCurrentLabel(event.label || "Pharmacophore");
      setIsLoadingMolecule(true);
      setMoleculeError(null);
      setQueryInfo(null);

      try {
        await viewerRef.current?.loadPharmacophore(event as unknown as PharmacophoreScene);
        sceneRef.current = { kind: "event", event };
      } catch (err) {
        console.error("Failed to load pharmacophore:", err);
        setMoleculeError(
          err instanceof Error ? err.message : "Failed to load pharmacophore"
        );
      } finally {
        setIsLoadingMolecule(false);
      }
    }

    // Electron density or GIST volumetric maps + optional aligned paralog overlays.
    if (event.type === "visualize_density" && event.receptor) {
      setCurrentLabel(event.label || "Volumetric Density");
      setIsLoadingMolecule(true);
      setMoleculeError(null);
      setQueryInfo(null);

      try {
        const result = await viewerRef.current?.loadDensityScene(
          event as unknown as DensityScene,
          sessionId,
          options?.allowMissingMaps ? { allowMissingMaps: true } : undefined
        );
        sceneRef.current = { kind: "event", event };
        if (result && result.failedMaps.length > 0) {
          const summary = result.failedMaps
            .map((m) => `${m.label || m.ref} (${m.error})`)
            .join("; ");
          const warning = `Receptor loaded, but volumetric map could not be fetched: ${summary}`;
          console.warn(warning);
          setMoleculeError(warning);
          setStateStatus((prev) =>
            prev
              ? {
                  ...prev,
                  kind: "warning",
                  details: [...(prev.details ?? []), warning],
                }
              : { kind: "warning", text: warning }
          );
        }
      } catch (err) {
        console.error("Failed to load density scene:", err);
        setMoleculeError(
          err instanceof Error ? err.message : "Failed to load density map"
        );
      } finally {
        setIsLoadingMolecule(false);
      }
    }

    // Show a selection the agent made (or the user did) by residue number.
    // Residues with only some atoms chosen arrive as `atoms`, so the viewer
    // does not light up atoms nobody picked.
    if (event.type === "show_selection" && (event.residues || event.atoms)) {
      const viewer = viewerRef.current;
      if (!viewer) return;
      // Residue numbers only mean something in the structure they came from.
      // When the event names one and a different one is loaded, show nothing:
      // highlighting them here would light up unrelated residues that happen
      // to share those numbers.
      const loaded = viewer.getLoadedRef();
      if (event.pdb_ref && loaded && loaded !== event.pdb_ref) {
        console.warn(
          `Not showing a selection of ${event.pdb_ref}: the viewer has ${loaded} loaded.`
        );
        return;
      }
      const residues = event.residues ?? [];
      const atoms = event.atoms ?? [];
      const colour = parseHexColour(event.colour);
      const found = viewer.showAtoms(residues, atoms, { focus: event.focus !== false });
      if (colour !== null && (found.residues > 0 || found.atoms > 0)) {
        await viewer.paintLayers([{ residues, atoms, colour }]);
      }
      if (found.residues > 0 || found.atoms > 0) {
        // PickSet only tracks polymer label-addressed entries; non-polymer/water
        // author-addressed entries stay highlighted in Mol* without polluting PickSet.
        const polymerResidues = residues.filter((r) => r.numbering !== "auth");
        const polymerAtoms = atoms.filter((a) => a.numbering !== "auth");
        if (polymerResidues.length > 0 || polymerAtoms.length > 0) {
          viewer.offerSelection(
            event.selection_ref || "Assistant's selection",
            polymerResidues,
            polymerAtoms
          );
        }
      }
      if (found.residues < residues.length || found.atoms < atoms.length) {
        console.warn(
          `show_selection ${event.selection_ref}: ${found.residues}/${residues.length} residues and ` +
            `${found.atoms}/${atoms.length} atoms are in the loaded structure`
        );
      }
      setQueryInfo(null);
    }

    // Handle structure query tool events (MolQL queries)
    if (event.type === "structure_query" && event.query?.molql) {
      // Use session_id from the event (matches the graph context) to avoid
      // mismatch when React state has a stale/new session after hot-reload.
      const postSid = event.session_id || sessionId;
      const selectionUrl = postSid
        ? `/api/selection?session_id=${encodeURIComponent(postSid)}`
        : "/api/selection";
      const molql = event.query.molql;
      const queryId = event.query_id;
      const queryAction = event.query.action || "select";

      // Any failure must still POST: the backend waits on this POST and, with
      // none, tells the model the viewer is not answering. The message says why
      // the query failed so the model can fix its syntax instead of guessing.
      const reportFailure = (detail: string) => {
        setQueryInfo("Error: Failed to execute query");
        if (queryId) {
          void postMolQLFailure(selectionUrl, queryId, molql, queryAction, detail);
        }
      };

      try {
        const parsed = parseMolQL(molql);
        if (parsed.error !== undefined) {
          console.error("Failed to parse MolQL expression:", molql);
          setQueryInfo("Error: Invalid MolQL expression");
          if (queryId) {
            void postMolQLFailure(selectionUrl, queryId, molql, queryAction, parsed.error);
          }
          return;
        }
        const expression = parsed.expression;

        const action = queryAction;
        const viewer = viewerRef.current;
        if (!viewer) return;

        // Always execute: select + focus
        // This unified behavior ensures:
        // 1. Selection is created for downstream analysis (python_execute)
        // 2. Camera focuses on selection for user visibility
        // 3. Selection info is POSTed back to backend for LLM context
        await viewer.select(expression);
        await viewer.focusOn(expression);
        offerQueryResult(viewer, expression, event.query.name);

        // POST selection data to backend for agent access
        // This enables the agent to analyze the selection with python_execute
        if (event.query_id) {
          try {
            const queryResult = viewer.query(expression);
            const atoms = viewer.getAtoms(expression);
            
            // Limit atoms to prevent oversized payloads (max 10,000 atoms)
            const MAX_ATOMS = 10000;
            const atomsToSend = atoms.slice(0, MAX_ATOMS);
            
            const atomCount = queryResult?.atomCount || atoms.length;
            const residueCount = queryResult?.residueCount || 0;
            const summary = queryResult?.summary || `Selected ${atoms.length} atoms`;
            
            const selectionData = {
              query_id: event.query_id,
              molql: event.query.molql,
              action: action,
              atoms: serializeAtoms(atomsToSend),
              atom_count: atomCount,
              residue_count: residueCount,
              summary: summary,
              ...(event.query.name ? { name: event.query.name } : {}),
            };

            // Update UI to show selection is active
            setSelectionInfo({
              summary: summary,
              atomCount: atomCount,
              residueCount: residueCount,
              action: action,
            });

            // POST to backend asynchronously (don't await - fire and forget for speed)
            fetch(selectionUrl, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(selectionData),
            }).then(response => {
              if (response.ok) {
                console.log(`Selection data posted for query ${event.query_id}: ${atomsToSend.length} atoms`);
              } else {
                console.error(`Failed to post selection data: ${response.status}`);
              }
            }).catch(err => {
              console.error("Error posting selection data:", err);
            });
            
            if (atoms.length > MAX_ATOMS) {
              console.warn(`Selection truncated: ${atoms.length} atoms -> ${MAX_ATOMS} atoms`);
            }
          } catch (err) {
            console.error("Failed to extract/post selection data:", err);
            reportFailure(describeError(err));
          }
        }

        console.log(
          `MolQL query executed: ${event.query.molql.substring(
            0,
            50
          )}..., action: ${action}`
        );
      } catch (err) {
        // An expression that parses but does not compile (e.g. an unimplemented
        // symbol such as `in`) throws from viewer.select before any POST.
        console.error("Failed to execute MolQL query:", err);
        reportFailure(describeError(err));
      }
    }
  }, [sessionId, claimViewer]);

  const handleToolEvent = useCallback(
    (event: ToolEvent) => {
      eventChainRef.current = eventChainRef.current
        .then(() => processToolEvent(event))
        .catch((err) => console.error("Tool event processing error:", err));
    },
    [processToolEvent],
  );

  // Task strip click: play a finished job's trajectory, or show a running
  // job's latest frame once. Queued behind any viewer work already in flight.
  const fetchBytes = useCallback(async (url: string, what: string): Promise<Uint8Array> => {
    const response = await fetch(url);
    if (!response.ok || !response.body) throw new Error(`The job's ${what} is not available`);
    const total = Number(response.headers.get("Content-Length")) || 0;
    const reader = response.body.getReader();
    const parts: Uint8Array[] = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      received += value.length;
      if (total > 4 * 2 ** 20) {
        setDownloadText(`Loading ${what} ${(received / 2 ** 20).toFixed(0)} / ${(total / 2 ** 20).toFixed(0)} MB`);
      }
    }
    const bytes = new Uint8Array(received);
    let offset = 0;
    for (const part of parts) {
      bytes.set(part, offset);
      offset += part.length;
    }
    return bytes;
  }, []);

  /** Fetch and show a live job's latest frame, if it is a newer instant than the one on screen. */
  const refreshLiveFrame = useCallback(
    async (job: BackgroundJob) => {
      if (!viewerRef.current || liveRef.current.jobId !== job.id || liveRef.current.status !== "live") return;
      const response = await fetch(`/api/jobs/${job.id}/latest-frame?session_id=${encodeURIComponent(sessionId)}`);
      if (!response.ok) return; // no frame yet: try again on the next poll
      const pdb = await response.text();
      const stamp = parseFrameStamp(pdb);
      if (!isNewFrame(liveRef.current, stamp?.simulatedPs ?? null)) return;
      await viewerRef.current.loadLiveFrame(pdb, `${chipLabel(job)} ${job.id.slice(0, 8)} (live)`);
      dispatchLive({ type: "frame", simulatedPs: stamp?.simulatedPs ?? null });
    },
    [sessionId],
  );

  const fetchDockPreview = useCallback(
    async (
      jobId: string,
      opts: { after?: number; includeReceptor?: boolean; mode?: "live" | "ranked"; limit?: number } = {}
    ): Promise<{
      status: string;
      receptor_ref?: string | null;
      receptor_pdb?: string | null;
      center?: [number, number, number] | null;
      box_size?: number | null;
      frames?: DockPoseFrame[];
      cursor?: number;
      poses_ref?: string | null;
      scores_ref?: string | null;
      pose_meta_by_compound?: Record<string, DockPoseEnrichment>;
    } | null> => {
      if (!sessionId) return null;
      const params = new URLSearchParams({
        session_id: sessionId,
        after: String(opts.after ?? -1),
        include_receptor: opts.includeReceptor ? "true" : "false",
        mode: opts.mode ?? "live",
        limit: String(opts.limit ?? 100),
      });
      const response = await fetch(`/api/jobs/${jobId}/dock-preview?${params.toString()}`);
      if (!response.ok) return null;
      return response.json();
    },
    [sessionId],
  );

  // Task strip click (or the agent): follow a running job live, or play/review a
  // finished one. Queued behind any viewer work already in flight.
  const openTask = useCallback(
    async (
      job: BackgroundJob,
      forced?: "peek" | "play",
      options?: { initialCursor?: number }
    ) => {
      const action = forced ?? clickAction(job);
      if (action === "none" || !viewerRef.current) return;
      const query = `session_id=${encodeURIComponent(sessionId)}`;
      const label = `${chipLabel(job)} ${job.id.slice(0, 8)}${action === "peek" ? " (live)" : ""}`;
      setCurrentLabel(label);
      setMoleculeError(null);
      setQueryInfo(null);

      if (job.job_type === "DockLib") {
        dispatchLive({ type: "stop" });
        lastRenderedDockPoseRef.current = null;
        const reviewMode = action === "play";
        sceneRef.current = reviewMode
          ? { kind: "dock_review", job_id: job.id, pose_index: options?.initialCursor ?? 0 }
          : null;
        dispatchDockPreview({
          type: "start",
          jobId: job.id,
          mode: reviewMode ? "review" : "live",
          source: reviewMode ? "ranked" : "sampled",
          jobStatus: job.status,
        });
        setIsLoadingMolecule(true);
        try {
          const data = await fetchDockPreview(job.id, {
            after: -1,
            includeReceptor: true,
            mode: reviewMode ? "ranked" : "live",
            limit: reviewMode ? 200 : 100,
          });
          if (!data) {
            throw new Error("Docking preview is not available for this job");
          }
          if (data.receptor_pdb) {
            await viewerRef.current.loadDockScene(
              data.receptor_pdb,
              data.receptor_ref || label,
              {
                receptorRef: data.receptor_ref ?? null,
                center: data.center ?? null,
                boxSize: data.box_size ?? null,
              }
            );
            dispatchDockPreview({
              type: "receptorLoaded",
              receptorRef: data.receptor_ref ?? null,
              center: data.center ?? null,
              boxSize: data.box_size ?? null,
            });
          }
          if (reviewMode) {
            dispatchDockPreview({
              type: "replaceWithRanked",
              frames: data.frames ?? [],
              posesRef: data.poses_ref ?? null,
              scoresRef: data.scores_ref ?? null,
              initialCursor: options?.initialCursor ?? 0,
            });
          } else {
            dispatchDockPreview({
              type: "appendFrames",
              frames: data.frames ?? [],
              cursor: data.cursor,
              posesRef: data.poses_ref ?? null,
              scoresRef: data.scores_ref ?? null,
            });
            if (data.status === "completed" && data.pose_meta_by_compound) {
              dispatchDockPreview({
                type: "enrichCompleted",
                posesRef: data.poses_ref ?? null,
                scoresRef: data.scores_ref ?? null,
                poseMetaByCompound: data.pose_meta_by_compound,
              });
            }
          }
        } catch (err) {
          console.error("Failed to open DockLib preview:", err);
          const msg = err instanceof Error ? err.message : "Could not load docking preview";
          dispatchDockPreview({ type: "error", message: msg });
          setMoleculeError(msg);
        } finally {
          setIsLoadingMolecule(false);
          setDownloadText(null);
        }
        return;
      }

      dispatchDockPreview({ type: "stop" });
      lastRenderedDockPoseRef.current = null;
      if (action === "peek") {
        // A live frame is not saved with the state: the job will not be running when it is loaded.
        sceneRef.current = null;
        dispatchLive({ type: "start", jobId: job.id });
        liveRef.current = { status: "live", jobId: job.id, shownPs: null, error: null };
        try {
          await refreshLiveFrame(job);
        } catch (err) {
          console.error("Failed to show the latest frame:", err);
          dispatchLive({ type: "error", message: "Could not show the latest frame" });
        }
        return;
      }
      dispatchLive({ type: "stop" });
      setIsLoadingMolecule(true);
      try {
        const [topology, trajectory] = await Promise.all([
          fetch(`/api/jobs/${job.id}/files/topology?${query}`).then((r) => {
            if (!r.ok) throw new Error("The job's trajectory is not available");
            return r.text();
          }),
          fetchBytes(`/api/jobs/${job.id}/files/trajectory?${query}`, "trajectory"),
        ]);
        setPlaybackTiming(frameTiming(job));
        await viewerRef.current.loadTrajectory(topology, trajectory, trajectoryFormat(job), label);
        sceneRef.current = { kind: "trajectory", job_id: job.id, frame: null };
      } catch (err) {
        console.error("Failed to open task:", err);
        setMoleculeError(err instanceof Error ? err.message : "Failed to open the job");
      } finally {
        setIsLoadingMolecule(false);
        setDownloadText(null);
      }
    },
    [sessionId, refreshLiveFrame, fetchBytes, fetchDockPreview],
  );
  openTaskRef.current = openTask;

  // Poll new sampled poses while watching a running DockLib job (continues in
  // the background even while paused so Jump to live (+N) stays accurate).
  useEffect(() => {
    const active =
      (dockPreview.mode === "live" || dockPreview.mode === "paused") &&
      dockPreview.jobId !== null &&
      dockPreview.jobStatus !== "completed" &&
      dockPreview.jobStatus !== "failed" &&
      dockPreview.jobStatus !== "cancelled";
    if (!active || !dockPreview.jobId) return;
    const jobId = dockPreview.jobId;
    const timer = window.setInterval(() => {
      if (document.visibilityState !== "visible") return;
      const curr = dockPreviewRef.current;
      if (curr.jobId !== jobId || (curr.mode !== "live" && curr.mode !== "paused")) return;
      void fetchDockPreview(jobId, {
        after: curr.lastSeq,
        includeReceptor: !curr.receptorLoaded,
        mode: "live",
        limit: 100,
      })
        .then(async (data) => {
          if (!data || dockPreviewRef.current.jobId !== jobId) return;
          if (!dockPreviewRef.current.receptorLoaded && data.receptor_pdb && viewerRef.current) {
            await viewerRef.current.loadDockScene(
              data.receptor_pdb,
              data.receptor_ref || `DockLib ${jobId.slice(0, 8)}`,
              {
                receptorRef: data.receptor_ref ?? null,
                center: data.center ?? null,
                boxSize: data.box_size ?? null,
              }
            );
            dispatchDockPreview({
              type: "receptorLoaded",
              receptorRef: data.receptor_ref ?? null,
              center: data.center ?? null,
              boxSize: data.box_size ?? null,
            });
          }
          if (data.frames?.length || (typeof data.cursor === "number" && data.cursor > dockPreviewRef.current.lastSeq)) {
            dispatchDockPreview({
              type: "appendFrames",
              frames: data.frames ?? [],
              cursor: data.cursor,
              posesRef: data.poses_ref ?? null,
              scoresRef: data.scores_ref ?? null,
            });
          }
          if (data.status === "completed") {
            dispatchDockPreview({
              type: "enrichCompleted",
              posesRef: data.poses_ref ?? null,
              scoresRef: data.scores_ref ?? null,
              poseMetaByCompound: data.pose_meta_by_compound ?? {},
            });
          }
        })
        .catch((err) => console.error("Dock preview poll error:", err));
    }, LIVE_POLL_MS);
    return () => window.clearInterval(timer);
  }, [dockPreview.mode, dockPreview.jobId, dockPreview.jobStatus, fetchDockPreview]);

  // Sync DockLib job lifecycle updates from the Task strip SSE stream and run
  // final completion enrichment when a watched DockLib job finishes.
  useEffect(() => {
    if (!isDockPreviewActive(dockPreview) || !dockPreview.jobId) return;
    const job = jobs.find((j) => j.id === dockPreview.jobId);
    if (!job) return;
    if (job.status !== dockPreview.jobStatus) {
      dispatchDockPreview({
        type: "jobUpdate",
        jobId: job.id,
        status: job.status,
        error: job.error,
      });
      if (job.status === "completed" && dockPreview.source === "sampled") {
        const jobId = job.id;
        void fetchDockPreview(jobId, { after: -1, includeReceptor: false, mode: "live" })
          .then((data) => {
            if (!data || dockPreviewRef.current.jobId !== jobId) return;
            dispatchDockPreview({
              type: "enrichCompleted",
              posesRef: data.poses_ref ?? null,
              scoresRef: data.scores_ref ?? null,
              poseMetaByCompound: data.pose_meta_by_compound ?? {},
            });
          })
          .catch((err) => console.error("Dock completion enrichment error:", err));
      }
    }
  }, [jobs, dockPreview.mode, dockPreview.jobId, dockPreview.jobStatus, dockPreview.source, fetchDockPreview]);

  // Paced auto-advance for live DockLib streaming and review playback.
  useEffect(() => {
    const autoStepping =
      dockPreview.frames.length > 1 &&
      (dockPreview.mode === "live" || (dockPreview.mode === "review" && dockPreview.reviewPlaying));
    if (!autoStepping) return;
    const timer = window.setInterval(() => {
      if (document.visibilityState !== "visible") return;
      dispatchDockPreview({ type: "advance" });
    }, dockPreview.stepMs);
    return () => window.clearInterval(timer);
  }, [dockPreview.mode, dockPreview.reviewPlaying, dockPreview.stepMs, dockPreview.frames.length]);

  // Sync the active DockLib pose to Mol* (swapping only the ligand subtree
  // without resetting the camera) and keep ViewerState metadata up to date.
  const activeDockFrame = currentFrame(dockPreview);
  const activeDockSavedRef = activeDockFrame
    ? dockPreview.savedRefs[activeDockFrame.compound] ?? null
    : null;
  useEffect(() => {
    if (!isDockPreviewActive(dockPreview) || !dockPreview.receptorLoaded || !activeDockFrame || !dockPreview.jobId) {
      return;
    }
    const jobId = dockPreview.jobId;
    const meta: DockPoseMeta = {
      compound: activeDockFrame.compound,
      affinity_kcal_mol: activeDockFrame.affinity_kcal_mol,
      smiles: activeDockFrame.smiles ?? null,
      rotatable_bonds: activeDockFrame.rotatable_bonds ?? null,
      chunk_index: activeDockFrame.chunk_index ?? null,
      rank: activeDockFrame.rank ?? null,
      is_chunk_best: activeDockFrame.is_chunk_best,
      receptor_ref: dockPreview.receptorRef,
      job_id: jobId,
      pose_ref: activeDockFrame.pose_ref ?? null,
      saved_ref: activeDockSavedRef,
      posebusters_passed: activeDockFrame.posebusters_passed ?? null,
      posebusters_failed_checks: activeDockFrame.posebusters_failed_checks,
    };
    const prev = lastRenderedDockPoseRef.current;
    const samePose =
      prev !== null &&
      prev.jobId === jobId &&
      prev.seq === activeDockFrame.seq &&
      prev.compound === activeDockFrame.compound;

    if (samePose) {
      viewerRef.current?.updateDockPoseMetadata(meta);
      return;
    }

    lastRenderedDockPoseRef.current = {
      jobId,
      seq: activeDockFrame.seq,
      compound: activeDockFrame.compound,
    };
    const affText =
      activeDockFrame.affinity_kcal_mol != null
        ? ` (${activeDockFrame.affinity_kcal_mol.toFixed(2)} kcal/mol)`
        : "";
    setCurrentLabel(`${activeDockFrame.compound}${affText} · DockLib ${jobId.slice(0, 8)}`);
    if (sceneRef.current?.kind === "dock_review" && sceneRef.current.job_id === jobId) {
      sceneRef.current = { kind: "dock_review", job_id: jobId, pose_index: dockPreview.cursor };
    }
    eventChainRef.current = eventChainRef.current
      .then(async () => {
        if (dockPreviewRef.current.jobId !== jobId || !isDockPreviewActive(dockPreviewRef.current)) return;
        await viewerRef.current?.showDockPose(activeDockFrame.sdf, meta);
      })
      .catch((err) => console.error("Failed to swap docked pose:", err));
  }, [
    dockPreview.mode,
    dockPreview.jobId,
    dockPreview.receptorLoaded,
    dockPreview.receptorRef,
    dockPreview.cursor,
    activeDockFrame,
    activeDockSavedRef,
  ]);

  const handleSaveDockPose = useCallback(
    async (frame: DockPoseFrame) => {
      const jobId = dockPreviewRef.current.jobId;
      if (!sessionId || !jobId) return;
      setSavingDockCompound(frame.compound);
      try {
        const response = await fetch(
          `/api/jobs/${jobId}/save-pose?session_id=${encodeURIComponent(sessionId)}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              compound: frame.compound,
              ...(frame.chunk_index != null ? { chunk_index: frame.chunk_index } : {}),
            }),
          }
        );
        if (!response.ok) {
          throw new Error(`Could not save pose (HTTP ${response.status})`);
        }
        const saved = (await response.json()) as { reference: string; compound: string };
        dispatchDockPreview({
          type: "markSaved",
          compound: saved.compound || frame.compound,
          reference: saved.reference,
        });
        setStorageRefreshTrigger((t) => t + 1);
      } catch (err) {
        console.error("Failed to save docked pose:", err);
        setMoleculeError(err instanceof Error ? err.message : "Failed to save pose");
      } finally {
        setSavingDockCompound((curr) => (curr === frame.compound ? null : curr));
      }
    },
    [sessionId],
  );

  const handleAskDockPoseInChat = useCallback(
    (frame: DockPoseFrame, savedRef?: string | null) => {
      const ref = savedRef || frame.pose_ref;
      if (ref) {
        chatRef.current?.insertBubble(ref);
        return;
      }
      const aff =
        frame.affinity_kcal_mol != null ? `${frame.affinity_kcal_mol.toFixed(2)} kcal/mol` : "docked";
      const rec = dockPreviewRef.current.receptorRef
        ? ` in ${dockPreviewRef.current.receptorRef}`
        : "";
      const smi = frame.smiles ? ` (SMILES: ${frame.smiles})` : "";
      chatRef.current?.setInputText(
        `Analyze the docked pose of ${frame.compound} (${aff})${rec}${smi}`
      );
    },
    [],
  );

  const handleReviewRankedDock = useCallback(() => {
    const curr = dockPreviewRef.current;
    if (!curr.jobId) return;
    const jobId = curr.jobId;
    claimViewer();
    eventChainRef.current = eventChainRef.current
      .then(async () => {
        setIsLoadingMolecule(true);
        try {
          const needReceptor = !dockPreviewRef.current.receptorLoaded;
          const data = await fetchDockPreview(jobId, {
            after: -1,
            includeReceptor: needReceptor,
            mode: "ranked",
            limit: 200,
          });
          if (!data) throw new Error("Ranked poses are not available");
          if (needReceptor && data.receptor_pdb && viewerRef.current) {
            await viewerRef.current.loadDockScene(
              data.receptor_pdb,
              data.receptor_ref || `DockLib ${jobId.slice(0, 8)}`,
              {
                receptorRef: data.receptor_ref ?? null,
                center: data.center ?? null,
                boxSize: data.box_size ?? null,
              }
            );
            dispatchDockPreview({
              type: "receptorLoaded",
              receptorRef: data.receptor_ref ?? null,
              center: data.center ?? null,
              boxSize: data.box_size ?? null,
            });
          }
          lastRenderedDockPoseRef.current = null;
          dispatchDockPreview({
            type: "replaceWithRanked",
            frames: data.frames ?? [],
            posesRef: data.poses_ref ?? null,
            scoresRef: data.scores_ref ?? null,
            initialCursor: 0,
          });
          sceneRef.current = { kind: "dock_review", job_id: jobId, pose_index: 0 };
        } finally {
          setIsLoadingMolecule(false);
        }
      })
      .catch((err) => {
        console.error("Failed to open ranked poses:", err);
        setMoleculeError(err instanceof Error ? err.message : "Failed to load ranked poses");
      });
  }, [claimViewer, fetchDockPreview]);

  const handleCloseDockPreview = useCallback(() => {
    claimViewer();
    dispatchDockPreview({ type: "stop" });
    lastRenderedDockPoseRef.current = null;
  }, [claimViewer]);

  // While live: refresh the frame every few seconds (visible tab only), through the viewer queue.
  useEffect(() => {
    if (live.status !== "live" || !live.jobId) return;
    const jobId = live.jobId;
    const timer = window.setInterval(() => {
      if (document.visibilityState !== "visible") return;
      const job = jobsRef.current.find((j) => j.id === jobId);
      if (!job) return;
      eventChainRef.current = eventChainRef.current
        .then(() => refreshLiveFrame(job))
        .catch((err) => console.error("Live frame error:", err));
    }, LIVE_POLL_MS);
    return () => window.clearInterval(timer);
  }, [live.status, live.jobId, refreshLiveFrame]);

  // The watched job finishing (or failing) ends the live view.
  useEffect(() => {
    if (live.status !== "live" || !live.jobId) return;
    const job = jobs.find((j) => j.id === live.jobId);
    if (!job) return;
    dispatchLive({ type: "job", jobId: job.id, status: job.status, error: job.error });
    if (job.status === "completed") setCurrentLabel(`${chipLabel(job)} ${job.id.slice(0, 8)}`);
  }, [jobs, live.status, live.jobId]);

  const handleCancelTask = useCallback(
    async (job: BackgroundJob) => {
      try {
        await fetch(`/api/jobs/${job.id}/cancel?session_id=${encodeURIComponent(sessionId)}`, { method: "POST" });
      } catch (err) {
        console.error("Failed to cancel task:", err);
      }
      setJobsRefreshTrigger((t) => t + 1);
    },
    [sessionId],
  );

  const handleOpenTask = useCallback(
    (job: BackgroundJob, action?: "peek" | "play") => {
      if ((action ?? clickAction(job)) !== "none") claimViewer();
      eventChainRef.current = eventChainRef.current
        .then(() => openTask(job, action))
        .catch((err) => console.error("Task open error:", err));
    },
    [openTask, claimViewer],
  );

  // A running MD or DockLib job is shown live without a click, unless the user
  // or the agent has asked for something else since it was submitted.
  useEffect(() => {
    const job = autoFollowCandidate(
      jobs,
      live,
      jobFirstSeenRef.current,
      autoFollowedRef.current,
      viewerClaimedAtRef.current,
      isDockFollowingLive(dockPreview),
    );
    if (!job) return;
    autoFollowedRef.current.add(job.id);
    const seen = jobFirstSeenRef.current.get(job.id) ?? 0;
    eventChainRef.current = eventChainRef.current
      .then(() => {
        // Something queued ahead of it may have claimed the viewer meanwhile.
        if (viewerClaimedAtRef.current > seen) return;
        return openTask(job, "peek");
      })
      .catch((err) => console.error("Auto-follow error:", err));
  }, [jobs, live, dockPreview, openTask]);

  const handleCloseLive = useCallback(() => {
    claimViewer();
    dispatchLive({ type: "stop" });
  }, [claimViewer]);

  // Saving and loading the whole session as a .state file.
  const [chatStreaming, setChatStreaming] = useState(false);
  const [stateBusy, setStateBusy] = useState(false);
  const [stateStatus, setStateStatus] = useState<StateStatus | null>(null);
  // A loaded state's viewer, replayed once the session it was loaded into is current.
  const [pendingRestore, setPendingRestore] = useState<{ sessionId: string; viewer: ViewerSection } | null>(null);

  const handleSaveState = useCallback(async () => {
    if (!sessionId) return;
    setStateBusy(true);
    setStateStatus({ kind: "info", text: "Saving…" });
    try {
      const viewer = viewerRef.current;
      const scene = sceneRef.current;
      const savedScene: ViewerScene | null =
        scene?.kind === "trajectory"
          ? { ...scene, frame: viewer?.getFrame() ?? null }
          : scene?.kind === "dock_review"
            ? { ...scene, pose_index: dockPreviewRef.current.cursor }
            : scene;
      const filename = await saveState(sessionId, {
        scene: savedScene,
        label: currentLabel,
        selectionInfo,
        view: viewer?.captureView() ?? null,
      });
      setStateStatus({ kind: "info", text: `Saved ${filename}` });
    } catch (err) {
      console.error("Failed to save state:", err);
      setStateStatus({ kind: "error", text: err instanceof Error ? err.message : "Could not save the state" });
    } finally {
      setStateBusy(false);
    }
  }, [sessionId, currentLabel, selectionInfo]);

  const handleLoadState = useCallback(
    async (file: File) => {
      const hasWork = artifacts.length > 0 || jobs.length > 0 || (chatRef.current?.hasMessages() ?? false);
      if (
        hasWork &&
        !window.confirm(
          "Loading a state replaces this session's conversation, storage and tasks. " +
            "Save the current state first if you want to keep it.\n\nLoad it anyway?"
        )
      ) {
        return;
      }
      setStateBusy(true);
      setStateStatus({ kind: "info", text: `Loading ${file.name}…` });
      try {
        const loaded = await loadState(file);
        resetWorkspace();
        chatRef.current?.clearMessages();
        const warnings = [...loaded.warnings];
        const savedModel = loaded.model_id;
        if (savedModel && availableModels.some((m) => m.id === savedModel)) {
          setSelectedModel(savedModel);
          setActiveModel(savedModel);
        } else {
          setActiveModel(selectedModel);
          if (savedModel && savedModel !== selectedModel) {
            warnings.push(
              `It was saved with ${savedModel}, which is not available here. The next message starts ` +
                "a fresh conversation with the selected model; storage and findings carry over."
            );
          }
        }
        setSessionId(loaded.session_id);
        setPendingRestore({ sessionId: loaded.session_id, viewer: loaded.viewer });
        const savedAt = loaded.manifest.saved_at ? new Date(loaded.manifest.saved_at).toLocaleString() : null;
        setStateStatus({
          kind: warnings.length ? "warning" : "info",
          text: `Loaded ${file.name}${savedAt ? ` (saved ${savedAt})` : ""}`,
          details: warnings,
        });
      } catch (err) {
        console.error("Failed to load state:", err);
        setStateStatus({ kind: "error", text: err instanceof Error ? err.message : "Could not load the state" });
      } finally {
        setStateBusy(false);
      }
    },
    [artifacts.length, jobs.length, availableModels, selectedModel, resetWorkspace]
  );

  const replayViewer = useCallback(
    async (viewer: ViewerSection) => {
      claimViewer();
      const { scene, view } = viewer;
      if (scene?.kind === "event") {
        await processToolEvent(scene.event, { allowMissingMaps: true });
      } else if (scene?.kind === "trajectory") {
        const response = await fetch(`/api/jobs?session_id=${encodeURIComponent(sessionId)}`);
        const listed = response.ok ? ((await response.json()) as { jobs?: BackgroundJob[] }).jobs || [] : [];
        const job = listed.find((j) => j.id === scene.job_id);
        if (job) await openTask(job, "play");
      } else if (scene?.kind === "dock_review") {
        const response = await fetch(`/api/jobs?session_id=${encodeURIComponent(sessionId)}`);
        const listed = response.ok ? ((await response.json()) as { jobs?: BackgroundJob[] }).jobs || [] : [];
        const job = listed.find((j) => j.id === scene.job_id);
        if (job) {
          await openTask(job, "play", { initialCursor: scene.pose_index ?? 0 });
        }
      }
      if (viewer.label) setCurrentLabel(viewer.label);
      if (viewer.selectionInfo) setSelectionInfo(viewer.selectionInfo);
      if (view) {
        await viewerRef.current?.restoreView(view, {
          frame: scene?.kind === "trajectory" ? scene.frame : null,
        });
      }
    },
    [sessionId, processToolEvent, openTask, claimViewer]
  );

  useEffect(() => {
    if (!pendingRestore || pendingRestore.sessionId !== sessionId) return;
    const { viewer } = pendingRestore;
    setPendingRestore(null);
    eventChainRef.current = eventChainRef.current
      .then(() => replayViewer(viewer))
      .catch((err) => {
        console.error("Failed to restore the viewer:", err);
        setMoleculeError("Could not restore the saved view");
      });
  }, [pendingRestore, sessionId, replayViewer]);

  return (
    <div className="app">
      <header className="app-header">
        <div className="logo">
          <span className="logo-icon">⚗️</span>
          <h1>aevom</h1>
        </div>
        <div className="header-right">
          <div className="header-info">
            <p className="tagline">AI Molecular Scientist</p>
            <p className="version">{import.meta.env.VERSION_NUMBER}</p>
            {availableModels.length > 0 ? (
              <select
                className="model-selector"
                value={selectedModel || ""}
                onChange={(e) => setSelectedModel(e.target.value)}
                title="Select AI model"
              >
                {groupModelsByProvider(availableModels).map(([provider, models]) => {
                  const options = models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.pretty_name}
                    </option>
                  ));
                  // A single provider needs no group heading.
                  return modelProviderCount(availableModels) > 1 ? (
                    <optgroup key={provider} label={PROVIDER_LABELS[provider] ?? provider}>
                      {options}
                    </optgroup>
                  ) : (
                    options
                  );
                })}
              </select>
            ) : (
              // Keep the control present when the list is unavailable. Hiding it
              // made a transient fetch failure look like the feature had been
              // removed, with a manual reload the only way to find out otherwise.
              <select
                className="model-selector"
                // Stays enabled on failure so the click can retry; a disabled
                // select swallows mouse events.
                disabled={!modelsFailed}
                value=""
                title={
                  modelsFailed
                    ? "Could not load models. Click to retry."
                    : "Loading models..."
                }
                onMouseDown={(e) => {
                  if (modelsFailed) {
                    e.preventDefault();
                    loadModels();
                  }
                }}
              >
                <option value="">
                  {modelsFailed ? "Models unavailable — retry" : "Loading models..."}
                </option>
              </select>
            )}
          </div>
          <button
            className="tool-panel-toggle"
            onClick={() => setToolPanelOpen(!toolPanelOpen)}
            title={toolPanelOpen ? "Close tool manager" : "Open tool manager"}
          >
            <HamburgerIcon />
          </button>
        </div>
      </header>
      <main className="app-main split-layout">
        <Group
          orientation="horizontal"
          defaultLayout={defaultLayout}
          onLayoutChanged={onLayoutChanged}
        >
          <Panel
            id="chat"
            className="chat-panel"
            defaultSize="30%"
            minSize="360px"
            maxSize="50%"
          >
            <StorageStrip
              onInjectRef={handleInjectRef}
              artifacts={artifacts}
              isLoading={artifactsLoading}
              downloadConfig={downloadConfig}
              onDownload={handleDownloadArtifact}
            />
            <TaskStrip jobs={jobs} onOpen={handleOpenTask} onCancel={handleCancelTask} />
            <Chat
              ref={chatRef}
              onToolEvent={handleToolEvent}
              onToolCallEnd={handleToolCallEnd}
              getViewerState={getViewerState}
              beforeSend={commitPicks}
              sessionId={sessionId}
              onResponseComplete={handleResponseComplete}
              onStorageUpdate={handleStorageUpdate}
              availableArtifacts={availableArtifacts}
              selectedModel={selectedModel}
              activeModel={activeModel}
              onModelSwitch={resetForModelSwitch}
              uploadConfig={uploadConfig}
              onUploaded={handleUploaded}
              onStreamingChange={setChatStreaming}
            />
          </Panel>

          <Separator className="panel-separator" />

          <Panel
            id="viewer"
            className="viewer-panel"
            minSize="400px"
          >
            <MolstarViewer ref={viewerRef} sessionId={sessionId || undefined} onPlayback={setStepper} />
            <JobOverlay
              job={jobs.find((j) => j.id === live.jobId)}
              live={live}
              onPlay={(job) => handleOpenTask(job, "play")}
              onClose={handleCloseLive}
            />
            <DockOverlay
              job={jobs.find((j) => j.id === dockPreview.jobId)}
              preview={dockPreview}
              savingCompound={savingDockCompound}
              onSavePose={handleSaveDockPose}
              onAskInChat={handleAskDockPoseInChat}
              onInjectRef={handleInjectRef}
              onReviewRanked={handleReviewRankedDock}
              onClose={handleCloseDockPreview}
            />
            {stepper && <PlaybackBar stepper={stepper} timing={playbackTiming} />}
            {!stepper && isDockPreviewActive(dockPreview) && (
              <DockPlaybackBar
                preview={dockPreview}
                onStep={(delta) => dispatchDockPreview({ type: "step", delta })}
                onSeek={(index) => dispatchDockPreview({ type: "seek", index })}
                onPause={() => dispatchDockPreview({ type: "pause" })}
                onResumeLive={() => dispatchDockPreview({ type: "resumeLive" })}
                onSetPace={(stepMs) => dispatchDockPreview({ type: "setPace", stepMs })}
                onSetOrder={(sortOrder) => dispatchDockPreview({ type: "setOrder", sortOrder })}
              />
            )}
            {(currentLabel || queryInfo || selectionInfo) && (
              <div className="viewer-info">
                {currentLabel && (
                  <code className="smiles-display">{currentLabel}</code>
                )}
                {isLoadingMolecule && (
                  <span className="viewer-status">{downloadText || "Loading..."}</span>
                )}
                {moleculeError && (
                  <span className="viewer-error">{moleculeError}</span>
                )}
                {queryInfo && <span className="query-info">{queryInfo}</span>}
                {selectionInfo && (
                  <div className="selection-info">
                    <span className="selection-badge">
                      ✓ Selection Active
                    </span>
                    <span className="selection-details">
                      {selectionInfo.atomCount} atoms, {selectionInfo.residueCount} residues
                    </span>
                  </div>
                )}
              </div>
            )}
          </Panel>
        </Group>

        {/* Tool Manager Side Panel */}
        <ToolManagerPanel
          key={toolPanelRefreshKey}
          isOpen={toolPanelOpen}
          onClose={() => setToolPanelOpen(false)}
          sessionId={sessionId}
          onAddServer={() => setAddServerModalOpen(true)}
          storageAccessEnabled={storageAccessEnabled}
          onCopySessionId={copySessionId}
          sessionCopyFeedback={sessionCopyFeedback}
          feedbackEnabled={feedbackEnabled}
          onOpenFeedback={() => setFeedbackModalOpen(true)}
          stateEnabled={stateFilesEnabled}
          onSaveState={handleSaveState}
          onLoadState={handleLoadState}
          stateBusy={stateBusy || chatStreaming || !sessionId}
          stateStatus={stateStatus}
        />
      </main>

      {/* Add MCP Server / Skill Modal */}
      <AddExtensionModal
        isOpen={addServerModalOpen}
        onClose={() => setAddServerModalOpen(false)}
        sessionId={sessionId}
        onAdded={handleServerAdded}
        httpRequestToolEnabled={httpRequestToolEnabled}
      />

      {/* Free-text Feedback Modal */}
      <FeedbackModal
        isOpen={feedbackModalOpen}
        onClose={() => setFeedbackModalOpen(false)}
      />
    </div>
  );
}

export default App;
