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

import {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
  ReactNode,
} from "react";
import { createRoot } from "react-dom/client";
import { createPluginUI } from "molstar/lib/mol-plugin-ui";
import { PluginUIContext } from "molstar/lib/mol-plugin-ui/context";
import { PluginConfig } from "molstar/lib/mol-plugin/config";
import { Color } from "molstar/lib/mol-util/color";
import type { Expression } from "molstar/lib/mol-script/language/expression";

import "molstar/lib/mol-plugin-ui/skin/dark.scss";

// Import query utilities
import {
  ligandQuery,
  residuesNearLigandQuery,
  chainQuery,
  residueQuery,
  atomQuery,
  polymerQuery,
  backboneQuery,
  sidechainQuery,
  alphaCarbonQuery,
  withinDistanceQuery,
} from "../lib/molstar/queries";
import type { LabelAtom, LabelResidue } from "../lib/molstar/queries";
import { ResiduePicker, withRightClickFreed, type PickerState } from "../lib/molstar/residuePicker";
import DesignRolesPanel from "./DesignRolesPanel";
import { FrameStepper, type StepperSettings } from "../lib/molstar/stepper";
import { canUpdateInPlace, countAtomRecords, updateLiveFrame, type LiveFrame } from "../lib/molstar/live";
import {
  dockPoseViewerMetadata,
  focusDockPocket,
  formatDockLigandLabel,
  loadDockReceptor,
  swapDockLigand,
  type DockPoseMeta,
  type DockReceptorOptions,
  type DockSceneHandle,
} from "../lib/molstar/dockLive";
import {
  loadTrajectoryIntoPlugin,
  setFrame,
  type CoordinatesFormat,
} from "../lib/molstar/trajectory";
import { disableDepthClipping } from "../lib/molstar/clipping";
import {
  applyViewerStyle,
  registerStyleThemes,
  VIEWER_COLOUR_MODE,
  VIEWER_STYLE,
  type ChainRoles,
} from "../lib/molstar/styles";
import {
  showResidues,
  showAtoms,
  paintLayers,
  clearPaint,
  selectedPicks,
  type PaintLayer,
  type ShownCounts,
} from "../lib/molstar/residues";
import type { CameraState, ViewSnapshot } from "../lib/sessionState";
import { PLUGIN_VERSION } from "molstar/lib/mol-plugin/version";
import {
  applyPrimitiveGroups,
  featureBounds,
  LAYER,
  pocketResiduesExpression,
  removePharmacophoreLayers,
  sceneToPrimitiveGroups,
  setLayerVisibility,
  type PharmacophoreScene,
} from "../lib/molstar/pharmacophore";
import {
  loadDensitySceneIntoPlugin,
  type DensityScene,
  type LoadDensitySceneOptions,
  type LoadDensitySceneResult,
} from "../lib/molstar/density";
import PharmacophoreLegend from "./PharmacophoreLegend";
import { Sphere3D } from "molstar/lib/mol-math/geometry";
import { Vec3 } from "molstar/lib/mol-math/linear-algebra";

import {
  queryStructure,
  getResidueInfo,
  getAtomInfo,
  highlightSelection,
  clearHighlights,
  selectAtoms,
  clearSelection,
  focusOnSelection,
  measureDistance,
  measureAngle,
  measureDihedral,
  getCenterOfMass,
  getBoundingBox,
  getViewerState,
  type StructureLabelEntry,
} from "../lib/molstar/selections";

import type {
  QueryResult,
  ResidueInfo,
  AtomInfo,
  HighlightOptions,
  ChainSelector,
  ResidueSelector,
  AtomSelector,
  ViewerStateInfo,
} from "../lib/molstar/types";

// Adapter for React 18's createRoot to match Molstar's expected render signature
function renderReact18(component: ReactNode, container: Element) {
  const root = createRoot(container);
  root.render(component);
  return root;
}

/**
 * Structure text formats the viewer can parse. These are Molstar's own
 * `parseTrajectory` format ids.
 */
export type StructureFormat = "pdb" | "mmcif";

/**
 * Extended interface for programmatic interaction with the Molstar viewer.
 */
export interface MolstarViewerRef {
  // === Loading Methods ===
  /** Load a molecule from SDF data */
  loadSdf: (sdfData: string, label?: string) => Promise<void>;
  /**
   * Load a protein structure. Boltz-2 emits mmCIF and nothing else, so the
   * format has to be passed rather than assumed.
   */
  loadPdb: (
    pdbData: string,
    label?: string,
    format?: StructureFormat,
    roles?: ChainRoles | null,
    pdbRef?: string | null
  ) => Promise<void>;
  /**
   * The artifact reference of what is loaded, or null when it was loaded
   * without one. Lets a selection that names its structure refuse to light up
   * residue numbers of a different one.
   */
  getLoadedRef: () => string | null;
  /**
   * Load an MD trajectory (PDB topology + DCD/XTC coordinates) and start
   * playing it; ``onPlayback`` receives the stepper the playback bar drives.
   */
  loadTrajectory: (
    topologyPdb: string,
    coordinates: Uint8Array,
    format: CoordinatesFormat,
    label?: string,
    settings?: StepperSettings
  ) => Promise<void>;
  /**
   * Show the latest frame of a running job. The first call loads it; later
   * calls with the same atoms update the loaded data in place, so the camera
   * and the user's view stay where they are.
   */
  loadLiveFrame: (pdbData: string, label?: string) => Promise<void>;
  /**
   * Load the fixed receptor for a DockLib live preview or ranked review scene,
   * focused on the docking pocket. Subsequent poses are swapped in via
   * ``showDockPose`` without resetting the camera.
   */
  loadDockScene: (
    receptorData: string,
    label?: string,
    options?: DockReceptorOptions
  ) => Promise<void>;
  /**
   * Swap the docked ligand pose in an active DockLib scene while keeping the
   * receptor and camera untouched, and sync pose metadata to ViewerState.
   */
  showDockPose: (sdfData: string, meta: DockPoseMeta) => Promise<void>;
  /**
   * Update the synced ViewerState metadata of the currently displayed DockLib
   * pose (e.g. after mid-run Save pose or job completion enrichment) without
   * reloading geometry.
   */
  updateDockPoseMetadata: (meta: DockPoseMeta) => void;
  /**
   * Show a pharmacophore: its receptor, any posed ligands, and the model's
   * features drawn over them, with a legend. Replaces the scene.
   */
  loadPharmacophore: (scene: PharmacophoreScene) => Promise<void>;
  /**
   * Show a receptor with optional aligned paralog overlays and volumetric CCP4 maps
   * (2mFo-DFc, mFo-DFc, GIST dG, or differential GIST ddG). Replaces the scene.
   */
  loadDensityScene: (
    scene: DensityScene,
    sessionId?: string | null,
    options?: LoadDensitySceneOptions
  ) => Promise<LoadDensitySceneResult>;
  /** Clear all loaded structures */
  clear: () => Promise<void>;

  // === Query Methods ===
  /** Execute a custom query expression and return results */
  query: (expression: Expression) => QueryResult | null;
  /** Get residues matching a query */
  getResidues: (expression: Expression) => ResidueInfo[];
  /** Get atoms matching a query */
  getAtoms: (expression: Expression) => AtomInfo[];

  // === Preset Queries ===
  /** Select ligand (non-polymer) atoms */
  selectLigand: () => QueryResult | null;
  /** Select residues within distance of ligand */
  selectResiduesNearLigand: (radiusAngstroms: number) => QueryResult | null;
  /** Select atoms in a specific chain */
  selectChain: (chainId: string) => QueryResult | null;
  /** Select specific residue(s) */
  selectResidues: (
    selector: ResidueSelector,
    chainId?: string
  ) => QueryResult | null;
  /** Select backbone atoms only */
  selectBackbone: () => QueryResult | null;
  /** Select sidechain atoms only */
  selectSidechain: () => QueryResult | null;
  /** Select alpha carbon atoms */
  selectAlphaCarbons: () => QueryResult | null;

  // === Visual Methods ===
  /** Highlight atoms matching a query */
  highlight: (
    expression: Expression,
    options?: HighlightOptions
  ) => Promise<void>;
  /** Clear all highlights */
  clearHighlights: () => void;
  /** Create a persistent selection */
  select: (
    expression: Expression,
    options?: { add?: boolean }
  ) => Promise<void>;
  /** Clear the current selection */
  clearSelection: () => void;
  /** Focus camera on atoms matching a query */
  focusOn: (expression: Expression) => Promise<void>;
  /**
   * Select residues given by label ids, replacing the current selection.
   * Returns how many were found in the loaded structure.
   */
  showResidues: (residues: LabelResidue[], options?: { focus?: boolean }) => number;
  /**
   * Select whole residues plus individual atoms of other residues, replacing
   * the current selection. Used for selections with only some atoms chosen.
   */
  showAtoms: (
    residues: LabelResidue[],
    atoms: LabelAtom[],
    options?: { focus?: boolean }
  ) => ShownCounts;
  /**
   * Offer a selection the assistant made as something the user can take as a
   * pick and give a role ("Use as…"). Replaces any earlier offer.
   */
  offerSelection: (label: string, residues: LabelResidue[], atoms: LabelAtom[]) => void;
  /** Paint colour layers over the structure, replacing earlier ones. */
  paintLayers: (layers: PaintLayer[]) => Promise<void>;
  /** Remove painted colour layers. */
  clearPaint: () => Promise<void>;
  /**
   * Store the residues the user has picked (right mouse button) as selections
   * on the backend, if they changed since last stored. Resolves to the new
   * references; never rejects, because the user's message must still go out.
   */
  commitPicks: (sessionId: string | undefined) => Promise<string[]>;

  // === Measurement Methods ===
  /** Calculate distance between two atoms */
  measureDistance: (atom1: AtomInfo, atom2: AtomInfo) => number;
  /** Calculate angle between three atoms */
  measureAngle: (atom1: AtomInfo, atom2: AtomInfo, atom3: AtomInfo) => number;
  /** Calculate dihedral angle between four atoms */
  measureDihedral: (
    atom1: AtomInfo,
    atom2: AtomInfo,
    atom3: AtomInfo,
    atom4: AtomInfo
  ) => number;
  /** Get center of mass of a selection */
  getCenterOfMass: (expression: Expression) => [number, number, number] | null;
  /** Get bounding box of a selection */
  getBoundingBox: (
    expression: Expression
  ) => { min: [number, number, number]; max: [number, number, number] } | null;

  // === Query Builders (for custom queries) ===
  queries: {
    ligand: () => Expression;
    polymer: () => Expression;
    backbone: () => Expression;
    sidechain: () => Expression;
    alphaCarbons: () => Expression;
    chain: (selector: ChainSelector) => Expression;
    residue: (selector: ResidueSelector, chain?: ChainSelector) => Expression;
    atom: (
      selector: AtomSelector,
      residue?: ResidueSelector,
      chain?: ChainSelector
    ) => Expression;
    withinDistance: (
      target: Expression,
      radiusAngstroms: number,
      wholeResidues?: boolean
    ) => Expression;
    residuesNearLigand: (radiusAngstroms: number) => Expression;
  };

  // === State Query (for LLM context) ===
  /** Get the current viewer state for LLM context */
  getState: () => ViewerStateInfo;

  // === Saved state ===
  /** What is on show beyond the loaded scene: selection, picks, paint, camera. */
  captureView: () => ViewSnapshot;
  /**
   * Put back what {@link captureView} recorded, once the same scene is loaded
   * again. `frame` moves a loaded trajectory to that frame, paused.
   */
  restoreView: (view: ViewSnapshot, options?: { frame?: number | null }) => Promise<void>;
  /** The frame a loaded trajectory is on, or null when none is loaded. */
  getFrame: () => number | null;

  // === Direct Plugin Access (advanced usage) ===
  getPlugin: () => PluginUIContext | null;
}

interface MolstarViewerProps {
  className?: string;
  /** The session role selections are stored under, so a role is visible to the agent at once. */
  sessionId?: string;
  /** The playback of the loaded trajectory, or null when none is loaded (for the playback bar). */
  onPlayback?: (stepper: FrameStepper | null) => void;
}

/** ATOM/HETATM records: what decides whether a live frame can replace the loaded one in place. */
const MolstarViewer = forwardRef<MolstarViewerRef, MolstarViewerProps>(
  ({ className, sessionId, onPlayback }, ref) => {
    const containerRef = useRef<HTMLDivElement>(null);
    const pluginRef = useRef<PluginUIContext | null>(null);
    // Track labels, formats, and optional metadata for loaded structures (keyed by structure hash)
    const structureLabelsRef = useRef<Map<string, StructureLabelEntry>>(new Map());
    const [isLoading, setIsLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [isEmpty, setIsEmpty] = useState(true);
    const pickerRef = useRef<ResiduePicker | null>(null);
    const sessionIdRef = useRef<string | undefined>(sessionId);
    useEffect(() => {
      sessionIdRef.current = sessionId;
      pickerRef.current?.setSession(sessionId);
    }, [sessionId]);
    const [pickerState, setPickerState] = useState<PickerState | null>(null);

    // Chain roles of the loaded design, if it is one: target and binder.
    const rolesRef = useRef<ChainRoles | null>(null);

    // A live frame loaded in place (its raw-data node), a fixed-receptor DockLib
    // scene handle, and the playback of a loaded trajectory.
    const liveRef = useRef<LiveFrame | null>(null);
    const dockRef = useRef<DockSceneHandle | null>(null);
    const stepperRef = useRef<FrameStepper | null>(null);
    const onPlaybackRef = useRef(onPlayback);
    onPlaybackRef.current = onPlayback;

    // A pharmacophore on show: the state refs of each legend layer and of each
    // ligand's structure, and what the legend shows of it.
    const pharmRef = useRef<{ layers: Map<string, string[]>; ligands: string[] } | null>(null);
    type PharmView = { scene: PharmacophoreScene; hidden: Set<string>; active: number | null };
    const [pharmView, setPharmView] = useState<PharmView | null>(null);
    // The same, readable at once after a load, before the next render.
    const pharmViewRef = useRef<PharmView | null>(null);
    const showPharmView = (view: PharmView | null) => {
      pharmViewRef.current = view;
      setPharmView(view);
    };

    // The artifact reference of the loaded structure, when it was loaded by one.
    const loadedRefRef = useRef<string | null>(null);
    // The colour layers last painted through paintLayers, for a saved state.
    const paintRef = useRef<PaintLayer[] | null>(null);

    /** Anything that replaces the scene ends live updates and playback first. */
    const endTransient = () => {
      loadedRefRef.current = null;
      paintRef.current = null;
      liveRef.current = null;
      dockRef.current = null;
      if (stepperRef.current) {
        stepperRef.current.dispose();
        stepperRef.current = null;
        onPlaybackRef.current?.(null);
      }
      pharmRef.current = null;
      showPharmView(null);
    };

    /** A legend layer's state refs; a ligand's layer includes its structure. */
    const layerRefs = (layer: string): string[] => {
      const pharm = pharmRef.current;
      if (!pharm) return [];
      const refs = [...(pharm.layers.get(layer) ?? [])];
      const ligand = /^ligand:(\d+)$/.exec(layer);
      if (ligand) {
        const ref = pharm.ligands[Number(ligand[1])];
        if (ref) refs.push(ref);
      }
      return refs;
    };

    const applyPharmacophoreVisibility = (scene: PharmacophoreScene, hidden: Set<string>) => {
      const plugin = pluginRef.current;
      const pharm = pharmRef.current;
      if (!plugin || !pharm) return;
      const layers = new Set([...pharm.layers.keys(), ...scene.ligands.map((_, i) => LAYER.ligand(i))]);
      for (const layer of layers) setLayerVisibility(plugin, layerRefs(layer), !hidden.has(layer));
    };

    /** (Re)draw the primitive layers, coloured by the active ligand's matches. */
    const drawPharmacophore = async (scene: PharmacophoreScene, active: number | null, hidden: Set<string>) => {
      const plugin = pluginRef.current;
      const pharm = pharmRef.current;
      if (!plugin || !pharm) return;
      await removePharmacophoreLayers(plugin);
      pharm.layers = await applyPrimitiveGroups(plugin, sceneToPrimitiveGroups(scene, { activeLigand: active }));
      applyPharmacophoreVisibility(scene, hidden);
    };

    const togglePharmacophoreLayer = (layer: string) => {
      if (!pharmView) return;
      const hidden = new Set(pharmView.hidden);
      if (hidden.has(layer)) hidden.delete(layer);
      else hidden.add(layer);
      applyPharmacophoreVisibility(pharmView.scene, hidden);
      showPharmView({ ...pharmView, hidden });
    };

    /** Make one ligand the one the model is coloured by; the others are hidden. */
    const chooseLigand = async (index: number | null) => {
      if (!pharmView) return;
      const hidden = new Set(pharmView.hidden);
      pharmView.scene.ligands.forEach((_, i) => {
        if (i === index) hidden.delete(LAYER.ligand(i));
        else hidden.add(LAYER.ligand(i));
      });
      showPharmView({ ...pharmView, hidden, active: index });
      try {
        await drawPharmacophore(pharmView.scene, index, hidden);
      } catch (err) {
        console.error("Failed to redraw the pharmacophore:", err);
      }
    };

    const applyLook = async () => {
      const plugin = pluginRef.current;
      if (!plugin) return;
      try {
        await applyViewerStyle(plugin, VIEWER_STYLE, VIEWER_COLOUR_MODE, rolesRef.current);
      } catch (err) {
        console.error("Failed to apply viewer style:", err);
      }
    };

    useEffect(() => {
      const initPlugin = async () => {
        if (!containerRef.current || pluginRef.current) return;

        try {
          const plugin = await createPluginUI({
            target: containerRef.current,
            render: renderReact18,
            spec: {
              // Right-click is for picking residues, not re-centring the camera.
              ...withRightClickFreed(),
              config: [
                [PluginConfig.VolumeStreaming.Enabled, false],
                // Aevom's playback bar drives trajectories; Mol*'s own frame control would fight it.
                [PluginConfig.Viewport.ShowTrajectoryControls, false],
                [PluginConfig.Viewport.ShowAnimation, false],
              ],
              layout: {
                initial: {
                  isExpanded: false,
                  showControls: false,
                  controlsDisplay: "reactive",
                },
              },
            },
          });

          // Set dark background to match theme
          const renderer = plugin.canvas3d?.props.renderer;
          if (renderer) {
            plugin.canvas3d?.setProps({
              renderer: {
                ...renderer,
                backgroundColor: Color(0x0a0e14),
              },
            });
          }

          registerStyleThemes(plugin);
          // A left click focuses a residue; do not clip or fog the rest of the scene.
          disableDepthClipping(plugin);
          pluginRef.current = plugin;

          const picker = new ResiduePicker(plugin, setPickerState);
          picker.attach();
          picker.setSession(sessionIdRef.current);
          pickerRef.current = picker;
          setPickerState(picker.getState());
          // The role catalog is the backend's; without it the buttons stay hidden.
          fetch("/api/design-roles")
            .then((response) => (response.ok ? response.json() : null))
            .then((payload) => {
              if (payload && pickerRef.current === picker) picker.setRegistry(payload);
            })
            .catch((err) => console.error("Failed to load design roles:", err));
        } catch (err) {
          console.error("Failed to initialize Molstar:", err);
          setError("Failed to initialize 3D viewer");
        }
      };

      initPlugin();

      return () => {
        pickerRef.current?.detach();
        pickerRef.current = null;
        if (pluginRef.current) {
          pluginRef.current.dispose();
          pluginRef.current = null;
        }
      };
    }, []);

    useImperativeHandle(ref, () => ({
      // === Loading Methods ===
      loadSdf: async (sdfData: string, label?: string) => {
        const plugin = pluginRef.current;
        if (!plugin) {
          throw new Error("Plugin not initialized");
        }

        setIsLoading(true);
        setError(null);

        try {
          // Clear existing structures and labels
          await plugin.clear();
          endTransient();
          structureLabelsRef.current.clear();
          pickerRef.current?.reset();

          const structureLabel = label || "Molecule";

          // Load SDF data
          const data = await plugin.builders.data.rawData({
            data: sdfData,
            label: structureLabel,
          });

          const trajectory = await plugin.builders.structure.parseTrajectory(
            data,
            "mol"
          );

          await plugin.builders.structure.hierarchy.applyPreset(
            trajectory,
            "default"
          );

          // Store the label for this structure
          const structures = plugin.managers.structure.hierarchy.current.structures;
          if (structures.length > 0) {
            const structure = structures[0].cell?.obj?.data;
            if (structure) {
              structureLabelsRef.current.set(structure.hashCode.toString(), {
                label: structureLabel,
                format: "sdf",
              });
            }
          }

          rolesRef.current = null;
          await applyLook();

          // Reset camera to focus on the molecule
          plugin.canvas3d?.requestCameraReset();

          setIsEmpty(false);
        } catch (err) {
          console.error("Failed to load SDF:", err);
          setError("Failed to load molecule");
          throw err;
        } finally {
          setIsLoading(false);
        }
      },

      loadPdb: async (
        pdbData: string,
        label?: string,
        format: StructureFormat = "pdb",
        roles: ChainRoles | null = null,
        pdbRef: string | null = null
      ) => {
        const plugin = pluginRef.current;
        if (!plugin) {
          throw new Error("Plugin not initialized");
        }

        setIsLoading(true);
        setError(null);

        try {
          // Clear existing structures and labels
          await plugin.clear();
          endTransient();
          structureLabelsRef.current.clear();
          pickerRef.current?.reset();

          const structureLabel = label || "Protein Structure";

          // Load structure data
          const data = await plugin.builders.data.rawData({
            data: pdbData,
            label: structureLabel,
          });

          const trajectory = await plugin.builders.structure.parseTrajectory(
            data,
            format
          );

          await plugin.builders.structure.hierarchy.applyPreset(
            trajectory,
            "default"
          );

          // Store the label for this structure
          const structures = plugin.managers.structure.hierarchy.current.structures;
          if (structures.length > 0) {
            const structure = structures[0].cell?.obj?.data;
            if (structure) {
              structureLabelsRef.current.set(structure.hashCode.toString(), {
                label: structureLabel,
                format,
              });
            }
          }

          rolesRef.current = roles;
          loadedRefRef.current = pdbRef;
          await applyLook();

          // Reset camera to focus on the structure
          plugin.canvas3d?.requestCameraReset();

          setIsEmpty(false);
        } catch (err) {
          console.error(`Failed to load ${format}:`, err);
          setError("Failed to load protein structure");
          throw err;
        } finally {
          setIsLoading(false);
        }
      },

      loadTrajectory: async (
        topologyPdb: string,
        coordinates: Uint8Array,
        format: CoordinatesFormat,
        label?: string,
        settings?: StepperSettings
      ) => {
        const plugin = pluginRef.current;
        if (!plugin) {
          throw new Error("Plugin not initialized");
        }

        setIsLoading(true);
        setError(null);

        try {
          await plugin.clear();
          endTransient();
          structureLabelsRef.current.clear();
          pickerRef.current?.reset();

          const structureLabel = label || "MD trajectory";
          const loaded = await loadTrajectoryIntoPlugin(plugin, topologyPdb, coordinates, format, structureLabel);

          const structures = plugin.managers.structure.hierarchy.current.structures;
          const structure = structures[0]?.cell?.obj?.data;
          if (structure) {
            structureLabelsRef.current.set(structure.hashCode.toString(), {
              label: structureLabel,
              format,
            });
          }

          rolesRef.current = null;
          await applyLook();
          plugin.canvas3d?.requestCameraReset();
          setIsEmpty(false);
          const stepper = new FrameStepper(
            loaded.frameCount,
            (index) => setFrame(plugin, loaded.frameRef, index),
            settings
          );
          stepperRef.current = stepper;
          onPlaybackRef.current?.(stepper);
          stepper.play();
        } catch (err) {
          console.error(`Failed to load ${format} trajectory:`, err);
          setError("Failed to load trajectory");
          throw err;
        } finally {
          setIsLoading(false);
        }
      },

      loadLiveFrame: async (pdbData: string, label?: string) => {
        const plugin = pluginRef.current;
        if (!plugin) {
          throw new Error("Plugin not initialized");
        }
        const atoms = countAtomRecords(pdbData);
        const live = liveRef.current;
        const structureLabel = label || "Latest frame";
        if (canUpdateInPlace(plugin, live, atoms)) {
          await updateLiveFrame(plugin, live, pdbData, structureLabel);
          return;
        }
        setIsLoading(true);
        setError(null);
        try {
          await plugin.clear();
          endTransient();
          structureLabelsRef.current.clear();
          pickerRef.current?.reset();
          const data = await plugin.builders.data.rawData({ data: pdbData, label: structureLabel });
          const trajectory = await plugin.builders.structure.parseTrajectory(data, "pdb");
          await plugin.builders.structure.hierarchy.applyPreset(trajectory, "default");
          const structure = plugin.managers.structure.hierarchy.current.structures[0]?.cell?.obj?.data;
          if (structure) {
            structureLabelsRef.current.set(structure.hashCode.toString(), { label: structureLabel, format: "pdb" });
          }
          rolesRef.current = null;
          await applyLook();
          plugin.canvas3d?.requestCameraReset();
          liveRef.current = { dataRef: data.ref, atoms };
          setIsEmpty(false);
        } catch (err) {
          console.error("Failed to load the latest frame:", err);
          setError("Failed to load the latest frame");
          throw err;
        } finally {
          setIsLoading(false);
        }
      },

      loadDockScene: async (
        receptorData: string,
        label?: string,
        options: DockReceptorOptions = {}
      ) => {
        const plugin = pluginRef.current;
        if (!plugin) {
          throw new Error("Plugin not initialized");
        }
        setIsLoading(true);
        setError(null);
        try {
          await plugin.clear();
          endTransient();
          structureLabelsRef.current.clear();
          pickerRef.current?.reset();

          const structureLabel = label || options.receptorRef || "Receptor";
          const format = options.format ?? "pdb";
          const handle = await loadDockReceptor(plugin, receptorData, structureLabel, options);
          if (handle.receptorStructureHash) {
            structureLabelsRef.current.set(handle.receptorStructureHash, {
              label: structureLabel,
              format,
              metadata: {
                kind: "docklib_receptor",
                ...(options.receptorRef ? { receptor_ref: options.receptorRef } : {}),
              },
            });
          }

          rolesRef.current = null;
          loadedRefRef.current = options.receptorRef ?? null;
          dockRef.current = handle;
          await applyLook();
          focusDockPocket(plugin, options.center, options.boxSize);
          setIsEmpty(false);
        } catch (err) {
          console.error("Failed to load DockLib receptor scene:", err);
          setError("Failed to load docking receptor");
          throw err;
        } finally {
          setIsLoading(false);
        }
      },

      showDockPose: async (sdfData: string, meta: DockPoseMeta) => {
        const plugin = pluginRef.current;
        const handle = dockRef.current;
        if (!plugin || !handle) {
          return;
        }
        const prevHash = handle.ligandStructureHash;
        try {
          const swapped = await swapDockLigand(plugin, handle, sdfData, meta);
          if (prevHash && prevHash !== swapped.ligandStructureHash) {
            structureLabelsRef.current.delete(prevHash);
          }
          if (swapped.ligandStructureHash) {
            structureLabelsRef.current.set(swapped.ligandStructureHash, {
              label: swapped.label,
              format: "sdf",
              metadata: dockPoseViewerMetadata(meta),
            });
          }
          setIsEmpty(false);
        } catch (err) {
          console.error("Failed to swap docked ligand pose:", err);
          throw err;
        }
      },

      updateDockPoseMetadata: (meta: DockPoseMeta) => {
        const handle = dockRef.current;
        if (!handle?.ligandStructureHash) return;
        structureLabelsRef.current.set(handle.ligandStructureHash, {
          label: formatDockLigandLabel(meta),
          format: "sdf",
          metadata: dockPoseViewerMetadata(meta),
        });
      },

      loadPharmacophore: async (scene: PharmacophoreScene) => {
        const plugin = pluginRef.current;
        if (!plugin) {
          throw new Error("Plugin not initialized");
        }

        setIsLoading(true);
        setError(null);

        try {
          await plugin.clear();
          endTransient();
          structureLabelsRef.current.clear();
          pickerRef.current?.reset();

          // The receptor first, so everything that addresses "the structure"
          // (queries, selections, painting) still addresses it.
          const receptorLabel = scene.receptor.ref || scene.label || "Receptor";
          const format: StructureFormat = scene.receptor.format === "mmcif" ? "mmcif" : "pdb";
          const data = await plugin.builders.data.rawData({ data: scene.receptor.pdb, label: receptorLabel });
          const trajectory = await plugin.builders.structure.parseTrajectory(data, format);
          await plugin.builders.structure.hierarchy.applyPreset(trajectory, "default");
          const receptor = plugin.managers.structure.hierarchy.current.structures[0];
          const structure = receptor?.cell?.obj?.data;
          if (structure) {
            structureLabelsRef.current.set(structure.hashCode.toString(), { label: receptorLabel, format });
          }

          // The residues the features sit against, as sticks, so a feature
          // can be read against the side chain it engages.
          const pocket = pocketResiduesExpression(scene);
          if (receptor?.cell && pocket) {
            const component = await plugin.builders.structure.tryCreateComponentFromExpression(
              receptor.cell, pocket, "pharmacophore-pocket", { label: "Pharmacophore pocket" }
            );
            if (component) {
              await plugin.builders.structure.representation.addRepresentation(component, {
                type: "ball-and-stick",
                typeParams: { sizeFactor: 0.2 },
                color: "element-symbol",
              });
            }
          }

          const ligands: string[] = [];
          for (const ligand of scene.ligands) {
            const ligandData = await plugin.builders.data.rawData({ data: ligand.sdf, label: ligand.label });
            const ligandTrajectory = await plugin.builders.structure.parseTrajectory(ligandData, "mol");
            await plugin.builders.structure.hierarchy.applyPreset(ligandTrajectory, "default");
            ligands.push(ligandData.ref);
          }

          rolesRef.current = null;
          loadedRefRef.current = scene.receptor.ref ?? null;
          await applyLook();

          const active = scene.ligands.length ? 0 : null;
          const hidden = new Set(scene.ligands.map((_, i) => LAYER.ligand(i)).filter((_, i) => i !== active));
          pharmRef.current = { layers: new Map(), ligands };
          await drawPharmacophore(scene, active, hidden);
          showPharmView({ scene, hidden, active });

          const bounds = featureBounds(scene);
          if (bounds) {
            plugin.managers.camera.focusSphere(
              Sphere3D.create(Vec3.create(...bounds.center), bounds.radius)
            );
          } else {
            plugin.canvas3d?.requestCameraReset();
          }
          setIsEmpty(false);
        } catch (err) {
          console.error("Failed to load pharmacophore:", err);
          setError("Failed to load pharmacophore");
          throw err;
        } finally {
          setIsLoading(false);
        }
      },

      loadDensityScene: async (
        scene: DensityScene,
        sessionId?: string | null,
        options?: LoadDensitySceneOptions
      ) => {
        const plugin = pluginRef.current;
        if (!plugin) throw new Error("Mol* viewer is not initialized yet");

        setIsLoading(true);
        setError(null);
        try {
          await plugin.clear();
          endTransient();
          structureLabelsRef.current.clear();
          rolesRef.current = null;
          pickerRef.current?.reset();

          const result = await loadDensitySceneIntoPlugin(plugin, scene, sessionId, options);
          const receptor = plugin.managers.structure.hierarchy.current.structures[0];
          const structure = receptor?.cell?.obj?.data;
          if (structure) {
            structureLabelsRef.current.set(structure.hashCode.toString(), {
              label: scene.receptor.label || scene.receptor.ref || scene.label || "Structure",
              format: scene.receptor.format === "mmcif" ? "mmcif" : "pdb",
            });
          }
          loadedRefRef.current = scene.receptor.ref || null;
          setIsEmpty(false);
          return result;
        } catch (err) {
          console.error("Failed to load density scene:", err);
          setError("Failed to load density map scene");
          throw err;
        } finally {
          setIsLoading(false);
        }
      },

      clear: async () => {
        const plugin = pluginRef.current;
        if (plugin) {
          await plugin.clear();
          endTransient();
          structureLabelsRef.current.clear();
          pickerRef.current?.reset();
          setIsEmpty(true);
          setError(null);
        }
      },

      // === Query Methods ===
      query: (expression: Expression) => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        return queryStructure(plugin, expression);
      },

      getResidues: (expression: Expression) => {
        const plugin = pluginRef.current;
        if (!plugin) return [];
        return getResidueInfo(plugin, expression);
      },

      getAtoms: (expression: Expression) => {
        const plugin = pluginRef.current;
        if (!plugin) return [];
        return getAtomInfo(plugin, expression);
      },

      // === Preset Queries ===
      selectLigand: () => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        return queryStructure(plugin, ligandQuery());
      },

      selectResiduesNearLigand: (radiusAngstroms: number) => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        return queryStructure(plugin, residuesNearLigandQuery(radiusAngstroms));
      },

      selectChain: (chainId: string) => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        return queryStructure(plugin, chainQuery({ chainId }));
      },

      selectResidues: (selector: ResidueSelector, chainId?: string) => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        const chain = chainId ? { chainId } : undefined;
        return queryStructure(plugin, residueQuery(selector, chain));
      },

      selectBackbone: () => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        return queryStructure(plugin, backboneQuery());
      },

      selectSidechain: () => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        return queryStructure(plugin, sidechainQuery());
      },

      selectAlphaCarbons: () => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        return queryStructure(plugin, alphaCarbonQuery());
      },

      // === Visual Methods ===
      highlight: async (expression: Expression, options?: HighlightOptions) => {
        const plugin = pluginRef.current;
        if (!plugin) return;
        await highlightSelection(plugin, expression, options);
      },

      clearHighlights: () => {
        const plugin = pluginRef.current;
        if (!plugin) return;
        clearHighlights(plugin);
      },

      select: async (expression: Expression, options?: { add?: boolean }) => {
        const plugin = pluginRef.current;
        if (!plugin) return;
        await selectAtoms(plugin, expression, options);
      },

      clearSelection: () => {
        const plugin = pluginRef.current;
        if (!plugin) return;
        clearSelection(plugin);
      },

      focusOn: async (expression: Expression) => {
        const plugin = pluginRef.current;
        if (!plugin) return;
        await focusOnSelection(plugin, expression);
      },

      showAtoms: (
        residues: LabelResidue[],
        atoms: LabelAtom[],
        options?: { focus?: boolean }
      ) => {
        const plugin = pluginRef.current;
        if (!plugin) return { residues: 0, atoms: 0 };
        return showAtoms(plugin, residues, atoms, options);
      },

      showResidues: (residues: LabelResidue[], options?: { focus?: boolean }) => {
        const plugin = pluginRef.current;
        if (!plugin) return 0;
        return showResidues(plugin, residues, options);
      },

      offerSelection: (label: string, residues: LabelResidue[], atoms: LabelAtom[]) => {
        pickerRef.current?.offerAgentSelection(label, residues, atoms);
      },

      paintLayers: async (layers: PaintLayer[]) => {
        const plugin = pluginRef.current;
        if (!plugin) return;
        await paintLayers(plugin, layers);
        paintRef.current = layers;
      },

      clearPaint: async () => {
        const plugin = pluginRef.current;
        if (!plugin) return;
        await clearPaint(plugin);
        paintRef.current = null;
      },

      commitPicks: async (sessionId: string | undefined) => {
        const picker = pickerRef.current;
        if (!picker) return [];
        try {
          return await picker.commit(sessionId);
        } catch (err) {
          console.error("Failed to store picked residues:", err);
          return [];
        }
      },

      // === Measurement Methods ===
      measureDistance,
      measureAngle,
      measureDihedral,

      getCenterOfMass: (expression: Expression) => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        return getCenterOfMass(plugin, expression);
      },

      getBoundingBox: (expression: Expression) => {
        const plugin = pluginRef.current;
        if (!plugin) return null;
        return getBoundingBox(plugin, expression);
      },

      // === Query Builders ===
      queries: {
        ligand: ligandQuery,
        polymer: polymerQuery,
        backbone: backboneQuery,
        sidechain: sidechainQuery,
        alphaCarbons: alphaCarbonQuery,
        chain: (selector: ChainSelector) => chainQuery(selector),
        residue: (selector: ResidueSelector, chain?: ChainSelector) =>
          residueQuery(selector, chain),
        atom: (
          selector: AtomSelector,
          residue?: ResidueSelector,
          chain?: ChainSelector
        ) => atomQuery(selector, residue, chain),
        withinDistance: (
          target: Expression,
          radiusAngstroms: number,
          wholeResidues = true
        ) =>
          withinDistanceQuery(target, {
            radius: radiusAngstroms,
            wholeResidues,
          }),
        residuesNearLigand: residuesNearLigandQuery,
      },

      // === State Query (for LLM context) ===
      getState: (): ViewerStateInfo => {
        const plugin = pluginRef.current;
        if (!plugin) {
          console.log("[MolstarViewer] getState: plugin not initialized, returning empty");
          return {
            isEmpty: true,
            structures: [],
            hasSelection: false,
            selectionInfo: null,
          };
        }
        const state = getViewerState(
          plugin,
          structureLabelsRef.current,
          pickerRef.current?.describe()
        );
        console.log("[MolstarViewer] getState:", JSON.stringify(state, null, 2));
        return state;
      },

      getLoadedRef: () => loadedRefRef.current,

      // === Saved state ===
      captureView: (): ViewSnapshot => {
        const plugin = pluginRef.current;
        const pharm = pharmViewRef.current;
        const snapshot = plugin?.canvas3d?.camera.getSnapshot();
        const triple = (v: ArrayLike<number>): [number, number, number] => [v[0], v[1], v[2]];
        const camera: CameraState | null = snapshot
          ? {
              position: triple(snapshot.position),
              target: triple(snapshot.target),
              up: triple(snapshot.up),
              mode: snapshot.mode,
              fov: snapshot.fov,
              radius: snapshot.radius,
              fog: snapshot.fog,
              clipFar: snapshot.clipFar,
              minNear: snapshot.minNear,
              minFar: snapshot.minFar,
            }
          : null;
        return {
          selection: plugin ? selectedPicks(plugin) : null,
          picker: pickerRef.current?.snapshot() ?? null,
          paint:
            paintRef.current?.map((layer) => ({
              residues: layer.residues,
              atoms: layer.atoms ?? [],
              colour: layer.colour as number,
            })) ?? null,
          pharmacophore: pharm ? { hidden: [...pharm.hidden], active: pharm.active } : null,
          camera,
          molstarVersion: PLUGIN_VERSION,
        };
      },

      restoreView: async (view: ViewSnapshot, options: { frame?: number | null } = {}) => {
        const plugin = pluginRef.current;
        if (!plugin) return;
        const stepper = stepperRef.current;
        if (stepper && options.frame != null) {
          stepper.pause();
          await stepper.seek(Math.min(Math.max(0, options.frame), stepper.snapshot.frameCount - 1));
        }
        const pharm = pharmViewRef.current;
        if (pharm && view.pharmacophore) {
          const hidden = new Set(view.pharmacophore.hidden);
          const saved = view.pharmacophore.active;
          const active = saved !== null && saved < pharm.scene.ligands.length ? saved : null;
          showPharmView({ scene: pharm.scene, hidden, active });
          await drawPharmacophore(pharm.scene, active, hidden);
        }
        if (view.paint) {
          const layers = view.paint.map((p) => ({ residues: p.residues, atoms: p.atoms, colour: Color(p.colour) }));
          await paintLayers(plugin, layers);
          paintRef.current = layers;
        }
        if (view.picker) pickerRef.current?.restore(view.picker);
        if (view.selection) showAtoms(plugin, view.selection.residues, view.selection.atoms, { focus: false });
        if (view.camera) {
          // A reset request, not setState: the load queued a reset of its own
          // for the next frame, and a later request replaces it.
          const { position, target, up, ...rest } = view.camera;
          plugin.canvas3d?.requestCameraReset({
            durationMs: 0,
            snapshot: {
              ...rest,
              position: Vec3.create(...position),
              target: Vec3.create(...target),
              up: Vec3.create(...up),
            },
          });
        }
      },

      getFrame: () => stepperRef.current?.snapshot.index ?? null,

      // === Direct Plugin Access ===
      getPlugin: () => pluginRef.current,
    }));

    return (
      <div className={`molstar-viewer ${className || ""}`}>
        <div ref={containerRef} className="molstar-container" />

        {isEmpty && !isLoading && !error && (
          <div className="molstar-placeholder">
            <div className="placeholder-icon">🔬</div>
            <p>3D Molecule Viewer</p>
            <span>Molecules will appear here when discussed in chat</span>
          </div>
        )}

        {!isEmpty && pickerState && (
          <DesignRolesPanel state={pickerState} picker={pickerRef.current} />
        )}

        {pharmView && (
          <PharmacophoreLegend
            scene={pharmView.scene}
            hidden={pharmView.hidden}
            activeLigand={pharmView.active}
            onToggle={togglePharmacophoreLayer}
            onChooseLigand={chooseLigand}
          />
        )}

        {isLoading && (
          <div className="molstar-loading">
            <span className="loading-spinner"></span>
            <span>Loading 3D structure...</span>
          </div>
        )}

        {error && (
          <div className="molstar-error">
            <span>{error}</span>
          </div>
        )}
      </div>
    );
  }
);

MolstarViewer.displayName = "MolstarViewer";

export default MolstarViewer;
