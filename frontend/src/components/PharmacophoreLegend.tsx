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

import { useState } from "react";
import {
  AVOID_COLOUR,
  CLASHED_COLOUR,
  EXCLUDED_COLOUR,
  LAYER,
  MISSED_COLOUR,
  familyCounts,
  familyStyle,
  type PharmacophoreScene,
} from "../lib/molstar/pharmacophore";

interface Props {
  scene: PharmacophoreScene;
  hidden: Set<string>;
  activeLigand: number | null;
  onToggle: (layer: string) => void;
  onChooseLigand: (index: number | null) => void;
}

function Row({
  colour,
  label,
  detail,
  layer,
  hidden,
  onToggle,
  hollow = false,
}: {
  colour: string;
  label: string;
  detail?: string;
  layer?: string;
  hidden?: Set<string>;
  onToggle?: (layer: string) => void;
  hollow?: boolean;
}) {
  const off = layer !== undefined && hidden?.has(layer);
  const swatch = (
    <span
      className={`pharm-swatch${hollow ? " pharm-swatch-hollow" : ""}`}
      style={hollow ? { borderColor: colour } : { background: colour }}
    />
  );
  if (layer === undefined || !onToggle) {
    return (
      <div className="pharm-row pharm-row-static">
        {swatch}
        <span className="pharm-name">{label}</span>
        {detail && <span className="pharm-detail">{detail}</span>}
      </div>
    );
  }
  return (
    <label className={`pharm-row${off ? " pharm-row-off" : ""}`}>
      <input type="checkbox" checked={!off} onChange={() => onToggle(layer)} />
      {swatch}
      <span className="pharm-name">{label}</span>
      {detail && <span className="pharm-detail">{detail}</span>}
    </label>
  );
}

/**
 * The key to a pharmacophore drawn in the viewer, and its layer switches.
 *
 * Mol* has no legend for custom shapes, and no two pharmacophore tools agree
 * on a palette, so the colours have to be spelled out beside the picture.
 */
export default function PharmacophoreLegend({ scene, hidden, activeLigand, onToggle, onChooseLigand }: Props) {
  const [collapsed, setCollapsed] = useState(false);
  const families = familyCounts(scene);
  const roles = new Set(scene.features.map((f) => f.role));
  const avoid = scene.features.filter((f) => f.role === "avoid").length;
  const ligand = activeLigand != null ? scene.ligands[activeLigand] ?? null : null;

  return (
    <div className="pharm-legend">
      <div className="pharm-header">
        <span className="pharm-title" title={scene.label}>{scene.label}</span>
        <button
          type="button"
          className="pharm-collapse"
          onClick={() => setCollapsed(!collapsed)}
          aria-label={collapsed ? "Expand legend" : "Collapse legend"}
        >
          {collapsed ? "+" : "\u2212"}
        </button>
      </div>
      {!collapsed && (
        <>
          <div className="pharm-section">
            {families.map(({ family, count }) => {
              const style = familyStyle(family);
              return (
                <Row
                  key={family}
                  colour={style.colour}
                  label={`${style.name} (${style.code})`}
                  detail={String(count)}
                  layer={LAYER.family(family)}
                  hidden={hidden}
                  onToggle={onToggle}
                />
              );
            })}
            {avoid > 0 && (
              <Row
                colour={AVOID_COLOUR}
                label="Avoid (off-target wants it)"
                detail={String(avoid)}
                layer={LAYER.avoid}
                hidden={hidden}
                onToggle={onToggle}
              />
            )}
            {scene.excluded_volumes.length > 0 && (
              <Row
                colour={EXCLUDED_COLOUR}
                label="Excluded volume"
                detail={
                  scene.excluded_volumes_dropped
                    ? `${scene.excluded_volumes.length} of ${scene.excluded_volumes.length + scene.excluded_volumes_dropped}`
                    : String(scene.excluded_volumes.length)
                }
                layer={LAYER.excluded}
                hidden={hidden}
                onToggle={onToggle}
              />
            )}
            <Row colour="#ffffff" label="Labels" layer={LAYER.labels} hidden={hidden} onToggle={onToggle} hollow />
          </div>

          {(roles.has("shared") || roles.has("required")) && (
            <div className="pharm-section pharm-note">
              Solid: on-target only (required). Faint: shared by both targets.
            </div>
          )}

          {scene.ligands.length > 0 && (
            <div className="pharm-section">
              {scene.ligands.map((lig, i) => (
                <label key={lig.ref} className="pharm-row">
                  <input
                    type="radio"
                    name="pharm-ligand"
                    checked={activeLigand === i}
                    onChange={() => onChooseLigand(i)}
                  />
                  <span className="pharm-name" title={lig.ref}>{lig.label}</span>
                  <span className={`pharm-detail ${lig.passes ? "pharm-pass" : "pharm-fail"}`}>
                    {lig.num_features ? `${lig.num_matched}/${lig.num_features}` : "unscored"}
                  </span>
                </label>
              ))}
              <label className="pharm-row">
                <input
                  type="radio"
                  name="pharm-ligand"
                  checked={activeLigand === null}
                  onChange={() => onChooseLigand(null)}
                />
                <span className="pharm-name">Model only</span>
              </label>
              {ligand && ligand.num_features > 0 && (
                <>
                  <Row
                    colour={MISSED_COLOUR}
                    label="Missed by this pose"
                    detail={String(ligand.missed.length)}
                  />
                  <Row
                    colour={CLASHED_COLOUR}
                    label="Clashed volume"
                    detail={String(ligand.clashed_volumes.length)}
                  />
                  <div className="pharm-note">
                    {ligand.passes ? "Passes" : "Does not pass"}
                    {scene.min_required_features ? ` (needs ${scene.min_required_features} features, no clashes)` : ""}
                    {ligand.affinity_kcal_mol != null ? `; ${ligand.affinity_kcal_mol.toFixed(1)} kcal/mol` : ""}
                  </div>
                </>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
