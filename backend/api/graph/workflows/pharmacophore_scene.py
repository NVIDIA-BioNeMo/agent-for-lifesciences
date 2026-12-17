# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""What the viewer draws for a pharmacophore: one payload, every tool.

``pharmacophore_model``, ``pharmacophore_compare``, ``pharmacophore_screen``
and ``visualize_pharmacophore`` all describe the same picture -- a receptor,
the model's features over it, the volumes a ligand must stay out of, and
optionally some posed ligands scored against the model -- so they share one
scene payload and the frontend is a renderer of it rather than of four tools.

Two decisions:

**Roles, not tools, decide how a feature looks.** A feature of a model is
``model``; a selectivity comparison splits features into ``required`` (the
on-target asks for it and the off-target does not), ``shared`` and ``avoid``
(the off-target asks for it, so a selective ligand should not present it).
The renderer knows four roles and nothing about which tool produced them.

**Excluded volumes are capped, nearest first.** A pocket's exclusions run to
hundreds of receptor atoms, most of them behind other atoms; drawing every one
hides the features they surround. The ones nearest a feature are the ones that
constrain anything, so those are kept -- along with any a shown ligand clashes
with, because that clash is the thing the picture has to explain. How many
were left out is in the payload.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import numpy as np

#: The event type the frontend renders.
EVENT_TYPE = "visualize_pharmacophore"

#: The roles a feature can be drawn in.
ROLES: tuple[str, ...] = ("model", "required", "shared", "avoid")

#: Most excluded volumes one scene draws.
MAX_EXCLUDED_VOLUMES = 300

#: Most ligands one scene overlays.
MAX_LIGANDS = 5


def scene_feature(feature: dict[str, Any], role: str = "model",
                  index: Optional[int] = None) -> dict[str, Any]:
    """One model feature as the viewer needs it.

    ``tolerance_a`` becomes ``radius_a``: the renderer draws a sphere, and a
    sphere has a radius whatever the model calls its match distance.
    """
    if role not in ROLES:
        raise ValueError(f"Unknown feature role '{role}'; roles are {', '.join(ROLES)}.")
    return {
        "index": int(feature["index"] if index is None else index),
        "family": feature["family"],
        "role": role,
        "position": [float(v) for v in feature["position"]],
        "radius_a": float(feature.get("tolerance_a") or feature.get("radius_a") or 1.0),
        "spread_a": feature.get("spread_a"),
        "projected_point": feature.get("projected_point"),
        "normal": feature.get("normal"),
        "support": feature.get("support"),
        "of": feature.get("of"),
        "fraction": feature.get("fraction"),
        "residues": list(feature.get("residues") or []),
    }


def scene_volumes(volumes: list[dict[str, Any]], features: list[dict[str, Any]],
                  *, keep: Iterable[int] = (),
                  limit: int = MAX_EXCLUDED_VOLUMES) -> tuple[list[dict[str, Any]], int]:
    """The excluded volumes worth drawing, and how many were left out.

    Each keeps its index into the model's ``excluded_volumes``, which is what
    :func:`~.pharmacophore.score_pose` reports clashes against.
    """
    if not volumes:
        return [], 0
    must = {int(i) for i in keep if 0 <= int(i) < len(volumes)}
    if features:
        points = np.array([f["position"] for f in features], dtype=float).reshape(-1, 3)
        nearest = [
            float(np.linalg.norm(points - np.asarray(v["position"], dtype=float), axis=1).min())
            for v in volumes
        ]
    else:
        nearest = [0.0] * len(volumes)
    order = sorted(range(len(volumes)), key=lambda i: (i not in must, nearest[i], i))
    chosen = sorted(order[:max(limit, len(must))])
    out = [
        {
            "index": i,
            "kind": volumes[i].get("kind", "receptor"),
            "position": [float(v) for v in volumes[i]["position"]],
            "radius_a": float(volumes[i].get("radius_a", 1.4)),
            "label": volumes[i].get("label", ""),
        }
        for i in chosen
    ]
    return out, len(volumes) - len(out)


def ligand_layer(ref: str, label: str, sdf: str, score: dict[str, Any],
                 affinity_kcal_mol: Optional[float] = None) -> dict[str, Any]:
    """One posed ligand and how it scored against the model."""
    return {
        "ref": ref,
        "label": label or ref,
        "sdf": sdf,
        "matched": [
            {
                "index": m["index"],
                "distance_a": m.get("distance_a"),
                "ligand_position": m.get("ligand_position"),
            }
            for m in score.get("matched", [])
        ],
        "missed": [m["index"] for m in score.get("missed", [])],
        "clashed_volumes": list(score.get("clashed_volumes", [])),
        "num_matched": score.get("num_matched", 0),
        "num_features": score.get("num_features", 0),
        "passes": bool(score.get("passes", False)),
        "affinity_kcal_mol": affinity_kcal_mol,
    }


def build_scene(model: dict[str, Any], receptor_text: str, *,
                receptor_format: str = "pdb",
                receptor_ref: str = "",
                model_ref: Optional[str] = None,
                label: str = "",
                source: str = "",
                features: Optional[list[dict[str, Any]]] = None,
                ligands: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
    """The ``visualize_pharmacophore`` event for ``model`` over its receptor.

    ``features`` overrides the model's own, already in scene form, which is how
    a comparison draws its roles. ``ligands`` are :func:`ligand_layer` dicts.
    """
    frame = model.get("frame") or {}
    drawn = features if features is not None else [
        scene_feature(f) for f in model.get("features", [])
    ]
    shown = list(ligands or [])[:MAX_LIGANDS]
    clashed = {i for lig in shown for i in lig.get("clashed_volumes", [])}
    volumes, dropped = scene_volumes(
        list(model.get("excluded_volumes") or []), drawn, keep=clashed,
    )
    ref = receptor_ref or frame.get("receptor_ref", "")
    return {
        "type": EVENT_TYPE,
        "label": label or f"Pharmacophore in {ref or 'receptor'}",
        "source": source,
        "model_ref": model_ref,
        "receptor": {
            "pdb": receptor_text,
            "format": "mmcif" if receptor_format == "mmcif" else "pdb",
            "ref": ref,
            "chain": frame.get("chain", ""),
        },
        "frame": {
            "center": frame.get("center"),
            "fingerprint": frame.get("fingerprint"),
        },
        "features": drawn,
        "excluded_volumes": volumes,
        "excluded_volumes_dropped": dropped,
        "min_required_features": model.get("min_required_features"),
        "ligands": shown,
    }


def comparison_features(target: dict[str, Any],
                        result: dict[str, Any]) -> list[dict[str, Any]]:
    """A selectivity comparison's features in the target's frame, with roles.

    Required features come first, so their scene index is the one the stored
    selectivity model gives them. The off-target's features were superposed
    into the target frame by :func:`~.pharmacophore.compare`, but only their
    positions were: a direction still in the off-target's frame would point
    somewhere meaningless, so an ``avoid`` feature is drawn without one.
    """
    out: list[dict[str, Any]] = []
    for feature in result.get("target_only", []):
        out.append(scene_feature(feature, "required", index=len(out)))
    for pair in result.get("shared", []):
        feature = target["features"][pair["target_index"]]
        out.append(scene_feature(feature, "shared", index=len(out)))
    for feature in result.get("counter_only", []):
        entry = scene_feature(feature, "avoid", index=len(out))
        entry["projected_point"] = None
        entry["normal"] = None
        out.append(entry)
    return out
