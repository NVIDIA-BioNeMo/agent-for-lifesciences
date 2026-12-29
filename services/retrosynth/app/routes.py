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

"""Route trees, and the summary a chemist actually reads.

Everything in this module is pure. AiZynthFinder's own output is a nested dict
whose shape is stable across versions, so the search lives behind
``planner.py`` and the interpretation lives here, where it can be tested
without a 1 GB model download.

The distinction that matters, and the reason this service exists alongside the
SA score already in ``molecule_gates``: SA score asks "does this molecule look
hard to make", from atom-environment frequencies. It never looks for a route and
never consults a catalog, so it cannot tell a five-step synthesis from an
unmakeable cage, and it scores both on the same axis. A route search answers the
question a chemist asks instead -- is there a path, how long is it, and can I buy
the ends of it -- and is wrong in different places, which is the point of having
both.

A route is "solved" when every leaf of the tree is a purchasable building block.
An unsolved route is not necessarily an unmakeable molecule: it means the policy
network found no disconnection to in-stock material within the search budget.
That distinction is preserved all the way to the model, because collapsing it
turns "we did not find a route" into "there is no route", which is a claim this
service cannot support.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

# A route deeper than this is reported, not rejected. The gate thresholds live
# in the caller; this module only describes what was found.
DEEP_ROUTE_STEPS = 6


def iter_nodes(tree: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """Walk a route tree depth-first, parents before children.

    AiZynthFinder alternates ``mol`` and ``reaction`` nodes, so a caller that
    wants only molecules has to filter on ``type``; both kinds come back here.
    """
    if not isinstance(tree, dict):
        return
    yield tree
    for child in tree.get("children") or []:
        yield from iter_nodes(child)


def leaf_molecules(tree: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the molecule nodes with no children: the starting materials.

    These are the ends of the synthesis -- what you would order. A reaction node
    never has zero children in a well-formed tree, but one is skipped rather
    than trusted, because a truncated search can emit one and a reaction is not
    something you can buy.
    """
    leaves: list[dict[str, Any]] = []
    for node in iter_nodes(tree):
        if node.get("type") != "mol":
            continue
        if node.get("children"):
            continue
        leaves.append(node)
    return leaves


def count_reactions(tree: dict[str, Any]) -> int:
    """Count reaction nodes: the number of synthetic steps in the route."""
    return sum(1 for node in iter_nodes(tree) if node.get("type") == "reaction")


def max_depth(tree: dict[str, Any]) -> int:
    """Longest chain of reactions from the target to a starting material.

    This is the *linear* step count, which is what determines how long the
    synthesis takes in the lab. ``count_reactions`` is the total, which
    determines how much work it is. A convergent route has a total well above
    its depth, and is the better route of the two -- so both are reported.
    """
    if not isinstance(tree, dict):
        return 0
    children = tree.get("children") or []
    if not children:
        return 0
    deepest = max(max_depth(child) for child in children)
    return deepest + (1 if tree.get("type") == "reaction" else 0)


def in_stock(node: dict[str, Any]) -> bool:
    """Whether a molecule node was found in one of the configured catalogs.

    AiZynthFinder marks this ``in_stock`` on the node. A node that does not say
    is treated as not purchasable: assuming availability is how an unsolved
    route gets reported as solved.
    """
    return node.get("in_stock") is True


def summarize_route(tree: dict[str, Any], score: Optional[float] = None) -> dict[str, Any]:
    """Reduce one route tree to the handful of numbers that decide anything.

    Returns the step counts, the starting materials split by availability, and
    whether the route is solved. The tree itself is not returned: it is large,
    the model does not read it, and the one consumer that wants it (route
    display) can ask for the raw payload.
    """
    leaves = leaf_molecules(tree)
    purchasable = [leaf for leaf in leaves if in_stock(leaf)]
    missing = [leaf for leaf in leaves if not in_stock(leaf)]

    return {
        "solved": not missing and bool(leaves),
        "steps": count_reactions(tree),
        "depth": max_depth(tree),
        "score": score,
        "n_building_blocks": len(leaves),
        "building_blocks": [
            {"smiles": leaf.get("smiles", ""), "in_stock": in_stock(leaf)}
            for leaf in leaves
        ],
        "missing_building_blocks": [leaf.get("smiles", "") for leaf in missing],
        "n_purchasable": len(purchasable),
    }


def best_route(summaries: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Pick the route to report when the search returned several.

    Solved beats unsolved, then fewer linear steps, then fewer total steps, then
    the search's own score. Step count is preferred over score deliberately: the
    policy score ranks how plausible the *model* finds each disconnection, which
    is not the same as how much work the route is, and a chemist comparing two
    solved routes asks how long it is first.
    """
    if not summaries:
        return None
    return min(
        summaries,
        key=lambda route: (
            not route.get("solved", False),
            route.get("depth", 0),
            route.get("steps", 0),
            -(route.get("score") or 0.0),
        ),
    )


def summarize_search(
    smiles: str,
    trees: list[dict[str, Any]],
    scores: Optional[list[float]] = None,
    search_seconds: Optional[float] = None,
    exhausted: bool = False,
) -> dict[str, Any]:
    """Turn one molecule's whole search into the per-molecule result row.

    ``exhausted`` says the search stopped on its time or iteration budget rather
    than because it had explored the tree. It travels with the result because an
    unsolved verdict from an exhausted search is much weaker evidence than one
    from a completed search, and the difference changes what a chemist does
    next: raise the budget, or believe the answer.
    """
    scores = scores or []
    summaries = [
        summarize_route(tree, scores[index] if index < len(scores) else None)
        for index, tree in enumerate(trees)
    ]
    solved = [route for route in summaries if route["solved"]]
    chosen = best_route(summaries)

    result: dict[str, Any] = {
        "smiles": smiles,
        "solved": bool(solved),
        "n_routes": len(summaries),
        "n_solved_routes": len(solved),
        "search_exhausted": exhausted,
    }
    if search_seconds is not None:
        result["search_seconds"] = round(search_seconds, 2)
    if chosen is not None:
        result["top_route"] = chosen
        result["steps"] = chosen["steps"]
        result["depth"] = chosen["depth"]
    else:
        result["steps"] = None
        result["depth"] = None
    return result


def render_route_text(route: dict[str, Any]) -> list[str]:
    """Describe a chosen route in the few lines a model should be shown."""
    if not route:
        return ["No route was found."]

    lines = [
        (
            f"{route['steps']} step(s), {route['depth']} linear, "
            f"{route['n_building_blocks']} starting material(s)"
        )
    ]
    if route["solved"]:
        lines.append("All starting materials are in the configured catalogs.")
    else:
        missing = route.get("missing_building_blocks") or []
        shown = ", ".join(entry[:48] for entry in missing[:3])
        more = f" (and {len(missing) - 3} more)" if len(missing) > 3 else ""
        lines.append(f"Not purchasable: {shown}{more}")
    return lines
