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

"""Tests for route-tree interpretation.

No models are involved: these build AiZynthFinder-shaped trees by hand. That is
the whole reason the interpretation lives apart from the search -- the failures
worth catching here are about reading a tree, and none of them need a gigabyte
of policy network to reproduce.

The ones that matter: a leaf that does not say it is in stock must not be read
as purchasable, a convergent route's linear depth must not be confused with its
total step count, and an unsolved search must not be reported as "cannot be
made".
"""

from app import routes


def mol(smiles: str, *, in_stock: bool = False, children: list | None = None) -> dict:
    """Build a molecule node the way AiZynthFinder emits one."""
    node: dict = {"type": "mol", "smiles": smiles, "in_stock": in_stock}
    if children:
        node["children"] = children
    return node


def rxn(*children: dict) -> dict:
    """Build a reaction node with the given precursor molecules."""
    return {"type": "reaction", "smiles": ">>", "children": list(children)}


# A linear two-step route: target <- A <- (B + C), all purchasable.
LINEAR_SOLVED = mol(
    "CCOc1ccccc1",
    children=[
        rxn(
            mol(
                "CCOc1ccccc1Br",
                children=[rxn(mol("Oc1ccccc1Br", in_stock=True), mol("CCI", in_stock=True))],
            ),
            mol("CCO", in_stock=True),
        )
    ],
)

# One step, and the only precursor is not in any catalog.
UNSOLVED = mol(
    "CC(=O)Nc1ccccc1",
    children=[rxn(mol("Nc1ccccc1", in_stock=True), mol("CC(=O)OC(C)=O"))],
)


class TestTreeWalking:
    def test_leaf_molecules_are_the_starting_materials(self):
        leaves = {leaf["smiles"] for leaf in routes.leaf_molecules(LINEAR_SOLVED)}
        assert leaves == {"Oc1ccccc1Br", "CCI", "CCO"}

    def test_reaction_nodes_are_never_leaves(self):
        # A reaction is not something you can buy, so even a childless one
        # (which a truncated search can emit) must not land in the shopping list.
        truncated = mol("CCO", children=[{"type": "reaction", "smiles": ">>"}])
        assert routes.leaf_molecules(truncated) == []

    def test_count_reactions_counts_every_step(self):
        assert routes.count_reactions(LINEAR_SOLVED) == 2
        assert routes.count_reactions(UNSOLVED) == 1

    def test_depth_is_the_longest_chain_not_the_total(self):
        # A convergent route: two independent single steps feeding one coupling.
        convergent = mol(
            "target",
            children=[
                rxn(
                    mol("left", children=[rxn(mol("a", in_stock=True))]),
                    mol("right", children=[rxn(mol("b", in_stock=True))]),
                )
            ],
        )
        # Three reactions in total, but only two of them are in series.
        assert routes.count_reactions(convergent) == 3
        assert routes.max_depth(convergent) == 2

    def test_single_node_tree_has_no_steps(self):
        assert routes.count_reactions(mol("CCO", in_stock=True)) == 0
        assert routes.max_depth(mol("CCO", in_stock=True)) == 0


class TestStockHandling:
    def test_missing_in_stock_flag_is_not_purchasable(self):
        # The failure this guards: treating "the node did not say" as "yes".
        # It turns an unsolved route into a solved one, which is the single
        # most misleading thing this service could report.
        assert routes.in_stock({"type": "mol", "smiles": "CCO"}) is False

    def test_non_boolean_in_stock_is_not_purchasable(self):
        assert routes.in_stock({"type": "mol", "in_stock": "yes"}) is False
        assert routes.in_stock({"type": "mol", "in_stock": 1}) is False

    def test_in_stock_true_is_purchasable(self):
        assert routes.in_stock({"type": "mol", "in_stock": True}) is True


class TestSummarizeRoute:
    def test_solved_route_reports_every_block_purchasable(self):
        summary = routes.summarize_route(LINEAR_SOLVED, score=0.9)
        assert summary["solved"] is True
        assert summary["steps"] == 2
        assert summary["depth"] == 2
        assert summary["n_building_blocks"] == 3
        assert summary["n_purchasable"] == 3
        assert summary["missing_building_blocks"] == []
        assert summary["score"] == 0.9

    def test_unsolved_route_names_what_cannot_be_bought(self):
        summary = routes.summarize_route(UNSOLVED)
        assert summary["solved"] is False
        assert summary["missing_building_blocks"] == ["CC(=O)OC(C)=O"]
        assert summary["n_purchasable"] == 1

    def test_empty_tree_is_not_solved(self):
        # No leaves at all means nothing was found, which is not the same as
        # "found a route needing no starting materials".
        assert routes.summarize_route({})["solved"] is False


class TestBestRoute:
    def test_solved_beats_unsolved_however_short(self):
        short_unsolved = {"solved": False, "depth": 1, "steps": 1, "score": 1.0}
        long_solved = {"solved": True, "depth": 5, "steps": 7, "score": 0.1}
        assert routes.best_route([short_unsolved, long_solved]) is long_solved

    def test_shorter_linear_route_wins_among_solved(self):
        convergent = {"solved": True, "depth": 2, "steps": 4, "score": 0.5}
        linear = {"solved": True, "depth": 4, "steps": 4, "score": 0.9}
        # Higher score, but twice the linear length: the chemist takes the
        # convergent one, so the policy score must not be the first key.
        assert routes.best_route([linear, convergent]) is convergent

    def test_score_breaks_a_genuine_tie(self):
        worse = {"solved": True, "depth": 2, "steps": 3, "score": 0.2}
        better = {"solved": True, "depth": 2, "steps": 3, "score": 0.8}
        assert routes.best_route([worse, better]) is better

    def test_no_routes_gives_none(self):
        assert routes.best_route([]) is None


class TestSummarizeSearch:
    def test_reports_the_chosen_route_and_the_counts(self):
        result = routes.summarize_search(
            "CCOc1ccccc1",
            trees=[LINEAR_SOLVED, UNSOLVED],
            scores=[0.9, 0.3],
            search_seconds=4.321,
            exhausted=False,
        )
        assert result["smiles"] == "CCOc1ccccc1"
        assert result["solved"] is True
        assert result["n_routes"] == 2
        assert result["n_solved_routes"] == 1
        assert result["steps"] == 2
        assert result["search_seconds"] == 4.32
        assert result["top_route"]["solved"] is True

    def test_no_routes_found_is_unsolved_with_no_step_count(self):
        result = routes.summarize_search("c1ccccc1", trees=[])
        assert result["solved"] is False
        assert result["n_routes"] == 0
        assert result["steps"] is None
        assert "top_route" not in result

    def test_exhausted_search_says_so(self):
        # The distinction a chemist acts on: no route found within the budget
        # is a reason to raise the budget, not a verdict on the molecule.
        result = routes.summarize_search("c1ccccc1", trees=[], exhausted=True)
        assert result["search_exhausted"] is True
        assert result["solved"] is False


class TestRenderRouteText:
    def test_solved_route_says_everything_is_available(self):
        text = "\n".join(routes.render_route_text(routes.summarize_route(LINEAR_SOLVED)))
        assert "2 step(s)" in text
        assert "in the configured catalogs" in text

    def test_unsolved_route_names_the_missing_material(self):
        text = "\n".join(routes.render_route_text(routes.summarize_route(UNSOLVED)))
        assert "Not purchasable" in text
        assert "CC(=O)OC(C)=O" in text

    def test_many_missing_materials_are_truncated(self):
        route = {
            "steps": 1,
            "depth": 1,
            "n_building_blocks": 5,
            "solved": False,
            "missing_building_blocks": ["a", "b", "c", "d", "e"],
        }
        text = "\n".join(routes.render_route_text(route))
        assert "and 2 more" in text
