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

"""Structure Prediction workflow subgraph.

Workflow 3 from prompts.md:
  Fetch sequence -> (optional) MSA Search -> OpenFold3 -> Visualize

Trigger: "Predict structure", "fold this sequence", "show complex of X and Y"
"""

import logging
from typing import Annotated, Any, Literal, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

logger = logging.getLogger(__name__)

WORKFLOW_DESCRIPTION = (
    "Run an AI structure prediction workflow using Boltz-2 (default) or OpenFold3. "
    "Fetches the protein sequence from UniProt, aligns homologous sequences (MSA) "
    "for higher prediction quality, predicts the 3D protein or protein-ligand "
    "complex structure, and visualizes the result. Use this when the user asks to "
    "predict, fold, or model a protein structure or protein-ligand complex."
)


class StructurePredictionState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    viewer_state: dict
    storage_state: dict
    selections: list[dict]
    findings: list[dict]
    tool_budgets: list[dict]
    candidates: list[dict]
    exclusions: list[dict]
    request_id: str
    session_id: str


STRUCTURE_PREDICTION_SYSTEM = """You are executing the Structure Prediction workflow.
Your task is to predict a 3D structure and visualize it.

Choose the predictor first:
- boltz2 (DEFAULT): primary predictor for single proteins, multi-chain assemblies,
  and protein-ligand complexes (with optional binding affinity estimation). Takes
  SMILES or 1-3 char CCD codes directly without needing a CCD lookup.
- openfold3: optional alternative when OpenFold3 is explicitly requested or for a
  4-5 char CCD cofactor.

Steps:
1. Use fetch_protein_sequence(gene_name=...) to get the protein sequence reference
2. If a named small molecule is involved, call search_pubchem(name="...") to get its SMILES
3. Call boltz2 (MSA is searched and cached automatically per protein chain unless msa_ref is supplied):
   - Single protein: boltz2(sequence_ref="...")
   - Protein-ligand: boltz2(polymers=[{"molecule_type": "protein", "sequence_ref": "..."}], ligands=[{"smiles": "...", "predict_affinity": true}])
   - Explicit OpenFold3 request: openfold3(sequence_ref="...") or openfold3(molecules=[...])
4. Call visualize_pdb with the resulting reference (`visualize_pdb` reads both mmCIF and PDB directly)
5. Summarize the prediction result and confidence metrics (pLDDT, pTM, ipTM)

IMPORTANT: Always complete visualization. Do not stop after prediction.
Boltz-2 returns an mmcif reference. visualize_pdb accepts it directly; use
convert_structure only when a downstream tool needs PDB.
A Boltz-2 pIC50 is a model estimate for ranking, not a measured affinity.
"""


def build_structure_prediction_graph(
    llm: Any,
    tools: list[Any],
) -> Any:
    """Build the structure prediction subgraph."""
    from api.graph.workflows import build_workflow_assembler

    relevant_names = {
        "fetch_protein_sequence",
        "search_pubchem",
        "msa_search",
        "boltz2",
        "openfold3",
        "convert_structure",
        "visualize_pdb",
        "lookup_ccd_code",
    }
    workflow_tools = [t for t in tools if t.name in relevant_names]
    if not workflow_tools:
        workflow_tools = tools

    llm_with_tools = llm.bind_tools(workflow_tools)
    assemble = build_workflow_assembler(llm, llm_with_tools, STRUCTURE_PREDICTION_SYSTEM)

    async def agent_node(state: StructurePredictionState) -> dict:
        response = await llm_with_tools.ainvoke(assemble(state))
        return {"messages": [response]}

    def should_continue(state: StructurePredictionState) -> Literal["tools", "__end__"]:
        messages = state["messages"]
        if not messages:
            return "__end__"
        last = messages[-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "__end__"

    async def refresh_node(
        state: StructurePredictionState, config: Optional[RunnableConfig] = None
    ) -> dict:
        from api.graph.state import refresh_state_from_backends

        return await refresh_state_from_backends(state, config)

    async def await_pending_ops_node(state: StructurePredictionState) -> dict:
        from api.graph.tools import drain_pending_ops

        unacked = await drain_pending_ops(timeout=10.0)
        if unacked:
            logger.warning(f"await_pending_ops: unacknowledged ops: {unacked}")
        return {}

    tool_node = ToolNode(workflow_tools)

    graph = StateGraph(StructurePredictionState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("await_pending_ops", await_pending_ops_node)
    graph.add_node("refresh_state", refresh_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("tools", "await_pending_ops")
    graph.add_edge("await_pending_ops", "refresh_state")
    graph.add_edge("refresh_state", "agent")

    return graph.compile()
