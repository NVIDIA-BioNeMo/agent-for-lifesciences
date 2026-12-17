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

"""Workflow subgraphs for Aevom.

Each module defines a compiled subgraph that encodes one of the four
primary workflows from prompts.md as a deterministic LangGraph graph.
These subgraphs are exposed to the main agent as callable tools.
"""

import logging
from typing import Any, Optional

from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import StructuredTool

logger = logging.getLogger(__name__)

# How many agent turns a workflow subgraph gets. Unlike the main graph, none of
# the subgraphs routes to a `force_respond` of its own, so LangGraph's super-step
# budget is the only stop they have -- which is why `_run_subgraph` treats
# exhausting it as a result to report rather than an error to raise.
WORKFLOW_MAX_ITERATIONS = 25


def build_workflow_assembler(llm: Any, llm_with_tools: Any, system_prompt: str) -> Any:
    """The main graph's context assembler, for a workflow's own prompt.

    A workflow's history grows for up to ``WORKFLOW_MAX_ITERATIONS`` tool
    rounds, and it used to be sent whole on every one of them, with the state
    envelope appended to the system prompt. Through the assembler it gets the
    same budget, ladder, trailing envelope and reasoning handling the parent
    does -- including being charged for the tool schemas it binds.
    """
    from api.context import build_context_assembler

    client = getattr(llm, "client", None)
    return build_context_assembler(
        system_prompt,
        config=getattr(client, "config", None),
        tool_schemas=(getattr(llm_with_tools, "kwargs", None) or {}).get("tools"),
    )


async def cap_workflow_result(tool_name: str, text: str) -> str:
    """Bound a workflow's result the way every other tool's result is bounded.

    Workflows are LangChain tools rather than registry tools, so their output
    skipped ``ToolRegistry``'s response cap and reached the parent at any
    length. This runs the same cap: the overflow is stored as an artifact and
    the parent gets a head/tail preview naming it.
    """
    from api.graph.tools import _graph_storage_ctx
    from api.tools.base import ToolResult
    from api.tools.registry import get_registry

    result = ToolResult.text(text)
    try:
        await get_registry()._apply_response_budget(
            tool_name, None, result, text, _graph_storage_ctx.get()
        )
    except Exception:  # noqa: BLE001 - an uncapped result beats a failed workflow
        logger.warning(f"Could not cap the {tool_name} result", exc_info=True)
        return text
    return result.response_override or text


def _render_subgraph_result(result: dict[str, Any]) -> str:
    """Render a workflow's structured return as the tool response.

    Artifact references are listed explicitly because the parent cannot see
    the child's tool output and would otherwise have no way to name what was
    created.

    The measurements are not repeated here. The child's tools filed them in the
    ledger as they ran, so the parent's very next call shows them verbatim in
    [SESSION LOG]; listing them again put every number in the prompt twice.
    What crosses instead is where to find them.
    """
    parts = [result.get("summary") or "Workflow completed but produced no output."]

    artifacts = result.get("artifacts_created") or []
    if artifacts:
        parts.append(f"Artifacts created: {', '.join(artifacts)}")

    measured = [f for f in result.get("findings") or [] if f.get("summary")]
    if measured:
        labels = sorted(
            {f"T{f.get('turn_seq', 1)}.{f.get('iteration', 0)}" for f in measured}
        )
        parts.append(
            f"Measured during this workflow: {len(measured)} "
            f"result{'s' if len(measured) != 1 else ''}, recorded verbatim in "
            f"[SESSION LOG] under {', '.join(labels)}."
        )

    return "\n\n".join(parts)


def build_workflow_tools(llm: Any, tools: list[Any]) -> list[StructuredTool]:
    """Build LangChain tools that invoke workflow subgraphs.

    Each workflow subgraph is compiled and wrapped as a StructuredTool so
    the main agent's LLM can call it like any other tool. When invoked,
    the subgraph takes over, executes its multi-step sequence, and returns
    the final result to the main agent.

    Args:
        llm: ChatAevomLLM instance.
        tools: All LangChain tool wrappers (subgraphs pick the subset they need).

    Returns:
        List of StructuredTool wrappers for each workflow subgraph.
    """
    from api.graph.workflows.small_molecule import (
        build_small_molecule_graph,
        WORKFLOW_DESCRIPTION as SM_DESC,
    )
    from api.graph.workflows.structure_prediction import (
        build_structure_prediction_graph,
        WORKFLOW_DESCRIPTION as SP_DESC,
    )
    from api.graph.workflows.docking import (
        build_docking_graph,
        WORKFLOW_DESCRIPTION as DK_DESC,
    )
    from api.graph.workflows.protein_ligand import (
        build_protein_ligand_graph,
        WORKFLOW_DESCRIPTION as PL_DESC,
    )
    from api.graph.workflows.selectivity import (
        build_selectivity_graph,
        WORKFLOW_DESCRIPTION as SEL_DESC,
    )
    from api.graph.agent import NODES_PER_ITERATION
    from langchain_core.messages import HumanMessage
    from langgraph.errors import GraphRecursionError

    # Derived rather than fixed, for the reason spelled out on
    # api.graph.agent.GRAPH_RECURSION_LIMIT: a literal budget silently stops
    # meaning what it says the moment the node cycle changes shape.
    workflow_recursion_limit = WORKFLOW_MAX_ITERATIONS * NODES_PER_ITERATION

    sm_graph = build_small_molecule_graph(llm, tools)
    sp_graph = build_structure_prediction_graph(llm, tools)
    dk_graph = build_docking_graph(llm, tools)
    pl_graph = build_protein_ligand_graph(llm, tools)
    sel_graph = build_selectivity_graph(llm, tools)

    async def _run_subgraph(
        graph: Any,
        query: str,
        extra_state: Optional[dict[str, Any]] = None,
        *,
        workflow_name: str = "workflow",
    ) -> dict[str, Any]:
        """Stream a workflow subgraph, forwarding inner tool events to the
        shared workflow event queue so they appear on the frontend timeline.

        Wraps subgraph execution in an OpenTelemetry ``tool.{workflow_name}``
        span (OpenInference kind ``AGENT``) activated via
        ``start_as_current_span()``. Because LangGraph copies ``ContextVar``s
        into every subgraph node, all inner LLM calls and inner tool calls
        automatically nest under ``tool.{workflow_name}`` rather than dumping
        flat onto the outer reasoning iteration.
        """
        from opentelemetry.trace import Status, StatusCode

        from api.conversations import get_recorder
        from api.graph.state import refresh_state_from_backends
        from api.graph.tools import (
            _graph_storage_ctx,
            _graph_session_id_ctx,
            _graph_request_id_ctx,
            get_workflow_event_queue,
        )
        from api.telemetry import (
            active_tracer,
            resolve_parent_context,
            set_io,
            set_session_id,
            set_span_kind,
        )
        from api.tools.registry import get_registry
        from langchain_core.messages import AIMessage, ToolMessage

        storage = _graph_storage_ctx.get()
        session_id = _graph_session_id_ctx.get()
        request_id = _graph_request_id_ctx.get()
        wf_queue = get_workflow_event_queue()
        registry = get_registry()
        recorder = get_recorder()

        subgraph_config: dict[str, Any] = {
            "recursion_limit": workflow_recursion_limit,
            "configurable": {"storage": storage},
        }

        initial_state: dict[str, Any] = {
            "messages": [HumanMessage(content=query)],
            "viewer_state": {"is_empty": True, "structures": []},
            "storage_state": {"is_empty": True, "artifacts": []},
            "selections": [],
            "findings": [],
            "tool_budgets": [],
            "candidates": [],
            "exclusions": [],
            "nim_notices": [],
            "job_notices": [],
            "request_id": request_id,
            "session_id": session_id,
        }
        if extra_state:
            initial_state.update(extra_state)
        try:
            initial_state.update(
                await refresh_state_from_backends(initial_state, subgraph_config)
            )
        except Exception:
            logger.warning(
                "Could not seed the workflow with the session's state", exc_info=True
            )
        findings_before = len(initial_state["findings"])

        # Prevent inner graph events from leaking into the outer
        # astream_events stream. The inner graph uses identical node
        # names ("agent", "tools", etc.), which confuses the streaming
        # layer's event matching.
        token = var_child_runnable_config.set(None)
        final_content = ""
        with active_tracer().start_as_current_span(
            f"tool.{workflow_name}", context=resolve_parent_context()
        ) as wf_span:
            wf_span.set_attribute("tool.name", workflow_name)
            wf_span.set_attribute("tool.type", "workflow")
            set_span_kind(wf_span, "AGENT")
            set_session_id(wf_span, session_id)
            set_io(wf_span, input_value=query)
            try:
                async for event in graph.astream_events(
                    initial_state,
                    version="v2",
                    config=subgraph_config,
                ):
                    kind = event.get("event")
                    data = event.get("data", {})
                    name = event.get("name", "")
                    node = event.get("metadata", {}).get("langgraph_node", "")

                    if kind == "on_chat_model_stream" and node == "agent":
                        chunk = data.get("chunk")
                        if chunk and wf_queue is not None:
                            reasoning = getattr(chunk, "additional_kwargs", {}).get("reasoning")
                            if reasoning:
                                wf_queue.put_nowait({"workflow_reasoning": reasoning})

                    elif kind == "on_chat_model_end" and node == "agent":
                        output = data.get("output")
                        if not (output and isinstance(output, AIMessage)):
                            continue
                        if output.tool_calls:
                            if wf_queue is not None:
                                for tc in output.tool_calls:
                                    tc_id = tc.get("id", "")
                                    tc_name = tc.get("name", "")
                                    tc_args = tc.get("args", {})
                                    tool_def = registry.get(tc_name)
                                    summary = (
                                        tool_def.format_summary(tc_args)
                                        if tool_def
                                        else f"{tc_name} called"
                                    )
                                    wf_queue.put_nowait({
                                        "workflow_tool_call_start": {
                                            "id": tc_id,
                                            "name": tc_name,
                                            "args": tc_args,
                                            "summary": summary,
                                        }
                                    })
                        elif output.content:
                            final_content = output.content

                    elif kind == "on_tool_end" and node == "tools":
                        if wf_queue is not None:
                            output = data.get("output")
                            tool_call_id = ""
                            success = True
                            output_preview = ""
                            if isinstance(output, ToolMessage):
                                tool_call_id = output.tool_call_id or ""
                                raw = str(output.content)
                                success = "Error:" not in raw[:50]
                                output_preview = raw
                            wf_queue.put_nowait({
                                "workflow_tool_call_end": {
                                    "id": tool_call_id,
                                    "name": name,
                                    "success": success,
                                    "output_preview": output_preview,
                                }
                            })

                    elif kind == "on_chain_end" and name == "refresh_state":
                        output = data.get("output", {})
                        storage_state = output.get("storage_state", {})
                        if storage_state and not storage_state.get("is_empty", True):
                            artifacts = storage_state.get("artifacts", [])
                            if wf_queue is not None:
                                wf_queue.put_nowait({
                                    "workflow_storage_update": {
                                        "artifacts": artifacts,
                                    }
                                })

            except GraphRecursionError:
                # Running out of budget is an ordinary outcome for a subgraph that
                # has no other stop, so it crosses back as a result. Raised, it
                # would leave the tool through LangGraph's error handler and end the
                # user's whole turn -- discarding minutes of fetching and measuring
                # that the findings below still describe.
                logger.warning(
                    f"Workflow exhausted its {WORKFLOW_MAX_ITERATIONS}-iteration budget; "
                    "returning partial results"
                )
                note = (
                    f"This workflow used all {WORKFLOW_MAX_ITERATIONS} of its steps "
                    "without reaching a conclusion. Everything it established is "
                    "below; continue from there rather than starting it again."
                )
                final_content = f"{final_content}\n\n{note}" if final_content else note
                wf_span.set_attribute("workflow.hit_iteration_limit", True)
            except Exception as exc:
                wf_span.set_status(Status(StatusCode.ERROR, str(exc)[:500]))
                wf_span.record_exception(exc)
                raise
            finally:
                var_child_runnable_config.reset(token)

            set_io(wf_span, output_value=final_content)
            wf_span.set_attribute("tool.raw.output", final_content)
            wf_span.set_status(Status(StatusCode.OK))

        # Everything the child's tools recorded while it ran. They already
        # sit in the session ledger -- the recorder is request-scoped, so
        # subgraph tools file findings like any other -- but the parent
        # needs to know which of them are the answer to the call it just
        # made.
        child_findings: list[dict] = []
        if recorder is not None:
            child_findings = (await recorder.get_findings())[findings_before:]

        return {
            "summary": final_content,
            "artifacts_created": sorted(
                {
                    ref
                    for finding in child_findings
                    for ref in finding.get("output_refs") or []
                }
            ),
            "findings": child_findings,
        }

    async def run_small_molecule_analysis(query: str) -> str:
        return await cap_workflow_result(
            "run_small_molecule_analysis",
            _render_subgraph_result(
                await _run_subgraph(
                    sm_graph, query, workflow_name="run_small_molecule_analysis"
                )
            ),
        )

    async def run_structure_prediction(query: str) -> str:
        return await cap_workflow_result(
            "run_structure_prediction",
            _render_subgraph_result(
                await _run_subgraph(
                    sp_graph, query, workflow_name="run_structure_prediction"
                )
            ),
        )

    async def run_docking_workflow(query: str) -> str:
        return await cap_workflow_result(
            "run_docking_workflow",
            _render_subgraph_result(
                await _run_subgraph(
                    dk_graph, query, workflow_name="run_docking_workflow"
                )
            ),
        )

    async def run_protein_ligand_analysis(query: str) -> str:
        return await cap_workflow_result(
            "run_protein_ligand_analysis",
            _render_subgraph_result(
                await _run_subgraph(
                    pl_graph, query, workflow_name="run_protein_ligand_analysis"
                )
            ),
        )

    async def run_selectivity_analysis(
        ligands: list[str],
        target_label: str,
        counter_label: str,
        target_pdb_id: str = "",
        counter_pdb_id: str = "",
        target_ref: str = "",
        counter_ref: str = "",
        target_pocket_ligand: str = "",
        counter_pocket_ligand: str = "",
        target_pocket_residues: Optional[list[int]] = None,
        counter_pocket_residues: Optional[list[int]] = None,
        target_chain: str = "",
        counter_chain: str = "",
        notes: str = "",
        box_size: float = 0.0,
        exhaustiveness: int = 0,
    ) -> str:
        overrides: dict = {}
        if box_size:
            overrides.update(size_x=box_size, size_y=box_size, size_z=box_size)
        if exhaustiveness:
            overrides["exhaustiveness"] = exhaustiveness
        inputs = {
            "ligands": list(ligands or []),
            "protocol_overrides": overrides,
            "target": {
                "label": target_label or "on-target",
                "pdb_id": target_pdb_id,
                "ref": target_ref,
                "pocket_ligand": target_pocket_ligand,
                "pocket_residues": target_pocket_residues or [],
                "chain": target_chain,
            },
            "counter": {
                "label": counter_label or "off-target",
                "pdb_id": counter_pdb_id,
                "ref": counter_ref,
                "pocket_ligand": counter_pocket_ligand,
                "pocket_residues": counter_pocket_residues or [],
                "chain": counter_chain,
            },
            "notes": notes,
        }
        query = (
            f"Report the selectivity of {len(inputs['ligands'])} molecules for "
            f"{inputs['target']['label']} over {inputs['counter']['label']}."
            + (f" {notes}" if notes else "")
        )
        return await cap_workflow_result(
            "run_selectivity_analysis",
            _render_subgraph_result(
                await _run_subgraph(
                    sel_graph,
                    query,
                    extra_state={"inputs": inputs},
                    workflow_name="run_selectivity_analysis",
                )
            ),
        )

    workflow_tools = [
        StructuredTool.from_function(
            coroutine=run_small_molecule_analysis,
            name="run_small_molecule_analysis",
            description=SM_DESC,
        ),
        StructuredTool.from_function(
            coroutine=run_structure_prediction,
            name="run_structure_prediction",
            description=SP_DESC,
        ),
        StructuredTool.from_function(
            coroutine=run_docking_workflow,
            name="run_docking_workflow",
            description=DK_DESC,
        ),
        StructuredTool.from_function(
            coroutine=run_protein_ligand_analysis,
            name="run_protein_ligand_analysis",
            description=PL_DESC,
        ),
        StructuredTool.from_function(
            coroutine=run_selectivity_analysis,
            name="run_selectivity_analysis",
            description=SEL_DESC,
        ),
    ]

    # Structure prediction is OpenFold3 end to end; without the NVIDIA key that
    # serves it, the subgraph would fall back to every tool and wander.
    from api.tools.registry import nim_tools_unavailable

    if nim_tools_unavailable():
        workflow_tools = [t for t in workflow_tools if t.name != "run_structure_prediction"]

    logger.info(
        f"Built {len(workflow_tools)} workflow tools: "
        f"{[t.name for t in workflow_tools]}"
    )
    return workflow_tools
