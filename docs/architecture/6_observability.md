# 6. Observability

OpenTelemetry instrumentation, Arize Phoenix trace collection (split across `aevom` and `aevom-ops`), span hierarchy, OpenInference conventions, Phoenix Sessions, metrics, and feedback annotations.

## Telemetry Architecture

Telemetry is split into two isolated Arize Phoenix projects, each backed by its own `TracerProvider` registered with `batch=True` (`BatchSpanProcessor`) and `set_global_tracer_provider=False` (preventing FastAPI or third-party OTel libraries from exporting unsolicited spans):

- **`aevom` (`PHOENIX_PROJECT_NAME`, default `"aevom"`)** — interactive chat turns rooted at `chat_request`, with per-iteration, LLM, tool, workflow subgraph, inline compaction, and force-respond spans.
- **`aevom-ops` (`PHOENIX_OPS_PROJECT_NAME`, default `"aevom-ops"`)** — background and infrastructure spans (`blob.capacity`, `openshell.sandbox.wait_ready`, reconciler `job.*`, MD service `md.run`, and post-turn async compaction).

Span parentage is unified onto **standard OpenTelemetry ambient context** (`resolve_parent_context()` + `active_tracer()` / `ops_trace_scope()`), bridged across LangGraph's per-node ContextVar boundaries by a per-request `TurnTraceScope` stored in `RunnableConfig["configurable"]["trace_scope"]`.

```mermaid
flowchart TB
    subgraph backend ["Aevom Backend"]
        subgraph providers ["Dual Phoenix TracerProviders (batch=True, set_global_tracer_provider=False)"]
            ChatProv["Chat TracerProvider\nproject: aevom\nget_tracer() / active_tracer()"]
            OpsProv["Ops TracerProvider\nproject: aevom-ops\nget_ops_tracer() / ops_trace_scope()"]
        end

        subgraph instrumentation ["Interactive Chat Instrumentation (aevom)"]
            ChatSpan["ChatSpanContext\nRoot span: chat_request (AGENT)\nAttrs: session.id, input.value, output.value,\nllm.model_name, chat.*"]
            TraceScope["TurnTraceScope (backend/api/graph/tracing.py)\nPer-request scope in RunnableConfig\nCloses final iteration BEFORE chat_request"]
            IterSpan["IterationSpanContext\nChild span: reasoning_iteration.N (CHAIN)\nActivated per node via trace.use_span()"]
            LLMTrace["LLM Clients (client / anthropic / openai_responses)\nChild span: llm.stream / llm.complete (LLM)\nOpenInference messages + token_count + llm.raw.*"]
            ToolTrace["ToolRegistry.execute()\nChild span: tool.{name} (TOOL)\nActive in OTel context for nested sub-spans"]
            WfTrace["Workflow Subgraphs\nChild span: tool.run_*_workflow (AGENT)\nNests inner subgraph LLM + tool spans"]
        end

        subgraph ops_inst ["Background & Infra Instrumentation (aevom-ops)"]
            BlobCap["blob.capacity\nstorage/sweeper.py"]
            PoolWarm["openshell.sandbox.wait_ready\nsandbox/openshell_manager.py"]
            JobRec["job.queued / job.collect / job.finished\njobs/reconciler.py + jobs/telemetry.py"]
            PostCompact["Post-turn context.compaction -> llm.complete\ncontext/coordinator.py (ops_trace_scope)"]
        end

        TokenAcc["TokenAccumulator\nThread-safe token counter\nRecords input/output tokens"]
        TokenCounter["OTel Counter: llm_agent_tokens_total\nUnit: tokens"]

        FeedbackEndpoint["POST /api/feedback\nPhoenix client.spans.add_span_annotation()\nannotation_name: user_feedback"]
        SpanIdEmit["get_current_span_id()\nEmits span_id via SSE"]
    end

    subgraph md_svc ["MD Service"]
        MdRun["md.run -> md.{phase} / md.chunk\nservices/md/app/tracing.py"]
    end

    subgraph phoenix ["Arize Phoenix"]
        OTLP["OTLP Receiver\ngRPC :4317 / HTTP :6006"]
        ChatProj["Project: aevom\nTraces + Sessions (session.id)"]
        OpsProj["Project: aevom-ops\nInfra & Background Traces"]
        GraphQL["GraphQL API"]
        Annotations["Span Annotations\nuser_feedback"]
    end

    subgraph cli_tools ["CLI Debugging Tools"]
        PhoenixQuery["scripts/phoenix_query.py\nrecent, stats, errors, trace\n--ops / --project, --filter, --show-reasoning"]
        TestChat["scripts/test_chat.sh\nSend test + view trace"]
    end

    subgraph frontend ["Frontend"]
        FeedbackUI["Thumbs up/down buttons\nSends span_id + label"]
    end

    ChatProv -->|"OTLP batch"| OTLP
    OpsProv -->|"OTLP batch"| OTLP
    MdRun -->|"OTLP/HTTP (aevom-ops)"| OTLP
    OTLP --> ChatProj
    OTLP --> OpsProj
    ChatProj --> GraphQL
    OpsProj --> GraphQL

    ChatSpan --> TraceScope --> IterSpan
    IterSpan --> LLMTrace
    IterSpan --> ToolTrace
    IterSpan --> WfTrace
    TokenAcc --> TokenCounter

    FeedbackUI -->|"POST /api/feedback"| FeedbackEndpoint
    FeedbackEndpoint -->|"Phoenix client"| Annotations
    SpanIdEmit -->|"SSE span_id event"| FeedbackUI

    PhoenixQuery -->|"GraphQL"| GraphQL
```

## Span Hierarchy

### Interactive Chat Project (`aevom`)

```mermaid
flowchart TB
    subgraph trace ["Single Chat Request Trace (Project: aevom)"]
        ChatRequest["chat_request (AGENT, root)\nAttrs: session.id, input.value, output.value,\nllm.model_name, chat.total_iterations, chat.total_tool_calls"]

        Iter1["reasoning_iteration.1 (CHAIN)\nAttrs: iteration.number=1, iteration.tool_calls_count"]
        CompactIn["context.compaction (CHAIN, if triggered)\nAttrs: session.id, context.lcm.*"]
        CompactLLM["llm.complete (LLM)\nSummarizer call"]
        LLM1["llm.stream (LLM)\nAttrs: llm.model_name, llm.input_messages.*,\nllm.output_messages.*, llm.token_count.*, llm.raw.*"]
        Tool1["tool.{name} (TOOL)\nAttrs: session.id, tool.name, tool.arg.*, tool.raw.output"]
        SvcHTTP["tool_service.http"]
        SandboxClaim["openshell.sandbox.claim"]
        JobSub["job.submit"]
        SubQueryLLM["llm.complete (LLM, e.g. search_session_history)"]
        WfSpan["tool.run_*_workflow (AGENT)\nAttrs: session.id, input.value, output.value"]
        WfLLM["llm.stream (LLM)"]
        WfTool["tool.{inner} (TOOL)"]

        Iter2["reasoning_iteration.2 (CHAIN)\nAttrs: iteration.number=2, iteration.exit_reason=no_tool_calls"]
        LLM2["llm.stream (LLM, final response)"]

        ForceResp["force_respond (CHAIN, only if max_iterations hit)"]
        ForceLLM["llm.stream (LLM)"]
    end

    ChatRequest --> Iter1
    ChatRequest --> Iter2
    ChatRequest --> ForceResp

    Iter1 --> CompactIn
    CompactIn --> CompactLLM
    Iter1 --> LLM1
    Iter1 --> Tool1
    Iter1 --> WfSpan
    Tool1 --> SvcHTTP
    Tool1 --> SandboxClaim
    Tool1 --> JobSub
    Tool1 --> SubQueryLLM
    WfSpan --> WfLLM
    WfSpan --> WfTool

    Iter2 --> LLM2
    ForceResp --> ForceLLM
```

### Ops / Infrastructure Project (`aevom-ops`)

```mermaid
flowchart TB
    subgraph ops ["Background & Infra Traces (Project: aevom-ops)"]
        BlobCap["blob.capacity\nEvery 15m (Redis leader lock)"]
        PoolWarm["openshell.sandbox.wait_ready\nBackground spare sandbox warmup"]
        JobOps["job.queued / job.upstream_submit / job.resumed /\njob.collect (-> tool_service.http) / job.finished"]
        MdRun["md.run -> md.{phase} / md.chunk\n(from services/md)"]
        PostCompact["context.compaction (CHAIN, async_precomputed=true, session.id)"]
        PostCompactLLM["llm.complete (LLM)"]
    end

    PostCompact --> PostCompactLLM
```

## Span Attribute Reference

All production spans emit **OpenInference semantic conventions** (so Phoenix 13.x renders chat messages, reasoning, tool calls, token counts, and **Sessions** natively) **alongside** Aevom's custom attributes (`chat.*`, `llm.raw.*`, `llm.usage.*`, `tool.*`) used by `/api/feedback`, `scripts/phoenix_query.py`, `scripts/campaign_run.py`, and `scripts/profile_run.py`.

### Chat Request Span (`chat_request`)

| Attribute | Type | Description |
|-----------|------|-------------|
| `openinference.span.kind` | string | `"AGENT"` |
| `session.id` | string | Session ID (groups multi-turn chats in Phoenix **Sessions** tab) |
| `input.value` | string | User prompt for this turn |
| `output.value` | string | Final assistant response for this turn |
| `llm.model_name` | string | Configured model name |
| `chat.session_id` | string | Session ID (legacy join key) |
| `chat.user_message` | string | Full user message (no truncation) |
| `chat.total_iterations` | int | Total reasoning iterations |
| `chat.total_tool_calls` | int | Total tool calls made |
| `chat.hit_iteration_limit` | bool | Whether max iterations was reached |
| `llm.model` | string | Model name (legacy) |

> Token totals (`llm.token_count.*`) are intentionally emitted **only** on `LLM` spans (not on `chat_request`), because Phoenix sums `llm.token_count.*` across spans in a trace.

### LLM Spans (`llm.stream`, `llm.complete`)

Emitted consistently across `LLMClient`, `AnthropicLLMClient`, and `OpenAIResponsesClient` via `record_llm_request_openinference()` / `record_llm_response_openinference()`:

| Attribute | Type | Description |
|-----------|------|-------------|
| `openinference.span.kind` | string | `"LLM"` |
| `llm.model_name` | string | Model name (OpenInference) |
| `llm.input_messages.{i}.message.*` | string | Structured OpenInference input messages (role, content, tool_calls) |
| `llm.output_messages.0.message.*` | string | Structured OpenInference assistant output (reasoning + content, tool_calls) |
| `llm.tools.{i}.tool.json_schema` | string | Advertised tool schemas |
| `llm.token_count.prompt` / `.completion` / `.total` | int | OpenInference token counts (+ optional `prompt_details.cache_read`, `prompt_details.cache_write`, `completion_details.reasoning`) |
| `input.value` / `output.value` | string | Latest user/tool input and assistant response |
| `llm.model` | string | Model name (legacy) |
| `llm.temperature` / `llm.max_tokens` | float / int | Generation parameters |
| `llm.tools_count` / `llm.tool_calls_count` / `llm.tool_calls` | int / string | Tool count and comma-separated called tool names |
| `llm.has_reasoning` | bool | Whether reasoning content returned |
| `llm.raw.reasoning` / `llm.raw.content` / `llm.raw.tool_calls` | string | Untruncated reasoning, response content, and tool calls JSON |
| `llm.usage.input_tokens` / `output_tokens` / `cached_tokens` | int | Legacy usage attributes |

### Reasoning Iteration & Force-Respond Spans

| Span / Attribute | Type | Description |
|------------------|------|-------------|
| `reasoning_iteration.N` | `CHAIN` | Per-iteration container span (`iteration.number`, `iteration.messages_count`, `iteration.tool_calls_count`, `iteration.reasoning_length`, `iteration.exit_reason`) |
| `force_respond` | `CHAIN` | Container span created when `max_iterations` is hit; nests any pre-response compaction and the forced final `llm.stream` under `chat_request` |

### Tool & Workflow Spans

| Attribute | Type | Description |
|-----------|------|-------------|
| `openinference.span.kind` | string | `"TOOL"` for regular tools (and validation errors); `"AGENT"` for `tool.run_*_workflow` subgraphs |
| `session.id` | string | Session ID |
| `input.value` / `output.value` | string | Tool arguments JSON / query and result text |
| `tool.name` | string | Tool or workflow name |
| `tool.type` | string | `local`, `container`, `nvidia_api`, `external_api`, `workflow` |
| `tool.data_io_category` | string | `text_only`, `output_stores`, `input_retrieves`, `both` |
| `tool.arg.{key}` | string | Tool arguments (truncated at 500 chars for UI) |
| `tool.raw.arguments` / `tool.raw.output` | string | Full untruncated JSON arguments and output |
| `tool.result.content_type` / `tool.result.success` | string / bool | Result type and success status |
| `tool.error` / `tool.validation_error` | string / bool | Error message or Pydantic validation failure flag |
| `tool.source` / `tool.adapted` | string / bool | `builtin` or `mcp` |

### Background Job & Infrastructure Spans (`aevom-ops`)

Background jobs (`MDeq`, `MDsm`) outlive the chat request that started them. `job.submit` happens during an active tool call and therefore nests under `tool.{name}` in `aevom`; all subsequent reconciler lifecycle spans run out-of-band in `aevom-ops`, each carrying `job.id` and `session.id` so a job's history is `job.id == '<id>'`:

| Span | Project | When | Attributes beyond common (`job.id`, `job.type`, `job.tool`, `session.id`, `job.upstream_id`) |
|------|---------|------|--------------------------------------------------------------------------------------------|
| `job.submit` | `aevom` (child of tool) | Job row created (`JobManager.submit_background`) | `job.depends_on` |
| `job.upstream_submit` | `aevom-ops` | Queued job handed to its service after dependency completes | |
| `job.queued` | `aevom-ops` | Service reports the job running for the first time | `job.queue_wait_s` |
| `job.resumed` | `aevom-ops` | Reconciler restarts a job its service lost | `job.resume_reason`, `job.resume_attempt`, `job.resumed_from` |
| `job.collect` | `aevom-ops` | Around storing a finished job's outputs (nests `tool_service.http`) | `job.artifacts` |
| `job.finished` | `aevom-ops` | Completed, failed, or cancelled | `job.status`, `job.wall_s`, `job.ns_per_day`, `job.simulated_ps`, `job.platform`, `job.device`, `job.warnings`, `job.error` |

The MD service sends its spans (OTLP/HTTP, `MD_OTLP_TRACES_ENDPOINT`) to `PHOENIX_OPS_PROJECT_NAME` (`aevom-ops`): one `md.run` per job run, a child span per phase (`md.prepare`, `md.minimize`, `md.nvt_heat`, `md.npt_restr`, `md.npt_free`, `md.production`, ...), and one `md.chunk` per stored `MDsm` chunk.

`blob.capacity` is emitted every 15 minutes to `aevom-ops` by one API replica (picked via Redis lock): `blob.bytes`, `blob.sessions`, `blob.cap_bytes`, and `blob.used_fraction`.

Post-turn async LCM compaction (`run_post_turn_compaction()`) runs inside `ops_trace_scope()` so `context.compaction` (`context.lcm.async_precomputed=true`, `session.id`) and its summarizer `llm.complete` nest together in `aevom-ops`.

Example queries (Phoenix span filter syntax, in project `aevom-ops` or via `python3 scripts/phoenix_query.py --ops`):

```text
name == 'job.queued'                                        # queue_wait_s per job
name == 'job.finished' and attributes['job.status'] == 'failed'
name == 'job.finished' and attributes['job.type'] == 'MDsm'  # ns_per_day, wall_s
name == 'md.run' and attributes['md.platform'] != 'CUDA'     # runs that fell back to CPU
name == 'blob.capacity'                                      # store usage over time
name == 'context.compaction'                                 # post-turn async compaction
```

## Metrics

| Metric | Type | Unit | Description |
|--------|------|------|-------------|
| `llm_agent_tokens_total` | Counter | tokens | Cumulative LLM tokens consumed (input + output) |

Metrics are exported only when `AEVOM_OTEL_METRICS_ENDPOINT` names an OTLP metrics collector. Phoenix accepts traces only (exporting metrics to it fails with `UNIMPLEMENTED`), so job and storage metrics are recorded as span attributes in `aevom-ops`.

## CI Contract Enforcement

`backend/api/tests/test_telemetry_hierarchy.py` runs real `stream_graph()`, `build_agent_graph()`, workflow subgraphs, inline/post-turn compaction, `force_respond`, all three LLM clients, and ops emitters against dual `InMemorySpanExporter`s (`chat` and `ops`) in ~1.5s as part of `make test-fast` and CI `unit-tests`, locking down single-root trees, `child.end_time <= parent.end_time` lifetimes, nested tool sub-spans, ops project isolation, OpenInference attributes, and global `TracerProvider` non-registration.

## Source References

- `backend/api/telemetry.py` -- dual `init_telemetry()` providers, `get_tracer()`, `get_ops_tracer()`, `active_tracer()`, `ops_trace_scope()`, `resolve_parent_context()`, `ChatSpanContext`, `IterationSpanContext`, OpenInference helpers, `TokenAccumulator`, `flush_spans()`
- `backend/api/graph/tracing.py` -- per-request `TurnTraceScope` carried in LangGraph `RunnableConfig`, `use_node_iteration()`, `use_node_force_respond()`
- `backend/api/graph/streaming.py` -- `ChatSpanContext` + `TurnTraceScope` lifecycle, `output.value`, SSE `span_id` emission
- `backend/api/graph/agent.py` -- node trace scopes in `agent_node`, `tool_node`, `force_respond_node`
- `backend/api/graph/workflows/__init__.py` -- `tool.{workflow_name}` (`AGENT`) subgraph span wrapper
- `backend/api/context/compaction.py` & `coordinator.py` -- active `context.compaction` span (inline under chat, post-turn under `ops_trace_scope()`)
- `backend/api/llm/{client,anthropic_client,openai_responses_client}.py` -- OTel-native parenting + shared OpenInference LLM helpers
- `backend/api/tools/registry.py` & `backend/api/graph/tools.py` -- `tool.{name}` execution and validation-error spans
- `backend/api/jobs/telemetry.py` & `reconciler.py` -- in-turn `job.submit` vs. `aevom-ops` reconciler spans
- `backend/api/sandbox/openshell_manager.py` -- in-turn `openshell.sandbox.claim` vs. `aevom-ops` `openshell.sandbox.wait_ready`
- `backend/api/storage/sweeper.py` -- `CapacityReporter` (`blob.capacity` in `aevom-ops`)
- `services/md/app/tracing.py` -- `RunTrace` (`md.run`, phase, and chunk spans in `aevom-ops`)
- `scripts/phoenix_query.py` -- CLI for querying Phoenix traces (`--ops`, `--project`, `recent`, `stats`, `errors`, `trace`)
- `backend/api/tests/test_telemetry_hierarchy.py` -- end-to-end CI trace-tree contract suite
