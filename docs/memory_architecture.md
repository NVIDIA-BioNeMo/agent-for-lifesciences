# Agentic Memory and Context Architecture

How Aevom remembers what it has done, and how it decides what to show the model.

## Audience

- **System architects** evaluating the design: start with [The organizing idea](#the-organizing-idea) and [Why not the obvious alternatives](#why-not-the-obvious-alternatives).
- **Aevom engineers** changing this code: [Layer reference](#layer-reference) and [Invariants](#invariants-do-not-break-these) are the parts you will need before touching anything.
- **Agents working on Aevom**: [Invariants](#invariants-do-not-break-these) and [Where things live](#where-things-live) are the load-bearing sections. Read the invariants before proposing a change to the ladder or the envelope.
- **Engineers building something similar**: the design generalizes only partway, and [What transfers and what does not](#what-transfers-and-what-does-not) says which half.

---

## The organizing idea

Before this architecture, the conversation record and the model's context were the same object. Because they were the same object:

- The record could only be as long as the context window allowed.
- The frontend owned both, and it kept only `role` and `content`, so tool calls, tool results, and reasoning were discarded between user turns.
- Any attempt to bound the context necessarily destroyed the record.

The architecture splits them in two:

- The **backend owns a durable, queryable record** of everything that happened.
- A separate **explicit assembler renders a view** of that record into a prompt, under a declared token budget.

```mermaid
flowchart TB
    subgraph record ["Durable Record (backend owned, unbounded, lossless)"]
        Msgs["conversations / turns / messages"]
        DAG["conversation_summary_nodes (LCM Summary DAG: d0 leaves + d1+ condensed)"]
        Findings["findings ledger (typed scalars + collapsed refs)"]
        Artifacts["data_artifacts"]
    end
    subgraph assembly ["Context Assembly & Async Compaction (bounded)"]
        Coordinator["PendingSummaryCoordinator (async post-turn @ 65%)"]
        Assembler["ContextAssembler"]
        Budget["context_window budget + usage.prompt_tokens anchor"]
        Compaction["LCM 3-level compaction (Normal -> 2x Retry -> Deterministic)"]
        Ladder["4-level degradation ladder"]
    end
    subgraph consumers ["Consumers (must stay in parity)"]
        Prod["production LangGraph agent"]
        Train["training rollout loop"]
    end
    Msgs --> Assembler
    DAG --> Assembler
    Findings --> Assembler
    Artifacts --> Assembler
    Budget --> Assembler
    Msgs --> Coordinator
    Coordinator --> Compaction
    Assembler --> Compaction
    Compaction --> DAG
    Compaction --> Ladder
    Ladder --> Prod
    Ladder --> Train
    Findings -.->|"search_session_history (4-store + expand_id + question)"| Prod
    DAG -.->|"expand_id='sum_*' / 'T*'"| Prod
    Msgs -.->|"scope='transcript' / sub-query"| Prod
```

### The domain advantage

Most agent memory systems must summarize prose, and accept the loss and the hallucination risk that comes with it. Aevom does not have to.

A dock produces a number. A fold produces pLDDT and ipTM. Both produce references into an artifact store that already exists. Those are **facts**, and facts can be recorded once and re-rendered deterministically — no model call, no hallucination, no per-request latency.

That is why the centerpiece of this design is a typed ledger rather than a summarizer. The three lines below are permanent, cost nothing to produce, and are what make "re-dock that ligand to recover the -9.5 we measured twenty iterations ago" unnecessary:

```
[SESSION LOG]
T1.2 vina_dock(ligand=sdf_a1b2c3d4, receptor=pdb_b2c3d4e5) -> -9.50 kcal/mol [sdf_c3d4e5f6]
T1.4 vina_dock(ligand=sdf_d4e5f6a7, receptor=pdb_b2c3d4e5) -> -6.10 kcal/mol [sdf_e5f6a7b8]
T2.1 molecule_info(sdf_d4e5f6a7) -> MW 412.5, LogP 4.8, TPSA 62.3
```

---

## Layer reference

The system is seven layers. Layers 0–2 build the record; 3–5 render and retrieve from it; 6 folds the oldest context into a model-written summary once the prompt crosses a threshold. Layer 6 was first measured and not built; re-measuring the fixed floor (see Layer 6) is what changed that.

### Layer 0 — The conversation record lives server-side

Six tables in [backend/api/db/models.py](../backend/api/db/models.py), keyed on the `session_id` minted by `/api/session/create`:

| Table | Holds | Notable columns |
| --- | --- | --- |
| `conversations` | One transcript | `session_id`, `model_id` |
| `turns` | One user message plus the agent's whole response | `seq` (1-based, drives `T{turn}` numbering) |
| `messages` | Every message, with everything the model produced | `reasoning`, `tool_calls`, `tool_call_id`, `extra` |
| `conversation_summary_nodes` | Append-only Lossless Context Management (LCM) Summary DAG | `id` (`sum_<16hex>`), `kind` (`leaf`/`condensed`), `depth`, `min_turn_seq`, `max_turn_seq`, `child_ids`, `superseded_by_id`, `artifact_refs`, `summary_source` |
| `conversation_compactions` | Legacy single-blob compaction fallback (promoted into DAG roots if encountered) | `through_turn_seq`, `content` |
| `findings` | One row per tool execution | `scalars`, `input_refs`, `output_refs`, `summary` |

The `messages` columns are the point: `reasoning`, `tool_calls`, and `tool_call_id` are exactly the fields the frontend used to drop. A compaction never deletes or rewrites a message or an earlier summary node: the record stays complete, superseded leaf nodes remain inspectable via `search_session_history(expand_id="sum_...")`, and `GET /api/conversation` and state-file export still return every message.

**API contract.** `POST /api/chat` takes `session_id` plus only the new user message. The turn is seeded by `ConversationStore.get_context_transcript`: the active (non-superseded) `conversation_summary_nodes` roots rendered as `<summaries>` XML plus the messages of the turns after `max(max_turn_seq)`, so a long conversation costs a bounded read while keeping earlier leaf nodes byte-identical across turns. Each rehydrated user message carries its `turn_seq` in `additional_kwargs`, which is how the assembler knows which turns the DAG covers. `GET /api/conversation/{session_id}` returns the full transcript and findings; the frontend renders from that rather than owning history. The old whole-transcript `messages` field is still accepted for eval harnesses and scripts, and ignored when `message` is set.

**Model switching.** A switch starts a new conversation against the same session. Artifacts and findings carry across because chemistry is model-independent; the transcript starts fresh because chat templates and tokenizers are not.

**Ephemerality.** `conversations`, `turns`, `messages`, `conversation_summary_nodes`, `conversation_compactions`, and `findings` are dropped and recreated on backend restart, alongside `data_artifacts`. This is not convenience — transcripts, summary nodes, and findings name artifact references, so keeping a transcript whose refs have been dropped would leave the model reading about data it can no longer load.

**Recording is incremental and whitespace-sanitized**, not end-of-run. [`TurnRecorder`](../backend/api/conversations/recorder.py) takes a short-lived DB session per write, strips pathological degenerate whitespace runs (`>=5` consecutive newlines and `>=32` consecutive spaces/tabs, such as trailing `65k`-newline decoding glitches) before persisting assistant messages, and commits. A user who interrupts a long tool chain still leaves behind everything that happened up to that point — which is precisely the trajectory the next turn needs. Every method swallows its own failures: a dock that ran is worth more than the row describing it.

### Layer 1 — Cap tool output at the choke point

Every tool result funnels through one function, and it had no length bound. The storage pattern kept SDF and PDB payloads out of context, but a tool that *returns text* — `python_execute` printing a coordinate array, `load_skill` returning a document body — was exempt.

The budget in [backend/api/tools/base.py](../backend/api/tools/base.py) applies the same storage pattern to text: overflow becomes an artifact, and the model gets a head/tail preview plus the reference and a pointer to read it with `python_execute`.

| Tool | `max_response_tokens` | Why |
| --- | --- | --- |
| default | 2000 | |
| `python_execute` | 1800 | Sandbox output is arbitrary by nature, but an analog table must fit |
| `load_skill`, `load_skill_resource` | 1200 | Author-controlled prose of unbounded length |

The head gets 60% of the surviving budget: tool output is front-loaded, but the tail usually holds the summary line the model actually wants.

The cap is applied in `ToolRegistry`, not in the tool, and writes to `ToolResult.response_override` rather than mutating `data`. Visualization, training export, and telemetry (`tool.raw.output`) all continue to see the uncapped result.

The workflow subgraph tools are LangChain tools rather than registry tools and used to skip the cap entirely; `cap_workflow_result` in [workflows/\_\_init\_\_.py](../backend/api/graph/workflows/__init__.py) now runs the same registry function over their result.

**Repeated reads collapse.** A skill body is a document, not a measurement: loading the same skill twice returns the same text. The assembler keeps only the newest successful copy of each identical `load_skill` / `load_skill_resource` call and replaces older ones with a pointer, call ids intact (`drop_repeated_reads`; `drop_repeated_reads_in_input` on the training side).

### Layer 2 — The findings ledger

Written by `ToolRegistry._record_finding` after every tool execution, success or failure. Extraction lives in [backend/api/conversations/findings.py](../backend/api/conversations/findings.py) and is mostly plumbing, because the Vina, `dock_library`, Boltz-2, and OpenFold3 tools already parse these values into `metadata` (supplemented by structured regex extraction for unambiguous statistical outputs from `python_execute`).

Canonical scalars: `affinity_kcal_mol`, `top_affinity_kcal_mol`, `n_compounds`, `conserved_waters`, `plddt`, `iptm`, `ptm`, `confidence`, `molecular_weight`, `logp`, `tpsa`, `loo_roc_auc`, `num_actives`, `pearson_r`, `spearman_rho`, `p_value`, `r2`, `rmse`, `mae`. Several source keys map onto one canonical name — OpenFold3's API and the viewer metadata disagree, and the ledger normalizes.

Rendered scalars carry units (`-9.50 kcal/mol`, `Pearson r=0.0404`, `Spearman rho=-0.0539`). `-9.5` on its own invites the model to compare it against a pLDDT.

Three subtleties worth knowing:

- **Multi-record slice references are collapsed.** A batch tool like `dock_library` prints up to 40 pose slice handles (`sdf_64014af4:1 .. sdf_64014af4:40`) in its prose table. Listing all 40 in `output_refs` and `summary` bloated single finding lines to ~750 chars and caused `search_session_history` to overflow its 2,000-token response cap. `collapse_slice_refs` and `format_collapsed_refs_with_counts` in [lcm_dag.py](../backend/api/context/lcm_dag.py) collapse multi-slice bursts to their base artifact (`sdf_64014af4 (40 slices)`), shrinking batch finding lines 8× while keeping single-record slices (`sdf_lib:1`) verbatim.
- **`python_execute` announces its artifacts and statistical syntheses in its own text.** The extractor scans successful tool output for reference patterns and unambiguous statistical correlation outputs (`Pearson r`, `Spearman rho`, `p-value`, `R2`, `RMSE`, `MAE`, sample `n`), turning SAR analyses into permanent, searchable ledger entries. It does *not* scan failed output — a reference named in an error message is not an output that exists.
- **`search_session_history` is excluded from both the ledger and overflow `text_*` wrapping** (`_NOT_FINDINGS` in [registry.py](../backend/api/tools/registry.py) and `store_overflow_artifact = False` on `SearchSessionHistoryTool`). Recording a search as a finding makes it findable by the next search; wrapping a search result into a `text_*` overflow artifact caused models to burn 10+ `python_execute` calls unpacking nested `text_* -> text_*` blobs. `load_skill` and `load_skill_resource` are excluded from findings too: reading instructions measures nothing.
- **`get_findings` keeps the newest rows, and `format_session_log` stratifies by turn.** `get_findings` is bounded at 200 newest rows; when `[SESSION LOG]` exceeds `MAX_FINDINGS_IN_PROMPT` (40), `format_session_log` pins up to 12 high-salience milestone entries from earlier evicted turns (receptor prep, batch docking screens, Boltz-2 folds, and statistical correlations) ahead of the 28 most recent entries so a 35-call loop in a later turn never erases Turn 1–3 milestones. Similarly, `format_storage_state` collapses homogeneous bursts (`>8` `mmcif` or `text` items) and pins foundational inputs (`csv` tables, multi-record `sdf` libraries, uploaded/prepared `pdb` receptors) within `MAX_STORAGE_ARTIFACTS_IN_PROMPT` (20).

### Layer 3 — Budgeted context assembly

[`ContextAssembler`](../backend/api/context/assembler.py) replaces the old `build_state_modifier`, keeping the same call signature so `agent_node` is unchanged. The workflow subgraphs use it too (`build_workflow_assembler`), with their own system prompts.

**Layout.** Every call is sent in this order:

```
tool schemas  ->  static system prompt (+ LCM summary DAG)  ->  trajectory  ->  state envelope
```

Everything before the envelope is byte-identical from one iteration to the next — and across turns, until the next compaction — so a provider's prefix cache covers all of it. The envelope (viewer, storage, `[SESSION LOG]`, candidates, budgets, notices) changes after nearly every tool call, which is why it is last: appended to the system prompt, as it used to be, it invalidated the cache for the whole conversation on every iteration.

**Fill order.** A fixed floor first — system prompt, tool schemas, state envelope — then the current user message and the turn in progress, then earlier turns newest to oldest.

The session log lives in the envelope, in the floor, for a specific reason: it holds every number the session measured, so degrading or compacting the trajectory cannot lose a measurement, only the prose around it.

**The envelope as a message.** `build_envelope_message` in [state/format.py](../backend/api/state/format.py) renders it, beginning with `ENVELOPE_PREFIX` (`[VIEWER STATE:`) and ending with a line saying it is not from the user. The assembler sends it as a marked `HumanMessage`; the provider bridge picks the role: a `user` text block after the tool results on Anthropic, a trailing `developer` item on OpenAI, and `ModelConfig.envelope_role` (default `user`; `system` on the Nemotron 3 entries, whose templates drop earlier assistant turns' reasoning after a user message) on chat completions. The envelope is never recorded in the transcript. Anything added to an assembled prompt after the fact goes *before* it (`insert_before_envelope`) — `force_respond`'s stubs must stay next to the call they answer.

**What is dropped before measuring.** Three things leave the prompt before the ladder sees it, because they duplicate something else:

- **Reasoning of finished turns.** A finished turn is answered; its conclusion is in its closing text and its numbers in the session log. Its `reasoning` and the provider-native thinking layout are dropped (`Turn.strip_reasoning`). Within the turn in progress, a degraded exchange loses its plain `reasoning` text but keeps Anthropic's signed thinking blocks, which the tool loop requires. Skipped entirely for `requires_thought_signatures` models.
- **Repeated document reads** (Layer 1).
- **The tool list in the system prompt.** Every model's Jinja template used to print each tool's description, which the bound schemas already carry — about 21k tokens sent twice on every call. The templates now say only that tools are provided.

**The ladder.** Content is degraded, not dropped:

| Level | Name | What the model sees |
| --- | --- | --- |
| 0 | `LEVEL_VERBATIM` | The message as it was |
| 1 | `LEVEL_PREVIEW` | First 400 chars of each tool result, plus its artifact refs and a pointer to `python_execute` |
| 2 | `LEVEL_COLLAPSED` | Each call and result reduced to one line: first line plus refs |
| 3 | `LEVEL_SUMMARY` | The whole turn as its finding lines plus its closing assistant text; no tool calls survive |

Escalation is oldest-first within a level before moving to the next level, so a small overrun costs a little context from the oldest turn rather than flattening everything.

At level 1 the **reference matters more than the text**. A model that can still see `pdb_c3c3c3c3` can pass it to another tool or read it with `python_execute`; a model shown 400 characters of a PDB file can do neither.

Level 2 is safe to be this aggressive *because* the `[SESSION LOG]` in the envelope holds the scalars verbatim. What is dropped is prose, not measurement.

The ladder is recomputed on every call, so once it is active the boundary of what it degrades moves with each new exchange, and the prompt prefix — and the cache — moves with it. Compaction (Layer 6) runs first precisely so the ladder is rarely needed; it remains the last line of defense when a summary cannot be written.

**Budget.** `context_window - max_tokens - CONTEXT_SAFETY_MARGIN_TOKENS (2048) - tool schema cost`. Bound tool schemas go out on every call, so they are charged. A model that declares no `context_window` yields no budget, and assembly degenerates to "build the prompt and send it" — deliberately distinct from a computed budget of zero, which means the floor alone consumed the window and is a real problem worth reporting.

**Estimation and provider `usage.prompt_tokens` calibration anchor.** Baseline character estimation is `chars / 3.5` plus 4 tokens per message of wire framing, with `estimate_chemistry_aware_tokens` applying `chars / 2.6` on SMILES/numeric/punctuation-dense message content and tool calls before the first provider response arrives. Because SMILES tables, SDF/MMCIF coordinates, and `@ref` IDs tokenize ~40% denser than prose (`estimate_ratio` dropped to `0.54–0.59` in chemistry-heavy sessions), `agent_node` and `coordinator.py` record a model-scoped calibration `usage_anchor` (`{prompt_tokens, heuristic_tokens, tool_tokens}`) from the provider's actual `usage.prompt_tokens` after every LLM call (and clear it upon compaction). `ContextAssembler.plan_compaction` subtracts the anchor's `tool_tokens`, applies Hermes's additive delta when context grows, and scales proportionally on substantial post-compaction shrinks so chemistry-heavy sessions trigger compaction accurately without phantom offsets.

**Performance.** The fit loop tracks a running total and adjusts by deltas rather than re-measuring the whole prompt per step, and rendering is memoized per exchange per level. Re-measuring is quadratic in turns; with tool results running to tens of kilobytes that is the difference between assembly costing microseconds and seconds. There is a regression test that fails if this returns.

### Layer 4 — Lossless 4-store retrieval, paged expansion, and sub-query recall

The state envelope shows 20 stratified artifacts and 40 stratified findings, then says "and N more". Raising those caps only moves the cliff — the envelope has to stay small or it eats the budget it exists to protect.

[`search_session_history`](../backend/api/tools/session_history.py) removes the cliff instead, combining structured search with lossless LCM DAG expansion (`lcm_grep`, `lcm_describe`/`lcm_expand`, and `lcm_expand_query` ported from `Martian-Engineering/lossless-claw`):

```
search_session_history(
    query=None, tool=None, data_type=None,
    scope="all",          # "all" | "findings" | "artifacts" | "summaries" | "transcript"
    turn_seq=None,        # e.g. "1" or "T1..T3"
    expand_id=None,       # "sum_<id>" | "T1..T3" | "text_<hash>"
    offset_chars=0, max_chars=4000,
    question=None,        # bounded sub-query over expand_id / turn_seq
    limit=15,
)
```

1. **4-store search (`scope`, `turn_seq`):** Searches `findings`, `data_artifacts`, `conversation_summary_nodes` (both active roots and superseded child leaves), and raw `messages` (including compacted turns). On PostgreSQL, queries combine `pg_trgm` `word_similarity` (threshold 0.45) with full-phrase and multi-token `AND` substring `ILIKE` (accelerated by GIN trigram indexes created by `backend/api/db/config.py:ensure_schema()` on `findings.summary`, `conversation_summary_nodes.content`, and `messages.content`) so non-contiguous multi-word queries match reliably; SQLite and in-memory training stores use the same multi-token substring matching.
2. **Non-re-wrapping lossless expansion (`expand_id`, `offset_chars`, `max_chars`):**
   - `expand_id="sum_<id>"` inspects an LCM summary node: condensed nodes list their child summary nodes (`sum_*`) when paged manually, and expand underlying raw turn messages + findings when `question` is supplied; leaf nodes return their underlying raw turn transcript.
   - `expand_id="T1..T3"` retrieves the raw persisted messages for compacted turns `1..3` losslessly (no per-message truncation; bounded by `offset_chars`/`max_chars`).
   - `expand_id="text_<hash>"` pages capped overflow text artifacts directly in slices (`offset_chars`, `max_chars`) with an explicit `offset_chars=...` next-page hint — and `SearchSessionHistoryTool` sets `store_overflow_artifact = False` so `ToolRegistry._cap_response` **never** wraps search output into nested `text_*` artifacts.
3. **Bounded sub-query recall (`question`):** When `question` is supplied alongside `expand_id`, `turn_seq`, or a `query`/`scope` search, `SearchSessionHistoryTool` loads up to ~24,000 tokens of raw session material into an isolated, recursion-guarded, timeout-bounded, tool-free `client.complete` call (routing to `AEVOM_COMPACTION_MODEL_ID` or the active conversation's model, with 4096-token initial headroom for unconditional reasoning models and single retry on incomplete/truncated responses) and returns exact grounded numbers, correlations, and `@ref` handles at ~300–600 tokens of main-context cost, falling back to lossless paged text if unavailable or truncated.

**No vector database.** These are structured records and chronologically indexed turns/DAG nodes; SQL predicates + trigram indexes + exact `sum_*`/`T*` handles are deterministic and auditable in Phoenix.

### Layer 5 — Structured sub-agent returns

The four workflow subgraphs (small molecule, structure prediction, docking, protein-ligand) are the best context mechanism in the system: each starts a fresh `[HumanMessage(query)]`, so the child's trajectory never touches the parent's.

`_run_subgraph` returns `{summary, artifacts_created, findings}` rather than a single string, so the child's findings land in the parent's ledger instead of being flattened into prose. `_render_subgraph_result` formats that for the parent with the summary, the artifacts created, and a one-line pointer to where the measurements are in `[SESSION LOG]` (`T3.4`). It used to list every finding, which the parent's next envelope showed again verbatim.

Inside, each subgraph's own prompt goes through the same assembler as the parent's — budget, ladder, trailing envelope — so its up-to-25-iteration history is no longer sent whole on every call.

### Layer 6 — Lossless Context Management (LCM) Summary DAG & Async Coordinator

[backend/api/context/lcm_dag.py](../backend/api/context/lcm_dag.py), [backend/api/context/compaction.py](../backend/api/context/compaction.py), and [backend/api/context/coordinator.py](../backend/api/context/coordinator.py).

**Why single-blob overwrite compaction was replaced.** Two failure modes surfaced in production telemetry (`nemotron-3-5-super-vl`):
1. **Reasoning-token starvation & destructive overwrite:** Under iterative single-blob compaction (`get_latest_compaction`), each compaction re-summarized the previous global summary plus newly folded turns. On a reasoning model with `thinking_param=""`, the summarizer spent its entire 8,192-token generation cap on internal reasoning, stopped with `finish_reason="length"` mid-word, and **overwrote** the only summary of Turns 1–4 — causing immediate amnesia and cascading **summary poisoning** on subsequent compactions.
2. **Hot-path latency & prefix-cache churn:** Synchronous 120s compaction blocked `/api/chat` before the first token streamed, and rewriting one monolithic summary mutated the system prompt on every compaction.

**Append-only Hierarchical Summary DAG (LCM + Mastra Observational Memory hybrid).**
- **Immutable `leaf` nodes (`depth = 0`):** Newly folded turns are partitioned into bounded turn segments (`<= 14,000` input tokens) and summarized into append-only `leaf` rows in `conversation_summary_nodes` using structured observational bullets (`Decisions`, `Work done`, `Key artifacts`, `Open threads`). Earlier leaf nodes are **never** re-summarized or overwritten when later turns fold — eliminating summary poisoning and keeping earlier `<summary id="sum_...">` XML blocks byte-identical in the provider's KV prefix cache (Invariant 10).
- **Hierarchical `condensed` nodes (`depth >= 1` at `CONDENSED_MIN_FANOUT = 4`):** Only when `>= 4` contiguous active sibling nodes at the same depth exceed `SUMMARY_CONDENSE_TOKEN_THRESHOLD` (3,200 tokens) are they condensed into a higher-level parent node (`depth = d + 1`), setting `superseded_by_id` on the children without deleting them.
- **Missing-ref safety net:** Any artifact reference (`pdb_*`, `sdf_*`, `csv_*`, `mmcif_*`) present in the folded turns or child nodes that the summarizer omitted is automatically deduplicated (`collapse_slice_refs`) and appended to the node's `artifact_refs` and content.

**Truncation guards & 3-level convergence guarantee.**
Every LLM client (`LLMClient.complete`, `AnthropicClient.complete`, `OpenAIResponsesClient.complete`) exposes `finish_reason` and supports `disable_thinking=True` (injecting `enable_thinking: False` when `ModelConfig.thinking_param` is configured, and capping thinking budgets on Anthropic/OpenAI). `_summarize_with_escalation` enforces strict convergence:
1. **Level 1 (Normal):** Structured leaf/condensed prompt with `disable_thinking=True`. Accepted only if non-empty after stripping any `<think>` leak, `finish_reason` is not incomplete (`length` / `max_tokens` / `model_length` / `incomplete`), output does not look abruptly truncated mid-bullet/bracket/fence, and (for leaf/condensed nodes) the closing `Expand for details about: ...` completeness footer is present.
2. **Level 2 (Aggressive Retry):** Retries once with a terse prompt and `2x` output token headroom (up to `16,384` tokens) so models that reason unconditionally cannot starve the visible output; still rejects incomplete `finish_reason`, reasoning leaks, or abrupt cutoffs.
3. **Level 3 (Deterministic Extractive Fallback):** Zero-LLM fallback (`build_deterministic_fallback_summary` for leaves/turns, `build_deterministic_condensed_fallback` for sibling condensation) built directly from user requests, `[SESSION LOG]` findings, assistant conclusions, child summary bullets, and deduplicated `@ref` handles (`summary_source="deterministic_fallback"`). Compaction is **mathematically guaranteed** to converge without ever persisting a truncated summary.

**Async between-turn `PendingSummaryCoordinator` + synchronous safety net.**
- After SSE streaming finishes in `/api/chat`, `schedule_post_turn_compaction` ([coordinator.py](../backend/api/context/coordinator.py)) checks calibrated utilization in the background. If utilization exceeds `ASYNC_LEAF_WATER` (65%), it pre-computes and commits new `leaf` (and `condensed`) DAG nodes off the user-facing critical path, coordinated via per-session `asyncio.Lock` coalescing and PostgreSQL `pg_try_advisory_xact_lock` for multi-replica Kubernetes safety.
- If a rapid follow-up turn arrives while background compaction is in flight, `_open_turn` awaits it briefly (`await_pending_compaction`, bounded to 8s). Synchronous `maybe_compact` in `agent_node` at `HIGH_WATER` (85%) -> `LOW_WATER` (55%) remains as the safety net for massive single-turn tool loops (`[EARLIER IN THIS TURN, CONDENSED]`). `AEVOM_COMPACTION=false` turns compaction off; `AEVOM_ASYNC_COMPACTION=false` disables only background pre-computation; `AEVOM_COMPACTION_MODEL_ID` routes summaries to a dedicated fast non-reasoning model.

#### The original measurement

The plan made LLM-written compaction conditional on the ladder proving insufficient. It was measured against `nemotron-3-super-rc-nim` (131,072 window, 32,768 reserved for generation, ~20.7k floor) in the worst case: every turn running all `MAX_ITERATIONS` agent iterations, every tool result saturating its 2000-token cap.

Re-measured after `MAX_ITERATIONS` was raised from 20 to 50:

| turns | iterations/turn | level reached | estimated | available | over budget |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 20 | 0 | 46,737 | 75,504 | no |
| 1 | 50 | 2 | 73,413 | 75,504 | no |
| 2 | 50 | 3 | 74,292 | 75,504 | no |
| 10 | 50 | 3 | 74,466 | 75,504 | no |
| 50 | 50 | 3 | 75,386 | 75,504 | no |
| 100 | 50 | 3 | 91,954 | 75,504 | **yes** |

The ladder still holds, but with materially less headroom than at 20 iterations, where the same measurement survived 150 turns. Two consequences worth knowing:

- A single maximal 50-iteration turn now degrades *itself* to level 2 to fit, where a 20-iteration turn was sent verbatim. This is the designed behavior — the assembler collapses all but the most recent exchange of the current turn — but it means the trajectory the model sees during a long turn is compressed rather than complete.
- The breaking point moved from between 150 and 200 turns down to between 50 and 100.

Real sessions measured in Phoenix sit at 22% of budget, so this is a worst-case bound rather than an operational one.

Compaction would also buy less than it appears. At level 3 a turn is already reduced to its findings plus one closing sentence, and findings are exactly what anchored compaction preserves verbatim — so the only thing left to compress is that one sentence of narrative per turn.

**`context.still_over_budget` is the signal that this conclusion has expired.** It is emitted even at degradation level 0, which is the case where a single message is itself larger than the window: nothing degraded, and the call is about to fail.

That conclusion did expire — not through `still_over_budget`, but because the floor it assumed had quadrupled unnoticed. The lesson is in the floor test: a measurement that decides an architecture has to be re-run by CI, not by memory.

---

## Reasoning retention

Nemotron models reason in plain text and return it via `reasoning_content`. That train of thought was being thrown away in production while training already consumed it — the trained policy saw its own chain of thought and the deployed one did not.

`ModelConfig.retains_reasoning` (per model, on for the Nemotron family) causes `_langchain_to_openai_messages` in [backend/api/graph/llm.py](../backend/api/graph/llm.py) to emit reasoning back on the assistant message. Models whose clients split reasoning out of `content` via `</think>` tags are re-attached through that path instead, without double-emitting the delimiter.

Left off for Gemini 3 initially: `requires_thought_signatures` already drives special `provider_specific_fields` handling and strict validation, and perturbing it risks 400s.

Reasoning is retained only while it can matter. A finished turn's reasoning is dropped before anything is measured, and an exchange the ladder degrades loses its plain reasoning text before its result is previewed (Layer 3). Training mirrors the second: previewing a `function_call_output` empties the reasoning items produced since the previous output. Training has no finished turns, so the first needs no mirror.

---

## Training parity

**This is a hard constraint, not an aspiration.** Every layer here changes the observation distribution the policy is trained on. Shipping one to production alone means the deployed agent sees a world the trained agent never did.

| Layer | Mechanism | Parity |
| --- | --- | --- |
| 1 — tool output cap | Shared `ToolRegistry` | Automatic |
| 2 — findings ledger | Shared `extract_finding` (slice-ref collapse + statistical scalars); training keeps rows on `SessionState` | Same extraction, different store |
| 3 — degradation ladder & sanitizer | `assembler.py` (LangChain) and `responses.py` (Responses API) share `transforms.py` and `sanitize_degenerate_whitespace` (assistant + tool outputs) | Same policy, two message shapes |
| 3 — chemistry-aware estimation & usage anchor | Both use `estimate_chemistry_aware_tokens` and provider `usage.prompt_tokens` / `input_tokens` additive-delta + shrink calibration (`usage_anchor`) | Same estimator & anchor policy |
| 3 — stratified envelope placement | Both load up to 250 artifacts and send `build_envelope_message` (turn-stratified `[SESSION LOG]` + type-stratified `[STORAGE STATE]`) as the last message | Same text, same place |
| 3 — repeated reads, degraded reasoning | `drop_repeated_reads` / `drop_repeated_reads_in_input`; reasoning emptied with the output it preceded | Same policy, two shapes |
| 3 — tool schema cost | Both charge the bound schemas against the budget | Aligned |
| 4 — lossless session search | Recorder→PostgreSQL in production; `set_findings_source` + `set_transcript_source`→in-process lists in training; `store_overflow_artifact=False` on both | Same tool, two backends |
| 5 — subgraph returns | Production only (training has no subgraphs) | N/A |
| 6 — in-turn compaction | `compact_turn_input` with production's thresholds, 3-level escalation (`status=="incomplete"` -> 2x retry -> deterministic fallback), and renderer; off in training unless `AEVOM_COMPACTION=true` | Same summary & escalation for the same steps |
| 6 — cross-turn LCM Summary DAG | Production (`conversation_summary_nodes` + `PendingSummaryCoordinator`); training episodes have one user turn | N/A |
| Reasoning retention | Training already retained it; this closed the gap | Now aligned |
| 0 — server-side record | Production only until the training task grows a real second user turn | Deferred |

Three details make this work:

**The state envelope is one function in one place.** Both sides call `build_envelope_message` in [backend/api/state/format.py](../backend/api/state/format.py) and send it as the final message (`AEVOM_ENVELOPE_ROLE`, default `system`, picks the training role to match `ModelConfig.envelope_role`; a `user` envelope makes the Nemotron and Qwen3 templates drop earlier reasoning, which NeMo-RL rejects as a non-monotonic trajectory). The training agent removes any earlier envelope — a stale trailing item, or one an older layout appended to the system prompt, found by `INJECTION_SENTINEL` — before appending a fresh one each step. The envelope must therefore *begin* with `ENVELOPE_PREFIX`; a block placed ahead of it would not be recognized and would accumulate a stale copy every step.

**The training side imports no LangChain.** The rollout venv does not have it. `api.context` resolves its exports lazily and the shared transforms live in `transforms.py`, so `api.context.responses` imports there. It did not before this was fixed: the agent's import fallback silently set `degrade_responses_input` to `None`, and rollouts ran with no ladder at all. `test_the_ladder_is_importable_without_langchain` guards it.

**Moving the envelope changed what checkpoints see.** Policies trained with the envelope at the end of the system prompt now get it as the last message. Evaluate a checkpoint under the new layout before relying on numbers measured under the old one.

**Training's window is much smaller than production's, and overflowing it does not raise.** `policy.max_total_sequence_length` is 36,864 against production's 131,072, and NeMo-RL truncates the sequence rather than erroring — the episode silently loses its tail. The sbatch reads that value out of the GRPO YAML into `AEVOM_CONTEXT_WINDOW` so the two cannot drift.

Training episodes are currently single-user-turn (advanced mode front-loads all four steps into the initial prompt), so the ladder there stops at level 2 — there is no earlier turn to summarize. The Responses-API ladder only ever rewrites a `function_call_output` in place, never removing an item, so a call structurally cannot lose its result. In-turn compaction does remove items, but only whole exchanges — every `function_call` with its outputs — and the episode carries its summary across steps, re-applying it to each rebuilt input rather than summarizing again.

---

## Invariants (do not break these)

1. **Never orphan a tool result from its call.** Degradation operates on whole `AIMessage` + `ToolMessage` groups (`Exchange`). An orphaned tool message causes a provider 400 that names neither the message nor the tool, and is much harder to diagnose than the overflow it replaced.
2. **The session log is never degraded or compacted.** It lives in the envelope, in the floor. Everything else is compressible *because* the numbers are safe there.
3. **Findings key on `session_id`, not `conversation_id`.** They must survive a model switch.
4. **The state envelope is the last message and begins with `ENVELOPE_PREFIX`.** Anything earlier that changes per iteration breaks the prefix cache for everything after it. See parity above.
5. **Degrade or summarize, do not drop.** Naive sliding-window truncation orphans tool messages and hard-errors.
6. **An LLM call on the assembly path only on a threshold, with a deterministic fallback.** Compaction runs when the prompt crosses `HIGH_WATER`, and any failure leaves the call to the ladder. Never per call, never able to fail a turn.
7. **Tools that read the ledger must not write to it.** Add them to `_NOT_FINDINGS`.
8. **Silent degradation is worse than a loud failure.** A model quietly shown half its trajectory looks like a model that got worse. The telemetry is part of the feature.
9. **Any change to layers 1–6 lands in training and production together.**
10. **The prefix stays byte-stable.** Tool schemas, the skill catalog and stored key names are sorted; active LCM Summary DAG `leaf` nodes are append-only and never rewritten until `>= 4` siblings condense.
11. **The floor is measured in CI.** `test_context_floor.py` fails when the system prompt plus bound schemas grows past its ceiling. Raising the ceiling is a decision about every turn's history, not a fix.
12. **Never persist an incomplete (`finish_reason == "length"`) summary or overwrite validated earlier DAG nodes.** Truncated summarizer outputs must escalate (`Level 1 -> Level 2 2x retry -> Level 3 deterministic extractive fallback`), and `search_session_history` must never wrap its own output into nested `text_*` overflow artifacts.

---

## Telemetry

Emitted in Phoenix across the LLM/chat span, per-iteration spans (`context.breakdown.*`, `context.lcm.active_nodes`, `context.lcm.max_depth`, `context.tokens.anchor_source`, `context.sanitized_whitespace_chars`), and dedicated `context.compaction` spans.

| Attribute | Meaning |
| --- | --- |
| `context.tokens.used` / `.budget` / `.window` | Estimate, allowance, model capacity (LLM span) |
| `context.tokens.utilization` / `.headroom` | Fraction of budget used; tokens left (LLM span) |
| `context.tokens.actual` / `.estimate_error` / `.estimate_ratio` | Calibration against the provider's `prompt_tokens` (LLM span) |
| `context.tokens.anchor_source` | `provider_usage` when anchored on real `usage.prompt_tokens`, else `heuristic` (iteration span) |
| `context.sanitized_whitespace_chars` | Characters stripped by `sanitize_degenerate_whitespace` on assistant/tool messages (iteration span, when `> 0`) |
| `context.over_budget` | Estimate exceeded the allowance (LLM span) |
| `context.degradation_level` | 0–3, highest level the ladder reached (chat span) |
| `context.messages.degraded` | How many exchanges or turns were degraded (chat span) |
| `context.assembled.tokens` / `.available` | Post-assembly estimate against what was available (chat span) |
| `context.still_over_budget` | **Ladder exhausted**, after compaction. A single message larger than the window (chat span) |
| `context.breakdown.system` / `.tools` / `.summary` / `.envelope` / `.history` / `.total` | Where every call's prompt went, on the iteration span. Watch `.tools` and `.system` for floor growth |
| `context.lcm.active_nodes` / `.max_depth` | Count and max hierarchy depth of active LCM Summary DAG roots in the prompt (iteration & `context.compaction` spans) |
| `context.lcm.summary_source` / `.finish_reason` / `.async_precomputed` | Escalation tier (`llm`, `retry`, `deterministic_fallback`), summarizer finish reason, and whether `PendingSummaryCoordinator` ran off the hot path (`context.compaction` span) |
| `llm.usage.cache_read_tokens` | Prompt tokens served from the provider's prefix cache, on all three clients. The payoff of the stable prefix |
| `context.compaction.*` (span `context.compaction`) | `trigger_tokens`, `budget_tokens`, `turns_planned`, `exchanges_planned`, `turns_folded`, `exchanges_folded`, `through_turn_seq`, `tokens_before` / `tokens_after`, `latency_ms`, `fallback`, `error` |
| `tool.response.capped` / `.raw_chars` / `.kept_chars` / `.overflow_ref` | Layer 1 firing, and where the full output went |

`context.tokens.estimate_ratio` and `context.lcm.summary_source` are the two to watch routinely. `estimate_ratio` should sit near or slightly above 1.0 (with `provider_usage` anchoring guarding chemistry-dense sessions when it dips below 1.0); a spike in `deterministic_fallback` indicates the configured summarizer model is exhausting its output token cap on reasoning.

---

## Where things live

| Path | Role |
| --- | --- |
| [backend/api/context/lcm_dag.py](../backend/api/context/lcm_dag.py) | Pure-Python LCM Summary DAG rendering, `fanout >= 4` condensation selection, slice-ref collapse, whitespace sanitizer |
| [backend/api/context/assembler.py](../backend/api/context/assembler.py) | `ContextAssembler`, the ladder, `Exchange` / `Turn` grouping, envelope placement, `usage_anchor`-calibrated compaction planning |
| [backend/api/context/compaction.py](../backend/api/context/compaction.py) | Leaf partitioning, sibling condensation, 3-level escalation (`Normal -> Retry -> Deterministic`), `maybe_compact`, `make_summarizer` |
| [backend/api/context/coordinator.py](../backend/api/context/coordinator.py) | Async between-turn `PendingSummaryCoordinator` (`schedule_post_turn_compaction`, `await_pending_compaction`, PG advisory locks) |
| [backend/api/context/transforms.py](../backend/api/context/transforms.py) | The LangChain-free transforms both ladders share |
| [backend/api/context/budget.py](../backend/api/context/budget.py) | Token estimation, chemistry-aware density helpers, budget checks, calibration telemetry |
| [backend/api/context/responses.py](../backend/api/context/responses.py) | Whitespace sanitization, ladder, and 3-level in-turn compaction on Responses API input items (training) |
| [backend/api/context/rehydrate.py](../backend/api/context/rehydrate.py) | Stored records → LangChain messages, dropping unpaired blocks |
| [backend/api/conversations/store.py](../backend/api/conversations/store.py) | CRUD and 4-store search over transcripts, LCM summary nodes, and findings |
| [backend/api/conversations/recorder.py](../backend/api/conversations/recorder.py) | `TurnRecorder`, incremental persistence, whitespace sanitization, request-scoped `ContextVar` |
| [backend/api/conversations/findings.py](../backend/api/conversations/findings.py) | Scalar, statistical correlation, and slice-collapsed reference extraction; in-memory search for training |
| [backend/api/state/format.py](../backend/api/state/format.py) | Shared state envelope with turn-stratified `[SESSION LOG]` and type-stratified `[STORAGE STATE]` |
| [backend/api/tools/session_history.py](../backend/api/tools/session_history.py) | 4-store `search_session_history`, non-re-wrapping `expand_id` paging, and bounded `question` sub-query recall |
| [backend/api/tools/base.py](../backend/api/tools/base.py) | Response budget and `max_response_tokens` |
| [backend/api/db/models.py](../backend/api/db/models.py) | `Conversation`, `Turn`, `Message`, `ConversationSummaryNode`, `ConversationCompaction`, `Finding` |
| [backend/api/alembic/versions/20261120_0015_add_lcm_summary_dag.py](../backend/api/alembic/versions/20261120_0015_add_lcm_summary_dag.py) | Alembic migration creating `conversation_summary_nodes` (trigram GIN indexes are created on PostgreSQL by `backend/api/db/config.py:ensure_schema()`) |
| [backend/api/session_state/export.py](../backend/api/session_state/export.py), [importer.py](../backend/api/session_state/importer.py) | Session state v1.2 export/import (`schema.py`, `version.py`) preserving `ConversationSummaryNode` DAG rows with per-session remapped `sum_*` and `@ref` IDs |
| [backend/api/tests/test_context_floor.py](../backend/api/tests/test_context_floor.py) | The floor ceiling, and the check that no template repeats tool descriptions |
| [backend/api/tests/test_lcm_memory_dag.py](../backend/api/tests/test_lcm_memory_dag.py) | End-to-end LCM DAG, 3-level escalation, coordinator, recall, and 8-turn PGK2 campaign tests |
| [backend/skills/python-sandbox/SKILL.md](../backend/skills/python-sandbox/SKILL.md) | `python_execute`'s worked examples, loaded on demand (inlined for profiles without `load_skill`) |
| `training/agents/aevom_simple_agent/app.py` | Trailing envelope, 3-level compaction escalation, and ladder in the rollout loop |
| `training/nemo_gym_wrapper/app.py` | Findings & transcript sources on `SessionState`; binds in-memory search sources |

Related reading: [data_storage_pattern.md](data_storage_pattern.md) for the artifact reference pattern this builds on, [view_injection_pattern.md](view_injection_pattern.md) for the state envelope's origins, and [telemetry.md](telemetry.md) for the Phoenix setup.

---

## Why not the obvious alternatives

**A LangGraph checkpointer instead of explicit tables.** Less code, but a checkpointer blob is opaque, and this data must be *queried* — for the ledger, for retrieval, for training export. `AevomState` also carried non-serializable services (`_storage`, `_db_session_factory`); those moved into `config["configurable"]`, which is where they belonged anyway and which leaves the checkpointer available later for resumption.

**A vector database over findings.** Structured records, tens to hundreds per session, typed fields. SQL filtering is more precise and debuggable. Embeddings buy nothing here that trigram matching does not.

**Naive sliding-window truncation.** Orphans tool messages and hard-errors at the provider.

**Summarizing on every call.** Latency and nondeterminism, to reproduce what the ledger already gives exactly. Summarizing *on a threshold*, anchored, with the numbers left to the ledger and the ladder as fallback, is what Layer 6 does instead.

**Raising the artifact and finding caps.** Moves the cliff instead of removing it, and spends the budget the caps exist to protect.

---

## What transfers and what does not

If you are building something similar, the transferable parts are:

- **Splitting the record from the context.** Nearly every "our agent forgets things" problem is really this conflation. It is the single highest-leverage change here and it is domain-independent.
- **Degrading rather than dropping, on whole call/result groups.** The provider-400 failure mode is universal to tool-calling agents.
- **Capping tool output at the registry, not in each tool.** One choke point, and the raw result stays intact for non-model consumers.
- **Measuring before building the expensive layer — and keeping the measurement running.** The compaction machinery was scoped, measured, and not written, which was right against a 20k floor. The floor then quadrupled one tool description at a time, half of it a second copy of the tool list, and the decision silently expired. A measurement an architecture rests on belongs in CI.
- **Keeping the prompt prefix stable.** Put whatever changes per call last, sort what has no inherent order, and compact in large steps with hysteresis rather than a little every call. A provider prefix cache rewards all three.

The part that does **not** transfer directly is the ledger's determinism, and it is the part doing the most work here. It depends on your tools producing *typed facts* — a number with a unit, a reference to a stored object. If your tools return prose, you cannot re-render them losslessly and you will need summarization somewhere.

The useful question is not "how do I summarize my history" but "what part of my tool output is a fact, and can I extract it?" In this domain the answer was: almost all of it, and it was already sitting in `metadata`.
