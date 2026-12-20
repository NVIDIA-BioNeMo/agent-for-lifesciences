# Connecting External MCP Servers

Aevom can call tools from any remote MCP server that speaks the
streamable-HTTP transport. This page covers how to add one, what the agent
sees once it is connected, and the limits that shape how a server's tools
behave inside Aevom. The code lives in `backend/api/mcp/`.

## Adding a server

In the UI, open the **Tools** panel and choose **Add MCP server or skill**.
Pick **MCP Server** and fill in:

| Field | Notes |
|-------|-------|
| Name | A label for the Tools panel. |
| URL | The server's MCP endpoint. Aevom does not follow redirects, so give the final URL. A server that redirects is rejected with a message naming the target. |
| API Key | Optional. Sent as `Authorization: Bearer <key>`. Leave it empty for a public server. |

Aevom then connects, runs the MCP `initialize` handshake and lists the
server's tools. The server appears in the Tools panel as **N tools offered**.

**The tools are not usable yet.** A newly added server is connected but not
authorised: the agent can neither see nor call its tools. Expand the server,
review the tools it offers, and press **Review & enable**. Only then are they
added to the agent's toolset.

The UI drives these endpoints in `backend/api/mcp/routes.py`. Each takes
`?session_id=` and, like the rest of the API, the session's owner token:

| Endpoint | Purpose |
|----------|---------|
| `POST /api/mcp/servers` | Add and connect a server. Body: `name`, `url`, optional `api_key`. Returns the server id and the tools it offers. |
| `POST /api/mcp/servers/{server_id}/confirm` | Authorise its tools for the agent. |
| `GET /api/mcp/servers` | List the session's servers. |
| `DELETE /api/mcp/servers/{server_id}` | Remove a server. |
| `GET /api/mcp/tools` | List every tool the agent can call, built-in and MCP. |

Errors map to status codes: `401` when the server rejects the API key, `502`
when it cannot be reached, returns 404, redirects, or sends an oversized
response.

## Scope and lifetime

Servers belong to a chat session, not to the deployment. Each session keeps
its own list in Redis under `mcp:<session_id>`, and that list expires four
hours after it was last changed (`DEFAULT_SESSION_TTL` in
`session_store.py`). A new session starts with no external servers.

## How the tools appear to the agent

Each tool is registered as `mcp_<server_id>_<tool_name>`, where `server_id`
is an 8-character id assigned when the server is added. The prefix keeps two
servers that both expose, say, `search` from colliding. The Tools panel shows
the original names.

When a tool's parameters take chemistry or biology data (SMILES, SDF, PDB,
sequences), the adapter in `adapter.py` lets the agent pass a stored artifact
reference instead of pasting the data inline. Detection is by parameter name
and description, so clear parameter descriptions on the server side help.

## Response budget

Every tool response, built-in or MCP, passes through the same cap in
`ToolRegistry._apply_response_budget`: 2,000 tokens by default, which is
7,000 characters at 3.5 characters per token. A longer response is cut to the
budget and the full text is stored as an artifact the agent can open.

If you control the server, keep the first 7,000 characters of each response
self-sufficient. For search-style tools, a smaller result count often fits
the whole answer under the cap.

## Example: an open scientific data catalog

[Scigantic](https://scigantic.com) runs a public MCP server over a catalog of
open scientific datasets, at `https://api.scigantic.com/mcp`. It needs no API
key. Its tools include:

| Tool | Purpose |
|------|---------|
| `search_archives` | Find datasets by topic, e.g. "protein-ligand binding affinity" |
| `get_archive` | A dataset's description, license, size and source |
| `get_data_access` | Where the data is stored and code to load it |
| `get_schema_card` | The dataset's file layout and column schema |
| `list_archive_files` | List a sample of the dataset's files |
| `lookup_paper` | Look up an arXiv paper by id or title and the datasets behind it |

For example, an agent can chain `search_archives` to pick a binding-affinity
benchmark, `get_data_access` for its storage path and loading code,
`python_execute` to load the table, then a structure or SMILES from it into
Boltz-2 or DiffDock.

With its default of 10 results, `search_archives` returns about 6,500 to
7,300 characters, so some queries go over the budget. Ask for `limit: 8` to
keep the full result list in view.
