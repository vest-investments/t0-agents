# Production Guide

## Transport selection

FastMCP supports multiple transports. Choose based on your deployment model.

| Transport | Use case | Code | Elicitation | Notes |
|-----------|----------|------|-------------|-------|
| In-memory | Development, testing | `Client(mcp_instance)` | Yes | No network overhead. Server runs in-process. |
| HTTP Streamable | Production | `Client("https://host:8000/mcp")` | Yes | Needs a **stateful** server session; `stateless_http=True` breaks bidirectional elicitation. |
| SSE | Production, legacy | `Client("http://host:8000/sse")` | Yes | Stateful session supports elicitation. |
| stdio | Subprocess model | `Client(StdioTransport("python", "server.py"))` | Yes | Server runs as child process. |

## External MCP servers

The FastMCP client accepts URLs directly. Auth is handled at the transport level.

```python
from fastmcp import Client

client = Client("https://mcp.example.com/mcp")
# For auth: use StreamableHttpTransport with headers={"Authorization": "Bearer <token>"}
```

Mount the server's final URL. The MCP transports follow a redirect only
within the URL's origin (same scheme, host and port, or http to https on the
same host), such as a 307/308 that adds a trailing slash. A mount whose URL
redirects to another origin never connects: `MCPRuntime` leaves its tools
out of the inventory, and a call raises `httpx.HTTPStatusError` naming the
location.

## TensorZero gateway deployment

**Development**: use Docker Compose. The project includes a compose file that boots the gateway and ClickHouse.

```bash
docker compose up -d  # gateway:2026.6.0 + clickhouse:lts
```

**Production**:

- Run the TensorZero gateway as a dedicated service (Docker container or binary).
- Point it at a persistent ClickHouse instance (not the ephemeral dev container).
- Pass provider API keys as environment variables, never in config files.
- TensorZero configuration (`tensorzero.toml`) should be mounted read-only.

```bash
docker run -d \
  -v ./config/tensorzero.toml:/app/config/tensorzero.toml:ro \
  -e GROQ_API_KEY="$GROQ_API_KEY" \
  -p 3000:3000 \
  tensorzero/gateway:2026.6.0
```

## Gateway version compatibility

The library's floor is `tensorzero >= 2026.6.0` — the last upstream
release (the repository was archived in June 2026). The Python client
surface the library uses did not change between 2026.4.0 and 2026.6.0;
the gateway did, so every gateway behaviour the library leans on was
re-run against a real 2026.6.0 gateway before the floor moved:

| Behaviour | On 2026.6.0 | Checked by |
|---|---|---|
| `list_inferences` by `episode_id` + tag filters + `order_by` + `limit` (all of `TensorZeroMemory`) | unchanged | the `integration` suite |
| A client-minted UUIDv7 `episode_id` is stored verbatim; any other UUID version is HTTP 400 | unchanged | `tests/test_memory/test_tensorzero_integration.py` |
| `ModelInference.finish_reason` is `Nullable(Enum8('stop','length','tool_call','content_filter','unknown','stop_sequence'))`; `model_name` is the TensorZero alias, `model_provider_name` the provider | unchanged | `DESCRIBE` on a 2026.6.0-migrated ClickHouse plus one live row |
| `json_mode = "strict"` and `"on"` both return parsed JSON output (Groq); the DeepSeek provider still downgrades `strict` to `json_object` with a warning ([why, and what it costs](structured-outputs.md#deepseek-json_object-has-a-prompt-precondition)) | unchanged | the `integration` suite; gateway binary |
| The `model=` passthrough ignores a per-call `output_schema` | unchanged | one inference |
| A provider-side HTTP 400 surfaces as HTTP 502 with the provider's message embedded (what `RECOVERABLE_INFERENCE_STATUS_CODES` relies on) | unchanged | `temperature = 5.0` against Groq, both versions |
| `extra_body` declared on a provider reaches only that provider's request | unchanged | `raw_request` in ClickHouse |
| `weight` on a variant | still a boot-time deprecation warning, not an error | boot logs, both versions |
| 2026.6.0 client ↔ 2026.4.0 gateway, and the reverse | compatible | inference, `list_inferences`, `load_history` |
| ClickHouse schema 2026.4.0 → 2026.6.0 | one migration (`Migration0053`); a 2026.4.0 gateway still boots on the migrated schema, writes to it and reads it back, warning about "extra migrations" | boot logs; rows written and read from both versions |
| `observability.async_writes` | **defaults to `true` since 2026.4.1** — set `false` under `[gateway.observability]` wherever `TensorZeroMemory` is in use | [Memory — read-after-write timing](memory.md#read-after-write-timing) |

The last row is the one behaviour that changed, and it is why the
bundled `docker-compose.yml` sets `async_writes = false`.

## System prompts for tool-use reliability

System prompts significantly affect tool-use behavior. LLMs may default to asking clarification questions instead of calling available tools. Configure the system prompt in TensorZero via the function variant's template.

Recommended guidelines for the system prompt:

- Instruct the model to prefer tool calls over asking clarifying questions
- Direct the model to keep reasoning brief and act on available information
- Tell the model to give up on a tool after repeated failures, not retry indefinitely
- List the general categories of tools available so the model knows what to expect

Example system prompt (`system.minijinja`):

```
You are a helpful assistant with access to tools.

When a user asks a question that can be answered using the available tools,
call the appropriate tool immediately. Do not ask for clarification unless
the request is genuinely ambiguous.

Keep your reasoning brief. If a tool call fails, try a different approach
or explain what went wrong. Do not retry the same failing call more than twice.
```

See `examples/agent/02_agent_class/` for a complete example with Docker Compose and TensorZero configuration.

## Tuning max_turns

The `max_turns` parameter (default 20) caps the number of inference rounds before `MaxTurnsExceededError` is raised. Tune it per task:

| Task type | Suggested max_turns | Rationale |
|-----------|-------------------|-----------|
| Simple lookup (1 tool call) | 3-5 | One tool call + answer. Extra budget for retries. |
| Multi-step workflow | 10-15 | Several tool calls in sequence. |
| Complex research | 15-20 | Many tools, branching paths, error recovery. |

Setting `max_turns` too high risks the LLM entering retry loops on failing tools. Setting it too low causes premature `MaxTurnsExceededError` on legitimate multi-step tasks. Monitor the `turns` field in `AgentResult` to calibrate.

```python
result = await run_agent(
    t0, client, query, "agent",
    max_turns=5,  # Tight budget for simple queries
)
```

## Parallel vs sequential tool execution

`run_agent` and `AgentConfig` accept `parallel_tools: bool` (default `False`). The flag selects between two executors in `t0_agents.mcp.loop`:

**Sequential** (default): `execute_tool_calls` awaits each `ToolCall` block in turn. Safer for tools that share resources or have side effects.

**Parallel** (`parallel_tools=True`): `execute_tool_calls_parallel` dispatches concurrently. Faster for I/O-bound tools. Result order is preserved regardless of completion order. Set `max_parallel_tools` to bound the calls in flight per round: without it, one model response decides how many calls hit your tools at once.

```python
result = await run_agent(
    t0, client, query, "agent",
    parallel_tools=True,  # Concurrent tool execution
)
```

### Checklist before flipping `parallel_tools=True`

Confirm each of the following for the agents that will run with the flag on. If any item fails, leave the flag at its default.

- [ ] **Tool idempotency.** Every tool the agent might call in the same turn is either read-only or safe to run alongside its siblings. A retry of the same call should not corrupt state.
- [ ] **No shared mutable state across same-turn calls.** Tools do not write to the same record, file, or in-memory cache that another tool in the same turn reads.
- [ ] **Guardrails are race-safe.** Built-in `max_cost`, `max_tool_calls`, and `block_tools` are. **`require_approval` is not** (see [Guardrails / `parallel_tools=True`](guardrails.md#parallel_toolstrue)) — it fans out N approval prompts to one human. Custom guardrails that mutate shared state across an `await` boundary need an `asyncio.Lock`.
- [ ] **Provider rate limits absorb the burst.** Parallel dispatch collapses N latency budgets into one but multiplies your peak QPS to the tool backend and the LLM provider. Confirm your quotas and circuit breakers can take it.
- [ ] **Tracing tolerates concurrent calls.** TensorZero tags propagate per inference, not per parallel tool call. ClickHouse traces will show overlapping `call_tool` spans under the same `inference_id`; downstream dashboards should not assume serial ordering inside one turn.
- [ ] **The model actually emits multi-tool turns.** `parallel_tools=True` only helps when the LLM emits several `ToolCall` blocks in the same assistant turn. Check the model card for "parallel function calling" / "parallel tool use" support, confirm your provider is on TensorZero's `parallel_tool_calls` allowlist (Groq is currently not; OpenAI and Fireworks AI are), and run a one-inference probe against `dryrun=True` that counts the `ToolCall` blocks in `response.content`. If you get one tool call per turn, the L1 flag is a no-op — use the L2 batch-tool pattern from [Concurrency](concurrency.md#l2-inter-turn-dependencies-and-the-batch-tool-pattern) instead.

The full mental model — including what parallelism cannot fix (inter-turn dependencies) and how multi-agent dispatch composes with the flag — lives in [Concurrency](concurrency.md).

## Elicitation timeout

When tools use [elicitation](elicitation.md) (human-in-the-loop prompts),
the default `tool_timeout=30.0` may be too short. The timeout wraps the
entire `call_tool()` duration, including human response time. `None`
disables it on every path (`run_agent`, `AgentConfig`, `@app.agent`).

| Scenario | Recommended `tool_timeout` |
|----------|--------------------------|
| No elicitation-capable tools | `30.0` (default) |
| Mixed tools (some with elicitation) | `300.0` (5 minutes) |
| All tools may elicit | `None` (disable timeout) |

```python
# Generous timeout for mixed workloads
result = await run_agent(
    t0, client, query, "agent",
    tool_timeout=300.0,
)
```

Two production invariants beyond the per-call deadline:

- **Client windows must exceed the server's elicitation wait, with margin.**
  If any timeout on the client path (per-call deadline, or the remote hop's
  httpx read window — default 300 s of silence, per-server override via
  `MCPServer(timeout=...)`) is below the server's elicit deadline, confirms
  drop exactly when a human deliberates — a flaky, human-latency-dependent
  failure that looks like an order bug. Audit every client when a server's
  wait changes.
- **Long-held calls should heartbeat.** A server emitting `ctx.info(...)`
  (or progress) every few seconds resets every read window on the path —
  client, proxies, and load balancers — so no idle-timeout anywhere needs to
  tolerate a multi-minute silent connection.

The layer-by-layer breakdown (including the dead-stream hang mode) lives in
[Error handling § The timeout stack](error-handling.md#the-timeout-stack).
See [Elicitation](elicitation.md) for the full guide.

Note: the `parallel_tool_calls` inference parameter (which tells the LLM to emit multiple tool calls in one turn) is a separate provider-level concern. Only some providers support it (OpenAI, Fireworks AI). Even without provider support for parallel emission, the LLM may still emit multiple tool calls in one turn, which `parallel_tools=True` will execute concurrently.

## Integration with other libraries

### Pydantic

FastMCP tools accept Pydantic models as parameters. The model's JSON Schema is generated automatically and passed to TensorZero as `additional_tools`. Keep schemas to 2 or fewer nesting levels for broad provider compatibility -- deeply nested schemas may cause issues with some LLM providers.

```python
from pydantic import BaseModel

class SearchParams(BaseModel):
    query: str
    max_results: int = 10

@mcp.tool
def search(params: SearchParams) -> list[dict]:
    """Search the database."""
    ...
```

### asyncio

The library is async-first. Use `asyncio.run()` at the entry point. For existing event loops (web frameworks), call `run_agent` directly from an async context.

### Web frameworks

FastAPI/Starlette can wrap `run_agent` in endpoint handlers. Initialize the gateway and MCP client at startup, share across requests:

```python
@app.post("/agent")
async def agent_endpoint(query: str) -> dict:
    result = await run_agent(app.state.t0, app.state.client, query, "agent")
    return {"response": result.response, "turns": result.turns}
```

## Embedding t0-agents inside a larger application

`t0_agents` imports `fastmcp`, and importing FastMCP has process-global
side effects an embedding host inherits. None are bugs — they surprise
apps that assume a library import is inert.

- **Configuration from the environment and `.env`.** FastMCP settings
  read `FASTMCP_*` environment variables and an env file — by default
  `.env` in the process working directory (override the path with
  `FASTMCP_ENV_FILE`). In a deployment where a stray `.env` must not leak
  in, set the `FASTMCP_*` values explicitly.
- **A dedicated, non-propagating logger.** FastMCP logs through a
  `"fastmcp"` logger with `propagate=False` (and a Rich handler when it
  configures logging), so its records do **not** reach your root logger
  by default. To capture them, attach a handler to `"fastmcp"` (or set
  `logging.getLogger("fastmcp").propagate = True`).
- **A warnings-filter entry.** `import fastmcp` runs
  `warnings.simplefilter("default", FastMCPDeprecationWarning)`, adding a
  process-global filter entry. A host that froze the warnings filter (or
  runs under `-W error`) should set its own filter **after** the first
  t0-agents / FastMCP import.
- **OpenTelemetry trace propagation.** When an OTel tracer is active,
  FastMCP injects a `traceparent` into each tool call's `_meta` so the
  MCP server can continue the trace. Inert if you do not run OTel.

These are FastMCP behaviors, not t0-agents policy — t0-agents neither
suppresses nor re-exposes them.

## fastmcp version compatibility

t0-agents declares `fastmcp>=3.2.3` and **locks 3.2.4** (`uv.lock`), so CI
exercises the version production deployments run.
The tested range is **3.2.3–3.2.4**; the two are equivalent for every
FastMCP / MCP surface t0-agents depends on (client concurrency, transport
factories, the elicitation and task-notification wiring, `call_tool` /
`list_tools`, session-termination handling).

The `>=3.2.3` floor is a floor, not an endorsement of every later release.
FastMCP's versioning allows **breaking changes in minor releases**, so a
`3.3` / `3.4` bump can move surfaces t0-agents relies on. Treat those
minors as unvetted until audited against the installed source and this test
suite; the committed lock is the version t0-agents is validated against,
and `uv sync` installs it regardless of what the floor would otherwise
resolve.

`fastmcp.server.auth` is documented upstream as unstable even across patch
releases; t0-agents does not import it, so its churn does not affect this
library.

3.2.4 carries one open advisory, GHSA-7xgj-8392-5q4r (fixed in 3.4.10): a
FastMCP server that combines a component `AuthCheck` with a transform skips
the check on direct calls. t0-agents sets neither, so the fix waits for the
audited 3.4 bump; a deployment serving its own FastMCP with both should not.

## Rate limits and quotas

t0-agents intentionally does **not** auto-retry on `HTTP 429` from the
TensorZero gateway.  Rate-limit policy is a gateway concern
(`tensorzero.toml` `rate_limiting.rules.*`, Valkey/Postgres-backed,
scoped by api_key / tags); the agent loop propagates the
`TensorZeroError(status_code=429)` to the caller, who decides whether
to back off, fail the request, or queue.

For per-invocation budgets (cost cap, tool-call cap), use the t0-agents
`max_cost` / `max_tool_calls` guardrails — they raise
`GuardrailBlockedError` mid-run.  See
[Guardrails vs. TensorZero rate limits](guardrails.md#guardrails-vs-tensorzero-rate-limits)
for the layered model.

## Integration-test sensitivities by model

The integration suite (`pytest -m integration`) is smoke-validated against
Groq's `openai/gpt-oss-20b`.  Two model-specific failure modes are
handled with `pytest.skip` (not `assert`) so the gate is not held hostage
by the LLM picking a flake path on any given run.  Both skips include
the recognised Groq error fragment in the message so they are easy to
spot in CI output.

- **gpt-oss-20b sometimes short-circuits trivial arithmetic** and
  answers `"5"` as plain text when asked to `add 2 + 3` — no tool call
  is emitted, so any test that asserts a guardrail/audit-log entry for
  the tool invocation cannot run.  Pinned by
  `tests/test_guardrails/test_integration.py::test_require_approval_auto_decline_surfaces_to_llm`:
  the test uses non-trivial operands (`1247 + 8932`) and skips if the
  rejection branch still wasn't exercised.  Strict mechanism pinning
  lives in the offline `tests/test_guardrails/test_require_approval.py`.
- **gpt-oss-20b sometimes emits malformed retry arguments** after a
  tool failure (timeout, MCP error, auto-declined approval).  Groq's
  *own* server-side validator rejects these with `400 Tool call
  validation failed`, which the TensorZero gateway forwards as
  `502 TensorZeroError`.  The framework's loop-level recovery logic
  (`src/t0_agents/mcp/loop.py:369-377`) pattern-matches the
  `"not in request.tools"` substring (the trailing fragment of
  Groq's error text — see `RECOVERABLE_INFERENCE_PATTERNS` at
  `src/t0_agents/mcp/loop.py:49-51`) and continues; if the model
  keeps retrying with the same garbage, `MaxTurnsExceededError` is
  raised instead of `TensorZeroError`.  Both shapes are handled by integration tests:
  - `tests/test_mcp/test_integration.py::test_tool_timeout_does_not_crash_run_agent`
    and four sibling tests
    (`test_run_agent_survives_failing_tool`, `test_run_agent_allows_llm_retry`,
    `test_max_turns_raises_against_live_gateway`,
    `test_none_description_tool_is_usable_end_to_end`) catch
    `TensorZeroError`, pattern-match `"Tool call validation failed"`
    or `"tool_use_failed"` via `e.text`, and `pytest.skip`.
  - `tests/test_guardrails/test_integration.py::test_require_approval_auto_decline_surfaces_to_llm`
    catches `MaxTurnsExceededError` and `pytest.skip`s because the
    framework's loop recovers each malformed retry internally and
    the test only sees the exhaustion at the end.
  - Any other `TensorZeroError` is re-raised so a genuine regression
    is still loud.
- **gpt-oss-20b sometimes serialises tool calls as plain text** in the
  legacy OpenAI `{"function_call": {...}}` shape instead of emitting a
  structured `ToolCall` block.  The agent loop sees no tool call,
  terminates on turn 1, and surfaces the JSON-as-text as `response`.
  Same family of "model didn't actually invoke the tool this run" —
  handled by the same `if result.turns < 2: pytest.skip(...)` convention
  in `test_tool_timeout_does_not_crash_run_agent`,
  `test_run_agent_allows_llm_retry`, and the other tests listed above.

Both classes of flake disappear when the integration suite runs
against a frontier model (Claude Sonnet 4.6, GPT-4o, Gemini 2.5 Pro).
Swap the model in `examples/agent/01_first_agent/config/tensorzero.toml`
(or whichever compose your run targets) if you want the
zero-skip variant for a release-gate signal.

## Monitoring checklist

- Enable Python logging at INFO level in production (`t0_agents.mcp.loop` logger)
- Track `MaxTurnsExceededError` frequency -- high rates indicate prompt or tool issues
- Send episode-level boolean feedback (`task_success`) to measure task completion rates
- Monitor `AgentResult.turns` distribution to detect regressions in agent efficiency
- Set up ClickHouse dashboards for inference latency and tool call frequency
- Alert on elevated ERROR-level log rates (tool failures, invalid arguments)
- Track `response_source == "thought"` occurrences -- indicates reasoning-model fallback behavior
