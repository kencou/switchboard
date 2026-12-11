# Switchboard

Your own private Discord assistant.
It routes each channel to a plugin, only listens to you, and asks before doing anything that changes something.
Each Discord channel is bound to one plugin; the plugin's prompt and tools drive a Gemini tool-calling loop.

## Layout

```
main.py                    wiring only: .env -> Config -> Database/Registry/Runtime -> DiscordAdapter
core/                      no Discord, no host paths; google-genai only inside llm.py
  config.py                Config from env vars; MODEL_ALIAS_* -> alias map
  models.py                Message, ToolCall, ToolResult, Approval, Outbound protocol
  db.py                    SQLite (WAL): bindings, messages, pending_approvals, plugin_kv, audit_log, scheduled_jobs
  registry.py              loads plugins/<id>/{manifest.yaml, prompt.md, tools.py}
  tools.py                 @tool decorator, schema from type hints, ToolContext, run_tool
  llm.py                   LLMClient protocol + GeminiClient (canonical Message <-> genai Content)
  approvals.py             ApprovalGate over pending_approvals
  runtime.py               per-channel FIFO lock, turn loop, max_steps, approval resume
  scheduler.py             NOT IMPLEMENTED (table only)
adapters/
  discord_adapter.py       allowlist filter, /bind /unbind /status, persistent Approve/Reject buttons
plugins/
  template/                example: get_time, list_notes (read-only), save_note (side effect)
tests/                     runtime with a scripted LLM, db window, tool schema, Gemini mapping, message split
deploy/switchboard.service   example systemd unit
```

## Dependency direction

```
adapters/discord_adapter.py ──> core.runtime ──> core.{db, llm, registry, approvals, tools, models}
plugins/*/tools.py          ──> core.tools (only)
main.py                     ──> everything (wiring)
```

- The runtime talks to transports only through `Outbound` (`send_text`, `request_approval`, `approval_resolved`, `typing`).
- Channel ids are opaque strings.
- The runtime talks to models only through `LLMClient.generate(model, system_prompt, history, tools) -> LLMReply`.
- History is stored provider-neutral; Gemini thought signatures ride along in `ToolCall.provider_data`.

## Turn lifecycle

1. A message arrives in a bound channel from `ALLOWED_USER_ID`; anything else is ignored.
2. The channel lock is taken; waiters run in arrival order.
3. Tool calls still waiting from an earlier turn get a "cancelled" result, and their approvals become `superseded`.
   A call cut off by a crash gets an "interrupted, may or may not have run" result instead.
4. The model is called up to `max_steps` times.
   Read-only tools run immediately.
   Side-effect tools post Approve/Reject buttons, and the turn ends.
5. A button click decides the approval, runs or refuses the tool, and resumes the turn once every call in that batch has a result.
   Expired approvals record a result but do not resume.

History is kept per channel and plugin.
`/bind` to another plugin cancels the old plugin's pending approvals; binding back resumes its conversation.

## Setup

```sh
python3.11 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # fill in tokens, ids, MODEL_ALIAS_DEFAULT
python main.py
```

In the Discord developer portal, enable the **Message Content** privileged intent.
Invite the bot with the `bot` and `applications.commands` scopes.

## How to test

- Automated: `pytest`, `ruff check .`, `mypy`.
- Manual:
  1. Create a channel and run `/bind template`.
  2. Ask "what time is it?" and expect a direct answer.
  3. Say "remember to buy milk" and expect Approve/Reject buttons.
  4. Click Approve, then ask "what notes do I have?".
  5. Restart the bot while buttons are pending and click them again; they still work.

## Moving to another host

Stop the bot, then copy `.env`, `plugins/` and the whole `data/` folder.
Copy `agent.db-wal` and `agent.db-shm` too if they exist; they can hold the most recent writes.
Then install, and start from the project root.
Nothing in `core/` or `plugins/` depends on the host.

## Writing a plugin

Copy `plugins/template` to `plugins/<id>` and set `id: <id>` in `manifest.yaml`.
Tools are `async def name(ctx: ToolContext, ...)` with a docstring and hints of `str`, `int`, `float`, `bool` or `list` of those.
Use `Annotated[str, "description"]` to describe a parameter.
Mark side effects with `@tool(side_effect=True)`.
Persist state with `ctx.store`, not files.
Plugins are trusted code with no sandbox.

## Known gaps

- Scheduler not implemented.
- No durable inbound queue: a message being processed during a crash is not replayed.
- No schema migrations beyond a version check.
- Attachments, embeds and DMs are ignored.
- Code fences split across 2000-character chunks are not repaired.
- `ctx.store` is per plugin, so channels bound to the same plugin share it.
