# LLM Chat Log Viewer

A static, dependency-free page for inspecting LLM chat requests. Messages are split into columns: system, injected context, user, assistant, and tool results.

Everything runs in your browser. Files you open are read locally and never uploaded. The page does include Google Analytics (the same property as rafmudaf.github.io) for page views only; remove the `gtag` snippet in [index.html](index.html) if you fork this.

## Supported inputs

- OpenAI-style request bodies (`{"messages": [...]}`), including `tool_calls` and `tool` messages
- Anthropic-style request bodies (top-level `system`, content blocks, `tool_use` / `tool_result`)
- A single body, an array of bodies, a bare array of messages, or JSON Lines (one body per line)
- Raw VS Code Copilot developer logs (`Received request: POST to /v1/chat/completions with body {...}`)
- Copilot CLI session event logs (`~/.copilot/session-state/<session-id>/events.jsonl`). The conversation is rebuilt from `user.message`, `system.message`, `assistant.message` (including reasoning text) and `tool.execution_complete` events, with one request per agent (main agent or subagent) each time its system prompt is rebuilt. Compaction summaries and skill context show up as injected context.

See [sample.json](sample.json) for examples.

## Run locally

```sh
python3 -m http.server
```

Then open http://localhost:8000.

## GitHub Pages

Deployed from the root of the `main` branch (Settings → Pages → Deploy from a branch → `main` / `/ (root)`). Don't commit real logs; `*.log` and `local-*` files are git-ignored.
