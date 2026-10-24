# pi-lens

Inspect what [Pi](https://pi.dev) sent toward the model provider.

Local slash-command extension only — **not** an LLM tool. It hooks session events, keeps captures in memory, and opens a TUI. Nothing is registered via `registerTool`, so the model never sees `/lens` unless you mention it.

Ported from the `pi-deep-dive` experiment into a reusable package.

## Install

Prefer a **package** entry (absolute path — a relative path would resolve from `~/.pi/agent/`):

```bash
pi install /Users/boyu/projects/pi-lens
```

Then `/reload` or start a new session. `pi list` should show the path.

One-off without installing:

```bash
pi -e /Users/boyu/projects/pi-lens
```

## Commands

| Command | Effect |
|---------|--------|
| `/lens` | Open the TUI inspector |
| `/lens on` / `/lens off` | Toggle capture (default: on) |
| `/lens clear` | Drop in-memory captures |
| `/lens dump [id]` | Write capture JSON under `.pi/pi-lens/` in the current project |
| `/lens latest` | Dump the most recent capture |

Status bar shows `lens`, `lens:N`, or `lens:off`.

## Inspector

1. **Capture list** — `#N [context|wire] time` + usage / summary  
2. **Enter** → message list (`overview`, `#0 system`, …, `tools`, `raw JSON`)  
3. **Enter again** → Markdown body (code fences use Pi’s `highlightCode`)

Esc steps back one level.

## Capture sources

| Hook | What you get |
|------|----------------|
| `context_with_system` | Transcript Pi prepared for the turn (all providers, including Cursor SDK / `pi-cursor-sdk`) |
| `before_provider_request` | Exact HTTP wire JSON (HTTP providers only; upgrades a pending context capture) |
| `after_provider_response` | HTTP status / headers when available |
| `message_end` (assistant) | Turn token usage (footer-style `↑↓ R W tot`) |

Under Cursor, expect `[context]` captures. Non-zero `R`/`W` usually means real SDK turn usage; `R0 W0` often means approximate / char-estimate fallback (and can trip false “Cache miss … re-billed” notices from Pi’s cache-stats).

## Develop

```bash
cd ~/projects/pi-lens
# edit extensions/*.ts, then in any Pi session:
/reload
```

Dumps land in the **consuming** project’s `.pi/pi-lens/`, not in this repo.
