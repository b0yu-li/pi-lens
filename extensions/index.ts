/**
 * pi-lens — inspect what Pi sent toward the model provider.
 *
 * Capture sources:
 * - `context_with_system` — transcript Pi prepared for the turn (fires for every
 *   provider, including Cursor SDK / `pi-cursor-sdk`, which never hits HTTP hooks)
 * - `before_provider_request` — exact HTTP wire JSON (HTTP providers only; upgrades
 *   the pending context capture when both fire)
 * - `after_provider_response` — HTTP status/headers when available
 * - `message_end` (assistant) — turn token usage (footer-style ↑↓ R W tot)
 *
 * See docs/extensions.md and examples/extensions/provider-payload.ts.
 *
 * Commands:
 *   /lens              open TUI inspector
 *   /lens on|off       toggle capture (default: on)
 *   /lens clear        drop in-memory captures
 *   /lens dump [id]    write capture JSON under .pi/pi-lens/
 *   /lens latest       dump the most recent capture
 */

import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
	CONFIG_DIR_NAME,
	type ExtensionAPI,
	type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { createLensInspector } from "./inspector.ts";
import { CaptureStore, formatBytes, toTurnUsage } from "./store.ts";
import {
	auditSessionCaptures,
	formatLensStatus,
	persistAuditReport,
	summarizeLensHistory,
} from "./xray.ts";

const STATUS_KEY = "pi-lens";
const DUMP_DIR = "pi-lens";

export { formatLensStatus, persistAuditReport, summarizeLensHistory };

export default function (pi: ExtensionAPI) {
	const store = new CaptureStore();

	const updateStatus = (ctx: ExtensionContext) => {
		ctx.ui.setStatus(STATUS_KEY, formatLensStatus(store));
	};

	// Always fires before a model call — including Cursor SDK, which skips HTTP hooks.
	pi.on("context_with_system", (event, ctx) => {
		if (!store.enabled) return;
		store.recordContext({
			source: "context_with_system",
			provider: ctx.model?.provider,
			model: ctx.model?.id,
			api: ctx.model?.api,
			messages: cloneJson(event.messages),
		});
		const cu = ctx.getContextUsage?.();
		if (cu) store.setContextEstimate(cu.tokens, cu.contextWindow);
		updateStatus(ctx);
	});

	// HTTP providers only. Docs: "Provider hooks run only when that transport
	// exposes the corresponding stage." Cursor SDK never emits this.
	pi.on("before_provider_request", (event, ctx) => {
		if (!store.enabled) return;
		store.recordWire(event.payload);
		updateStatus(ctx);
	});

	pi.on("after_provider_response", (event, ctx) => {
		if (!store.enabled) return;
		store.recordResponse(event.status, event.headers);
		updateStatus(ctx);
	});

	// Attach turn token usage once the assistant message finalizes, and auto-persist .pi/pi-lens/audit.json.
	pi.on("message_end", (event, ctx) => {
		if (!store.enabled) return;
		const message = event.message as { role?: string; usage?: Parameters<typeof toTurnUsage>[0] };
		if (message.role !== "assistant" || !message.usage) return;
		store.recordUsage(toTurnUsage(message.usage));
		try {
			const sid = ctx.sessionManager?.getSessionId?.() ?? null;
			persistAuditReport(ctx.cwd, store, CONFIG_DIR_NAME, sid);
		} catch {
			/* ignore read-only cwd */
		}
		updateStatus(ctx);
	});

	pi.registerCommand("lens", {
		description: "Inspect provider request payloads (what was sent toward the LLM)",
		handler: async (args, ctx) => {
			const parts = args.trim().split(/\s+/).filter(Boolean);
			const sub = (parts[0] ?? "").toLowerCase();

			if (sub === "on" || sub === "off") {
				store.enabled = sub === "on";
				updateStatus(ctx);
				ctx.ui.notify(`pi-lens capture ${store.enabled ? "enabled" : "disabled"}`, "info");
				return;
			}

			if (sub === "clear") {
				store.clear();
				updateStatus(ctx);
				ctx.ui.notify("pi-lens captures cleared", "info");
				return;
			}

			if (sub === "dump" || sub === "latest") {
				const idArg = sub === "latest" ? undefined : parts[1];
				const capture = idArg ? store.get(Number(idArg)) : store.latest();
				if (!capture) {
					ctx.ui.notify(idArg ? `No capture #${idArg}` : "No captures yet", "warning");
					return;
				}
				const path = dumpCapture(ctx.cwd, capture.id, capture.json);
				ctx.ui.notify(`Wrote ${path} (${formatBytes(capture.bytes)})`, "info");
				return;
			}

			if (sub === "audit" || sub === "xray") {
				if (store.size === 0) {
					ctx.ui.notify("No captures yet — send a prompt first.", "warning");
					return;
				}
				const { jsonPath, mdPath } = persistAuditReport(ctx.cwd, store);
				const summary = auditSessionCaptures(store.list());
				ctx.ui.notify(
					`Wrote ${jsonPath} & ${mdPath} (sys ${formatBytes(summary.systemAnatomy?.totalBytes ?? 0)}, stable ${summary.prefixStability.stableTurns}/${summary.prefixStability.comparableTurns}, oversized tools: ${summary.toolDiscipline.oversizedResultCount})`,
					"info",
				);
				return;
			}

			if (sub && sub !== "open" && sub !== "show") {
				ctx.ui.notify(
					"Usage: /lens | /lens xray | /lens audit | /lens on|off | /lens clear | /lens dump [id] | /lens latest",
					"warning",
				);
				return;
			}

			if (ctx.mode !== "tui") {
				const latest = store.latest();
				if (!latest) {
					ctx.ui.notify("No captures yet (and /lens TUI needs interactive mode)", "warning");
					return;
				}
				const path = dumpCapture(ctx.cwd, latest.id, latest.json);
				ctx.ui.notify(`Non-TUI mode — dumped latest to ${path}`, "info");
				return;
			}

			await ctx.ui.custom((tui, theme, _kb, done) => {
				return createLensInspector(store.list(), tui, theme, done);
			});
		},
	});

	pi.on("session_start", (_event, ctx) => {
		updateStatus(ctx);
	});
}

function dumpCapture(cwd: string, id: number, json: string): string {
	const dir = join(cwd, CONFIG_DIR_NAME, DUMP_DIR);
	mkdirSync(dir, { recursive: true });
	const path = join(dir, `capture-${id}.json`);
	writeFileSync(path, json, "utf8");
	writeFileSync(join(dir, "latest.json"), json, "utf8");
	return path;
}

/** Deep-clone via JSON so we don't hold live session message references. */
function cloneJson<T>(value: T): T {
	try {
		return structuredClone(value);
	} catch {
		return JSON.parse(JSON.stringify(value)) as T;
	}
}
