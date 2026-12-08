/**
 * Turn a captured provider payload into a navigable list of entries
 * (overview, messages, tools, raw JSON) with Markdown bodies for the detail pane.
 */

import type { Capture } from "./store.ts";
import { formatBytes, formatTime, formatUsageDetail, looksLikeApproximateUsage } from "./store.ts";
import {
	analyzeSystemPromptAnatomy,
	diffSystemPromptPrefix,
	extractToolTelemetry,
	renderXrayMarkdown,
} from "./xray.ts";

const MAX_MARKDOWN_CHARS = 48_000;
const PREVIEW_CHARS = 90;

export interface LensEntry {
	id: string;
	/** SelectList primary column */
	label: string;
	/** SelectList secondary column */
	description?: string;
	/** Markdown body shown when the entry is opened */
	markdown: string;
}

export function buildCaptureEntries(capture: Capture, prevCapture?: Capture): LensEntry[] {
	const anatomy = analyzeSystemPromptAnatomy(capture.payload);
	const diff = prevCapture ? diffSystemPromptPrefix(prevCapture.payload, capture.payload) : null;
	const toolTel = extractToolTelemetry(capture.payload);
	const prefixBadge = diff
		? diff.identical
			? "prefix:stable"
			: `prefix:mutated(${diff.mutatedSections.length})`
		: "prefix:turn1";
	const turnWarnCount =
		toolTel.currentTurn.oversizedResults.length + toolTel.currentTurn.codemodeViolations.length;
	const totalWarnCount =
		toolTel.oversizedResults.length + toolTel.codemodeViolations.length;
	const warnBadge =
		totalWarnCount > 0
			? turnWarnCount === totalWarnCount
				? ` · ⚠️${totalWarnCount} bloat`
				: ` · ⚠️${turnWarnCount}/${totalWarnCount} bloat`
			: "";

	const entries: LensEntry[] = [
		{
			id: "overview",
			label: "overview",
			description: capture.summary,
			markdown: buildOverviewMarkdown(capture),
		},
		{
			id: "xray",
			label: "xray (harness & cache)",
			description: `sys ${formatBytes(anatomy.totalBytes)} (${anatomy.sections.length} layers) · ${prefixBadge}${warnBadge}`,
			markdown: renderXrayMarkdown(capture, prevCapture),
		},
	];

	const payload = asRecord(capture.payload);
	const messages = extractMessages(payload);
	for (let i = 0; i < messages.length; i++) {
		const msg = messages[i]!;
		const role = messageRole(msg);
		const text = messagePlainText(msg);
		entries.push({
			id: `msg-${i}`,
			label: `#${i}  ${role}`,
			description: previewText(text) || messageKindHint(msg),
			markdown: formatMessageMarkdown(i, msg),
		});
	}

	const tools = extractTools(payload);
	if (tools.length > 0) {
		entries.push({
			id: "tools",
			label: `tools (${tools.length})`,
			description: toolNamesPreview(tools),
			markdown: formatToolsMarkdown(tools),
		});
	}

	entries.push({
		id: "raw",
		label: "raw JSON",
		description: `${capture.json.split("\n").length} lines`,
		markdown: fence("json", truncateMarkdown(capture.json)),
	});

	return entries;
}

function buildOverviewMarkdown(capture: Capture): string {
	const lines: string[] = [
		`# Capture #${capture.id}`,
		"",
		`- **source:** \`${capture.source}\``,
		`- **time:** ${formatTime(capture.at)}`,
		`- **summary:** ${capture.summary}`,
	];

	if (capture.usage) {
		lines.push(`- **tokens:** ${formatUsageDetail(capture.usage)}`);
		lines.push(
			`- **fields:** ↑input(uncached)=${capture.usage.input} ↓output=${capture.usage.output} R=${capture.usage.cacheRead} W=${capture.usage.cacheWrite} tot=${capture.usage.totalTokens}`,
		);
		if (looksLikeApproximateUsage(capture.usage)) {
			lines.push("");
			lines.push("> R0 W0 — likely Cursor approximate usage (no turn-ended cache fields).");
		}
	} else {
		lines.push("- **tokens:** pending");
	}

	if (capture.contextTokens != null || capture.contextWindow) {
		const tok = capture.contextTokens != null ? String(capture.contextTokens) : "?";
		const win = capture.contextWindow ? ` / ${capture.contextWindow}` : "";
		lines.push(`- **context est:** ${tok}${win}`);
	}

	if (capture.response) {
		lines.push(`- **HTTP:** ${capture.response.status}`);
	}

	const payload = asRecord(capture.payload);
	if (payload) {
		const model = pickString(payload, ["model", "modelId", "model_id"]);
		const provider = pickString(payload, ["provider"]);
		const api = pickString(payload, ["api"]);
		if (model) lines.push(`- **model:** \`${model}\``);
		if (provider) lines.push(`- **provider:** \`${provider}\``);
		if (api) lines.push(`- **api:** \`${api}\``);
		const messages = extractMessages(payload);
		if (messages.length) lines.push(`- **messages:** ${messages.length}`);
	}

	lines.push("");
	lines.push("Enter a message below to inspect its body.");
	return lines.join("\n");
}

function extractMessages(payload: Record<string, unknown> | undefined): unknown[] {
	if (!payload) return [];
	const out: unknown[] = [];
	const cfg =
		payload.config && typeof payload.config === "object"
			? (payload.config as Record<string, unknown>)
			: undefined;
	const sysInst = payload.systemInstruction ?? cfg?.systemInstruction;

	// Google Vertex / Gemini top-level or `config.systemInstruction` (`{ parts: [{ text }] }` | string | array)
	if (typeof sysInst === "string" && sysInst.length > 0) {
		out.push({ role: "system", content: sysInst });
	} else if (Array.isArray(sysInst) && sysInst.length > 0) {
		out.push({ role: "system", parts: sysInst });
	} else if (sysInst && typeof sysInst === "object") {
		const sysObj = sysInst as Record<string, unknown>;
		out.push({ role: "system", ...sysObj });
	} else if (typeof payload.system === "string" && payload.system.length > 0) {
		out.push({ role: "system", content: payload.system });
	} else if (Array.isArray(payload.system) && payload.system.length > 0) {
		out.push({ role: "system", content: payload.system });
	}

	const candidates = [payload.messages, payload.contents, payload.input, payload.conversation];
	for (const c of candidates) {
		if (Array.isArray(c) && c.length > 0) {
			out.push(...c);
			break;
		}
	}
	return out;
}

function extractTools(payload: Record<string, unknown> | undefined): unknown[] {
	if (!payload) return [];
	const cfg =
		payload.config && typeof payload.config === "object"
			? (payload.config as Record<string, unknown>)
			: undefined;
	const raw = payload.tools ?? payload.functions ?? cfg?.tools ?? cfg?.functions;
	if (!Array.isArray(raw) || raw.length === 0) return [];
	// Unwrap Google Vertex / Gemini `tools: [{ functionDeclarations: [...] }]`
	const unwrapped: unknown[] = [];
	for (const item of raw) {
		if (item && typeof item === "object" && Array.isArray((item as { functionDeclarations?: unknown }).functionDeclarations)) {
			unwrapped.push(...((item as { functionDeclarations: unknown[] }).functionDeclarations));
		} else {
			unwrapped.push(item);
		}
	}
	return unwrapped;
}

function messageRole(msg: unknown): string {
	if (!msg || typeof msg !== "object") return typeof msg;
	const m = msg as Record<string, unknown>;
	if (typeof m.role === "string") return m.role;
	if (typeof m.type === "string") return m.type;
	if (m.toolCallId || m.tool_call_id) return "toolResult";
	return "message";
}

function messageKindHint(msg: unknown): string {
	if (!msg || typeof msg !== "object") return String(msg).slice(0, PREVIEW_CHARS);
	const m = msg as Record<string, unknown>;
	const blocks = Array.isArray(m.content) ? m.content : Array.isArray(m.parts) ? m.parts : undefined;
	if (blocks) {
		const kinds = blocks
			.map((c) => {
				if (!c || typeof c !== "object") return typeof c;
				const rec = c as Record<string, unknown>;
				if (rec.thought === true) return "thinking";
				if (rec.functionCall) return "functionCall";
				if (rec.functionResponse) return "functionResponse";
				if (rec.inlineData) return "inlineData";
				return String(rec.type ?? "text");
			})
			.slice(0, 4);
		return kinds.join(", ");
	}
	if (typeof m.name === "string") return m.name;
	return Object.keys(m).slice(0, 4).join(",");
}

function messagePlainText(msg: unknown): string {
	if (typeof msg === "string") return msg;
	if (!msg || typeof msg !== "object") return String(msg ?? "");
	const m = msg as Record<string, unknown>;
	const content = m.content ?? m.parts ?? m.text ?? m.message;
	if (typeof content === "string") return content;
	if (Array.isArray(content)) {
		return content
			.map((block) => {
				if (typeof block === "string") return block;
				if (!block || typeof block !== "object") return "";
				const b = block as Record<string, unknown>;
				if (b.thought === true && typeof b.text === "string") return b.text;
				if (typeof b.text === "string") return b.text;
				if (typeof b.content === "string") return b.content;
				if (b.functionCall && typeof b.functionCall === "object") {
					const fc = b.functionCall as { name?: string };
					return `[tool ${String(fc.name ?? "")}]`;
				}
				if (b.functionResponse && typeof b.functionResponse === "object") {
					const fr = b.functionResponse as { name?: string };
					return `[toolResult ${String(fr.name ?? "")}]`;
				}
				if (b.type === "toolCall" || b.type === "tool_use" || b.type === "functionCall") {
					return `[tool ${String(b.name ?? b.id ?? "")}]`;
				}
				if (b.type === "image" || b.type === "image_url" || b.inlineData) return "[image]";
				if (b.type === "thinking") return typeof b.thinking === "string" ? b.thinking : "[thinking]";
				return "";
			})
			.filter(Boolean)
			.join(" ");
	}
	if (typeof m.name === "string") return m.name;
	return "";
}

function formatMessageMarkdown(index: number, msg: unknown): string {
	if (typeof msg === "string") {
		return [`# Message #${index}`, "", truncateMarkdown(msg)].join("\n");
	}
	if (!msg || typeof msg !== "object") {
		return [`# Message #${index}`, "", fence("json", JSON.stringify(msg, null, 2))].join("\n");
	}

	const m = msg as Record<string, unknown>;
	const role = messageRole(msg);
	const lines: string[] = [`# #${index} · ${role}`, ""];

	for (const key of ["name", "toolCallId", "tool_call_id", "toolName", "id", "stopReason", "model"]) {
		if (m[key] != null && (typeof m[key] === "string" || typeof m[key] === "number")) {
			lines.push(`- **${key}:** \`${String(m[key])}\``);
		}
	}
	if (lines.length > 2) lines.push("");

	const content = m.content ?? m.parts ?? m.text ?? m.message;
	appendContent(lines, content);

	if (Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
		lines.push("", "## tool_calls", "");
		for (const call of m.tool_calls) {
			appendToolCall(lines, call);
		}
	}

	// Fallback: show leftover interesting keys if content was empty.
	if (!content && !m.tool_calls) {
		const clone = { ...m };
		delete clone.role;
		lines.push(fence("json", truncateMarkdown(JSON.stringify(clone, null, 2))));
	}

	return lines.join("\n");
}

function appendContent(lines: string[], content: unknown): void {
	if (content == null) return;
	if (typeof content === "string") {
		lines.push(truncateMarkdown(content));
		return;
	}
	if (!Array.isArray(content)) {
		lines.push(fence("json", truncateMarkdown(JSON.stringify(content, null, 2))));
		return;
	}

	for (const block of content) {
		if (typeof block === "string") {
			lines.push(truncateMarkdown(block), "");
			continue;
		}
		if (!block || typeof block !== "object") continue;
		const b = block as Record<string, unknown>;
		const type = typeof b.type === "string" ? b.type : "block";

		if (b.thought === true) {
			lines.push("### thinking", "", truncateMarkdown(String(b.text ?? b.thinking ?? "")), "");
			continue;
		}
		if (b.functionCall && typeof b.functionCall === "object") {
			appendToolCall(lines, b.functionCall);
			continue;
		}
		if (b.functionResponse && typeof b.functionResponse === "object") {
			const fr = b.functionResponse as { name?: string; response?: unknown };
			lines.push(`### functionResponse \`${String(fr.name ?? "")}\``, "");
			lines.push(fence("json", truncateMarkdown(JSON.stringify(fr.response ?? b.functionResponse, null, 2))), "");
			continue;
		}
		if (b.inlineData && typeof b.inlineData === "object") {
			const id = b.inlineData as { mimeType?: string };
			lines.push(`*[omitted ${String(id.mimeType ?? "inlineData")}]*`, "");
			continue;
		}
		if (type === "text" || typeof b.text === "string") {
			lines.push(truncateMarkdown(String(b.text ?? "")), "");
			continue;
		}
		if (type === "thinking" || typeof b.thinking === "string") {
			lines.push("### thinking", "", truncateMarkdown(String(b.thinking ?? b.text ?? "")), "");
			continue;
		}
		if (type === "image" || type === "image_url" || b.mimeType || b.media_type) {
			const mime = String(b.mimeType ?? b.media_type ?? b.type ?? "image");
			lines.push(`*[omitted ${mime}]*`, "");
			continue;
		}
		if (type === "toolCall" || type === "tool_use" || type === "functionCall" || type === "function") {
			appendToolCall(lines, b);
			continue;
		}
		if (type === "toolResult" || type === "tool_result") {
			lines.push(`### toolResult \`${String(b.toolCallId ?? b.tool_use_id ?? b.id ?? "")}\``, "");
			const result = b.content ?? b.output ?? b.result;
			if (typeof result === "string") lines.push(fence("text", truncateMarkdown(result)));
			else lines.push(fence("json", truncateMarkdown(JSON.stringify(result, null, 2))));
			lines.push("");
			continue;
		}
		lines.push(`### ${type}`, "", fence("json", truncateMarkdown(JSON.stringify(b, null, 2))), "");
	}
}

function appendToolCall(lines: string[], call: unknown): void {
	if (!call || typeof call !== "object") {
		lines.push(fence("json", String(call)), "");
		return;
	}
	const c = call as Record<string, unknown>;
	const name =
		(typeof c.name === "string" && c.name) ||
		(c.function && typeof c.function === "object" && typeof (c.function as { name?: string }).name === "string"
			? (c.function as { name: string }).name
			: undefined) ||
		"tool";
	const id = c.id ?? c.toolCallId ?? c.tool_use_id;
	lines.push(`### tool \`${name}\`${id != null ? ` · \`${String(id)}\`` : ""}`, "");

	let args: unknown = c.arguments ?? c.args ?? c.input;
	if (c.function && typeof c.function === "object") {
		const fn = c.function as { arguments?: unknown };
		if (args == null) args = fn.arguments;
	}
	if (typeof args === "string") {
		try {
			args = JSON.parse(args);
		} catch {
			/* keep string */
		}
	}
	if (args != null) {
		lines.push(fence("json", truncateMarkdown(typeof args === "string" ? args : JSON.stringify(args, null, 2))));
	}
	lines.push("");
}

function formatToolsMarkdown(tools: unknown[]): string {
	const lines: string[] = [`# Tools (${tools.length})`, ""];
	for (let i = 0; i < tools.length; i++) {
		const tool = tools[i];
		if (!tool || typeof tool !== "object") {
			lines.push(`## #${i}`, "", fence("json", JSON.stringify(tool, null, 2)), "");
			continue;
		}
		const t = tool as Record<string, unknown>;
		const name =
			pickString(t, ["name", "toolName"]) ??
			(t.function && typeof t.function === "object"
				? pickString(t.function as Record<string, unknown>, ["name"])
				: undefined) ??
			`tool-${i}`;
		const desc =
			pickString(t, ["description"]) ??
			(t.function && typeof t.function === "object"
				? pickString(t.function as Record<string, unknown>, ["description"])
				: undefined);
		lines.push(`## \`${name}\``);
		if (desc) lines.push("", truncateMarkdown(desc));
		const schema = t.parameters ?? t.input_schema ?? t.inputSchema ?? (t.function as { parameters?: unknown } | undefined)?.parameters;
		if (schema) {
			lines.push("", fence("json", truncateMarkdown(JSON.stringify(schema, null, 2))));
		}
		lines.push("");
	}
	return lines.join("\n");
}

function toolNamesPreview(tools: unknown[]): string {
	const names = tools
		.map((t) => {
			if (!t || typeof t !== "object") return "?";
			const rec = t as Record<string, unknown>;
			return (
				pickString(rec, ["name", "toolName"]) ??
				(rec.function && typeof rec.function === "object"
					? pickString(rec.function as Record<string, unknown>, ["name"])
					: undefined) ??
				"?"
			);
		})
		.filter(Boolean);
	return previewText(names.join(", "));
}

function fence(lang: string, body: string): string {
	return ["```" + lang, body, "```"].join("\n");
}

function truncateMarkdown(text: string): string {
	if (text.length <= MAX_MARKDOWN_CHARS) return text;
	return `${text.slice(0, MAX_MARKDOWN_CHARS)}\n\n… truncated (${text.length - MAX_MARKDOWN_CHARS} more chars)`;
}

function previewText(text: string): string {
	const one = text.replace(/\s+/g, " ").trim();
	if (!one) return "";
	return one.length <= PREVIEW_CHARS ? one : `${one.slice(0, PREVIEW_CHARS - 1)}…`;
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
	if (value && typeof value === "object" && !Array.isArray(value)) {
		return value as Record<string, unknown>;
	}
	return undefined;
}

function pickString(obj: Record<string, unknown>, keys: string[]): string | undefined {
	for (const key of keys) {
		const value = obj[key];
		if (typeof value === "string" && value.length > 0) return value;
	}
	return undefined;
}
