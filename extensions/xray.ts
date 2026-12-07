/**
 * extensions/xray.ts
 *
 * Harness X-Ray, Prompt-Cache Prefix Diffing, and `codemode` Discipline Auditor for `pi-lens`.
 *
 * Turns raw provider captures into actionable Pareto diagnostics:
 * 1. System Prompt 2-Layer & Memory Anatomy (`analyzeSystemPromptAnatomy`)
 * 2. Turn-over-Turn Prompt Cache Prefix Stability & Diff (`diffSystemPromptPrefix`)
 * 3. Tool Result Token Pareto & `codemode` Discipline Audit (`extractToolTelemetry`, `auditSessionCaptures`)
 */

import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { type Capture, type CaptureStore, formatBytes, formatTokens } from "./store.ts";

export interface SystemSectionStat {
	name: string;
	bytes: number;
	estTokens: number;
	sharePct: number;
	hash: string;
}

export interface SystemPromptAnatomy {
	totalBytes: number;
	totalEstTokens: number;
	hash: string;
	sections: SystemSectionStat[];
}

export interface PrefixDiffResult {
	identical: boolean;
	deltaBytes: number;
	mutatedSections: Array<{
		name: string;
		prevBytes: number;
		currBytes: number;
		deltaBytes: number;
	}>;
}

export interface ToolResultStat {
	toolName: string;
	bytes: number;
	estTokens: number;
	oversized: boolean;
	truncated: boolean;
	preview: string;
}

export interface CodemodeViolation {
	type: "CODEMODE_CEILING_INFLATION" | "CODEMODE_TRUNCATED_OUTPUT";
	detail: string;
}

export interface TurnToolTelemetry {
	totalToolCalls: number;
	codemodeCalls: number;
	directBashCalls: number;
	directReadCalls: number;
	otherToolCalls: number;
	toolResults: ToolResultStat[];
	oversizedResults: ToolResultStat[];
	codemodeViolations: CodemodeViolation[];
	autoRetrievedMemoryCount: number;
	autoRetrievedMemoryBytes: number;
}

export interface SessionAuditSummary {
	updatedAt: string;
	captureCount: number;
	latestCaptureId: number | null;
	model: string | null;
	provider: string | null;
	latestContextTokens: number | null;
	latestContextWindow: number | null;
	latestCacheHitPercent: number | null;
	avgCacheHitPercent: number | null;
	systemAnatomy: SystemPromptAnatomy | null;
	prefixStability: {
		comparableTurns: number;
		stableTurns: number;
		mutatedTurns: number;
		latestDiff: PrefixDiffResult | null;
	};
	toolDiscipline: {
		totalToolCalls: number;
		codemodeCalls: number;
		directBashCalls: number;
		directReadCalls: number;
		codemodeSharePct: number;
		oversizedResultCount: number;
		top5HeaviestResults: ToolResultStat[];
		codemodeViolations: CodemodeViolation[];
		autoRetrievedMemoryCount: number;
		autoRetrievedMemoryBytes: number;
	};
}

function shortHash(text: string): string {
	return createHash("sha1").update(text, "utf8").digest("hex").slice(0, 10);
}

function byteLen(text: string): number {
	return Buffer.byteLength(text || "", "utf8");
}

function estTok(bytes: number): number {
	return Math.round(bytes / 4);
}

/**
 * Extracts the complete system prompt string across Google Vertex / Gemini (`systemInstruction`),
 * Anthropic/OpenAI (`system` / `instructions`), or `messages[0].role === "system"`.
 */
export function extractSystemPromptText(payload: unknown): string {
	if (!payload || typeof payload !== "object") return "";
	const obj = payload as Record<string, unknown>;

	// 1. Google Vertex / Gemini `systemInstruction: { parts: [{ text }] }`
	if (obj.systemInstruction && typeof obj.systemInstruction === "object") {
		const sys = obj.systemInstruction as { parts?: Array<{ text?: string }> };
		if (Array.isArray(sys.parts)) {
			return sys.parts.map((p) => (p && typeof p.text === "string" ? p.text : "")).join("\n");
		}
	}

	// 2. Top-level `system` or `instructions`
	const topSys = obj.system ?? obj.instructions;
	if (typeof topSys === "string") return topSys;
	if (Array.isArray(topSys)) {
		return topSys
			.map((b) => {
				if (typeof b === "string") return b;
				if (b && typeof b === "object" && typeof (b as { text?: string }).text === "string") {
					return (b as { text: string }).text;
				}
				return "";
			})
			.join("\n");
	}

	// 3. `messages` array with `role === "system"`
	const msgs = obj.messages ?? obj.input;
	if (Array.isArray(msgs)) {
		const sysMsgs = msgs.filter((m) => m && typeof m === "object" && (m as { role?: string }).role === "system");
		if (sysMsgs.length > 0) {
			return sysMsgs
				.map((m) => {
					const c = (m as { content?: unknown }).content;
					if (typeof c === "string") return c;
					if (Array.isArray(c)) {
						return c.map((x) => (x && typeof x === "object" && typeof (x as { text?: string }).text === "string" ? (x as { text: string }).text : "")).join("\n");
					}
					return "";
				})
				.join("\n");
		}
	}

	return "";
}

/**
 * Decomposes the system prompt into Pi's & Harness's structural sections:
 * - Pi Base (`preamble` + `<tools>` + `<rules>` + `<docs>` + `<cwd>`)
 * - Layer 2 Workspace Adapter (`<addendum>` / `.pi/APPEND_SYSTEM.md`)
 * - Layer 1 Core OS (`<project_context>` / `AGENTS.md`)
 * - Agent Skills Index (`<skills>`)
 * - Ambient Memory (`## Memory`: `daily` + `MEMORY.md`)
 */
export function analyzeSystemPromptAnatomy(payload: unknown): SystemPromptAnatomy {
	const raw = extractSystemPromptText(payload);
	const totalBytes = byteLen(raw);
	if (totalBytes === 0) {
		return { totalBytes: 0, totalEstTokens: 0, hash: shortHash(""), sections: [] };
	}

	function extractTagBlock(tag: string): string {
		const re = new RegExp(`<${tag}>[\\s\\S]*?<\\/${tag}>`, "g");
		const matches = raw.match(re);
		return matches ? matches.join("\n") : "";
	}

	const addendumText = extractTagBlock("addendum");
	const projectContextText = extractTagBlock("project_context");
	const skillsText = extractTagBlock("skills");
	const toolsRulesDocsText = [extractTagBlock("tools"), extractTagBlock("rules"), extractTagBlock("docs"), extractTagBlock("cwd")]
		.filter(Boolean)
		.join("\n");

	// Extract `## Memory` trailing block injected by pi-memory
	const memMatch = raw.match(/(?:^|\n)(## Memory\n[\s\S]*)$/);
	const memoryText = memMatch ? memMatch[1] : "";

	const rawSections: Array<{ name: string; content: string }> = [
		{ name: "Layer 1 Core (<project_context>)", content: projectContextText },
		{ name: "Layer 2 Adapter (<addendum>)", content: addendumText },
		{ name: "Ambient Memory (## Memory)", content: memoryText },
		{ name: "Skills Index (<skills>)", content: skillsText },
		{ name: "Pi Base (<tools>/<rules>/<docs>)", content: toolsRulesDocsText },
	];

	const accountedBytes = rawSections.reduce((acc, s) => acc + byteLen(s.content), 0);
	const remainderBytes = Math.max(0, totalBytes - accountedBytes);

	const sections: SystemSectionStat[] = rawSections
		.filter((s) => s.content.length > 0)
		.map((s) => {
			const b = byteLen(s.content);
			return {
				name: s.name,
				bytes: b,
				estTokens: estTok(b),
				sharePct: Number(((b / totalBytes) * 100).toFixed(1)),
				hash: shortHash(s.content),
			};
		});

	if (remainderBytes > 64) {
		sections.push({
			name: "Preamble & Other",
			bytes: remainderBytes,
			estTokens: estTok(remainderBytes),
			sharePct: Number(((remainderBytes / totalBytes) * 100).toFixed(1)),
			hash: shortHash(raw.slice(0, 256)),
		});
	}

	sections.sort((a, b) => b.bytes - a.bytes);

	return {
		totalBytes,
		totalEstTokens: estTok(totalBytes),
		hash: shortHash(raw),
		sections,
	};
}

/**
 * Compares Turn N-1 vs Turn N's system prompt anatomy to pinpoint cache-busting mutations.
 */
export function diffSystemPromptPrefix(prevPayload: unknown, currPayload: unknown): PrefixDiffResult {
	const prev = analyzeSystemPromptAnatomy(prevPayload);
	const curr = analyzeSystemPromptAnatomy(currPayload);

	if (prev.hash === curr.hash) {
		return { identical: true, deltaBytes: 0, mutatedSections: [] };
	}

	const prevMap = new Map(prev.sections.map((s) => [s.name, s]));
	const currMap = new Map(curr.sections.map((s) => [s.name, s]));
	const allNames = new Set([...prevMap.keys(), ...currMap.keys()]);

	const mutatedSections: PrefixDiffResult["mutatedSections"] = [];
	for (const name of allNames) {
		const p = prevMap.get(name);
		const c = currMap.get(name);
		if (!p || !c || p.hash !== c.hash) {
			const pb = p?.bytes ?? 0;
			const cb = c?.bytes ?? 0;
			mutatedSections.push({
				name,
				prevBytes: pb,
				currBytes: cb,
				deltaBytes: cb - pb,
			});
		}
	}

	return {
		identical: false,
		deltaBytes: curr.totalBytes - prev.totalBytes,
		mutatedSections,
	};
}

/**
 * Extracts tool call counts, tool result sizes, `codemode` violations, and `pi-memory`
 * auto-retrieved blocks from a capture payload (supports both OpenAI/Anthropic and Vertex/Gemini).
 */
export function extractToolTelemetry(payload: unknown): TurnToolTelemetry {
	const out: TurnToolTelemetry = {
		totalToolCalls: 0,
		codemodeCalls: 0,
		directBashCalls: 0,
		directReadCalls: 0,
		otherToolCalls: 0,
		toolResults: [],
		oversizedResults: [],
		codemodeViolations: [],
		autoRetrievedMemoryCount: 0,
		autoRetrievedMemoryBytes: 0,
	};

	if (!payload || typeof payload !== "object") return out;
	const obj = payload as Record<string, unknown>;
	const messages = (obj.messages ?? obj.contents ?? obj.input) as unknown[];
	if (!Array.isArray(messages)) return out;

	const recordToolCall = (name: string, args: unknown) => {
		out.totalToolCalls++;
		const lower = (name || "").toLowerCase();
		if (lower.includes("codemode")) {
			out.codemodeCalls++;
			const codeStr =
				args && typeof args === "object" && typeof (args as { code?: string }).code === "string"
					? (args as { code: string }).code
					: typeof args === "string"
					? args
					: "";
			const ceilingMatch = codeStr.match(/"max_output_tokens"\s*:\s*(\d+)/);
			if (ceilingMatch && Number(ceilingMatch[1]) > 2000) {
				out.codemodeViolations.push({
					type: "CODEMODE_CEILING_INFLATION",
					detail: `codemode set max_output_tokens=${ceilingMatch[1]} (> 2000 ceiling)`,
				});
			}
		} else if (lower === "bash" || lower.endsWith(":bash")) {
			out.directBashCalls++;
		} else if (lower === "read" || lower.endsWith(":read")) {
			out.directReadCalls++;
		} else {
			out.otherToolCalls++;
		}
	};

	const recordToolResult = (toolName: string, rawOutput: unknown) => {
		const text = typeof rawOutput === "string" ? rawOutput : JSON.stringify(rawOutput ?? "");
		const bytes = byteLen(text);
		const truncated = /Warning:\s*truncated output/i.test(text);
		if (truncated && toolName.toLowerCase().includes("codemode")) {
			out.codemodeViolations.push({
				type: "CODEMODE_TRUNCATED_OUTPUT",
				detail: `codemode output hit truncation wall (${formatBytes(bytes)})`,
			});
		}
		const stat: ToolResultStat = {
			toolName: toolName || "tool",
			bytes,
			estTokens: estTok(bytes),
			oversized: bytes > 6_000, // > ~1,500 tokens
			truncated,
			preview: text.replace(/\s+/g, " ").trim().slice(0, 90),
		};
		out.toolResults.push(stat);
		if (stat.oversized) out.oversizedResults.push(stat);
	};

	const checkUserTextForMemory = (text: string) => {
		const idx = text.indexOf("## Relevant memories (auto-retrieved)");
		if (idx !== -1) {
			out.autoRetrievedMemoryCount++;
			out.autoRetrievedMemoryBytes += byteLen(text.slice(idx));
		}
	};

	for (const msg of messages) {
		if (!msg || typeof msg !== "object") continue;
		const m = msg as Record<string, unknown>;
		const role = typeof m.role === "string" ? m.role : "";

		if (role === "tool" || role === "toolResult" || m.toolCallId || m.tool_call_id) {
			recordToolResult(String(m.toolName ?? m.name ?? "tool"), m.content ?? m.output);
			continue;
		}

		if (Array.isArray(m.tool_calls)) {
			for (const tc of m.tool_calls) {
				if (tc && typeof tc === "object") {
					const fn = (tc as { function?: { name?: string; arguments?: unknown }; name?: string; arguments?: unknown }).function ?? tc;
					recordToolCall(String((fn as { name?: string }).name ?? "tool"), (fn as { arguments?: unknown }).arguments);
				}
			}
		}

		const blocks = Array.isArray(m.content) ? m.content : Array.isArray(m.parts) ? m.parts : null;
		if (typeof m.content === "string" && role === "user") {
			checkUserTextForMemory(m.content);
		}
		if (blocks) {
			for (const b of blocks) {
				if (!b || typeof b !== "object") continue;
				const rec = b as Record<string, unknown>;
				if (role === "user" && typeof rec.text === "string") {
					checkUserTextForMemory(rec.text);
				}
				if (rec.functionCall && typeof rec.functionCall === "object") {
					const fc = rec.functionCall as { name?: string; args?: unknown };
					recordToolCall(String(fc.name ?? "tool"), fc.args);
				} else if (rec.type === "toolCall" || rec.type === "tool_use" || rec.type === "functionCall") {
					recordToolCall(String(rec.name ?? "tool"), rec.arguments ?? rec.input ?? rec.args);
				} else if (rec.functionResponse && typeof rec.functionResponse === "object") {
					const fr = rec.functionResponse as { name?: string; response?: unknown };
					recordToolResult(String(fr.name ?? "tool"), fr.response);
				} else if (rec.type === "toolResult" || rec.type === "tool_result") {
					recordToolResult(String(rec.toolName ?? rec.name ?? "tool"), rec.content ?? rec.output);
				}
			}
		}
	}

	return out;
}

/**
 * Aggregates session-level harness telemetry from all captures in `CaptureStore`.
 */
export function auditSessionCaptures(captures: readonly Capture[]): SessionAuditSummary {
	const latest = captures[captures.length - 1];
	const prev = captures.length >= 2 ? captures[captures.length - 2] : undefined;

	let stableTurns = 0;
	let mutatedTurns = 0;
	for (let i = 1; i < captures.length; i++) {
		const diff = diffSystemPromptPrefix(captures[i - 1]!.payload, captures[i]!.payload);
		if (diff.identical) stableTurns++;
		else mutatedTurns++;
	}

	const latestDiff = latest && prev ? diffSystemPromptPrefix(prev.payload, latest.payload) : null;
	const systemAnatomy = latest ? analyzeSystemPromptAnatomy(latest.payload) : null;
	const latestTools = latest ? extractToolTelemetry(latest.payload) : null;

	const cacheRates = captures
		.map((c) => c.usage?.cacheHitPercent)
		.filter((v): v is number => typeof v === "number" && Number.isFinite(v));
	const avgCacheHitPercent =
		cacheRates.length > 0 ? Number((cacheRates.reduce((a, b) => a + b, 0) / cacheRates.length).toFixed(1)) : null;

	const top5HeaviestResults = latestTools
		? [...latestTools.toolResults].sort((a, b) => b.bytes - a.bytes).slice(0, 5)
		: [];

	const totalTools = latestTools?.totalToolCalls ?? 0;
	const codemodeCalls = latestTools?.codemodeCalls ?? 0;
	const codemodeSharePct = totalTools > 0 ? Number(((codemodeCalls / totalTools) * 100).toFixed(1)) : 0;

	const payloadObj = latest?.payload && typeof latest.payload === "object" ? (latest.payload as Record<string, unknown>) : undefined;

	return {
		updatedAt: new Date().toISOString(),
		captureCount: captures.length,
		latestCaptureId: latest?.id ?? null,
		model: (payloadObj?.model as string) ?? null,
		provider: (payloadObj?.provider as string) ?? null,
		latestContextTokens: latest?.contextTokens ?? latest?.usage?.totalTokens ?? null,
		latestContextWindow: latest?.contextWindow ?? null,
		latestCacheHitPercent:
			latest?.usage?.cacheHitPercent != null ? Number(latest.usage.cacheHitPercent.toFixed(1)) : null,
		avgCacheHitPercent,
		systemAnatomy,
		prefixStability: {
			comparableTurns: Math.max(0, captures.length - 1),
			stableTurns,
			mutatedTurns,
			latestDiff,
		},
		toolDiscipline: {
			totalToolCalls: totalTools,
			codemodeCalls,
			directBashCalls: latestTools?.directBashCalls ?? 0,
			directReadCalls: latestTools?.directReadCalls ?? 0,
			codemodeSharePct,
			oversizedResultCount: latestTools?.oversizedResults.length ?? 0,
			top5HeaviestResults,
			codemodeViolations: latestTools?.codemodeViolations ?? [],
			autoRetrievedMemoryCount: latestTools?.autoRetrievedMemoryCount ?? 0,
			autoRetrievedMemoryBytes: latestTools?.autoRetrievedMemoryBytes ?? 0,
		},
	};
}

/**
 * Renders the Markdown body for the `xray` entry inside `/lens` TUI and `.pi/pi-lens/audit.md`.
 */
export function renderXrayMarkdown(capture: Capture, prevCapture?: Capture): string {
	const anatomy = analyzeSystemPromptAnatomy(capture.payload);
	const diff = prevCapture ? diffSystemPromptPrefix(prevCapture.payload, capture.payload) : null;
	const tools = extractToolTelemetry(capture.payload);
	const topResults = [...tools.toolResults].sort((a, b) => b.bytes - a.bytes).slice(0, 5);

	const sectionRows =
		anatomy.sections
			.map((s) => `| ${s.name} | \`${formatBytes(s.bytes)}\` (~${formatTokens(s.estTokens)} tok) | **${s.sharePct}%** | \`${s.hash}\` |`)
			.join("\n") || "| *(empty)* | 0B | 0% | - |";

	let prefixLine = "First captured turn (no previous turn to diff).";
	if (diff) {
		if (diff.identical) {
			prefixLine = `🟢 **100% Byte-Stable** vs Capture #${prevCapture!.id} (\`hash ${anatomy.hash}\`)`;
		} else {
			const muts = diff.mutatedSections
				.map((m) => `${m.name} (${m.deltaBytes >= 0 ? "+" : ""}${m.deltaBytes}B)`)
				.join(", ");
			prefixLine = `🟠 **Prefix Mutated** vs Capture #${prevCapture!.id} (${diff.deltaBytes >= 0 ? "+" : ""}${diff.deltaBytes}B): ${muts}`;
		}
	}

	const topResultRows =
		topResults
			.map(
				(r, idx) =>
					`| #${idx + 1} | \`${r.toolName}\` | \`${formatBytes(r.bytes)}\` (~${formatTokens(r.estTokens)} tok)${r.oversized ? " ⚠️" : ""} | ${r.preview.replace(/\|/g, "\\|") || "-"} |`,
			)
			.join("\n") || "| - | *(no tool results yet)* | 0B | - |";

	const violationLines =
		tools.codemodeViolations.length > 0
			? tools.codemodeViolations.map((v) => `- ⚠️ **[${v.type}]** ${v.detail}`).join("\n")
			: "- 🟢 **0 `codemode` ceiling or truncation violations**";

	return [
		`# Harness X-Ray · Capture #${capture.id}`,
		"",
		"## Table of Contents",
		"- [1. System Prompt 2-Layer & Memory Anatomy](#1-system-prompt-2-layer-memory-anatomy)",
		"- [2. Prompt Cache & Prefix Stability](#2-prompt-cache-prefix-stability)",
		"- [3. Tool Call & `codemode` Pareto Breakdown](#3-tool-call-codemode-pareto-breakdown)",
		"- [4. Top 5 Heaviest Tool Results (80/20 Token Consumers)](#4-top-5-heaviest-tool-results-8020-token-consumers)",
		"",
		`## 1. System Prompt 2-Layer & Memory Anatomy (\`${formatBytes(anatomy.totalBytes)}\` / ~${formatTokens(anatomy.totalEstTokens)} tok)`,
		"",
		"| Harness Layer / Section | Size (Est. Tokens) | Share | Hash |",
		"|---|---:|---:|---|",
		sectionRows,
		"",
		"## 2. Prompt Cache & Prefix Stability",
		"",
		`- **Prefix Diff**: ${prefixLine}`,
		capture.usage?.cacheHitPercent != null
			? `- **Turn Cache Hit Rate**: **${capture.usage.cacheHitPercent.toFixed(1)}%** (R=${formatTokens(capture.usage.cacheRead)} / W=${formatTokens(capture.usage.cacheWrite)})`
			: "- **Turn Cache Hit Rate**: *(pending response usage)*",
		"",
		"## 3. Tool Call & `codemode` Pareto Breakdown",
		"",
		`- **Transcript Tool Calls**: **${tools.totalToolCalls}** total (\`codemode\`: **${tools.codemodeCalls}**, direct \`bash\`: **${tools.directBashCalls}**, direct \`read\`: **${tools.directReadCalls}**, other: **${tools.otherToolCalls}**)`,
		`- **Auto-Retrieved Memories (\`pi-memory\`)**: **${tools.autoRetrievedMemoryCount}** injection(s) (\`${formatBytes(tools.autoRetrievedMemoryBytes)}\`)`,
		`- **Oversized Tool Results (\`> 1.5k\` tok)**: **${tools.oversizedResults.length}**`,
		violationLines,
		"",
		"## 4. Top 5 Heaviest Tool Results (80/20 Token Consumers)",
		"",
		"| Rank | Tool | Payload Size | Preview |",
		"|---:|---|---:|---|",
		topResultRows,
	].join("\n");
}

/**
 * Formats the compact high-signal status bar string (`lens:N · Xk · R% · ⚠️W`).
 */
export function formatLensStatus(store: CaptureStore): string {
	if (!store.enabled) return "lens:off";
	const count = store.size;
	if (count === 0) return "lens";

	const list = store.list();
	const latest = list[count - 1]!;
	const prev = count >= 2 ? list[count - 2] : undefined;
	const parts: string[] = [`lens:${count}`];

	const ctxTok = latest.contextTokens ?? latest.usage?.totalTokens;
	if (typeof ctxTok === "number" && ctxTok > 0) {
		parts.push(formatTokens(ctxTok));
	}

	if (latest.usage?.cacheHitPercent != null && Number.isFinite(latest.usage.cacheHitPercent)) {
		parts.push(`R${Math.round(latest.usage.cacheHitPercent)}%`);
	}

	const toolTel = extractToolTelemetry(latest.payload);
	const diff = prev ? diffSystemPromptPrefix(prev.payload, latest.payload) : null;
	const warningCount =
		toolTel.oversizedResults.length +
		toolTel.codemodeViolations.length +
		(diff && !diff.identical ? 1 : 0);

	if (warningCount > 0) {
		parts.push(`⚠️${warningCount}`);
	}

	return parts.join(" · ");
}

/**
 * Atomically writes `.pi/pi-lens/audit.json` and `.pi/pi-lens/audit.md` for `/harness-checkin` and `doctor.mjs`.
 */
export function persistAuditReport(
	cwd: string,
	store: CaptureStore,
	configDirName = ".pi",
): { jsonPath: string; mdPath: string } {
	const dir = join(cwd, configDirName, "pi-lens");
	mkdirSync(dir, { recursive: true });
	const list = store.list();
	const audit = auditSessionCaptures(list);
	const jsonPath = join(dir, "audit.json");
	const mdPath = join(dir, "audit.md");
	writeFileSync(jsonPath, JSON.stringify(audit, null, 2) + "\n", "utf8");

	const latest = list[list.length - 1];
	const prev = list.length >= 2 ? list[list.length - 2] : undefined;
	if (latest) {
		writeFileSync(mdPath, renderXrayMarkdown(latest, prev) + "\n", "utf8");
	}
	return { jsonPath, mdPath };
}
