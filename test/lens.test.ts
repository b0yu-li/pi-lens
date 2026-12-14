import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import { buildCaptureEntries } from "../extensions/entries.ts";
import { CaptureStore, toTurnUsage } from "../extensions/store.ts";
import {
	analyzeSystemPromptAnatomy,
	auditSessionCaptures,
	diffSystemPromptPrefix,
	extractToolTelemetry,
	formatLensStatus,
	persistAuditReport,
	summarizeLensHistory,
} from "../extensions/xray.ts";

describe("pi-lens CaptureStore, X-Ray, Cache Diff & Harness Auditor", () => {
	const sampleSysPrompt = [
		"You are a coding assistant.",
		"<tools>\n- read\n- bash\n- codemode\n</tools>",
		"<rules>\n- Use codemode\n</rules>",
		"<docs>\nPi docs\n</docs>",
		"<addendum>\n# Layer 2 Workspace Adapter\n</addendum>",
		"<project_context>\n# Layer 1 Core OS\n</project_context>",
		"<skills>\n<skill><name>dbq</name></skill>\n</skills>",
		"<cwd>/workspace/my-app</cwd>",
		"## Memory\n#milestone [[pi-lens]] Shipped X-Ray.",
	].join("\n\n");

	it("upgrades pending context capture in place and builds X-Ray + Gemini entries", () => {
		const store = new CaptureStore();
		store.recordContext({
			source: "context_with_system",
			provider: "google-vertex",
			model: "gemini-2.5-pro",
			messages: [{ role: "user", content: "hello" }],
		});
		store.setContextEstimate(48_200, 1_000_000);

		store.recordWire({
			systemInstruction: {
				parts: [{ text: sampleSysPrompt }],
			},
			contents: [
				{ role: "user", parts: [{ text: "Inspect pi-lens\n\n## Relevant memories (auto-retrieved)\nsnippet 1" }] },
				{
					role: "model",
					parts: [
						{ thought: true, text: "Checking files..." },
						{
							functionCall: {
								name: "codemode",
								args: { code: '// @options: {"max_output_tokens": 1500}\nreturn "ok";' },
							},
						},
					],
				},
				{
					role: "user",
					parts: [{ functionResponse: { name: "codemode", response: { output: "file content" } } }],
				},
			],
			tools: [
				{
					functionDeclarations: [
						{ name: "read", description: "Read file", parameters: { type: "OBJECT" } },
						{ name: "bash", description: "Run command", parameters: { type: "OBJECT" } },
					],
				},
			],
		});
		store.recordUsage(
			toTurnUsage({
				input: 4_000,
				output: 600,
				cacheRead: 44_000,
				cacheWrite: 0,
				totalTokens: 48_600,
			}),
		);

		assert.equal(store.size, 1);
		const latest = store.latest()!;
		const entries = buildCaptureEntries(latest);
		// overview + xray + #0 system + #1 user + #2 model + #3 user + tools (2) + raw JSON = 8 entries
		assert.equal(entries.length, 8);
		assert.equal(entries[1]?.id, "xray");
		assert.ok(entries[1]?.markdown.includes("## 1. System Prompt 2-Layer & Memory Anatomy"));
		assert.ok(entries[1]?.markdown.includes("Layer 1 Core (<project_context>)"));
		assert.ok(entries[1]?.markdown.includes("Layer 2 Adapter (<addendum>)"));
		assert.ok(entries[1]?.markdown.includes("Ambient Memory (## Memory)"));

		// Status bar formatting (`lens:1 · 48k · R92%`)
		const status = formatLensStatus(store);
		assert.equal(status, "lens:1 · 48k · R92%");
	});

	it("detects exact cache-busting section when system prompt mutates across turns", () => {
		const turn1Payload = {
			systemInstruction: { parts: [{ text: sampleSysPrompt }] },
			contents: [{ role: "user", parts: [{ text: "turn 1" }] }],
		};
		const turn2Identical = {
			systemInstruction: { parts: [{ text: sampleSysPrompt }] },
			contents: [{ role: "user", parts: [{ text: "turn 2" }] }],
		};
		const turn3MutatedMemory = {
			systemInstruction: {
				parts: [{ text: sampleSysPrompt + "\n<!-- new memory appended -->\n#fact [[new]] extra bytes" }],
			},
			contents: [{ role: "user", parts: [{ text: "turn 3" }] }],
		};

		const diff12 = diffSystemPromptPrefix(turn1Payload, turn2Identical);
		assert.equal(diff12.identical, true);
		assert.equal(diff12.mutatedSections.length, 0);

		const diff23 = diffSystemPromptPrefix(turn2Identical, turn3MutatedMemory);
		assert.equal(diff23.identical, false);
		assert.equal(diff23.mutatedSections.length, 1);
		assert.equal(diff23.mutatedSections[0]?.name, "Ambient Memory (## Memory)");
		assert.ok((diff23.mutatedSections[0]?.deltaBytes ?? 0) > 0);
	});

	it("audits codemode ceiling inflation, oversized tool dumps, and persists .pi/pi-lens/audit.json", () => {
		const store = new CaptureStore();
		store.recordWire({
			systemInstruction: { parts: [{ text: sampleSysPrompt }] },
			contents: [
				{
					role: "model",
					parts: [
						{
							functionCall: {
								name: "codemode",
								args: { code: '// @options: {"max_output_tokens": 15000}\nreturn "bad";' },
							},
						},
					],
				},
				{
					role: "user",
					parts: [
						{
							functionResponse: {
								name: "bash",
								response: { output: "X".repeat(26_000) },
							},
						},
					],
				},
			],
		});

		const tel = extractToolTelemetry(store.latest()!.payload);
		assert.equal(tel.codemodeViolations.length, 1);
		assert.equal(tel.codemodeViolations[0]?.type, "CODEMODE_CEILING_INFLATION");
		assert.equal(tel.oversizedResults.length, 1);
		assert.equal(tel.oversizedResults[0]?.toolName, "bash");

		// Status bar includes warning badge (`⚠️2`: 1 oversized + 1 ceiling violation)
		const status = formatLensStatus(store);
		assert.ok(status.includes("⚠️2"), `expected warning badge in status: ${status}`);

		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-lens-audit-"));
		try {
			const { jsonPath, mdPath } = persistAuditReport(tmpDir, store);
			assert.ok(fs.existsSync(jsonPath));
			assert.ok(fs.existsSync(mdPath));
			const summary = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
			assert.equal(summary.toolDiscipline.oversizedResultCount, 1);
			assert.equal(summary.toolDiscipline.codemodeViolations.length, 1);
			const anatomy = analyzeSystemPromptAnatomy(store.latest()!.payload);
			assert.ok(anatomy.sections.length >= 5);
			const sessionAudit = auditSessionCaptures(store.list());
			assert.equal(sessionAudit.captureCount, 1);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("supports @google/genai nested config.systemInstruction & config.tools and separates Current Turn vs Cumulative Session", () => {
		const store = new CaptureStore();

		// Turn 1: @google/genai Vertex AI shape (`config.systemInstruction`, `config.tools`), with 1 oversized read + 1 ceiling violation
		const turn1Contents = [
			{
				role: "user",
				parts: [{ text: "Turn 1 prompt\n\n## Relevant memories (auto-retrieved)\nmem turn 1" }],
			},
			{
				role: "model",
				parts: [
					{
						functionCall: {
							name: "read",
							args: { path: "big.ts" },
						},
					},
					{
						functionCall: {
							name: "codemode",
							args: { code: '// @options: {"max_output_tokens": 15000}\nreturn "bad";' },
						},
					},
				],
			},
			{
				role: "user",
				parts: [
					{ functionResponse: { name: "read", response: { output: "A".repeat(26_000) } } },
					{ functionResponse: { name: "codemode", response: { output: "small" } } },
				],
			},
		];

		store.recordWire({
			model: "gemini-4-argon",
			contents: turn1Contents,
			config: {
				// Exact `google-vertex.js` `buildParams()` shape: `config.systemInstruction` is a plain string
				systemInstruction: sampleSysPrompt,
				tools: [
					{
						functionDeclarations: [
							{ name: "read", description: "Read file" },
							{ name: "codemode", description: "Run codemode" },
						],
					},
				],
			},
		});

		// Verify @google/genai `config.systemInstruction` (string) & `config.tools` extraction
		const cap1 = store.latest()!;
		assert.ok(cap1.summary.includes("2 tools"), `expected 2 tools in summary: ${cap1.summary}`);
		assert.ok(cap1.summary.includes("sys "), `expected sys size in summary: ${cap1.summary}`);
		const anatomy1 = analyzeSystemPromptAnatomy(cap1.payload);
		assert.ok(anatomy1.totalBytes > 100);
		assert.ok(anatomy1.sections.some((s) => s.name === "Layer 1 Core (<project_context>)"));
		const entries1 = buildCaptureEntries(cap1);
		assert.ok(entries1.some((e) => e.label === "#0  system" && e.markdown.includes("Layer 1 Core OS")));
		assert.ok(entries1.some((e) => e.id === "tools" && e.label === "tools (2)"));

		// On Turn 1, Current Turn == Cumulative Session (`⚠️2`)
		assert.equal(formatLensStatus(store), "lens:1 · ⚠️2");

		// Turn 2: User sends a new prompt; agent runs 1 clean codemode call (`max_output_tokens: 1500`, small output)
		const turn2Contents = [
			...turn1Contents,
			{
				role: "model",
				parts: [{ text: "Turn 1 answer." }],
			},
			{
				role: "user",
				parts: [{ text: "Turn 2 clean prompt\n\n## Relevant memories (auto-retrieved)\nmem turn 2" }],
			},
			{
				role: "model",
				parts: [
					{
						functionCall: {
							name: "codemode",
							args: { code: '// @options: {"max_output_tokens": 1500}\nreturn "clean";' },
						},
					},
				],
			},
			{
				role: "user",
				parts: [{ functionResponse: { name: "codemode", response: { output: "clean projected output" } } }],
			},
		];

		store.recordWire({
			model: "gemini-4-argon",
			contents: turn2Contents,
			config: {
				systemInstruction: {
					parts: [{ text: sampleSysPrompt }],
				},
				tools: [
					{
						functionDeclarations: [
							{ name: "read", description: "Read file" },
							{ name: "codemode", description: "Run codemode" },
						],
					},
				],
			},
		});

		const cap2 = store.latest()!;
		const tel2 = extractToolTelemetry(cap2.payload);

		// Current Turn is 100% clean (1 codemode call, 0 oversized, 0 violations, 1 memory)
		assert.equal(tel2.currentTurn.totalToolCalls, 1);
		assert.equal(tel2.currentTurn.codemodeCalls, 1);
		assert.equal(tel2.currentTurn.directReadCalls, 0);
		assert.equal(tel2.currentTurn.codemodeSharePct, 100);
		assert.equal(tel2.currentTurn.oversizedResults.length, 0);
		assert.equal(tel2.currentTurn.codemodeViolations.length, 0);
		assert.equal(tel2.currentTurn.autoRetrievedMemoryCount, 1);

		// Cumulative Session includes Turn 1 + Turn 2 (3 total calls: 2 codemode + 1 read, 1 oversized, 1 violation, 2 memories)
		assert.equal(tel2.cumulative.totalToolCalls, 3);
		assert.equal(tel2.cumulative.codemodeCalls, 2);
		assert.equal(tel2.cumulative.directReadCalls, 1);
		assert.equal(tel2.cumulative.oversizedResults.length, 1);
		assert.equal(tel2.cumulative.codemodeViolations.length, 1);
		assert.equal(tel2.cumulative.autoRetrievedMemoryCount, 2);

		// Status bar distinguishes Turn (0) vs Cumulative (2): `⚠️0/2`
		assert.equal(formatLensStatus(store), "lens:2 · ⚠️0/2");

		// Entries & X-Ray Markdown include the 2-column table and Turn/History scope tags
		const entries2 = buildCaptureEntries(cap2, cap1);
		const xrayEntry = entries2.find((e) => e.id === "xray")!;
		assert.ok(xrayEntry.description?.includes("⚠️0/2 bloat"), `unexpected xray description: ${xrayEntry.description}`);
		assert.ok(xrayEntry.markdown.includes("| Metric | Current Turn | Cumulative Session |"));
		assert.ok(xrayEntry.markdown.includes("| **Transcript Tool Calls** | **1** | **3** |"));
		assert.ok(xrayEntry.markdown.includes("| **Oversized Tool Results (`> 6k` tok)** | **0** | **1** ⚠️ |"));
		assert.ok(xrayEntry.markdown.includes("| #1 | `History` | `read` |"));
		assert.ok(xrayEntry.markdown.includes("| #2 | `Turn` | `codemode` |"));
	});

	it("appends per-turn time-series rows to .pi/pi-lens/history.jsonl across sessions", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-lens-hist-"));
		try {
			const s1 = new CaptureStore();
			s1.recordContext({ source: "context_with_system", provider: "p", model: "m", messages: [] });
			s1.recordWire({ systemInstruction: { parts: [{ text: sampleSysPrompt }] }, contents: [] });
			s1.recordUsage(toTurnUsage({ input: 2000, output: 100, cacheRead: 18000, cacheWrite: 0, totalTokens: 20100 }));
			const out1 = persistAuditReport(tmpDir, s1, ".pi", "sess-a");
			assert.ok(fs.existsSync(out1.historyPath));

			// Simulate a brand new session overwriting audit.json while preserving history.jsonl
			const s2 = new CaptureStore();
			s2.recordContext({ source: "context_with_system", provider: "p", model: "m", messages: [] });
			s2.recordWire({ systemInstruction: { parts: [{ text: sampleSysPrompt + "\nextra" }] }, contents: [] });
			s2.recordUsage(toTurnUsage({ input: 5000, output: 100, cacheRead: 5000, cacheWrite: 0, totalTokens: 10100 }));
			persistAuditReport(tmpDir, s2, ".pi", "sess-b");

			const summary = summarizeLensHistory(tmpDir, 14);
			assert.equal(summary.turns, 2);
			assert.equal(summary.sessions, 2);
			assert.equal(summary.avgCacheHitPct, 70);
			assert.ok(summary.maxSysBytes > sampleSysPrompt.length);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("records wireTools in audit.json and mutatedSections + ambientMemSharePct in history.jsonl", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-lens-syn-"));
		try {
			const store = new CaptureStore();
			store.recordWire({
				config: {
					systemInstruction: sampleSysPrompt,
					tools: [{ functionDeclarations: [{ name: "read", description: "read file" }, { name: "codemode", description: "run js" }] }],
				},
				contents: [],
			});
			persistAuditReport(tmpDir, store, ".pi", "sess-syn");

			// Mutate Ambient Memory section on Turn 2
			store.recordWire({
				config: {
					systemInstruction: sampleSysPrompt + "\n#lesson [[new-rule]] appended mid-session",
					tools: [{ functionDeclarations: [{ name: "read", description: "read file" }, { name: "codemode", description: "run js" }] }],
				},
				contents: [],
			});
			const out = persistAuditReport(tmpDir, store, ".pi", "sess-syn");
			const audit = JSON.parse(fs.readFileSync(out.jsonPath, "utf8"));
			assert.equal(audit.wireTools.count, 2);
			assert.deepEqual(audit.wireTools.names, ["read", "codemode"]);
			assert.ok(audit.wireTools.totalBytes > 20);

			const histLines = fs.readFileSync(out.historyPath, "utf8").trim().split("\n").map((l) => JSON.parse(l));
			const second = histLines[1];
			assert.equal(second.prefixMutated, true);
			assert.ok(Array.isArray(second.mutatedSections) && second.mutatedSections.some((s: string) => /Memory/i.test(s)));
			assert.equal(second.wireToolCount, 2);
			assert.equal(typeof second.ambientMemSharePct, "number");
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});
});
