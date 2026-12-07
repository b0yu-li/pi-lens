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
								args: { code: '// @options: {"max_output_tokens": 4000}\nreturn "bad";' },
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
								response: { output: "X".repeat(8_000) },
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
});
