/** In-memory ring buffer of provider request payloads captured by pi-lens. */

export const MAX_CAPTURES = 50;

/** `context` = Pi's prepared transcript (all providers). `wire` = HTTP body (HTTP providers only). */
export type CaptureSource = "context" | "wire";

export interface ProviderResponseMeta {
	status: number;
	headers: Record<string, string>;
}

/** Snapshot of pi-ai Usage from the assistant message that answered this request. */
export interface TurnUsage {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	totalTokens: number;
	/** Uncached input + output + cache write (excludes cheap cache reads). */
	billable: number;
	/** cacheRead / (input + cacheRead + cacheWrite), 0–100. */
	cacheHitPercent?: number;
	costTotal?: number;
}

export interface Capture {
	id: number;
	at: string;
	source: CaptureSource;
	payload: unknown;
	json: string;
	bytes: number;
	summary: string;
	response?: ProviderResponseMeta;
	usage?: TurnUsage;
	/** Context-window fill estimated at request time, when known. */
	contextTokens?: number | null;
	contextWindow?: number;
}

export function toTurnUsage(raw: {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	totalTokens: number;
	cost?: { total?: number };
}): TurnUsage {
	const input = Number(raw.input) || 0;
	const output = Number(raw.output) || 0;
	const cacheRead = Number(raw.cacheRead) || 0;
	const cacheWrite = Number(raw.cacheWrite) || 0;
	const totalTokens = Number(raw.totalTokens) || input + output + cacheRead + cacheWrite;
	const promptTokens = input + cacheRead + cacheWrite;
	const billable = input + output + cacheWrite;
	return {
		input,
		output,
		cacheRead,
		cacheWrite,
		totalTokens,
		billable,
		cacheHitPercent: promptTokens > 0 ? (cacheRead / promptTokens) * 100 : undefined,
		costTotal: raw.cost?.total,
	};
}

export class CaptureStore {
	private captures: Capture[] = [];
	private nextId = 1;
	private pending: Capture | undefined;
	enabled = true;

	get size(): number {
		return this.captures.length;
	}

	list(): readonly Capture[] {
		return this.captures;
	}

	latest(): Capture | undefined {
		return this.captures[this.captures.length - 1];
	}

	get(id: number): Capture | undefined {
		return this.captures.find((c) => c.id === id);
	}

	clear(): void {
		this.captures = [];
		this.pending = undefined;
	}

	/** Capture the transcript Pi prepared for this model turn (works for Cursor SDK + HTTP). */
	recordContext(payload: unknown): Capture {
		return this.pushCapture("context", payload);
	}

	/**
	 * Capture the serialized HTTP provider body.
	 * When a context capture is still pending for this turn, upgrade it in place so HTTP
	 * sessions show one entry — the wire payload that was actually sent.
	 */
	recordWire(payload: unknown): Capture {
		if (this.pending?.source === "context") {
			return this.rewriteCapture(this.pending, "wire", payload);
		}
		return this.pushCapture("wire", payload);
	}

	recordResponse(status: number, headers: Record<string, string>): Capture | undefined {
		const target = this.pending ?? this.latest();
		if (!target) return undefined;
		target.response = { status, headers };
		// Keep pending so message_end can still attach usage for HTTP providers.
		return target;
	}

	/** Attach turn token usage (from assistant message_end) to the pending capture. */
	recordUsage(usage: TurnUsage): Capture | undefined {
		const target = this.pending ?? this.latest();
		if (!target) return undefined;
		target.usage = usage;
		this.pending = undefined;
		return target;
	}

	setContextEstimate(tokens: number | null | undefined, contextWindow?: number): void {
		const target = this.pending ?? this.latest();
		if (!target) return;
		if (tokens !== undefined) target.contextTokens = tokens;
		if (contextWindow !== undefined) target.contextWindow = contextWindow;
	}

	private pushCapture(source: CaptureSource, payload: unknown): Capture {
		const json = safeStringify(payload);
		const capture: Capture = {
			id: this.nextId++,
			at: new Date().toISOString(),
			source,
			payload,
			json,
			bytes: Buffer.byteLength(json, "utf8"),
			summary: summarizePayload(source, payload),
		};

		this.captures.push(capture);
		this.pending = capture;

		while (this.captures.length > MAX_CAPTURES) {
			this.captures.shift();
		}

		return capture;
	}

	private rewriteCapture(capture: Capture, source: CaptureSource, payload: unknown): Capture {
		const json = safeStringify(payload);
		capture.source = source;
		capture.payload = payload;
		capture.json = json;
		capture.bytes = Buffer.byteLength(json, "utf8");
		capture.summary = summarizePayload(source, payload);
		capture.at = new Date().toISOString();
		return capture;
	}
}

function safeStringify(value: unknown): string {
	try {
		return JSON.stringify(value, replacer, 2);
	} catch {
		return JSON.stringify({ error: "unserializable payload", value: String(value) }, null, 2);
	}
}

/** Shrink/omit binary image blobs so captures stay inspectable. */
function replacer(_key: string, value: unknown): unknown {
	if (typeof value === "string" && value.length > 8_000 && looksLikeBase64(value)) {
		return `[omitted binary/base64 ${formatBytes(Buffer.byteLength(value, "utf8"))}]`;
	}
	if (value && typeof value === "object" && !Array.isArray(value)) {
		const obj = value as Record<string, unknown>;
		if (typeof obj.data === "string" && obj.data.length > 2_000 && (obj.type === "image" || obj.mimeType || obj.media_type)) {
			return {
				...obj,
				data: `[omitted image ${formatBytes(Buffer.byteLength(obj.data, "utf8"))}]`,
			};
		}
	}
	return value;
}

function looksLikeBase64(s: string): boolean {
	if (s.startsWith("data:")) return true;
	return /^[A-Za-z0-9+/=\s]+$/.test(s.slice(0, 200));
}

function summarizePayload(source: CaptureSource, payload: unknown): string {
	const parts: string[] = [source];

	if (!payload || typeof payload !== "object") {
		parts.push(typeof payload);
		return parts.join(" · ");
	}

	const obj = payload as Record<string, unknown>;
	const cfg = obj.config && typeof obj.config === "object" ? (obj.config as Record<string, unknown>) : undefined;

	const model = pickString(obj, ["model", "modelId", "model_id"]);
	if (model) parts.push(model);

	const provider = pickString(obj, ["provider"]);
	if (provider && provider !== model) parts.push(provider);

	const messages = obj.messages ?? obj.contents ?? obj.input;
	if (Array.isArray(messages)) parts.push(`${messages.length} msgs`);

	const rawTools = obj.tools ?? obj.functions ?? cfg?.tools ?? cfg?.functions;
	if (Array.isArray(rawTools)) {
		const toolCount = rawTools.reduce((acc: number, t: unknown) => {
			if (t && typeof t === "object" && Array.isArray((t as { functionDeclarations?: unknown }).functionDeclarations)) {
				return acc + (t as { functionDeclarations: unknown[] }).functionDeclarations.length;
			}
			return acc + 1;
		}, 0);
		parts.push(`${toolCount} tools`);
	}

	const system =
		obj.system ??
		obj.instructions ??
		obj.systemInstruction ??
		cfg?.systemInstruction ??
		cfg?.system ??
		cfg?.instructions;
	if (typeof system === "string" && system.length > 0) {
		parts.push(`sys ${formatBytes(Buffer.byteLength(system, "utf8"))}`);
	} else if (Array.isArray(system)) {
		parts.push(`sys×${system.length}`);
	} else if (system && typeof system === "object" && Array.isArray((system as { parts?: unknown }).parts)) {
		const sysText = ((system as { parts: Array<{ text?: string }> }).parts || [])
			.map((p) => (p && typeof p.text === "string" ? p.text : ""))
			.join("");
		if (sysText) parts.push(`sys ${formatBytes(Buffer.byteLength(sysText, "utf8"))}`);
	} else if (Array.isArray(messages)) {
		const sysMsg = messages.find(
			(m) => m && typeof m === "object" && (m as { role?: string }).role === "system",
		);
		if (sysMsg) {
			const content = (sysMsg as { content?: unknown }).content;
			const text =
				typeof content === "string"
					? content
					: Array.isArray(content)
						? content
								.map((c) => (c && typeof c === "object" && "text" in c ? String((c as { text: unknown }).text) : ""))
								.join("")
						: "";
			if (text) parts.push(`sys ${formatBytes(Buffer.byteLength(text, "utf8"))}`);
		}
	}

	if (parts.length === 1) {
		const keys = Object.keys(obj).slice(0, 4).join(",");
		parts.push(keys || "object");
	}

	return parts.join(" · ");
}

function pickString(obj: Record<string, unknown>, keys: string[]): string | undefined {
	for (const key of keys) {
		const value = obj[key];
		if (typeof value === "string" && value.length > 0) return value;
	}
	return undefined;
}

export function formatBytes(n: number): string {
	if (n < 1024) return `${n}B`;
	if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)}KB`;
	return `${(n / (1024 * 1024)).toFixed(2)}MB`;
}

export function formatTime(iso: string): string {
	const d = new Date(iso);
	if (Number.isNaN(d.getTime())) return iso;
	return d.toLocaleTimeString(undefined, { hour12: false });
}

export function formatTokens(count: number): string {
	if (count < 1000) return String(count);
	if (count < 10_000) return `${(count / 1000).toFixed(1)}k`;
	if (count < 1_000_000) return `${Math.round(count / 1000)}k`;
	if (count < 10_000_000) return `${(count / 1_000_000).toFixed(1)}M`;
	return `${Math.round(count / 1_000_000)}M`;
}

/**
 * Footer-style one-liner (same glyphs as Pi's status footer):
 * ↑ input  ↓ output  R cacheRead  W cacheWrite  CH%  tot
 */
export function formatUsageShort(usage: TurnUsage): string {
	const parts = [
		`↑${formatTokens(usage.input)}`,
		`↓${formatTokens(usage.output)}`,
	];
	if (usage.cacheRead) parts.push(`R${formatTokens(usage.cacheRead)}`);
	if (usage.cacheWrite) parts.push(`W${formatTokens(usage.cacheWrite)}`);
	if ((usage.cacheRead > 0 || usage.cacheWrite > 0) && usage.cacheHitPercent !== undefined) {
		parts.push(`CH${usage.cacheHitPercent.toFixed(0)}%`);
	}
	parts.push(`tot ${formatTokens(usage.totalTokens)}`);
	return parts.join(" ");
}

/** Whether this usage looks like Cursor's approximate fallback (no cache fields). */
export function looksLikeApproximateUsage(usage: TurnUsage): boolean {
	return usage.cacheRead === 0 && usage.cacheWrite === 0;
}

/** Multi-field breakdown for detail header. */
export function formatUsageDetail(usage: TurnUsage): string {
	const parts = [
		`↑${formatTokens(usage.input)}`,
		`↓${formatTokens(usage.output)}`,
	];
	if (usage.cacheRead) parts.push(`R${formatTokens(usage.cacheRead)}`);
	else parts.push("R0");
	if (usage.cacheWrite) parts.push(`W${formatTokens(usage.cacheWrite)}`);
	else parts.push("W0");
	parts.push(`tot ${formatTokens(usage.totalTokens)}`);
	if (usage.cacheHitPercent !== undefined) parts.push(`CH${usage.cacheHitPercent.toFixed(1)}%`);
	if (usage.costTotal !== undefined && usage.costTotal > 0) {
		parts.push(`$${usage.costTotal.toFixed(4)}`);
	}
	return parts.join("  ");
}
