/**
 * Interactive inspector for captured provider payloads.
 * Capture list → message list → Markdown detail (syntax-highlighted code fences).
 */

import type { Theme } from "@earendil-works/pi-coding-agent";
import { DynamicBorder, getMarkdownTheme } from "@earendil-works/pi-coding-agent";
import {
	Container,
	Markdown,
	matchesKey,
	type SelectItem,
	SelectList,
	ScrollView,
	Text,
	type TUI,
} from "@earendil-works/pi-tui";
import { buildCaptureEntries, type LensEntry } from "./entries.ts";
import {
	type Capture,
	formatTime,
	formatUsageShort,
	looksLikeApproximateUsage,
} from "./store.ts";

type Done = (value: undefined) => void;
type Mode = "list" | "messages" | "message";

export function createLensInspector(
	captures: readonly Capture[],
	tui: TUI,
	theme: Theme,
	done: Done,
) {
	let mode: Mode = "list";
	let selectedCapture: Capture | undefined;
	let entries: LensEntry[] = [];
	let selectedEntry: LensEntry | undefined;
	let selectList: SelectList | undefined;
	let scrollView: ScrollView | undefined;
	let markdown: Markdown | undefined;

	const container = new Container();
	const border = new DynamicBorder((s: string) => theme.fg("accent", s));
	const title = new Text("", 0, 0);
	const footer = new Text("", 0, 0);
	const mdTheme = getMarkdownTheme();

	const selectTheme = {
		selectedPrefix: (text: string) => theme.fg("accent", text),
		selectedText: (text: string) => theme.fg("accent", text),
		description: (text: string) => theme.fg("dim", text),
		scrollInfo: (text: string) => theme.fg("dim", text),
		noMatch: (text: string) => theme.fg("warning", text),
	};

	const rebuildList = () => {
		mode = "list";
		selectedCapture = undefined;
		entries = [];
		selectedEntry = undefined;
		scrollView = undefined;
		markdown = undefined;
		container.clear();
		container.addChild(border);
		title.setText(
			theme.fg("accent", theme.bold(`pi-lens · ${captures.length} capture${captures.length === 1 ? "" : "s"}`)),
		);
		container.addChild(title);

		if (captures.length === 0) {
			container.addChild(new Text(theme.fg("warning", "No requests captured yet."), 1, 0));
			container.addChild(new Text(theme.fg("dim", "Send a prompt, then reopen /lens."), 1, 0));
			container.addChild(
				new Text(theme.fg("dim", "Cursor SDK → context capture; HTTP providers → wire JSON."), 1, 0),
			);
			selectList = undefined;
		} else {
			const items: SelectItem[] = [...captures]
				.slice()
				.reverse()
				.map((c) => ({
					value: String(c.id),
					label: formatListLabel(c),
					description: formatListDescription(c),
				}));

			selectList = new SelectList(items, Math.min(items.length, 12), selectTheme);
			selectList.onSelect = (item) => {
				const capture = captures.find((c) => String(c.id) === item.value);
				if (!capture) return;
				openMessages(capture);
			};
			selectList.onCancel = () => done(undefined);
			container.addChild(selectList);
		}

		footer.setText(theme.fg("dim", "↑↓ navigate · enter messages · esc close"));
		container.addChild(footer);
		container.addChild(border);
	};

	const openMessages = (capture: Capture) => {
		mode = "messages";
		selectedCapture = capture;
		selectedEntry = undefined;
		scrollView = undefined;
		markdown = undefined;
		const capIdx = captures.findIndex((c) => c.id === capture.id);
		const prevCapture = capIdx > 0 ? captures[capIdx - 1] : undefined;
		entries = buildCaptureEntries(capture, prevCapture);

		container.clear();
		container.addChild(border);
		const usage = capture.usage ? ` · ${formatUsageShort(capture.usage)}` : "";
		title.setText(
			theme.fg(
				"accent",
				theme.bold(`#${capture.id}  [${capture.source}]  ${formatTime(capture.at)}${usage}`),
			),
		);
		container.addChild(title);
		container.addChild(new Text(theme.fg("dim", capture.summary), 0, 0));
		if (capture.usage && looksLikeApproximateUsage(capture.usage)) {
			container.addChild(
				new Text(theme.fg("warning", "R0 W0 — likely Cursor approximate usage"), 0, 0),
			);
		}

		const items: SelectItem[] = entries.map((e) => ({
			value: e.id,
			label: e.label,
			description: e.description,
		}));
		selectList = new SelectList(items, Math.min(Math.max(items.length, 1), 14), selectTheme);
		selectList.onSelect = (item) => {
			const entry = entries.find((e) => e.id === item.value);
			if (!entry) return;
			openMessage(entry);
		};
		selectList.onCancel = () => {
			rebuildList();
			tui.requestRender();
		};
		container.addChild(selectList);

		footer.setText(theme.fg("dim", "↑↓ navigate · enter open · esc back"));
		container.addChild(footer);
		container.addChild(border);
		tui.requestRender();
	};

	const openMessage = (entry: LensEntry) => {
		mode = "message";
		selectedEntry = entry;
		selectList = undefined;

		container.clear();
		container.addChild(border);
		const cap = selectedCapture!;
		title.setText(
			theme.fg("accent", theme.bold(`#${cap.id} · ${entry.label}`)),
		);
		container.addChild(title);
		if (entry.description) {
			container.addChild(new Text(theme.fg("dim", entry.description), 0, 0));
		}
		container.addChild(new Text(theme.fg("dim", "─".repeat(40)), 0, 0));

		markdown = new Markdown(entry.markdown, 1, 0, mdTheme);
		scrollView = new ScrollView(markdown, {
			scrollbar: "auto",
			follow: "none",
			scrollbarTrackStyle: (s) => theme.fg("dim", s),
			scrollbarThumbStyle: (s) => theme.fg("accent", s),
		});
		container.addChild(scrollView);

		footer.setText(theme.fg("dim", "↑↓/pgup/pgdn scroll · home/end · esc back"));
		container.addChild(footer);
		container.addChild(border);
		tui.requestRender();
	};

	rebuildList();

	return {
		render(width: number): string[] {
			return container.render(width);
		},
		invalidate(): void {
			container.invalidate();
			markdown?.invalidate();
		},
		handleInput(data: string): void {
			if (mode === "list" || mode === "messages") {
				if (!selectList) {
					if (matchesKey(data, "escape") || matchesKey(data, "enter")) done(undefined);
					return;
				}
				selectList.handleInput(data);
				tui.requestRender();
				return;
			}

			// message detail
			if (!scrollView) return;
			const viewport = Math.max(8, scrollView.viewportHeight || 20);

			if (matchesKey(data, "escape")) {
				if (selectedCapture) openMessages(selectedCapture);
				else rebuildList();
				tui.requestRender();
				return;
			}
			if (matchesKey(data, "up") || matchesKey(data, "k")) {
				scrollView.scrollBy(-1);
			} else if (matchesKey(data, "down") || matchesKey(data, "j")) {
				scrollView.scrollBy(1);
			} else if (matchesKey(data, "pageUp")) {
				scrollView.scrollBy(-viewport);
			} else if (matchesKey(data, "pageDown")) {
				scrollView.scrollBy(viewport);
			} else if (matchesKey(data, "home")) {
				scrollView.scrollToStart();
			} else if (matchesKey(data, "end")) {
				scrollView.scrollToEnd();
			} else {
				return;
			}
			tui.requestRender();
		},
	};
}

function formatListLabel(c: Capture): string {
	return `#${c.id}  [${c.source}]  ${formatTime(c.at)}`;
}

function formatListDescription(c: Capture): string {
	const parts: string[] = [];
	if (c.usage) {
		parts.push(formatUsageShort(c.usage));
		if (looksLikeApproximateUsage(c.usage)) parts.push("approx?");
	} else {
		parts.push("usage pending");
	}
	parts.push(c.summary);
	if (c.response) parts.push(`HTTP ${c.response.status}`);
	return parts.join(" · ");
}
