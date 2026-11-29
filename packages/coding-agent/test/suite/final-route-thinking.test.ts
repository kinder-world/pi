import type { AgentTool } from "@earendil-works/pi-agent-core";
import { type FauxResponseFactory, fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { BeforeModelRequestEventResult, ExtensionAPI } from "../../src/index.ts";
import { createHarness, type Harness, type HarnessOptions } from "./harness.ts";

const echoTool: AgentTool = {
	name: "echo",
	label: "Echo",
	description: "A tool that triggers a continuation",
	parameters: Type.Object({}),
	execute: async () => ({ content: [{ type: "text", text: "echoed" }], details: {} }),
};

function capThinking(pi: ExtensionAPI) {
	pi.on("before_model_request", ({ model, thinkingLevel, supportedThinkingLevels }) => {
		if (model.id === "capped" && thinkingLevel === "xhigh" && supportedThinkingLevels.includes("high")) {
			return { action: "set_thinking_level", thinkingLevel: "high" };
		}
	});
}

const harnesses: Harness[] = [];
afterEach(() => {
	for (const harness of harnesses.splice(0)) harness.cleanup();
});

async function createThinkingHarness(options: HarnessOptions = {}) {
	const harness = await createHarness({
		...options,
		models: [
			{ id: "open", reasoning: true },
			{ id: "capped", reasoning: true },
		],
		tools: [echoTool],
	});
	harnesses.push(harness);
	const { modelRuntime } = harness.session;
	const { provider, api, baseUrl } = harness.getModel();
	modelRuntime.registerProvider(provider, {
		api,
		baseUrl,
		apiKey: "faux-key",
		models: harness.models.map((model) => ({
			...model,
			thinkingLevelMap: model.reasoning ? { xhigh: "xhigh", medium: null } : undefined,
		})),
	});
	harness.session.agent.streamFunction = (model, context, options) =>
		modelRuntime.streamSimple(model, context, options);
	await harness.session.setModel(modelRuntime.getModel(provider, "open")!);
	harness.session.setThinkingLevel("xhigh");
	return harness;
}

function recordRequests(harness: Harness, ...responses: ReturnType<typeof fauxAssistantMessage>[]) {
	const requests: string[] = [];
	harness.setResponses(
		responses.map(
			(response): FauxResponseFactory =>
				(_context, options, _state, model) => {
					requests.push(`${model.id}:${options?.reasoning ?? "off"}`);
					return response;
				},
		),
	);
	return requests;
}

function recordedDispatches(harness: Harness) {
	return harness.sessionManager.getBranch().flatMap((entry) => {
		if (entry.type !== "message" || entry.message.role !== "assistant") return [];
		const { provider, model, thinkingLevel } = entry.message;
		return [`${provider}/${model}:${thinkingLevel}`];
	});
}

describe("before_model_request", () => {
	it("caps the actual physical model after a late turn_start switch", async () => {
		const harness = await createThinkingHarness({
			extensionFactories: [
				capThinking,
				(pi) => {
					pi.on("turn_start", async (_event, ctx) => {
						await pi.setModel(ctx.modelRegistry.find("faux", "capped")!);
						pi.setThinkingLevel("xhigh");
					});
				},
			],
		});
		const requests = recordRequests(harness, fauxAssistantMessage("done"));

		await harness.session.prompt("hello");

		expect(requests).toEqual(["capped:high"]);
		expect(recordedDispatches(harness)).toEqual(["faux/capped:high"]);
		expect(harness.session.model?.id).toBe("capped");
		expect(harness.session.thinkingLevel).toBe("xhigh");
		expect(
			harness.sessionManager.getBranch().findLast((entry) => entry.type === "thinking_level_change"),
		).toMatchObject({ thinkingLevel: "xhigh" });
	});

	it("applies policy to each virtual route, including retry and tool continuation", async () => {
		const routeTrace: unknown[] = [];
		const harness = await createThinkingHarness({
			settings: { retry: { enabled: true, maxRetries: 2, baseDelayMs: 1 }, compaction: { keepRecentTokens: 1 } },
			extensionFactories: [
				capThinking,
				(pi) => {
					pi.registerVirtualModel<number>({
						provider: "router",
						id: "auto",
						name: "Auto",
						thinkingLevels: ["xhigh"],
						route(request, ctx) {
							routeTrace.push([
								request.reason,
								request.thinkingLevel,
								request.failed?.thinkingLevel,
								request.previous?.thinkingLevel,
								request.state,
							]);
							return {
								model: ctx.modelRegistry.find("faux", request.reason === "continuation" ? "open" : "capped")!,
								thinkingLevel: "xhigh",
								state: (request.state ?? 0) + 1,
							};
						},
					});
				},
			],
		});
		const model = harness.session.modelRuntime.getModel("router", "auto")!;
		await harness.session.setModel(model);
		harness.session.setThinkingLevel("xhigh");
		const requests = recordRequests(
			harness,
			fauxAssistantMessage("", { stopReason: "error", errorMessage: "overloaded_error" }),
			fauxAssistantMessage(fauxToolCall("echo", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("done"),
			fauxAssistantMessage("direct"),
			fauxAssistantMessage("summary"),
		);

		await harness.session.prompt("hello");
		await harness.session.modelRuntime.completeSimple(model, { messages: [] }, { reasoning: "xhigh" });
		const compaction = await harness.session.compact();

		expect(compaction.summary).toContain("summary");
		expect(requests).toEqual(["capped:high", "capped:high", "open:xhigh", "capped:xhigh", "capped:xhigh"]);
		expect(routeTrace).toEqual([
			["user", "xhigh", undefined, undefined, undefined],
			["retry", "xhigh", "high", undefined, 1],
			["continuation", "xhigh", undefined, "high", 2],
			["direct", "xhigh", undefined, undefined, undefined],
			["direct", "xhigh", undefined, "xhigh", undefined],
		]);
		expect(recordedDispatches(harness)).toEqual(["faux/capped:high", "faux/capped:high", "faux/open:xhigh"]);
		expect(harness.session.model).toMatchObject({ provider: "router", id: "auto" });
		expect(harness.session.thinkingLevel).toBe("xhigh");
		expect(harness.session.routedModel).toMatchObject({ model: { id: "open" }, thinkingLevel: "xhigh" });
	});

	it("chains levels on a fixed dispatch model even when a handler changes the session selection", async () => {
		const seen = vi.fn();
		const harness = await createThinkingHarness({
			extensionFactories: [
				(pi) => {
					pi.on("before_model_request", async ({ model }, ctx) => {
						if (model.id !== "open") return;
						await pi.setModel(ctx.modelRegistry.find("faux", "capped")!);
						pi.setThinkingLevel("xhigh");
						return { action: "set_thinking_level", thinkingLevel: "off" };
					});
				},
				(pi) => {
					pi.on("before_model_request", (event, ctx) => {
						seen(event.model.id, event.thinkingLevel, event.supportedThinkingLevels, ctx.model?.id);
					});
				},
			],
		});
		const requests = recordRequests(
			harness,
			fauxAssistantMessage(fauxToolCall("echo", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("done"),
		);

		await harness.session.prompt("hello");

		const supported = ["off", "minimal", "low", "high", "xhigh"];
		expect(seen.mock.calls).toEqual([
			["open", "off", supported, "capped"],
			["capped", "xhigh", supported, "capped"],
		]);
		expect(requests).toEqual(["open:off", "capped:xhigh"]);
		expect(recordedDispatches(harness)).toEqual(["faux/open:off", "faux/capped:xhigh"]);
		expect(harness.session.thinkingLevel).toBe("xhigh");
	});

	it.each(["no handler", "no-op handler"])("keeps dispatch unchanged with %s", async (kind) => {
		const handler = vi.fn(() => undefined);
		const harness = await createThinkingHarness({
			extensionFactories:
				kind === "no handler"
					? []
					: [
							(pi) => {
								pi.on("before_model_request", handler);
							},
						],
		});
		const requests = recordRequests(harness, fauxAssistantMessage("done"));

		await harness.session.prompt("hello");

		expect(handler).toHaveBeenCalledTimes(kind === "no handler" ? 0 : 1);
		expect(requests).toEqual(["open:xhigh"]);
		expect(recordedDispatches(harness)).toEqual(["faux/open:xhigh"]);
	});

	it.each([
		[
			"explicit stop",
			(): BeforeModelRequestEventResult => ({ action: "stop", reason: "overloaded_error: policy denied" }),
			"overloaded_error: policy denied",
		],
		[
			"handler failure",
			(): never => {
				throw new Error("overloaded_error: policy unavailable");
			},
			"overloaded_error: policy unavailable",
		],
		[
			"unsupported level",
			(): BeforeModelRequestEventResult => ({ action: "set_thinking_level", thinkingLevel: "medium" }),
			"unsupported thinking level",
		],
	] as const)("prevents sending or retrying after %s", async (_kind, decision, error) => {
		const decide = vi.fn(decision);
		const later = vi.fn(() => undefined);
		const harness = await createThinkingHarness({
			settings: { retry: { enabled: true, maxRetries: 2, baseDelayMs: 1 } },
			extensionFactories: [
				(pi) => {
					pi.on("before_model_request", decide);
					pi.on("before_model_request", later);
				},
			],
		});
		harness.setResponses([fauxAssistantMessage("must not send")]);

		await harness.session.prompt("hello");

		expect(harness.faux.state.callCount).toBe(0);
		expect(decide).toHaveBeenCalledTimes(1);
		expect(later).not.toHaveBeenCalled();
		expect(harness.session.messages.at(-1)).toMatchObject({
			role: "assistant",
			errorMessage: expect.stringContaining(error),
		});
	});

	it("aborts an awaiting handler without sending or running later handlers", async () => {
		const started = Promise.withResolvers<void>();
		const release = Promise.withResolvers<void>();
		const returned = Promise.withResolvers<void>();
		const late = vi.fn(() => undefined);
		const harness = await createThinkingHarness({
			extensionFactories: [
				(pi) => {
					pi.on("before_model_request", async () => {
						started.resolve();
						await release.promise;
						returned.resolve();
						return { action: "set_thinking_level", thinkingLevel: "high" };
					});
					pi.on("before_model_request", late);
				},
			],
		});
		harness.setResponses([fauxAssistantMessage("must not send")]);

		try {
			const prompt = harness.session.prompt("hello");
			expect(await Promise.race([started.promise.then(() => "started"), prompt.then(() => "sent")])).toBe("started");
			await harness.session.abort();
			await prompt;
		} finally {
			release.resolve();
		}

		await returned.promise;
		expect(late).not.toHaveBeenCalled();
		expect(harness.faux.state.callCount).toBe(0);
		expect(harness.session.messages.at(-1)).toMatchObject({ role: "assistant", stopReason: "aborted" });
	});
});
