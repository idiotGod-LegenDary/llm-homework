import { readFileSync, writeFileSync } from "node:fs";
import {
	type AssistantMessage,
	createAssistantMessageEventStream,
	type Model,
	type UserMessage,
} from "@earendil-works/pi-ai";
import { obj, str } from "@earendil-works/pi-schema";
import { afterAll, describe, expect, it } from "vitest";
import { agentLoop } from "../../src/agent-loop.ts";
import type { AgentEvent, AgentLoopConfig, AgentTool } from "../../src/types.ts";
import { createToolAudit } from "./audit.ts";
import { createToolAudit as createBaselineAudit } from "./baseline.ts";

type Scenario = {
	name: string;
	mode: "sequential" | "parallel";
	calls: { id: string; args: Record<string, string>; executed: boolean; isError: boolean }[];
	hookIds: string[];
	writes: string[];
};

const scenarios = JSON.parse(readFileSync(new URL("./scenarios.json", import.meta.url), "utf-8")) as Scenario[];
const schema = obj({ value: str() });
const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const model: Model<"openai-responses"> = {
	id: "course-mock",
	name: "Course mock",
	api: "openai-responses",
	provider: "openai",
	baseUrl: "https://example.invalid",
	reasoning: false,
	input: ["text"],
	cost,
	contextWindow: 4096,
	maxTokens: 32,
};
const prompt: UserMessage = { role: "user", content: "Keep a local draft.", timestamp: 0 };

function assistantMessage(content: AssistantMessage["content"], stopReason: "stop" | "toolUse"): AssistantMessage {
	return {
		role: "assistant",
		content,
		stopReason,
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: { ...cost, totalTokens: 0, cost: { ...cost, total: 0 } },
		timestamp: 0,
	};
}

async function runScenario(scenario: Scenario) {
	const calls: string[] = [];
	const writes: string[] = [];
	const baseline = createBaselineAudit();
	const patched = createToolAudit();
	const tool: AgentTool<typeof schema> = {
		name: "record_draft",
		label: "Record draft",
		description: "Append an in-memory draft for the fixture",
		parameters: schema,
		async execute(callId, params) {
			calls.push(callId);
			if (params.value === "unavailable") throw new Error("Fixture write failed");
			writes.push(params.value);
			return { content: [{ type: "text", text: "Recorded draft" }], details: {} };
		},
	};
	const config: AgentLoopConfig = {
		model,
		toolExecution: scenario.mode,
		afterToolCall: baseline.afterToolCall,
		convertToLlm: (messages) =>
			messages.flatMap((m) =>
				m.role === "user" || m.role === "assistant" || m.role === "system" || m.role === "toolResult" ? [m] : [],
			),
	};
	let responses = 0;
	const stream = agentLoop([prompt], { messages: [], tools: [tool] }, config, undefined, () => {
		const mockStream = createAssistantMessageEventStream();
		const first = responses++ === 0;
		const reason = first ? "toolUse" : "stop";
		const content = first
			? scenario.calls.map((call) => ({
					type: "toolCall" as const,
					id: call.id,
					name: tool.name,
					arguments: call.args,
				}))
			: [{ type: "text" as const, text: "Finished" }];
		queueMicrotask(() => mockStream.push({ type: "done", reason, message: assistantMessage(content, reason) }));
		return mockStream;
	});
	const events: AgentEvent[] = [];
	for await (const event of stream) {
		patched.observe(event);
		events.push(event);
	}
	const messages = await stream.result();
	const toolResults = messages.flatMap((message) =>
		message.role === "toolResult"
			? [{ id: message.toolCallId, isError: message.isError, executed: message.durationMs !== undefined }]
			: [],
	);
	const trace = events.flatMap((event) => {
		if (event.type === "tool_execution_start") return [{ type: event.type, id: event.toolCallId }];
		if (event.type === "tool_execution_end")
			return [
				{
					type: event.type,
					id: event.toolCallId,
					isError: event.isError,
					executed: event.durationMs !== undefined,
				},
			];
		if (event.type === "message_end" && event.message.role === "toolResult") {
			return [{ type: "tool_result_message_end", id: event.message.toolCallId, isError: event.message.isError }];
		}
		return [];
	});
	return {
		name: scenario.name,
		mode: scenario.mode,
		calls,
		writes,
		responses,
		baseline: baseline.receipts,
		patched: patched.receipts,
		toolResults,
		trace,
	};
}

const results: Awaited<ReturnType<typeof runScenario>>[] = [];

describe("course audit coverage", () => {
	for (const scenario of scenarios) {
		it(scenario.name, async () => {
			const result = await runScenario(scenario);
			const expected = scenario.calls.map(({ id, executed, isError }) => ({ id, executed, isError }));
			expect(result.responses).toBe(2);
			expect(result.calls).toEqual(scenario.calls.filter((call) => call.executed).map((call) => call.id));
			expect(result.writes).toEqual(scenario.writes);
			expect(result.baseline.map((call) => call.id)).toEqual(scenario.hookIds);
			expect(result.patched).toHaveLength(expected.length);
			expect(result.patched).toEqual(
				expect.arrayContaining(expected.map((call) => ({ ...call, tool: "record_draft" }))),
			);
			expect(result.toolResults).toEqual(expected);
			results.push(result);
		});
	}
});

afterAll(() => {
	const path = process.env.PI_COURSE_TRACE_PATH;
	if (path) writeFileSync(path, `${JSON.stringify(results, null, 2)}\n`, "utf-8");
});
