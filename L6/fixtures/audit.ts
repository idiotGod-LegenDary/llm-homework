import type { AgentEvent } from "../../src/types.ts";

export function createToolAudit() {
	const receipts: { id: string; tool: string; isError: boolean; executed: boolean }[] = [];
	function observe(event: AgentEvent): void {
		if (event.type !== "tool_execution_end") return;
		receipts.push({
			id: event.toolCallId,
			tool: event.toolName,
			isError: event.isError,
			executed: event.durationMs !== undefined,
		});
	}
	return { receipts, observe };
}
