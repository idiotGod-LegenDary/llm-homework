import type { AgentLoopConfig } from "../../src/types.ts";

export function createToolAudit() {
	const receipts: { id: string; tool: string; isError: boolean; executed: boolean }[] = [];
	const afterToolCall: NonNullable<AgentLoopConfig["afterToolCall"]> = (context) => {
		receipts.push({
			id: context.toolCall.id,
			tool: context.toolCall.name,
			isError: context.isError,
			executed: true,
		});
		return undefined;
	};
	return { receipts, afterToolCall };
}
