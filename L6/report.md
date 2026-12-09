# Pi 工具调用审计

L6 第 178–194 页 · 智能体系统代码研读与改造 · 个人提交

## 1　问题、范围与可验收条件

一次工具请求被模型提出后，可能在参数校验时结束，也可能已经进入工具执行并返回或报错。工具执行后的钩子能拿到执行结果，容易被顺手用作运行审计入口。如果某个请求在校验前后就结束，审计就可能遗漏它，使用审计记录的人也无法知道失败发生在哪一层。

本实验选用课程指定的 Pi `v1.6.0`，固定提交 `faac585884ae2c013a6b1400f3e9e77f10b34bac`。实现一个很小的本地审计观察器。它只保存调用 ID、工具名称、最终错误状态和是否进入工具执行。启用这一观察器后，同批请求与工具写入行为应保持一致，审计应覆盖 agent loop 已发出终态事件的请求。独立工具调用 `runToolCall` 不属于该事件流，本实验的覆盖指标限于模型发起的外层循环工具请求。

| 验收项 | 可观测证据 |
| --- | --- |
| 正常路径 | 工具被调用一次，出现一次内存写入，终态有执行耗时字段。 |
| 早期失败 | 终态和工具结果均有错误标记，工具调用计数与写入次数均为零。 |
| 执行时报错 | 终态标为已执行且有错误，保留调用计数，写入为零。 |
| 混合并发 | 按调用 ID 匹配，完成事件与会话结果顺序允许不同。 |
| 修改边界 | 两套观察器同时读取同一次运行，不修改输入、工具、调度或会话结果。 |

[固定的 Pi 源码](https://github.com/earendil-works/pi/tree/faac585884ae2c013a6b1400f3e9e77f10b34bac)

<!-- pagebreak -->

## 2　执行路径与两类结束方式

`packages/agent/src/agent-loop.ts` 的入口 `agentLoop` 接受提示、工具上下文、配置与模型流函数。实验把流函数固定为返回预写工具请求，再返回一句终止文本。工具请求由循环实际调度。已安装的本地工具是 `record_draft`，只有一个必填字符串 `value`，成功时向内存数组追加一个条目。

| 固定源码位置 | 处理对象 | 记录的证据 |
| --- | --- | --- |
| 第 540、592 行开始 | 顺序或并行的工具调度 | 循环在准备前发出 `tool_execution_start`，事件附调用 ID。 |
| 第 708 行开始 | `prepareToolCall` | 校验必填字段，决定能否进入执行。准备失败直接形成错误结果。 |
| 第 824、862 行开始 | `executePreparedToolCall` 和 `finalizeExecutedToolCall` | 调用工具函数，收集执行结果和耗时，再处理 `afterToolCall`。 |
| 第 922、933 行开始 | `emitToolExecutionEnd` 和 `createToolResultMessage` | 两条路径都发终态并形成 `toolResult`。已执行的路径带 `durationMs`。 |

可复核的区别在于 `tool_execution_start` 先于参数检查。实验里的缺参调用确实出现了这个事件，同时工具函数的调用计数为零。是否进入工具函数，需要看终态中的耗时字段或同一次运行的调用计数。耗时可能四舍五入为零，所以判断采用 `durationMs !== undefined`。

并行模式先发各终态，再按原请求顺序生成工具结果消息。混合组先看见缺参的 `missing` 结束，再看见 `good` 结束；会话结果依次为 `good`、`missing`。因此审计条目保留调用 ID 和实际到达顺序，分析时按 ID 对应会话结果。

[调度与最终事件源码](https://github.com/earendil-works/pi/blob/faac585884ae2c013a6b1400f3e9e77f10b34bac/packages/agent/src/agent-loop.ts#L540-L951)

<!-- pagebreak -->

## 3　预测、运行与首次差异

先固定模型回复、工具注册和测试环境。基线组传入 `{ value: "draft" }`，缺参对照仅删除 `value`。故障边界对照给合法字符串 `"unavailable"`，工具进入后主动抛出教学错误。在另一组中让一个正常请求与一个缺参请求同批到达，检查并行顺序。

事前预测有三条。成功调用在两套观察器中各出现一次。缺参调用有开始与结束事件，执行后钩子看不到它。工具函数内的错误保留“已执行”这一事实，但没有产生草稿写入。测试同时检查工具结果与预期请求 ID 是否对应。

| 夹具 | 请求数 | 执行后钩子记录 | 终态观察器记录 | 工具函数进入次数 |
| --- | ---: | ---: | ---: | ---: |
| 正常调用，顺序模式 | 1 | 1 | 1 | 1 |
| 缺少必填字段，顺序模式 | 1 | 0 | 1 | 0 |
| 缺少必填字段，并行模式 | 1 | 0 | 1 | 0 |
| 已执行，工具内报错 | 1 | 1 | 1 | 1 |
| 混合并行 | 2 | 1 | 2 | 1 |
| 混合并行，缺参移至队首 | 2 | 1 | 2 | 1 |

缺参样例的第一处差异出现在 `prepareToolCall`。它形成 `immediate` 错误结果并绕开执行后的钩子。终态仍发出 `id=missing, isError=true, executed=false`，同一个调用 ID 随后出现在工具结果消息。混合组验证了一个合理输入可以写草稿，另一个缺字段的输入留在准备失败分支。工具内报错组得到 `executed=true, isError=true`，与缺参组可以区分。

实测环境为 Windows、Node 24.22.3、Vitest 4.1.12。两份测试文件 **46 个测试通过**，其中 40 个来自 Pi 原有测试，6 个来自课程对照。八个工具请求产生八条终态，旧观察器记录四条，终态观察器记录八条。

<!-- pagebreak -->

## 4　最小补丁与回归边界

改动对象为自建的课程审计观察器。基线文件 `fixtures/baseline.ts` 接入 `afterToolCall`。补丁把观测入口换成 `observe(event)`，遇到 `tool_execution_end` 便保存结果，根据是否具有 `durationMs` 表示已进入执行。`audit.patch` 展示相同观察器改动前后的差异。Pi 的调度和校验代码来自固定快照，课程测试没有改写这部分源码。

在 agent loop 同一次运行中，钩子和终态订阅分别写两个数组。这样可以确保旧版与补丁看到的是同一批工具调用。断言逐项比较条目数量、错误标记、实际执行次数、内存草稿结果和会话结果。测试保留了正常路径和工具内报错路径，避免只提高缺参失败的计数，却破坏正常成功的记录。

| 可复查结论 | 证据 |
| --- | --- |
| 观测改动小且可重放 | `audit.patch`、`run.ps1` 与固定源码版本。 |
| 缺参被记录，且没有误计执行 | `trace/tool-audit.json` 中两组 `missing-*` 的 `baseline`、`patched`、`calls` 和 `writes`。 |
| 并行结果可以关联 | 混合组的 `trace` 记录实际事件顺序，`toolResults` 记录会话顺序。 |
| 原来行为得到复验 | `trace/vitest.txt` 中 46 个通过，`fixtures/audit.test.ts` 可逐项复跑。 |

补丁对同一 Pi 进程里正常收尾的工具请求有效。若进程在终态发出前中断，观察器无法推导工具有没有产生外部效果。扩展到持久日志时要同时保留尝试、完成和业务写入三类证据，并让跨会话标识带上运行或会话身份。当前夹具刻意省去真实网络和持久业务写入，结论限定在实际运行过的边界内。

<!-- pagebreak -->

## 5　跨系统对读

用一个同样的问题读四套材料：一条工具请求在日志里没有正常完成时，系统有什么证据判断它被拒绝、已执行但失败，还是结果未知？本报告只在 Pi 运行比较，其他项目以固定版本源码、测试断言或公开契约为证据。

| 系统 | 观察到的机制 | 证据范围 |
| --- | --- | --- |
| Pi `faac585` | 准备失败也进入 `tool_execution_end`，执行后钩子只覆盖执行路径。耗时字段可区分本实验的两类失败。 | 固定源码与 6 个本地夹具，未测试进程崩溃后的恢复。 |
| OpenClaw `e31bbf0` | 工具包裹器可以按运行和调用标识记录执行前阻止。会话结果守卫在允许补齐时写合成缺失结果，并置 `isSynthetic`。 | 前置阻止和历史补齐的静态对读，合成条目不提供成功执行的证据。 |
| DeepSeek Harness `4b399c3` | 恢复测试先留下第一个工具的调用记录再中断。重开时已开始的条目为 `TOOL_OUTCOME_UNKNOWN`，尚未开始的条目为 `TOOL_NOT_STARTED`。 | 固定测试断言覆盖 `resume` 与 `fork`，本报告未在该系统执行测试。 |
| Claude Code 公开接口 | 文档说明 `PostToolUseFailure` 对应运行过的工具错误。未知工具或校验阶段拒绝不触发该事件。 | 官方钩子契约，未检查产品内部实现。 |

Pi 对应的是实时循环的终态观察；OpenClaw 和 DeepSeek Harness 的对照还包含事后恢复和历史补位。若系统判断某个外部动作能否安全重试，需要在工具调用 ID 之外持有可从目标系统对账的业务标识和回执。仅看失败字符串不足以完成这个判断。

[OpenClaw 前置诊断](https://github.com/openclaw/openclaw/blob/e31bbf056de321127988ec5c1a36ff1b59297de0/src/agents/agent-tools.before-tool-call.wrapper.ts#L686) · [OpenClaw 结果补齐](https://github.com/openclaw/openclaw/blob/e31bbf056de321127988ec5c1a36ff1b59297de0/src/agents/session-tool-result-guard.ts#L398-L420) · [DeepSeek Harness 恢复测试](https://github.com/deepseek-ai/deepseek-harness/blob/4b399c39a6d1479cd84ca591b4d7c88e24d38a96/packages/core/agent-loop/tests/resume.spec.ts#L1047-L1085) · [Claude Code 钩子参考](https://code.claude.com/docs/en/hooks#posttoolusefailure)

<!-- pagebreak -->

## 6　复现清单与个人完成记录

固定版本的 Pi 源码准备好后，在快照根安装锁文件中的依赖，命令为 `npm ci --ignore-scripts --no-audit --no-fund`。再运行本目录的 `run.ps1 -PiRoot <Pi 快照路径>`。脚本复制课程夹具，直接执行 Pi 原有 agent loop 测试和课程对照。依赖版本、源码与运行证据 SHA-256 见 `manifest.json`。产物只包含合成输入和去掉本机路径的测试输出。

| 复查顺序 | 核对项 |
| --- | --- |
| 1 | 打开 `fixtures/scenarios.json`，先对缺参和工具异常写出预期。 |
| 2 | 核查 `trace/vitest.txt` 的通过数，打开 `trace/tool-audit.json` 的调用、写入与终态。 |
| 3 | 对照 `audit.patch`，说明为什么在实时终态收集事件。验证正常结果以及错误发生时的执行标记。 |
| 4 | 对照 `mixed-parallel` 和 `mixed-parallel-missing-first`。两个输入只交换调用顺序，结果应保持按 ID 对应，只有 `good` 写入。 |

**个人提交范围。** 本项目按个人形式提交，覆盖源码走读、观察器补丁、夹具与回归、跨系统对读。复验轨迹和每组断言的对应关系见 `trace/tool-audit.json` 与 `fixtures/audit.test.ts`。

**关键取舍与修正。** 第一，缺参组验证了开始事件只记录请求进入调度。原先用开始事件推断工具已执行的办法，在这个样例中会产生误判。第二，观察器保留耗时字段是否存在这一信息，避免把 0 ms 的实际执行当成未执行。第三，混合并发的结果按调用 ID 对应，以保留终态到达顺序和会话顺序的差异。

**相邻复验。** 将混合批的 `missing` 调到队首，预测它仍在执行前结束，`good` 仍写入一次。实跑两条终态分别为 `missing / 未执行 / 错误`、`good / 已执行 / 成功`，结果按调用 ID 与正常顺序的混合批一致。个人自评随 Piazza 正文填写。
