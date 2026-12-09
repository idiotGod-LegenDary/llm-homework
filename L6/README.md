# Pi 工具调用审计

L6 第 178–194 页的个人项目。固定 Pi `v1.6.0`，把观察入口从工具执行后的钩子迁移到工具终态事件，用相同的调用记录比较两套观察器。[六页报告 PDF](report.pdf) · [可编辑报告](report.md)

## 复现

1. 准备 [指定的 Pi 快照](https://github.com/earendil-works/pi/tree/faac585884ae2c013a6b1400f3e9e77f10b34bac) 和 Node 22.19.0 或更新版本。在 Pi 快照根目录执行 `npm ci --ignore-scripts --no-audit --no-fund`。
2. 从本目录执行 `./run.ps1 -PiRoot <Pi 快照路径>`。可用 `-NodePath` 指定 Node。脚本把课程夹具放进 Pi 的 `packages/agent/test/course-tool-audit`，同时运行该夹具和原有 `agent-loop.test.ts`。默认把新回放写入 `trace-replay/`。
3. 本次结果见 [实际轨迹](trace/tool-audit.json) 和 [Vitest 输出](trace/vitest.txt)。[清单](manifest.json) 保存版本、校验值与实验计数。

| 文件 | 用途 |
| --- | --- |
| `fixtures/baseline.ts` | 旧观察器，记录 `afterToolCall` 实际看到的结果。 |
| `fixtures/audit.ts` | 终态观察器，记录调用标识、工具、错误标志与是否执行。 |
| `audit.patch` | 从旧观察器到终态观察器的统一差异。 |
| `fixtures/scenarios.json` 与 `audit.test.ts` | 六组固定输入及可执行断言，含缺参调用排到并行队首的复验。测试替身只提供模型输出和内存草稿工具。 |

本次实跑共 46 个测试通过，其中 Pi 原测试 40 个、课程测试 6 个。八个工具请求中，旧观察器记录四条，终态观察器记录八条。四个缺参请求均未进入工具实际执行；另有一个已进入工具执行的报错请求。
