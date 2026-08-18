# Workchestra 测试难点与问题总结

> 更新时间：2026-08-17  
> 结论：核心离线链路和 DeepSeek 在线多智能体链路均已跑通。当前主要风险已从“API 协议不兼容”转向“自动重规划下的成本边界与可观测性”。

## 一、测试范围与结果

| 测试项 | 结果 | 关键证据 |
| --- | --- | --- |
| 自动化测试 | 通过 | `73 passed` |
| Python 源码编译 | 通过 | `python3 -m compileall -q workchestra tests examples` |
| Mock DAG Demo | 通过 | `run_16aa77a151`，4 个任务全部 `SUCCEEDED` |
| Document Demo | 通过 | `run_9cc9f99161`，3 个任务、3 个 Artifact，报告生成成功 |
| Coding Agent Demo | 通过 | `run_541c4bdf1b`，pytest 先返回 1，Patch 后返回 0 |
| DeepSeek 最小工具链 | 通过 | `run_ee01fd31e7`，规划、Tool、续轮、Artifact、SQLite 全链路成功 |
| DeepSeek 复杂四节点 DAG | 通过 | `run_7769843de0`，4 个任务、4 个 Artifact、4 个 Handoff，无 HTTP 400 |
| DeepSeek 单节点预算测试 | 通过 | `run_c088debca6`，7 次 LLM、12 次 Tool、无 LLM 错误 |
| DeepSeek 并行与 Handoff 测试 | 最终通过 | `run_de5716f4c8`，3 个任务最终全部成功，3 个 Artifact、2 个 Handoff |

本轮在线并行测试中，`doc1` 与 `res1` 在 `2026-08-17T10:47:38Z` 同时进入 `RUNNING`，证明两个无依赖节点确实并行执行。最终 reviewer 对 README 和 `pyproject.toml` 的版本、依赖及能力描述完成了交叉核验。

运行环境为 Python 3.11.5；项目声明要求 Python 3.12+。当前源码和测试可以在 3.11.5 上运行，但这不能替代正式的 Python 3.12 安装与构建验证。

## 二、已解决的关键难点

### 1. 没有 AK 时，“全链路测试”的边界容易被误解

- **现象**：早期 58 项测试和 Demo 全部通过，但没有 DeepSeek/OpenAI AK。
- **根因**：离线测试使用 `MockLLMProvider`；OpenAI-compatible Provider 只通过 `httpx.MockTransport` 验证请求结构，并未访问真实模型。
- **影响**：只能证明 Runtime、DAG、Tool 和持久化链路正确，不能证明真实服务的协议兼容性和模型行为。
- **处理**：明确区分“离线全链路”与“真实 Provider 全链路”，收到 AK 后补做真实运行。
- **验证**：`run_ee01fd31e7`、`run_7769843de0`、`run_c088debca6`、`run_de5716f4c8` 均为真实 DeepSeek 调用。

### 2. `.env` 最初不会自动加载

- **现象**：用户已把 AK 写入 `.env`，但 Provider 只读取进程环境变量。
- **根因**：`OpenAICompatibleProvider.from_env()` 没有 `.env` 加载逻辑；同时通用入口要求额外设置模型和 Base URL。
- **影响**：直接执行 CLI 会报告配置缺失，或者需要每次手动 `source .env`。
- **处理**：增加安全的 `.env` 加载；新增 `--provider deepseek`，支持 `DEEPSEEK_API_KEY`，并兼容现有 `OPENAI_API_KEY`；模型和地址提供 DeepSeek 默认值。
- **验证**：`run_759b394427` 未设置临时模型和地址变量，仅依赖 `.env` 即成功。

### 3. DeepSeek 不接受 OpenAI 的 `json_schema` response format

- **现象**：真实规划请求返回 HTTP 400。
- **根因**：DeepSeek JSON 模式要求 `{"type":"json_object"}`，不接受 OpenAI 风格的 `json_schema` 参数。
- **影响**：LeadAgent 无法生成初始 Plan，任务在创建 run 前失败。
- **处理**：DeepSeek Host 自动将 `json_schema` 降级为 `json_object`，并把完整 JSON Schema 注入提示词，避免模型丢失结构约束。
- **验证**：后续真实运行均可生成通过 Pydantic 和 DAG 校验的 Plan。

### 4. DeepSeek `usage` 包含嵌套对象

- **现象**：API 已成功返回内容，但 `LLMResponse` 发生 Pydantic ValidationError。
- **根因**：本地将 `usage` 声明为 `dict[str, int]`，DeepSeek 返回 `prompt_tokens_details` 等嵌套对象。
- **影响**：有效模型响应在进入 LeadAgent 前被丢弃。
- **处理**：将 LLM Response 和 LLM Trace 的 usage 改为 JSON-compatible 值结构。
- **验证**：嵌套 usage 已有回归测试，真实响应可正常持久化。

### 5. 思考模式 Tool Calling 必须回传 `reasoning_content`

- **现象**：前两轮 Tool Calling 正常，后续请求稳定返回 HTTP 400。
- **根因**：DeepSeek 默认思考模式在工具续轮中要求原样回传 assistant 的 `reasoning_content`；原消息模型只保留 `content` 和 `tool_calls`。
- **影响**：任何超过一轮的真实 Agent 工具链都会中断。
- **处理**：在 `ChatMessage`、`LLMResponse`、Provider 序列化和 AgentRuntime 中端到端保留该字段；Trace 不记录推理正文。
- **验证**：最小工具链和复杂仓库分析均已完成多轮调用。

### 6. Context 压缩会制造孤立 Tool 消息

- **现象**：DeepSeek 返回：`Messages with role 'tool' must be a response to a preceding message with 'tool_calls'`。
- **根因**：旧实现按“最近 N 条消息”切片，可能保留 tool response，却把声明该 ID 的 assistant tool_calls 压入 Stage Summary。
- **影响**：长上下文达到压缩阈值后，请求违反 Chat Completions 消息协议。
- **处理**：压缩边界改为完整保留 `assistant tool_calls + 全部 tool responses` 原子组；`reasoning_content` 和工具参数也计入上下文大小。
- **验证**：增加“压缩后不得产生孤立 Tool response”回归测试；`run_7769843de0` 后续无 HTTP 400。

### 7. Tool 输出和并行调用导致上下文快速膨胀

- **现象**：模型曾在一轮请求 9 个 `repository_map`，Sandbox 单次输出上限又高达 1 MB；一次复杂 run 使用 98 次 Tool。
- **根因**：只有 `max_iterations`，没有单轮调用数、任务调用数、重复调用和 observation 大小限制。
- **影响**：上下文膨胀、请求失败、延迟和 API 成本增加。
- **处理**：默认每轮最多执行 4 个唯一调用、每次 attempt 最多请求 16 个 Tool；同轮相同调用去重；单 observation 最大 8,000 字符，单轮总 observation 最大 16,000 字符；达到总预算后下一轮不再暴露 Tool definitions。
- **验证**：预算、去重、严格总字符上限均有单元测试；`run_c088debca6` 在 12 次 Tool 内完成。

### 8. Provider 错误缺少可诊断信息

- **现象**：最初只看到通用 `HTTPStatusError: 400 Bad Request`，无法区分 JSON 参数、思考字段或消息顺序错误。
- **根因**：直接调用 `response.raise_for_status()`，未提取服务端 error message。
- **影响**：只能猜测根因并反复在线调用。
- **处理**：新增脱敏的 `LLMHTTPError`，只保留状态码和服务端错误说明，不包含请求头、AK 或完整请求。
- **验证**：最终准确定位到 `reasoning_content` 和孤立 Tool message 两个不同问题。

### 9. 瞬时网络错误会直接终止规划

- **现象**：一次在线测试在 TLS 建连阶段返回 `ConnectError`，run 尚未创建就退出。
- **根因**：Provider 没有网络级重试。
- **影响**：短暂网络抖动会导致整个工作流失败。
- **处理**：连接/超时、HTTP 429 和 5xx 默认重试两次并指数退避；确定性 4xx 不重试；重试耗尽后的错误同样脱敏。
- **验证**：MockTransport 覆盖“首次连接失败、第二次恢复”和“耗尽后脱敏”场景，之后在线运行成功。

### 10. 失败 run 曾错误返回退出码 0

- **现象**：任务表显示 `FAILED`，CLI 进程却返回 0。
- **根因**：CLI 打印最终状态后没有根据 `RunStatus` 设置退出码。
- **影响**：CI、Shell 脚本或上游编排会误判成功。
- **处理**：非 `SUCCEEDED` run 统一返回退出码 1，配置错误返回 2。
- **验证**：失败 run 返回 1，成功 run 返回 0。

### 11. 模型可能把未经验证的推断写成改进建议

- **现象**：`run_c088debca6` 声称“缺少 Dispatcher 失败路径测试”，但 `tests/test_dispatcher.py` 和 `tests/test_replan.py` 已覆盖重试、失败阻塞和重规划。
- **根因**：Agent 在预算内完成了源码阅读，却没有在提出“缺少测试”前搜索 tests。
- **影响**：结果语句流畅但事实不准确，单节点任务没有 reviewer 时尤其明显。
- **处理**：所有 Profile 都要求在声称功能、测试、文档或集成缺失前验证；CodingAgent 额外要求先用 `find_tests` 或搜索检查覆盖情况。
- **验证**：Profile 证据规则已有自动化测试；`run_de5716f4c8` 的 reviewer 对版本、依赖和能力声明逐项核验通过。

## 三、当前仍需解决的问题

### Q1. CLI 的 Retries 列不能反映 Replan 产生的新 attempt（高优先级）

- **现象**：`run_de5716f4c8` 最终表显示 doc1、rev1 都是 `Retries 0/0`；但 TaskRun 实际记录为：
  - doc1 attempt 1：`AgentIterationLimitError`，attempt 2：成功；
  - rev1 attempt 1：`AgentIterationLimitError`，attempt 2：成功。
- **根因推测**：CLI 展示 `Task.retry_count/max_retries`，而 LeadAgent Replan 重新激活任务不会同步为 Runtime retry_count。
- **影响**：用户会低估实际模型调用次数、运行时间和费用，状态表与 Trace 观察不一致。
- **建议**：状态表同时展示 `runtime retries`、`TaskRun attempts` 和 `replan count`，或把列名改成更准确的 `Runtime retries`。
- **验收标准**：对上述 run 显示 doc1/rev1 均有 2 次 attempt，并能区分 Retry 与 Replan。

### Q2. “任务级 16 次 Tool 预算”实际上按 attempt 重置（高优先级）

- **现象**：`tool_call_count` 是 `AgentRuntime.execute()` 的局部变量；任务失败后 Replan 再执行时从 0 重新计数。
- **影响**：单个 attempt 不超过 16，但同一逻辑任务经过多次 Replan 后仍可能累计大量 Tool 和 LLM 调用。本轮在线 run 共 40 次 Tool，其中 doc1 两次 attempt 共 21 次，rev1 两次 attempt 共 16 次。
- **建议**：在 SQLite 持久化 run/task 级预算，Dispatcher/AgentRuntime 每次 attempt 前读取剩余额度；Replan 默认继承已消耗额度，只有显式策略才能扩容。
- **验收标准**：同一 task_id 跨 Retry/Replan 的累计 Tool 数不超过配置值；Trace 记录预算消耗与拒绝原因。

### Q3. Agent 已有足够证据但仍达到 8 轮上限（中高优先级）

- **现象**：本轮 doc1 和 rev1 的首次 attempt 都因 `AgentIterationLimitError` 失败，随后 Replan 重跑才成功；两次失败都不是 LLM API 错误。
- **根因推测**：模型持续探索目录/文件，没有明确的“剩余轮次”和“必须收敛”信号；达到 Tool 总预算前可能先达到 iteration 上限。
- **影响**：增加一次完整 attempt 和自动 Replan，放大延迟与费用。
- **建议**：把当前轮次与剩余轮次注入 Prompt；最后一轮隐藏 Tool definitions 并明确要求最终回答；可在证据重复率高时提前触发收敛。
- **验收标准**：相同三节点任务连续运行 3 次，均无 `AgentIterationLimitError`，且每个节点只产生 1 个 TaskRun。

### Q4. 模型会把目录传给 `read_file`（中优先级）

- **现象**：出现 `IsADirectoryError`，例如 reviewer 尝试读取 `.workchestra/runs/run_de5716f4c8/tasks/res1` 目录。
- **影响**：Registry 能安全返回结构化错误，不会破坏任务，但浪费一次 Tool 配额和一次模型续轮。
- **建议**：增强 `read_file` Tool 描述，明确只接受文件；Handoff 中直接提供 Artifact 文件路径；也可提供统一的 `inspect_path` 返回类型后再选择读取方式。
- **验收标准**：Document/Reviewer 在线测试中不再出现目录读取错误。

### Q5. Python 3.12 安装与 wheel 内容尚未验证（中优先级）

- **现象**：当前主机只有 Python 3.11.5，且未安装 `hatchling`/`build`；只能完成源码测试和 compileall。
- **配置风险**：`pyproject.toml` 的 wheel 配置只有 `packages = ["workchestra"]`，但内置 Skill 位于仓库顶层 `skills/`，CLI 又通过源码相对路径查找它们。
- **影响**：源码目录运行正常，但正式 wheel 可能缺少内置 Skill，安装后 `workchestra skill list` 或 `load_skill` 可能失效。该风险尚未通过实际 wheel 内容确认。
- **建议**：在 Python 3.12 CI 中构建 wheel，解包检查 `skills/*/SKILL.md`；将内置 Skill 移入 `workchestra/skills/builtin/` 或通过 Hatch shared-data 配置显式打包。
- **验收标准**：全新 Python 3.12 虚拟环境安装 wheel 后，三个内置 Skill 可列出并加载，73 项测试和三个 Demo 全部通过。

### Q6. MCP 与语义 Memory 仍停留在接口/Mock 层（产品边界）

- **现状**：MCP 已有 `MCPClient`、Provider 适配和 Mock 测试，但没有真实协议 Transport/Server 联调；`EmbeddingProvider` 已定义，但实际召回仍是关键词匹配。
- **影响**：核心 Runtime 已验证，外部 MCP 互操作性和语义检索质量尚不能宣称生产可用。
- **建议**：下一阶段分别增加一个 stdio MCP 集成测试和一个可替换 EmbeddingMemoryRetriever，并在无网络模式保留确定性 Fake Provider。

## 四、建议执行顺序

| 优先级 | 工作项 | 预期收益 |
| --- | --- | --- |
| P0 | 持久化跨 attempt 的任务预算 | 直接控制 Replan 导致的费用放大 |
| P0 | 修正状态表 attempts/retries/replans 展示 | 让用户看到真实执行与成本 |
| P1 | 最后一轮强制收敛与剩余轮次提示 | 降低 `AgentIterationLimitError` 和重复 Replan |
| P1 | Python 3.12 wheel 构建及内置 Skill 打包验证 | 消除“源码可用、安装包不可用”的发布风险 |
| P2 | Tool 路径类型引导 | 减少无效调用和额度浪费 |
| P2 | 真实 MCP Transport 与 Embedding Retriever | 补齐 Phase 6 的生产能力边界 |

## 五、可复用经验

- Mock 全链路通过不等于真实 Provider 兼容；必须单独验证结构化输出、Tool Calling、多轮消息和 usage。
- Provider 错误必须脱敏但不能丢掉服务端错误说明，否则协议问题会退化成猜测。
- Tool 消息不能按普通聊天消息随意压缩；协议关联必须作为原子组处理。
- 限制 iteration 还不够，需要同时限制单轮 Tool、跨轮 Tool、observation 大小和跨 attempt 总预算。
- 最终 `SUCCEEDED` 不能掩盖中间失败；TaskRun、Replan 和成本数据必须在状态界面可见。
- 对“缺失”“没有测试”“未实现”等否定性结论，Agent 必须先搜索验证。
