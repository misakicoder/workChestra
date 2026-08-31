# Workchestra

Workchestra 是一个将复杂任务自动拆解为多智能体协作流程，并支持并行执行、失败恢复、全程审计和成果交付的平台。

Workchestra 是面向办公、知识工作与研发场景的多智能体任务执行平台。系统由 LeadAgent 规划任务 DAG，再由确定性的 Runtime 调度共享运行时的 Worker Agent。Coding Agent 只是其中一种 Worker，而不是平台本身。

当前仓库已完成 **Phase 1–6**：确定性 DAG、共享 Agent Runtime、Workspace/Artifact/Recovery、渐进式 Skill、Sandbox/Trace、Coding Agent，以及 Context/Memory、MCP 抽象和动态增量 Replan。

## Architecture

```mermaid
flowchart TD
    CLI[Typer / Rich CLI] --> Planner[LeadAgent / Structured Planner]
    Provider[Mock or OpenAI-compatible LLM] --> Planner
    Planner -->|structured Plan| DAG[DAG Validation\nreferences → cycles → dependencies]
    DAG --> Dispatcher[Event-driven Dispatcher]
    Dispatcher --> Repository[TaskRepository]
    Repository --> SQLite[(SQLite)]
    Repository --> Recovery[Checkpoint / Task-level Recovery]
    Dispatcher --> Runtime[Shared ReAct Agent Runtime]
    Provider --> Runtime
    Runtime --> Context[Short-term Context Compression]
    Runtime --> Memory[Profile / Episodic Memory]
    Runtime --> Instructions[Personal Instructions]
    Runtime --> General[General Agent]
    Runtime --> Research[Research Agent]
    Runtime --> Document[Document Agent]
    Runtime --> Coding[Coding Agent]
    Runtime --> Registry[AgentProfile Registry]
    Runtime --> Skills[Progressive Skill Runtime]
    Runtime --> Tools[Traced Tool Registry]
    Tools --> MCP[MCP Tool Provider]
    Tools --> Sandbox[Local Sandbox]
    Sandbox --> Workspace[Per-run / Per-task Workspace]
    Workspace --> Artifacts[Artifact + Handoff]
    Artifacts --> Repository
    Planner -->|incremental Replan| DAG
```

依赖方向保持简单：领域模型不依赖存储，Dispatcher 只依赖 `TaskRepository` 与 `Worker` 协议；`AgentRuntime` 实现 Worker 协议，并只依赖 `LLMProvider`、Profile Registry 和 Tool Registry 抽象。

## Phase 1 runtime

核心数据结构：

- `Plan` / `TaskPlan`：Planner 的 Pydantic 
- v2 结构化输出边界。
- `Task`：持久任务，状态为 `TODO → READY → RUNNING → SUCCEEDED/FAILED`。
- `TaskRun`：每次尝试的独立记录，保存 attempt、Worker、lease token、lease expiration、heartbeat、progress、operation deadline 和错误信息。
- `TraceEvent`：记录计划、状态迁移、重试与最终运行状态。

DAG 在任何任务执行前依次完成引用校验、Kahn 拓扑环检测和依赖校验。增量添加依赖通过 `TaskDAG.with_dependency()` 构造并验证新图；如果形成环，原图不变。

Dispatcher 是完成事件驱动的。它等待任意运行任务完成，立即持久化结果、重新计算 `READY` 节点并调度，不会等待同批其他分支。`READY → RUNNING` 使用 SQLite 事务和带状态条件的 `UPDATE` 原子 claim，避免重复执行。claim 同时创建 TaskRun attempt 与随机 lease token；只有当前有效 token 才能续租、报告进度或提交结果，过期 attempt 会被 fencing，不能发布 Artifact 或覆盖新结果。

Worker heartbeat 与 TaskRun progress 分开判断：heartbeat 超时表示 Worker Lost，lease 到期表示 execution ownership 失效，operation deadline 到期表示当前操作超时，没有 operation deadline 且长期无 progress 表示 Agent Stalled。支持 ExecutionContext 的 Worker 可在 LLM、Tool、Artifact 或 step 边界调用 `progress()`，并为合法长操作声明独立 timeout。

瞬时错误在 `max_retries` 范围内按指数退避回到 `READY`；参数、类型和权限错误被分类为 permanent，直接失败。重试预算耗尽后 Task 转为 `FAILED`，所有强依赖下游递归转为 `BLOCKED`。这些语义由 Runtime 决定，不由 Worker 自行声明。

## LeadAgent and Worker Agents

LeadAgent 更接近 Plan-and-Execute：它接收最终目标和可用 Worker 描述，通过 LLM 生成 JSON，然后依次经过 JSON 解析、Pydantic v2 `Plan` 校验、assignee 白名单检查和完整 DAG 校验。任何自由文本、未知 Agent、悬空引用或环形计划都不会进入执行阶段；规划失败可将精确校验错误反馈给模型进行一次受限修正。

五类 Worker 通过 `AgentRuntime + AgentProfile` 组合，而不是五份独立 Runtime：

- `general`：通用任务和综合。
- `research`：聚焦调查。
- `document`：文档读取、比较和撰写。
- `coding`：代码仓库工作，Prompt 强制 Search → Read → Patch → Test。
- `reviewer`：按目标和约束审查结果。

每个 Profile 独立声明 system prompt、allowed skills 和 allowed tools。AgentRuntime 执行 ReAct 循环：模型选择 Tool，Registry 校验权限并执行，结果或结构化错误作为 Tool observation 返回模型，直到得到最终回答。`max_iterations` 保证错误模型不会无限调用 Tool。默认每轮最多执行 4 个唯一 Tool、每任务最多请求 16 个；相同调用会去重，超额调用获得结构化提示并在下一轮隐藏 Tool definitions，推动 Agent 基于已有证据收敛。

## LLM providers

业务代码仅依赖 `LLMProvider.chat()` 和 `LLMProvider.tool_call()`：

- `MockLLMProvider`：脚本化、无网络、确定性，所有 Runtime 测试和默认 Demo 使用它。
- `OpenAICompatibleProvider`：通过 `httpx` 调用 `/chat/completions`，支持 JSON Schema response format 和 function tools，不依赖特定模型 SDK；DeepSeek 模式会自动使用 `json_object`、注入 Schema，并在思考模式工具续轮中回传 `reasoning_content`。连接/超时、429 和 5xx 默认有限重试两次并指数退避，确定性的 4xx 不重试；对外错误经过脱敏，不包含 AK 或请求头。

## Skills and tools

Skill 表示“如何做”，Tool 表示“实际执行”。启动时 Skill Registry 只读取每个 `SKILL.md` 的 frontmatter，向 Agent 暴露 name/description；只有 Agent 显式调用 `load_skill` 且 Profile 允许该 Skill 时，完整正文才作为 Tool observation 进入当前任务上下文。

内置 Skill 为 `code-review`、`document-summary`、`research`。内置 Tool 为 `load_skill`、`list_directory`、`read_file`、`write_file`、`search_files`、`grep`、`apply_patch` 和 `run_command`。

### Skill self-evolution

每次 `load_skill` 成功后，Runtime 会按
`(skill_name, run_id, task_id, attempt)` 幂等记录一次 Skill invocation，并在
Task 进入终态后补齐最终输出、错误、Artifact 摘要及精简执行统计。每个 Skill
使用独立、持久化且单调递增的序号；严格按 `1-10`、`11-20` 等不重叠区间，
每十次完整调用创建一次 Review。

Review 复用 reviewer Profile 和配置的 LLM Provider，通过严格 JSON Schema
比较十次真实执行。`KEEP` 不改变文件；`UPDATE` 必须提供多条 invocation
evidence，并经过 frontmatter、名称、正文、体积和任务数据泄漏检查。通过 gate
后，旧版归档到 `.workchestra/skill_evolution/<skill>/versions/`，Review 保存到
`reviews/`，候选版本使用原子替换并由全新 Registry 重载；失败时自动回滚。
整个流程是旁路能力，记录、Review 或更新失败均不会改变原 Task 状态。

```bash
workchestra skill stats
workchestra skill history research
workchestra skill invocations research
workchestra skill review research --provider deepseek
```

所有 Tool 共享统一 schema、Profile 权限检查和调用入口。即使模型虚构或越权调用，也只会得到结构化错误 observation。

## Sandbox

本地文件和命令 Tool 必须经过 `LocalSandbox`。默认 CLI Policy 以启动目录为 root，拒绝绝对路径、`..` 和 symlink 解析后的目录逃逸，并限制 allowed directories、argv 命令白名单、working directory、timeout 和 stdout/stderr 最大字节数。

命令通过 `subprocess.Popen(argv, shell=False)` 执行，不接受 shell 字符串。Runtime 使用 asyncio 轮询进程状态，不依赖平台 child watcher；运行中持续检查 timeout 和输出大小，取消时主动终止子进程。默认允许 `python/python3/pytest/git/go/npm`，实际部署应按项目进一步收窄。结构化 Patch 要求目标存在、路径合法且 old context 恰好出现一次，结果包含 unified diff。

## Coding Agent

Coding Agent 仍使用共享 `AgentRuntime`，通过 coding Profile、`code-review` Skill 和受控 Tool 获得专项能力。新增 `repository_map` 会忽略 `.git`、虚拟环境、缓存、vendor 和 node_modules，并受 max depth/files 限制；`find_tests` 只定位候选测试，不读取整个仓库。

标准闭环为：

```text
Repository Map → Find Tests → Read Selected Files → Run Tests
       → Failure Evidence → Read Relevant Source → Structured Patch
       → Unified Diff Trace → Run Tests Again → Final Result Artifact
```

测试 stdout、stderr、exit code 会作为 Tool observation 回填 Agent。Agent 只能做增量修改，`max_iterations` 防止无限修复。每次 Coding Demo 都把故障模板复制到独立 Task Workspace，因此可重复执行且不会污染 `examples/demo_repo`。

## Context, memory and instructions

短期 Context 保留 System Prompt、当前 Task 和最近 ReAct 消息；超过字符阈值后，旧阶段被确定性压缩为 `Stage summary`，避免无限累积。压缩边界按完整的 assistant tool_calls + tool responses 分组，绝不会产生孤立 Tool 消息；`reasoning_content`、工具参数和 observation 都计入预算。单个 observation 最多 8,000 字符、单轮合计最多 16,000 字符，完整 Tool 结果仍保存在 Trace。Artifact 与 Handoff 仍是大内容的主要载体。

长期 Memory 分为 `PROFILE` 和 `EPISODIC`，与 Personal Instruction 分表存储。`KeywordMemoryRetriever` 仅按当前 Task objective 召回相关记录，并预留 `EmbeddingProvider` 接口；无关历史不会全部注入。未完成任务恢复仍只依赖 DAG、TaskRun、Checkpoint、Workspace 和 Artifact，不依赖长期记忆。

```bash
workchestra memory add "Reports should stay concise" --type profile
workchestra memory list
workchestra memory delete <id>
workchestra instruction add "Always answer in Chinese"
workchestra instruction list
workchestra instruction delete <id>
```

## MCP

`MCPClient` 定义 `list_tools` 和 `call_tool`，`MCPToolProvider` 将远程 MCP Tool 转换为统一 `Tool` 接口，因此仍经过 Profile 权限、AgentRuntime 和 Tool Trace。第一版提供 `MockMCPClient` 用于无网络测试；完整协议传输或具体 Server 连接可作为 provider 插件加入，不侵入 Runtime。

## Dynamic replan

LeadAgent 在任务耗尽 Runtime retry 后可返回结构化 `ReplanDecision`：`RETRY`、`REPLAN`、`BLOCKED` 或 `ABORT`。增量 Patch 支持 `add_task`、`add_dependency`、`change_assignee`、`update_objective` 和 `cancel_task`。

ReplanManager 先对候选 Plan 完成引用、环和依赖校验，再开启 SQLite 事务；非法候选图保持数据库零修改。成功后仅插入/修改相关未完成任务，更新 Workspace metadata 并记录 `REPLAN_APPLIED`。已 `SUCCEEDED` 或正在 `RUNNING` 的任务禁止修改，成功节点在继续调度时不会重跑。

## Workspace, Artifact and Handoff

每次运行创建隔离目录：

```text
.workchestra/runs/<run_id>/
├── metadata.json
├── tasks/<task_id>/result.md
├── artifacts/
└── logs/
```

`metadata.json` 保存最终目标和经过校验的完整 Plan。每个成功 Task 的结果先原子写入自己的 `result.md`，再注册为包含 id、type、path、summary 和 metadata 的 Artifact。重复执行同一 Task 时使用确定性 Artifact id 和数据库 upsert，不会无限制造重复记录。

依赖任务之间不复制完整历史。Dispatcher 为每条依赖边持久化 Handoff，其中只包含摘要、Artifact 引用、重要事实和约束；后继 Agent 的 Prompt 只注入这份紧凑上下文，需要完整内容时再通过后续文件 Tool 加载。Workspace 的路径解析拒绝绝对路径和 `..` 逃逸。

## Checkpoint and recovery

Task 的 READY、RUNNING、SUCCEEDED、FAILED、BLOCKED、重试、取消和恢复均写入 SQLite Checkpoint。恢复粒度是 Task，而不是 LLM token：

```text
SUCCEEDED ───────────────→ 跳过
lease/worker/progress timeout → 旧 TaskRun 标记 ABANDONED → READY/FAILED
READY / eligible TODO ───→ 继续调度
```

恢复时从持久化 Task 重建 Plan，并再次执行完整 DAG 校验；只回收 lease 已过期或 Worker 已失联的 execution，不会抢占仍有有效所有权的远端执行。运行期 watchdog 回收会消耗 retry budget，显式进程恢复和协作式 Ctrl+C 不消耗业务 retry，但新的 TaskRun attempt 仍会递增。Dispatcher 先以 fenced 状态提交确认当前 attempt，再允许 Artifact/Handoff 发布，因此恢复后的 stale Worker 无法污染新结果。

## Trace and replay

SQLite 同时保存高层 `TraceEvent` 与独立的 LLM/Tool 调用记录。ToolCall 包含工具名、arguments、attempt、起止时间、result 和错误；LLMCall 包含 Agent、调用类型、请求/响应摘要、模型、usage、起止时间和错误。Plan、Task 状态、Retry、Recovery、Artifact 与 Handoff 进入同一时间线。

Replay 不重新调用模型或工具，只按持久 Trace 重建执行顺序。

## Setup

需要 Python 3.12+：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

## CLI demo

直接启动会进入类似 Codex 的多轮交互模式：

```bash
workchestra
# 或显式选择 Provider
workchestra --provider deepseek
workchestra chat --provider openai
```

同一进程内的后续输入会自动携带最近对话上下文。交互命令包括
`/help`、`/history`、`/clear` 和 `/exit`；每轮任务仍会生成独立、可恢复的
run，并显示对应的 run id。默认使用 DeepSeek，也可通过 `--provider` 选择
OpenAI 或离线 Mock。

原有的一次性执行方式继续保留：

```bash
workchestra run demo --provider mock
```

Demo 执行以下 DAG，其中 B 与 C 真实并行：

```text
    A
   / \
  B   C
   \ /
    D
```

运行结果持久化到 `.workchestra/workchestra.db`，每个任务的目录位于 `.workchestra/runs/<run_id>/tasks/<task_id>/`。

```bash
workchestra status <run_id>
workchestra trace <run_id>
workchestra artifact list <run_id>
workchestra artifact list <run_id> --task A
workchestra resume <run_id> --provider mock
workchestra skill list
workchestra replay <run_id>
workchestra demo coding
workchestra demo document
workchestra memory list
workchestra instruction list
```

Mock 模式会真实经过 LeadAgent 和 AgentRuntime，但使用固定 Demo 计划，适合离线验证。运行真实模型：

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="..."
export OPENAI_BASE_URL="https://api.openai.com/v1"  # 可替换为兼容服务
workchestra run "分析三份方案并形成对比报告" --provider openai
```

DeepSeek 可只在项目根目录的 `.env` 中配置密钥（该文件已被 `.gitignore` 忽略）：

```dotenv
DEEPSEEK_API_KEY="..."
```

你也可以沿用 `OPENAI_API_KEY`。模型和地址已有默认值：

```bash
workchestra run "分析当前项目并给出摘要" --provider deepseek
```

在线模式现在可以在当前项目根目录内使用受控文件和命令 Tool。可离线运行完整 Coding Agent 演示：

```bash
workchestra demo coding
```

输出会明确展示第一次 pytest `exit_code=1`、结构化 Patch 和第二次 pytest `exit_code=0`。

三个最终 Demo 均可重复运行：

- `workchestra run demo --provider mock`：A → (B ∥ C) → D 的核心 DAG。
- `workchestra demo document`：Document/Research 并行分析三份方案，通过 Handoff 生成中文 `report.md` 和 Artifact。
- `workchestra demo coding`：真实测试失败、错误回填、Patch、测试通过闭环。

## Tests

SWE-bench Verified 随机 20 题的评分口径、逐题失败根因、模型/工程归因和本轮修正见 [失败复盘](docs/swebench-random20-postmortem.md)。

```bash
python -m pytest
```

当前 104 项测试覆盖前述全部 Runtime 行为，以及协议安全的 Stage Context 压缩、Tool 去重/单轮与任务级预算/observation 截断、Coding 完成门禁与 Patch/Test 阶段预算、Skill invocation 幂等计数、严格 Review 批次、结构化 Reviewer、版本更新与回滚、SWE-bench 基础设施故障分类、DeepSeek JSON/思考工具协议、网络重试/错误脱敏与 `.env` 配置、Agent 缺口声明的证据约束、Memory CRUD/关键词召回、Instruction 独立注入、MCP Tool 适配、Replan 环检测零写入、成功任务不可修改、自动 LeadAgent 重规划闭环，以及 Document/Research 并行生成报告的端到端流程。

## Roadmap boundaries

- **Phase 1 — Core Runtime:** 已完成。
- **Phase 2 — Agent Runtime:** 已完成。
- **Phase 3 — Workspace / Artifact / Recovery:** 已完成。
- **Phase 4 — Skill / Tool / Sandbox / Trace:** 已完成。
- **Phase 5 — Coding Agent:** 已完成。
- **Phase 6 — Memory / MCP / Replan:** 已完成。

核心六阶段 MVP 已完成。后续可扩展真实 MCP transports、embedding/vector retriever、分布式 TaskRepository 和 Web UI，但这些不是当前 Runtime 的前置依赖。
