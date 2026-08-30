# SWE-bench Verified 随机 20 题失败复盘

日期：2026-08-24
随机种子：`20260824`

## 结论与评分口径

官方评分产物为 **8/20（40.0%）**。人工审计原始日志后发现 2 个 Astropy 任务在测试收集前因依赖安装污染而失败，因此不能用于判断补丁正确性。排除这两个不可评分任务后的描述性结果是 **8/18（44.4%）**，但它不是官方替代分数；在完成密封环境重跑前，对外仍应报告 8/20，并同时披露 2 个基础设施失败。

因果判断：**模型能力是补丁正确率的主要瓶颈，工程设计是运行可靠性和评分可信度的主要瓶颈。** 12 个未通过项中，6 个以模型推理/完整性问题为主，5 个以工程问题为主（3 个空补丁、2 个环境故障），1 个是混合问题。

## 逐题根因

| 实例 | 直接原因 | 主要归因 |
|---|---|---|
| `scikit-learn-12973` | 已计算局部 `copy_X`，但调用 `_preprocess_data` 时仍传 `self.copy_X`；调用链数据流未闭合。目标测试 1 失败、33 通过。 | 模型 |
| `sympy-20428` | 在 `densetools` 增加 strip，修改层级错误；真正根因是 `Expression.__bool__` 使用 `f.ex != 0`，应基于 `is_zero`。 | 模型 |
| `django-14404` | 把 resolver 输入从内部 `path_info` 改成外部 `path`；正确行为是用 `path_info` 解析、用 `path` 重定向。隐藏测试得到 404 而非 301。 | 模型 |
| `astropy-14182` | 找到 RST 初始化缺少 `header_rows`，但预算耗尽前没有修改；完整修复还涉及动态 border 行索引和 `start_line`。 | 工程为主 |
| `django-11820` | 遇到主键后 `break`，提前终止后续字段校验；应把 pk 映射为 `_meta.pk` 后继续处理关系/非关系字段。 | 模型 |
| `astropy-14309` | `pip install -e .` 从可变索引安装了不兼容依赖，`setuptools.dep_util` 缺失，pytest 在 conftest 阶段退出 4。现有补丁与参考语义接近，需密封环境重跑。 | 工程 |
| `django-13121` | 空补丁；任务跨表达式层及 Base/MySQL/SQLite duration arithmetic 后端，探索后没有进入实现。 | 工程为主 |
| `astropy-13977` | 同样在依赖安装/测试收集阶段失败；此外补丁只处理 converter/no-value 分支，未覆盖整个 ufunc 的异常与 overriding operand 协商语义。 | 工程 + 模型 |
| `sympy-21930` | 修复 CreateBoson/CreateFermion 的 LaTeX，但漏掉 `AntiSymmetricTensor._latex`；6 个目标中 5 个通过、1 个失败。 | 模型 |
| `django-11490` | 目标行为通过，但修改了共享 combined query，导致 `test_combining_multiple_models` 回归；应保留 guard 并 clone `compiler.query` 后再 `set_values`。 | 混合 |
| `django-13158` | 找到根因但空补丁；需要 clone `combined_queries` 并递归传播 `set_empty`。 | 工程为主 |
| `sphinx-7590` | 只消费 identifier suffix，未实现 C++ UDL 所需 AST、标识符/签名/查找及 C/C++ 共享解析。实际是目标 1 失败、其余 24 通过，不是 24 个维护测试回归。 | 模型 |

## 共性机制

1. **完成条件只检查文本。** Agent 返回总结就被标记成功，导致 3 个空补丁进入评分。
2. **预算没有按阶段保留。** 搜索和环境排障可以耗尽全部工具调用，Patch/Test 阶段没有硬预算。
3. **验证没有成为门禁。** 非零退出码不会阻止“完成”，目标通过但维护测试回归也缺少自动拒绝机制。
4. **模型容易做局部表面修复。** 高频表现是漏调用方、漏分支、漏同类 producer，以及破坏共享对象/clone 语义。
5. **评测环境不是时间密封的。** 旧提交的构建隔离访问当前包索引，使镜像内容之外的依赖随时间漂移。
6. **官方日志分类不是充分证据。** `infra_failure=false` 仍可能是测试收集前环境失败；tox 输出也可能让逐测试 pass 计数失真。

## 本轮已落地修正

- `AgentRuntime` 增加可配置完成门禁。SWE-bench coding run 必须成功调用代码修改工具，并至少有一次 `run_command` 退出码为 0；否则文本回答会被拒绝并要求继续工作，预算耗尽后明确报错。
- 增加阶段预算保留。当剩余调用进入保留区时，只暴露当前未满足阶段的工具，先保证 Patch，再保证 Test。
- SWE-bench runner 在运行时门禁之外再次检查最终 Git diff，空补丁不能标为 `completed`，并把门禁结果写入 JSON。
- coding prompt 改为 `Hypothesis → Invariants → Patch → Test → Diff review`，要求检查调用方、分支边界和共享状态。
- Docker evaluator 默认 `--network none`，并结合容器退出码、构建失败和 conftest 收集失败识别基础设施故障；超时也会形成可审计报告，而不是中断整批任务。
- 修正本次报告：Astropy 2 项标为不可评分；Sphinx 更正为 1 failed / 24 passed。
- 保留原始 `evaluation/report.json`，另由审计脚本生成 `evaluation/audited_report.json` 和 `analysis_audited/summary.json`，避免用人工结论覆盖原始评分证据。

## 尚未解决的能力上限

这些工程修复会减少空补丁、假完成和错误评分，但不会自动修复 6 个语义推理失败。盲目追加一次相同模型 self-review 已实测为 0/12 恢复，容器化命令环境在 3 个代表任务上也是 0/3。下一步应在相同 20 题上做受控 A/B：保持新门禁和环境一致，仅替换更强 coding model，并引入独立 reviewer；reviewer 输入应包含 issue、diff、变更函数上下文、调用方和真实测试输出，而不是仅有先前总结。

## 验收标准

- 工程可靠性：空补丁完成率为 0；所有 completed coding task 均有非空 diff 和零退出码验证；基础设施失败单独统计。
- 补丁质量：目标测试与维护测试均通过才计 resolved；出现任何维护回归必须拒绝候选。
- 评测可复现：镜像 digest、数据集版本、随机种子、模型版本、prompt 版本和完整工具 trace 均持久化。
