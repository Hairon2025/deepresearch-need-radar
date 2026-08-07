# MVP 代码约束

## 基本规则

- 一个文件只对应一个清晰职责。
- 不提前创建尚未实现的 Agent。
- 优先使用 LangChain/LangGraph SDK，不自己实现 Agent 循环和模型 JSON 解析。
- 所有 Agent 输入输出使用 Pydantic Schema。
- Graph State 使用 TypedDict。
- CLI 只负责参数解析和调用主图。

## Agent

- 所有 Agent 继承薄 `BaseAgent`，只统一 `name` 和 `run()`。
- LLM Agent 通过 LangChain `create_agent` 和 `response_format` 返回结构化结果。
- Collector、Cluster 等 Agent 可以调用确定性工具，不强制使用 LLM。
- Agent 不保存文件，也不连接 LangGraph 的边。
- Reader 的 `evidence_quote` 必须是原文连续子串。

## LangGraph

- 项目只保留一个主图。
- 节点名使用动词加宾语，例如 `plan_research`、`collect_sources`。
- 节点只返回需要更新的 State 字段。
- 节点不原地修改 State。
- 模型调用、聚类和保存结果不得混在同一个节点。

## Token 与测试

- 默认运行上限为 3 条反馈。
- 自动测试禁止网络请求和真实模型调用。
- 测试使用 Fixture Agent 和人工标注数据。
- 真实模型运行必须由用户显式执行 CLI。
- 不在测试中下载 Embedding 模型。

## 配置和错误

- 模型、Base URL 和 API Key 统一从 Settings 获取。
- 批处理边界允许隔离单条失败，其他位置捕获具体异常。
- 不静默忽略结构化输出和证据校验错误。
- 运行结果必须记录来源链接和失败原因。

## 提交前检查

```bash
ruff format src tests
ruff check src tests
pytest
```

三项全部通过后才继续增加功能。
