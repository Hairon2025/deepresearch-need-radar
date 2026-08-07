# MVP 架构

## 定位

项目是单平台 DeepResearch 日报工具。用户每次选择 Reddit、YouTube 或 X 中的一个
平台，系统研究该平台的 AI 创意写作反馈并生成一份带来源链接的报告。

当前使用人工测试评论模拟平台 API。

目标模型由人工维护在 `config/target_models.toml`。系统不会让 Agent 判断哪些模型是
“最新模型”；一次研究可以包含多个人工指定的目标模型。

## 主流程

```mermaid
flowchart LR
    P["Planner"] --> Q["Query"]
    Q --> C["Collector"]
    C --> R["Reader"]
    R --> T["Cluster"]
    T --> O["Report"]
```

这是项目当前唯一的 LangGraph 主图。

## Agent 职责

| Agent | 当前实现 | 是否调用 MiniMax |
|---|---|---|
| Planner | 按人工目标模型拆解研究问题 | 默认是 |
| Query | 生成所选平台查询 | 默认是 |
| Collector | 从人工 CSV 返回所选平台数据 | 否 |
| Reader | 批量阅读并抽取需求证据 | 默认是 |
| Cluster | 按需求维度归并证据 | 否 |
| Report | 根据主题和证据生成日报 | 默认是 |

Agent 表示工作流角色，不代表每一步都必须使用 LLM。Collector 和 Cluster 调用确定性
工具，可以避免无意义的 Token 消耗。

## DeepResearch 特征

- 先规划，再查询和采集。
- Reader 只抽取有原文支持的证据。
- Report 根据证据综合结论，并保留来源链接。
- 一次运行只处理一个平台，不做跨平台混合推断。

后续可以在 Cluster 后加入覆盖检查。如果证据不足，则回到 Query 生成补充查询；MVP
暂时只执行一轮。

## 模块关系

```text
CLI → LangGraph Workflow → Agents → Tools
                         ↘ Schemas ↙
```

- `agents/`：六个研究环节。
- `schemas/`：环节之间传递的数据。
- `tools/`：CSV、证据校验和持久化。
- `workflow.py`：节点顺序，不包含 Agent 内部逻辑。

## Token 边界

- 默认最多处理 3 条反馈。
- Planner、Query、Reader、Report 各调用一次。
- Reader 一次批量处理本次反馈，不按评论逐条调用。
- Cluster 不调用聊天模型。
- `--dry-run` 和全部自动测试不调用任何模型。
- 模型输出校验失败时不进行无限重试。

## 后续顺序

1. 用真实 MiniMax 跑通少量 Reddit 测试数据。
2. 接入 Reddit API，替换 Fixture Collector。
3. 用 LangChain Embeddings 替换当前简单聚类。
4. 数据稳定后增加历史趋势和 Critic。
5. 最后增加每日调度。
