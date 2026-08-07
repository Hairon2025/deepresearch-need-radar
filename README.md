# DeepResearch Need Radar

每天选择一个平台，研究 AI 创意写作相关用户反馈，并生成带原文引用和来源链接的日报。

## MVP 流程

```text
Research Planner
→ Query Agent
→ Fixture Collector
→ Reader Agent
→ Cluster Agent
→ Report Agent
```

- Planner、Query、Reader、Report 默认调用 `config.py` 中配置的 MiniMax。
- Collector 当前读取人工测试 CSV，只返回本次选择的平台。
- Reader 将同一批反馈一次提交给模型，减少调用次数。
- Cluster 当前按抽取出的需求维度归并，不调用模型、不下载 Embedding。
- Report 只接收主题和代表证据，不重复读取全部原文。

## 运行

运行前必须人工维护目标模型文件：

```toml
# config/target_models.toml
[[models]]
name = "MiniMax-M3"
aliases = ["MiniMax M3"]
```

可以添加多个 `[[models]]`。这里的目标模型是“被研究的模型”，与 `config.py` 中调用
Agent 的 MiniMax 配置是两个概念。Planner 不会自行发现或修改最新模型名单；配置文件
缺失、为空或名称/别名冲突时，命令会直接报错。

```bash
source .venv/bin/activate

# 零 Token：检查 Reddit 测试数据
need-radar validate --platform reddit --limit 3

# 零 Token：用人工标注结果跑通完整工作流
need-radar run --platform reddit --limit 3 --dry-run

# 零 Token：只查看 Planner 的结构化输出
need-radar plan --platform reddit --limit 3 --dry-run

# MiniMax：只调用 Planner 一次，便于单独评估 Prompt
need-radar plan --platform reddit --limit 3

# MiniMax：Planner、Query、Reader、Report 各调用一次
need-radar run --platform reddit --limit 3
```

可选平台：`reddit`、`youtube`、`x`。一次运行只处理其中一个平台。

## 输出

```text
outputs/reports/<platform>/<date>.md
outputs/runs/<run_id>/result.json
```

日报包含研究范围、主题、代表性原文、来源链接和数据限制。测试数据是人工模拟数据，
因此报告会明确标注不能代表平台真实趋势。

## 目录

```text
src/need_radar/
├── agents/       # Planner、Query、Collector、Reader、Cluster、Report
├── schemas/      # Agent 之间的数据契约
├── tools/        # 假数据读取、证据校验和结果保存
├── workflow.py   # 唯一 LangGraph 主图
├── model.py      # MiniMax/LangChain 模型初始化
├── config.py
└── cli.py
```

项目根目录的 `config/target_models.toml` 是当前研究模型名单的唯一来源。

架构说明见 [docs/architecture.md](docs/architecture.md)，代码约束见
[docs/coding_standards.md](docs/coding_standards.md)。逐模块开发与验收顺序见
[docs/module_optimization_plan.md](docs/module_optimization_plan.md)。

## 当前没有实现

- Reddit、YouTube、X 真实 API
- Embedding 语义聚类
- 历史趋势
- Research Critic
- 定时任务

这些能力只在当前 MVP 稳定后逐步增加。
