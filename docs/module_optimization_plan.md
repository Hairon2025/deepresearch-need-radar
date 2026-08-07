# 模块优化实施计划

## 1. 最终目标

用户每天选择一个平台和研究问题，系统按照 DeepResearch 流程生成一份带原文和来源
链接的研究报告。

第一优先平台是 Reddit。YouTube 和 X 只保留统一接口，等 Reddit 跑通后再接入。

最终报告应包含：

- 研究问题和实际使用的查询；
- 当天收集的帖子、评论和失败数量；
- 主要用户反馈主题；
- 每个主题的代表原文和链接；
- 有历史数据后的新增、上升需求；
- 有证据支持的产品机会和待验证假设；
- Critic 发现的证据不足与冲突。

## 2. 最终工作流

```mermaid
flowchart LR
    A["Research Request"] --> B["Planner"]
    B --> C["Query"]
    C --> D["Collector"]
    D --> E["Reader"]
    E --> F["Cluster"]
    F --> G["Coverage Check"]
    G -->|"证据不足且未超预算"| C
    G -->|"证据足够或达到预算"| H["Trend / Opportunity"]
    H --> I["Report"]
    I --> J["Critic"]
    J --> K["Final Report"]
```

当前先运行一轮，不立即实现补充查询、趋势和 Critic。

## 3. 当前代码状态

| 模块 | 当前实现 | 主要差距 |
|---|---|---|
| Planner | v2 结构化研究维度 + 人工目标模型 | 等待一次 MiniMax 实际输出验收；缓存后置 |
| Query | MiniMax 生成查询 | 查询不影响假数据采集 |
| Collector | 按平台读取 CSV | 没有真实搜索、增量和去重 |
| Reader | MiniMax 批量抽取并校验原文 | 没有修复和准确率评测 |
| Cluster | 按 `aspect` 分组 | 不是 Embedding 语义聚类 |
| Report | MiniMax 生成 Markdown | 没有确定性引用检查 |
| Storage | Markdown + JSON | 没有跨天历史 |
| Coverage / Trend / Critic | 未实现 | 当前图只执行一轮 |

## 4. 开发原则

1. 一次只优化一个模块，通过验收后再进入下一个。
2. 一次运行只处理一个平台。
3. 自动测试、`validate` 和 `--dry-run` 必须零 Token、零外部 API。
4. 每个模块先用 Fixture/Fake 测试，再显式运行最多 3 条真实数据。
5. Agent 使用 Pydantic 输入输出，LangGraph 只负责编排。
6. 优先使用 LangChain/LangGraph SDK，不自己实现 Agent 循环和 JSON 解析。
7. 每条结论必须能追溯到 `feedback_id`、原文和 `source_url`。

## 5. 模块顺序

### M0：公共契约收口（取消独立阶段）

公共 Schema 不再单独集中重构，而是跟随当前模块做最小必要调整，避免一次修改全部模块。

Planner 本轮只调整 ResearchRequest、ResearchDimension 和 ResearchPlan；其他 Schema 保持
不变。运行 metadata 会在对应运行与监控模块中补充。

验收：当前模块的 Schema、完整 dry-run、Ruff 和 pytest 同时通过。

### M1：Research Planner Agent（代码完成，等待真实输出验收）

目标：将每日研究问题拆成明确、有限、可被用户证据回答的研究维度。

ResearchPlan 输出研究维度和需要寻找的证据；样本数、日期和查询轮数保留在
ResearchRequest，由用户和 CLI 决定，不交给模型。

目标模型只从 `config/target_models.toml` 读取。Planner 必须原样保留人工填写的名称和
别名，不能自行搜索、添加或改名；配置文件缺失或无有效模型时运行失败。

验收：

- 不生成用户反馈结论；
- 平台和问题不能被模型修改；
- 限制研究维度数量；
- 真实测试最多调用 MiniMax 一次。

### M2：Query Agent

目标：根据 Planner 的每个研究维度生成适合所选平台的查询。

验收：

- 查询标注研究维度和优先级；
- 不出现其他平台的查询语法；
- 重复查询被去除；
- Fixture Collector 的返回结果会随查询变化；
- 每轮最多调用 MiniMax 一次。

### M3：Collector Agent

目标：先建立稳定采集接口，再把 Fixture Collector 替换为 Reddit Collector。

Fixture 阶段支持查询匹配、平台、时间范围、limit、重复数据和空结果测试。Reddit 阶段
支持搜索、分页、帖子与评论上下文、增量游标、限流和去重。

验收：

- Collector 不调用聊天模型；
- Fixture 和 Reddit Collector 输出相同 RawFeedback Schema；
- 更换 Collector 不修改后续模块；
- 重复内容不会被重复处理。

### M4：Reader Agent 与需求证据

目标：稳定地把正文和评论转换为可追溯 EvidenceCard。

工作重点：相关性、使用场景、痛点、需求、替代方案、情绪、强度和原文证据；按帖子
线程组批，失败时只修复失败项一次。

验收：

- `evidence_quote` 原文匹配率为 100%；
- 错误 ID、重复证据和遗漏都有失败记录；
- 不合格证据不得进入 Cluster；
- 默认真实测试使用 3 条数据和一次批量 Reader 调用。

### M5：Cluster Agent

目标：将语义相似但表达不同的证据归并为需求主题。

实施：先保留 `aspect` 分组作为基线；测试使用 Fake Embeddings；真实运行再接 LangChain
Embeddings 和 BGE。小规模阶段不使用向量数据库。

验收：

- 同义反馈可以合并，明显不同的问题不会误合并；
- 聚类阈值来自配置且结果可复现；
- 每个主题保留 evidence ID、原文和链接；
- Cluster 不消耗聊天模型 Token。

### M6：Snapshot Report Agent

目标：在没有历史趋势前，先稳定生成当日单平台快照报告。

验收：

- 关键发现至少有一条原文和链接；
- 不声称尚未计算的趋势、普遍性或因果关系；
- Fixture 报告明确标注人工测试数据；
- 通过确定性代码检查报告链接；
- 同日重复运行不会静默覆盖旧报告。

### M7：Coverage Check 与补充查询

目标：从单轮流水线升级为受预算控制的 DeepResearch。

Coverage Check 判断 Planner 各研究维度是否有足够证据；存在缺口时回到 Query 生成补充
查询。

验收：默认最多两轮；没有新证据时停止；达到样本或模型调用预算时停止；测试覆盖
“直接结束”和“补充查询”两条路由。

### M8：Research Critic Agent

目标：检查报告的 claim-evidence 对齐、引用一致性、单样本泛化、因果误判和证据冲突。

验收：输出结构化问题列表；高风险结论被删除或降级为待验证假设；Critic 最多调用
一次模型；URL 再经过确定性校验。

### M9：历史、趋势与机会

目标：真实每日运行后识别新增和上升需求，并输出产品机会候选。

此阶段才加入 SQLite，因为需要保存增量游标、历史证据、稳定主题 ID、每日主题指标和
历史报告。趋势比较今天与过去 7 天、当前 7 天与之前 7 天。

验收：

- 历史不足时输出“证据不足”；
- 单一热门帖子不能被误判为跨用户趋势；
- 趋势可以回到每日主题和原始证据；
- 机会输出目标用户、场景、证据和待验证假设；
- 低证据主题不能得到高置信度机会。

### M10：每日调度与监控

目标：每天自动运行 Reddit 研究，并保存完整运行记录。

验收：记录节点状态、耗时、模型调用数和 Token；失败任务不输出伪完整报告；同一天
重复执行不重复采集；支持手工重新运行指定日期。

## 6. Token 和 API 预算

| 模块 | 默认调用 | 控制方式 |
|---|---:|---|
| Planner | 1 | 当前每次调用一次；缓存作为后续成本优化 |
| Query | 每轮 1 | 最多两轮、限制查询数 |
| Collector | 0 | 只调用平台 API |
| Reader | 每批 1 | 按线程组批、先限制 3 条 |
| Cluster | 0 | 本地 Embedding/算法 |
| Coverage | 0 或 1 | 规则优先 |
| Report | 1 | 只发送主题和代表证据 |
| Critic | 1 | 只检查最终报告一次 |

真实模型测试必须由用户显式执行。扩大数据量前，先记录上一轮输入/输出 Token、失败率
和报告质量。模型失败不得无限重试。

## 7. 每个模块的执行方式

1. 确认本模块输入、输出和本轮不做的内容。
2. 编写零 Token Fixture/Fake 测试。
3. 只修改当前模块及必要 Schema。
4. 运行 Ruff、pytest 和完整 dry-run。
5. 展示模块输出，由用户检查。
6. 用户确认后，再运行最多 3 条数据的真实 MiniMax/API 测试。
7. 通过验收后进入下一个模块。

## 8. 当前下一步

当前先检查 `need-radar plan --dry-run` 的 ResearchPlan。用户确认结构后，可以显式运行
一次 `need-radar plan` 验证 MiniMax 输出；通过后再进入 **M2 Query Agent**。
