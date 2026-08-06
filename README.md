# DeepResearch Need Radar

面向 AI 创意写作场景的跨平台用户需求雷达。第一阶段使用人工整理的
50～100 条 Reddit、X、YouTube 真实反馈，验证以下离线链路：

```text
CSV → 需求证据抽取 → 证据校验 → 主题聚类 → 趋势统计 → 报告 → Critic
```

## 当前阶段

阶段一已实现需求证据抽取工作流：读取 CSV、调用 LangChain structured
output、校验证据原文、单条修复、保存 JSONL 和生成基础运行指标。模型接口
保持供应商无关；Embedding、聚类和平台 API 尚未接入。

## 输入数据

将人工收集的数据填写到 `data/raw/feedback.csv`。每行代表一条帖子或评论：

| 字段 | 含义 |
|---|---|
| `id` | 样本唯一标识 |
| `platform` | `reddit`、`x` 或 `youtube` |
| `model_name` | 反馈涉及的 AI 模型 |
| `published_at` | 原内容发布时间，ISO 8601 格式 |
| `title` | 帖子或视频标题，可为空 |
| `content` | 原始反馈正文 |
| `source_url` | 可访问的原始链接 |
| `engagement` | 点赞或综合互动数，可为空 |
| `manual_notes` | 人工备注，可为空 |

## 本地使用

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
need-radar validate-data
need-radar run --limit 1
need-radar evaluate
need-radar cluster
pytest
```

`run` 默认只处理一条反馈，防止误触发整批模型调用。运行前需要配置
`MODEL_NAME`，并安装所选模型供应商对应的 LangChain integration package。

阶段一运行产物：

```text
data/processed/model_evidence.jsonl
outputs/runs/<run_id>/failed_items.jsonl
outputs/runs/<run_id>/evaluation.json
outputs/runs/<run_id>/run_summary.json
```

## 阶段二：主题聚类

阶段一生成 `model_evidence.jsonl` 后，安装本地 Embedding 依赖并运行：

```bash
pip install -e '.[dev,embeddings]'
need-radar cluster
```

默认只聚类 `pain_point`、`feature_request` 和 `workaround`，避免正面评价和
总体评价干扰需求主题；使用本地 `BAAI/bge-m3` 和零成本的 aspect 主题名称。
首次运行会从 Hugging Face 下载模型权重。需要让聊天模型改写主题名称时再显式运行：

```bash
need-radar cluster --label-with-llm
```

阶段二产物：

```text
data/processed/evidence_index.jsonl
data/processed/topics.json
outputs/runs/stage2_<run_id>/stage2_summary.json
```

## 模块边界

- `schemas.py`：输入、需求证据、失败记录和工作流状态。
- `model.py`：LangChain 模型初始化接口。
- `agents.py`：Extractor Agent 和结构化输出调用。
- `validators.py`：引用原文和业务规则校验。
- `storage.py`：JSONL 与运行产物持久化。
- `evaluation.py`：阶段一基础离线指标。
- `workflow.py`：LangGraph 阶段一主执行图。
- `cli.py`：本地命令行入口。
