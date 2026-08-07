from __future__ import annotations

# LangChain Agent 工厂方法
from langchain.agents import create_agent

# 聊天模型抽象基类
from langchain_core.language_models.chat_models import BaseChatModel

# 引入 Agent 基类与查询计划相关数据结构
from need_radar.agents.base import BaseAgent
from need_radar.schemas.research import QueryPlan, ResearchPlan

# Query Agent 的提示词版本号
QUERY_PROMPT_VERSION = "query_v1"

# 各平台的预置检索词表（fixture 模式使用）
# 实际项目可根据平台 API 检索语法动态扩展
PLATFORM_QUERIES = {
    "reddit": [
        '"creative writing" AI model feedback',
        '"story writing" model review',
        '"roleplay" model instruction following',
        '"novel writing" AI model experience',
    ],
    "youtube": [
        "AI creative writing model review",
        "AI story writing comparison",
        "AI roleplay model test",
    ],
    "x": [
        '"AI writing" model feedback',
        '"creative writing" LLM',
        '"story writing" AI model',
    ],
}


class FixtureQueryAgent(BaseAgent[ResearchPlan, QueryPlan]):
    """零 token 的查询生成器：从预置词表中按平台取检索词。"""

    def run(self, input_data: ResearchPlan) -> QueryPlan:
        return QueryPlan(
            platform=input_data.platform,
            queries=PLATFORM_QUERIES[input_data.platform],
        )


class QueryAgent(BaseAgent[ResearchPlan, QueryPlan]):
    """在线多语言查询生成器：仅服务于单个选定平台。"""

    def __init__(self, model: BaseChatModel) -> None:
        self._agent = create_agent(
            model=model,
            tools=[],
            system_prompt=(
                # 强调只针对单个平台生成查询，避免混入其他平台数据或结论
                "Generate concise search queries for the single platform in the research plan. "
                "Use that platform's natural vocabulary. Do not mix platforms or report findings."
            ),
            # 指定响应格式为 QueryPlan
            response_format=QueryPlan,
        )

    def run(self, input_data: ResearchPlan) -> QueryPlan:
        # 将研究计划序列化为 JSON 传入 Agent
        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": input_data.model_dump_json()}]}
        )
        parsed = QueryPlan.model_validate(result["structured_response"])
        # 强制保留请求中的平台字段
        return parsed.model_copy(update={"platform": input_data.platform})
