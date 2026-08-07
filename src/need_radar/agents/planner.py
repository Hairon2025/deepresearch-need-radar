from __future__ import annotations

# LangChain 提供的 Agent 工厂方法，用于构建结构化输出的 Agent
from langchain.agents import create_agent
# 聊天模型抽象基类，便于在不同模型之间替换
from langchain_core.language_models.chat_models import BaseChatModel

# 引入 Agent 基类与研究计划相关数据结构
from need_radar.agents.base import BaseAgent
from need_radar.schemas.research import ResearchDimension, ResearchPlan, ResearchRequest

# Planner Agent 的提示词版本号，用于追踪与回滚
PLANNER_PROMPT_VERSION = "planner_v1"


class FixturePlannerAgent(BaseAgent[ResearchRequest, ResearchPlan]):
    """零 token 的研究计划生成器，专为 fixture MVP 设计。"""

    def run(self, input_data: ResearchRequest) -> ResearchPlan:
        """根据请求构造固定结构的研究计划，覆盖三个常驻维度。"""
        return ResearchPlan(
            platform=input_data.platform,
            question=input_data.question,
            dimensions=[
                ResearchDimension(
                    name="creative_quality",
                    # 文采、情节、对话、立意等创作质量维度
                    description="Creativity, prose, dialogue, and idea quality.",
                ),
                ResearchDimension(
                    name="control_and_consistency",
                    # 指令遵循、记忆与长篇一致性等控制力维度
                    description="Instruction following, memory, and long-form consistency.",
                ),
                ResearchDimension(
                    name="workflow_and_workarounds",
                    # 用户工作流、重复提示、模型切换等使用习惯维度
                    description="User workflows, repeated prompting, and model switching.",
                ),
            ],
            # 时间范围：当前请求对应的日报日期
            time_scope=f"Daily report for {input_data.report_date.isoformat()}",
            # 停止条件：达到样本数量上限即停止采集
            stop_condition=f"Stop after at most {input_data.limit} relevant source items.",
        )


class ResearchPlannerAgent(BaseAgent[ResearchRequest, ResearchPlan]):
    """在线 LangChain 版规划器，仅在 CLI 显式传入 --live 时才会被构造。"""

    def __init__(self, model: BaseChatModel) -> None:
        # 使用 LangChain create_agent 构造结构化输出的 Agent
        self._agent = create_agent(
            model=model,
            tools=[],
            system_prompt=(
                # 限定 Agent 只负责规划研究维度，不允许凭空捏造发现
                "You plan a single-platform daily DeepResearch task about AI creative writing. "
                "Break the question into a small set of research dimensions. Do not invent findings."
            ),
            # 指定响应格式为 ResearchPlan，便于下游直接校验
            response_format=ResearchPlan,
        )

    def run(self, input_data: ResearchRequest) -> ResearchPlan:
        # 将请求序列化为 JSON 作为用户消息传入 Agent
        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": input_data.model_dump_json()}]}
        )
        # 校验并解析模型返回的结构化结果
        parsed = ResearchPlan.model_validate(result["structured_response"])
        # 强制使用输入的平台与研究问题，防止模型覆写关键字段
        return parsed.model_copy(
            update={"platform": input_data.platform, "question": input_data.question}
        )