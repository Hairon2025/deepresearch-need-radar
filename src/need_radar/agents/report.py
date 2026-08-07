from __future__ import annotations

# LangChain Agent 工厂方法
from langchain.agents import create_agent

# 聊天模型抽象基类
from langchain_core.language_models.chat_models import BaseChatModel

# 引入 Agent 基类与日报相关数据结构
from need_radar.agents.base import BaseAgent
from need_radar.schemas.result import DailyReport, ReportRequest

# Report Agent 的提示词版本号
REPORT_PROMPT_VERSION = "report_v1"


class TemplateReportAgent(BaseAgent[ReportRequest, DailyReport]):
    """确定性的模板报告生成器，专用于测试和显式的 dry run。"""

    def run(self, input_data: ReportRequest) -> DailyReport:
        # 平台名首字母大写，用于标题展示
        platform_name = input_data.request.platform.capitalize()
        title = f"{platform_name} AI 创意写作用户反馈日报"
        # 逐行构造 Markdown 报告内容
        lines = [
            f"# {title}",
            "",
            f"- 报告日期：{input_data.request.report_date.isoformat()}",
            f"- 研究问题：{input_data.request.question}",
            f"- 分析样本：{input_data.feedback_count} 条",
            f"- 需求主题：{len(input_data.topics)} 个",
            "",
        ]
        # 当处于 fixture 模式时，明确告知读者数据来源
        if input_data.fixture_mode:
            lines.extend(["> 当前报告使用人工测试数据，不代表平台真实趋势。", ""])

        # 主题列表部分
        lines.extend(["## 主要主题", ""])
        if not input_data.topics:
            # 没有可用证据时的友好提示
            lines.extend(["当前样本没有提取出可用需求证据。", ""])
        for topic in input_data.topics:
            lines.extend([f"### {topic.name}", "", f"证据数量：{topic.size}", ""])
            # 每个主题最多展示 3 条代表性证据
            for item in topic.evidence[:3]:
                lines.append(
                    f"- “{item.card.evidence_quote}” — {item.model_name} "
                    f"([来源]({item.source_url}))"
                )
            lines.append("")

        # 研究范围与限制说明，避免读者过度推断
        lines.extend(["## 研究范围与限制", ""])
        lines.append("本报告只描述当前选择平台和当前样本中的用户反馈，不推断总体市场趋势。")
        if input_data.failed_items:
            # 提示失败项数量，便于追溯质量问题
            lines.append(f"有 {len(input_data.failed_items)} 条内容未通过证据校验。")
        return DailyReport(
            platform=input_data.request.platform,
            report_date=input_data.request.report_date,
            title=title,
            markdown="\n".join(lines).rstrip() + "\n",
        )


class ReportAgent(BaseAgent[ReportRequest, DailyReport]):
    """基于大语言模型综合产出有据可查的日报。"""

    def __init__(self, model: BaseChatModel) -> None:
        self._agent = create_agent(
            model=model,
            tools=[],
            system_prompt=(
                # 强调：只能使用提供的证据，且必须带原文引用与来源 URL
                # 禁止声称普遍性、趋势或因果关系
                # 在 fixture 模式下必须明确告知数据为人工合成
                # 最终以中文 Markdown 输出，保持简洁
                "You write one platform's daily DeepResearch report about AI creative writing. "
                "Use only the supplied topic evidence. Every substantive finding must include a "
                "verbatim quote and its source URL. Do not claim prevalence, trends, or causality. "
                "Clearly state that fixture data is synthetic when fixture_mode is true. Return "
                "concise Markdown in Chinese."
            ),
            response_format=DailyReport,
        )

    def run(self, input_data: ReportRequest) -> DailyReport:
        # 将整个请求序列化后传给模型
        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": input_data.model_dump_json()}]}
        )
        parsed = DailyReport.model_validate(result["structured_response"])
        # 强制使用请求中的平台与日期字段，避免模型覆写
        return parsed.model_copy(
            update={
                "platform": input_data.request.platform,
                "report_date": input_data.request.report_date,
            }
        )
