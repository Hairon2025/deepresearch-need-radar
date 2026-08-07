from __future__ import annotations

# 用于解析 gold 标准 JSONL 文件
import json

# 用于按 feedback_id 聚合证据卡片
from collections import defaultdict

# Path 类型注解
from pathlib import Path

# LangChain Agent 工厂方法
from langchain.agents import create_agent

# 聊天模型抽象基类
from langchain_core.language_models.chat_models import BaseChatModel

# 引入 Agent 基类与读取阶段相关数据结构
from need_radar.agents.base import BaseAgent
from need_radar.schemas.evidence import (
    EvidenceCard,
    ExtractionResult,
    FailedItem,
    ReaderRequest,
    ReaderResult,
)

# 工具方法：校验抽取结果是否与原始内容一致
from need_radar.tools.evidence import validate_extraction

# Reader Agent 的提示词版本号
READER_PROMPT_VERSION = "reader_v1"


class FixtureReaderAgent(BaseAgent[ReaderRequest, ReaderResult]):
    """使用人工标注的 fixture 数据，无需调用模型即可完成抽取。"""

    def __init__(self, gold_path: Path) -> None:
        # gold 标准文件路径（每行一个 JSON 对象）
        self._gold_path = gold_path

    def run(self, input_data: ReaderRequest) -> ReaderResult:
        # 按 feedback_id 分组读取所有 gold 证据卡片
        grouped: dict[str, list[EvidenceCard]] = defaultdict(list)
        for line in self._gold_path.read_text(encoding="utf-8").splitlines():
            if not line:
                # 跳过空行
                continue
            payload = json.loads(line)
            grouped[payload["feedback_id"]].append(EvidenceCard.model_validate(payload))

        # 遍历每条反馈，组装抽取结果并做合规校验
        extractions: list[ExtractionResult] = []
        failures: list[FailedItem] = []
        for feedback in input_data.feedback:
            cards = grouped.get(feedback.id, [])
            result = ExtractionResult(
                feedback_id=feedback.id,
                # 是否有 gold 证据用于判断相关性
                is_relevant=bool(cards),
                relevance_reason="Human-annotated fixture evidence"
                if cards
                else "No fixture evidence",
                evidence_cards=cards,
            )
            issues = validate_extraction(feedback, result)
            if issues:
                # 校验失败时记录失败项
                failures.append(FailedItem(feedback_id=feedback.id, reason="; ".join(issues)))
            else:
                # 通过校验则加入有效结果
                extractions.append(result)
        return ReaderResult(extractions=extractions, failed_items=failures)


class ReaderAgent(BaseAgent[ReaderRequest, ReaderResult]):
    """读取一个小批次，并通过一次大模型调用抽取有据可查的证据。"""

    def __init__(self, model: BaseChatModel) -> None:
        self._agent = create_agent(
            model=model,
            tools=[],
            system_prompt=(
                # 系统提示词：明确 Reader 在工作流中的职责与边界
                "You are the reader in a single-platform DeepResearch workflow. Read every source "
                "item and extract grounded feedback about AI creative writing. Return one "
                "ExtractionResult per feedback_id. evidence_quote must be a short, continuous, "
                "verbatim substring of that item's content. A user opinion is evidence only of "
                "that user's experience. Use failed_items only when an item cannot be processed."
            ),
            response_format=ReaderResult,
        )

    def run(self, input_data: ReaderRequest) -> ReaderResult:
        # 仅向模型暴露必要的字段，避免泄露内部数据
        sources = [
            {
                "feedback_id": item.id,
                "model_name": item.model_name,
                "title": item.title,
                "parent_context": item.parent_context,
                "content": item.content,
                "source_url": str(item.source_url),
            }
            for item in input_data.feedback
        ]
        result = self._agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Read this source batch:\n"
                        + json.dumps(sources, ensure_ascii=False),
                    }
                ]
            }
        )
        # 校验模型结构化响应
        parsed = ReaderResult.model_validate(result["structured_response"])
        source_by_id = {item.id: item for item in input_data.feedback}
        valid: list[ExtractionResult] = []
        failures = list(parsed.failed_items)
        # 记录模型返回了哪些 feedback_id，便于后续补齐缺失项
        returned_ids: set[str] = set()

        for extraction in parsed.extractions:
            returned_ids.add(extraction.feedback_id)
            source = source_by_id.get(extraction.feedback_id)
            if source is None:
                # 模型返回了未知的 feedback_id，记录为失败项
                failures.append(
                    FailedItem(
                        feedback_id=extraction.feedback_id,
                        reason="Reader returned an unknown feedback_id",
                    )
                )
                continue
            issues = validate_extraction(source, extraction)
            if issues:
                # 抽取不符合校验规则时记为失败
                failures.append(
                    FailedItem(feedback_id=extraction.feedback_id, reason="; ".join(issues))
                )
            else:
                valid.append(extraction)

        # 模型未覆盖的反馈也作为失败项记录，方便人工排查
        for missing_id in source_by_id.keys() - returned_ids:
            failures.append(FailedItem(feedback_id=missing_id, reason="Reader returned no result"))
        return ReaderResult(extractions=valid, failed_items=failures)
