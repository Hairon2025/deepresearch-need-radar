from __future__ import annotations

# defaultdict 用于按主题（aspect）对证据进行分组
from collections import defaultdict

# 引入统一的 Agent 基类与所需的数据结构
from need_radar.agents.base import BaseAgent
from need_radar.schemas.result import ClusteringRequest, EvidenceRecord, TopicSummary


class ClusterAgent(BaseAgent[ClusteringRequest, list[TopicSummary]]):
    """零 token 的最小可行聚类器（MVP）。

    目前仅按 evidence card 中的 aspect 字段做归一化分组，
    后续可替换为基于真实 Embeddings 的相似度聚类策略。
    """

    def run(self, input_data: ClusteringRequest) -> list[TopicSummary]:
        # 建立 feedback_id -> 原始反馈的映射，便于后续追溯来源
        feedback_by_id = {item.id: item for item in input_data.feedback}
        # 按归一化后的 aspect 字段聚合证据记录
        grouped: dict[str, list[EvidenceRecord]] = defaultdict(list)

        for extraction in input_data.extractions:
            # 找到该抽取结果对应的原始反馈
            source = feedback_by_id.get(extraction.feedback_id)
            if source is None:
                # 找不到来源时跳过，避免产生孤儿证据
                continue
            for index, card in enumerate(extraction.evidence_cards, start=1):
                # 对 aspect 做标准化，便于统一聚合
                key = _normalize_aspect(card.aspect)
                grouped[key].append(
                    EvidenceRecord(
                        # 生成全局唯一的证据 id，便于后续追踪
                        evidence_id=f"{source.id}:ev:{index:03d}",
                        feedback_id=source.id,
                        model_name=source.model_name,
                        published_at=source.published_at,
                        source_url=source.source_url,
                        card=card,
                    )
                )

        # 按证据数量降序排序，证据越多的主题排得越靠前
        ordered = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
        return [
            TopicSummary(
                # 生成顺序编号的主题 id
                topic_id=f"topic_{index:03d}",
                # 将下划线形式的 aspect 转成可读的标题形式
                name=aspect.replace("_", " ").title(),
                evidence=evidence,
            )
            for index, (aspect, evidence) in enumerate(ordered, start=1)
        ]


def _normalize_aspect(aspect: str) -> str:
    """将 aspect 字段归一化：去空格、转小写、用下划线连接单词。"""
    return "_".join(aspect.strip().lower().replace("-", " ").split())
