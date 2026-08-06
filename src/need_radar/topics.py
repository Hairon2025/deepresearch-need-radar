from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel

from need_radar.schemas import EvidenceRecord, TopicLabel

TOPIC_PROMPT_VERSION = "topic_namer_v1"

TOPIC_NAMER_SYSTEM_PROMPT = """
You name a cluster of grounded user-feedback evidence about AI creative writing.
Return a concise product-research theme name and a one-sentence description.
Describe only the shared meaning visible in the samples. Do not claim prevalence,
growth, causality, or product opportunity. Do not mention sample counts.
""".strip()


class TopicNamer(Protocol):
    def name_topic(self, records: Sequence[EvidenceRecord]) -> TopicLabel: ...


class AspectTopicNamer:
    """Zero-cost fallback that names a cluster from its most common aspect."""

    def name_topic(self, records: Sequence[EvidenceRecord]) -> TopicLabel:
        aspect_counts = Counter(record.card.aspect.strip() for record in records)
        aspect = aspect_counts.most_common(1)[0][0]
        readable_name = aspect.replace("_", " ").strip().title()
        return TopicLabel(
            name=readable_name,
            description=f"User feedback grouped around {aspect.strip().lower()}.",
        )


class LangChainTopicNamer:
    def __init__(self, model: BaseChatModel) -> None:
        self._agent = create_agent(
            model=model,
            tools=[],
            system_prompt=TOPIC_NAMER_SYSTEM_PROMPT,
            response_format=TopicLabel,
        )

    def name_topic(self, records: Sequence[EvidenceRecord]) -> TopicLabel:
        samples = "\n\n".join(
            (
                f"Sample {index}\n"
                f"aspect: {record.card.aspect}\n"
                f"type: {record.card.feedback_type}\n"
                f"scenario: {record.card.writing_scenario or ''}\n"
                f"pain point: {record.card.pain_point or ''}\n"
                f"user need: {record.card.user_need or ''}\n"
                f"quote: {record.card.evidence_quote}"
            )
            for index, record in enumerate(records[:5], start=1)
        )
        result = self._agent.invoke(
            {"messages": [{"role": "user", "content": f"Name this cluster:\n\n{samples}"}]}
        )
        structured = result.get("structured_response")
        if structured is None:
            raise ValueError("Topic namer returned no structured_response")
        if isinstance(structured, TopicLabel):
            return structured
        return TopicLabel.model_validate(structured)
