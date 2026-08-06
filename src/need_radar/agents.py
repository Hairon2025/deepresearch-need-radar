from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel

from need_radar.schemas import ExtractionResult, RawFeedback

PROMPT_VERSION = "extractor_v1"

EXTRACTOR_SYSTEM_PROMPT = """
You extract grounded user feedback about AI creative writing.

Scope includes fiction, scripts, roleplay, character writing, worldbuilding,
dialogue, prose style, poetry, creative copy, and revision workflows.

Rules:
1. Return zero, one, or multiple evidence cards for a single source item.
2. Only include claims directly stated or strongly supported by the source.
3. A user opinion is evidence of that user's experience, not an objective model verdict.
4. A user need may be summarized from an explicit pain point, but must not exceed it.
5. evidence_quote must be a short, continuous, verbatim substring of content.
6. Never translate, correct grammar, join non-contiguous spans, or invent a quote.
7. If the content is unrelated or contains no usable creative-writing feedback,
   set is_relevant=false and return an empty evidence_cards list.
""".strip()


class Extractor(Protocol):
    def extract(
        self,
        feedback: RawFeedback,
        repair_issues: Sequence[str] | None = None,
    ) -> ExtractionResult: ...


class LangChainEvidenceExtractor:
    def __init__(self, model: BaseChatModel) -> None:
        self._agent = create_agent(
            model=model,
            tools=[],
            system_prompt=EXTRACTOR_SYSTEM_PROMPT,
            response_format=ExtractionResult,
        )

    def extract(
        self,
        feedback: RawFeedback,
        repair_issues: Sequence[str] | None = None,
    ) -> ExtractionResult:
        prompt = self._build_prompt(feedback, repair_issues)
        result = self._agent.invoke({"messages": [{"role": "user", "content": prompt}]})
        structured = result.get("structured_response")
        if structured is None:
            raise ValueError("Extractor returned no structured_response")
        if isinstance(structured, ExtractionResult):
            return structured
        return ExtractionResult.model_validate(structured)

    @staticmethod
    def _build_prompt(
        feedback: RawFeedback,
        repair_issues: Sequence[str] | None,
    ) -> str:
        repair = ""
        if repair_issues:
            formatted = "\n".join(f"- {issue}" for issue in repair_issues)
            repair = (
                "\nThe previous extraction failed deterministic validation. "
                "Return a corrected full result.\nValidation issues:\n"
                f"{formatted}\n"
            )

        return (
            "Analyze this single source item.\n"
            f"feedback_id: {feedback.id}\n"
            f"platform: {feedback.platform}\n"
            f"model_name: {feedback.model_name}\n"
            f"title: {feedback.title or ''}\n"
            f"parent_context: {feedback.parent_context or ''}\n"
            f"content:\n{feedback.content}\n"
            f"{repair}"
        )
