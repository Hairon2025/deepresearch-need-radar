from __future__ import annotations

import json

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from need_radar.agents.base import BaseAgent
from need_radar.schemas.research import ResearchDimension, ResearchPlan, ResearchRequest

PLANNER_PROMPT_VERSION = "planner_v2"

PLANNER_SYSTEM_PROMPT = """
You are the Research Planner in a single-platform DeepResearch workflow for
AI creative-writing user feedback.

Your only task is to decompose the user's research question into 3 to 5
distinct research dimensions. Each dimension must be answerable using
first-hand user posts or comments from the selected platform.

Each dimension must:
1. Cover one distinct aspect of the main research question.
2. Use a stable lowercase snake_case dimension_id.
3. Include a concrete research_question that evidence can answer.
4. Include 2 to 5 observable evidence signals in evidence_to_find.
5. Be useful to a later Query Agent without containing search queries itself.

evidence_to_find may request observable feedback such as first-hand pain-point
descriptions, explicit feature requests, model comparisons, user workarounds,
or positive capability reports. It must not state that a finding already exists.

Do not generate search queries, answer the research question, invent user
findings, estimate prevalence or trends, recommend products, or claim that
evidence has already been collected.

The target model list is manually selected by the user. Preserve every
canonical name and alias exactly. Do not add, remove, rename, or infer models.
""".strip()

PLANNER_USER_PROMPT = """
Selected platform: {platform}
Main research question: {question}
Manually selected target models: {target_models}

Return only the structured research plan.
""".strip()


class FixturePlannerAgent(BaseAgent[ResearchRequest, ResearchPlan]):
    """Zero-token plan used by automated tests and explicit dry runs."""

    def run(self, input_data: ResearchRequest) -> ResearchPlan:
        return ResearchPlan(
            platform=input_data.platform,
            question=input_data.question,
            target_models=input_data.target_models,
            dimensions=[
                ResearchDimension(
                    dimension_id="instruction_following",
                    research_question=(
                        "What instruction-following problems occur during creative writing?"
                    ),
                    evidence_to_find=[
                        "first-hand reports of ignored writing constraints",
                        "prompting workarounds used to regain control",
                        "requests for stronger instruction control",
                    ],
                ),
                ResearchDimension(
                    dimension_id="long_form_consistency",
                    research_question=(
                        "What information or narrative state do models lose in long-form writing?"
                    ),
                    evidence_to_find=[
                        "forgotten character facts or relationships",
                        "lost worldbuilding or plot constraints",
                        "external memory and story-bible workarounds",
                    ],
                ),
                ResearchDimension(
                    dimension_id="creative_quality",
                    research_question=("How do users evaluate prose, dialogue, and originality?"),
                    evidence_to_find=[
                        "positive examples of creative-writing quality",
                        "complaints about generic or repetitive writing",
                        "comparisons with another model",
                    ],
                ),
            ],
        )


class ResearchPlannerAgent(BaseAgent[ResearchRequest, ResearchPlan]):
    """MiniMax-backed planner used by the default CLI path."""

    def __init__(self, model: BaseChatModel) -> None:
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", PLANNER_SYSTEM_PROMPT),
                ("human", PLANNER_USER_PROMPT),
            ]
        )
        self._chain = prompt | model.with_structured_output(ResearchPlan)

    def run(self, input_data: ResearchRequest) -> ResearchPlan:
        result = self._chain.invoke(
            {
                "platform": input_data.platform,
                "question": input_data.question,
                "target_models": json.dumps(
                    [model.model_dump(mode="json") for model in input_data.target_models],
                    ensure_ascii=False,
                ),
            }
        )
        parsed = result if isinstance(result, ResearchPlan) else ResearchPlan.model_validate(result)
        return self._bind_request(parsed, input_data)

    @staticmethod
    def _bind_request(plan: ResearchPlan, request: ResearchRequest) -> ResearchPlan:
        """Prevent model output from changing user-controlled research scope."""
        return plan.model_copy(
            update={
                "platform": request.platform,
                "question": request.question,
                "target_models": request.target_models,
            }
        )
