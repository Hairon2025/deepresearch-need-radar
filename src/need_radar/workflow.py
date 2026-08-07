from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from need_radar.agents.base import BaseAgent
from need_radar.config import Settings
from need_radar.schemas.content import RawFeedback
from need_radar.schemas.evidence import ReaderRequest, ReaderResult
from need_radar.schemas.research import (
    CollectionRequest,
    QueryPlan,
    ResearchPlan,
    ResearchRequest,
)
from need_radar.schemas.result import (
    ClusteringRequest,
    DailyReport,
    ReportRequest,
    TopicSummary,
)
from need_radar.schemas.state import ResearchState
from need_radar.tools.storage import save_research_run


def build_research_graph(
    *,
    planner: BaseAgent[ResearchRequest, ResearchPlan],
    query_agent: BaseAgent[ResearchPlan, QueryPlan],
    collector: BaseAgent[CollectionRequest, list[RawFeedback]],
    reader: BaseAgent[ReaderRequest, ReaderResult],
    clusterer: BaseAgent[ClusteringRequest, list[TopicSummary]],
    reporter: BaseAgent[ReportRequest, DailyReport],
    settings: Settings,
):
    def plan_research(state: ResearchState) -> ResearchState:
        return {"plan": planner.run(state["request"])}

    def generate_queries(state: ResearchState) -> ResearchState:
        return {"query_plan": query_agent.run(state["plan"])}

    def collect_sources(state: ResearchState) -> ResearchState:
        request = CollectionRequest(
            query_plan=state["query_plan"],
            limit=state["request"].sample_limit,
        )
        feedback = collector.run(request)
        if not feedback:
            raise ValueError(f"No fixture data found for {state['request'].platform}")
        return {"feedback": feedback}

    def read_sources(state: ResearchState) -> ResearchState:
        return {"reader_result": reader.run(ReaderRequest(feedback=state["feedback"]))}

    def cluster_evidence(state: ResearchState) -> ResearchState:
        request = ClusteringRequest(
            feedback=state["feedback"],
            extractions=state["reader_result"].extractions,
        )
        return {"topics": clusterer.run(request)}

    def write_report(state: ResearchState) -> ResearchState:
        request = ReportRequest(
            request=state["request"],
            plan=state["plan"],
            query_plan=state["query_plan"],
            feedback_count=len(state["feedback"]),
            topics=state["topics"],
            failed_items=state["reader_result"].failed_items,
            fixture_mode=state["fixture_mode"],
        )
        return {"report": reporter.run(request)}

    def persist_report(state: ResearchState) -> ResearchState:
        return {"output_paths": save_research_run(state, settings)}

    graph = StateGraph(ResearchState)
    graph.add_node("plan_research", plan_research)
    graph.add_node("generate_queries", generate_queries)
    graph.add_node("collect_sources", collect_sources)
    graph.add_node("read_sources", read_sources)
    graph.add_node("cluster_evidence", cluster_evidence)
    graph.add_node("write_report", write_report)
    graph.add_node("persist_report", persist_report)
    graph.add_edge(START, "plan_research")
    graph.add_edge("plan_research", "generate_queries")
    graph.add_edge("generate_queries", "collect_sources")
    graph.add_edge("collect_sources", "read_sources")
    graph.add_edge("read_sources", "cluster_evidence")
    graph.add_edge("cluster_evidence", "write_report")
    graph.add_edge("write_report", "persist_report")
    graph.add_edge("persist_report", END)
    return graph.compile()
