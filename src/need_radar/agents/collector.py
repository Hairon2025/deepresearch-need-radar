from __future__ import annotations

# Path 用于类型注解，标识 fixture 数据文件的路径
from pathlib import Path

# 引入 Agent 基类与相关数据结构
from need_radar.agents.base import BaseAgent
from need_radar.schemas.content import RawFeedback
from need_radar.schemas.research import CollectionRequest

# 从工具模块引入读取 fixture 数据的辅助函数
from need_radar.tools.fixture_collector import read_feedback_fixture


class FixtureCollectorAgent(BaseAgent[CollectionRequest, list[RawFeedback]]):
    """MVP 阶段的采集 Agent：使用本地 fixture 数据模拟单个平台 API。"""

    def __init__(self, fixture_path: Path) -> None:
        # 保存 fixture 文件路径，运行时会从该路径读取模拟反馈数据
        self._fixture_path = fixture_path

    def run(self, input_data: CollectionRequest) -> list[RawFeedback]:
        # 委托给 fixture 工具读取数据，
        # 并按研究计划中的平台与 limit 限制返回数量
        return read_feedback_fixture(
            self._fixture_path,
            platform=input_data.query_plan.platform,
            limit=input_data.limit,
        )
