from __future__ import annotations

# 抽象基类（ABC）与泛型支持，用于定义统一的 Agent 协议
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

# 输入类型与输出类型的类型变量，由子类在继承时具体化
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


class BaseAgent(ABC, Generic[InputT, OutputT]):
    """所有 Agent 的最小公共契约。

    一个 Agent 代表流水线中的一道职责，可以是调用大语言模型的智能体，
    也可以是完全基于规则或确定性工具的实现。
    """

    @property
    def name(self) -> str:
        # 默认使用类名作为 Agent 名称，便于日志和追踪
        return self.__class__.__name__

    @abstractmethod
    def run(self, input_data: InputT) -> OutputT:
        """执行该 Agent 对应的流水线职责，子类必须实现。"""
