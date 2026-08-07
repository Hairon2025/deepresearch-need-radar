"""单平台 DeepResearch 工作流所使用的智能体集合。

本模块按照流水线职责拆分出多个 Agent：
- 规划（Planner）：拆解研究问题与维度
- 查询（Query）：生成检索关键词
- 采集（Collector）：拉取原始反馈数据
- 读取（Reader）：抽取证据卡片
- 聚类（Cluster）：将证据按主题分组
- 报告（Report）：综合输出日报

每个 Agent 都遵循 ``BaseAgent`` 抽象基类，既支持零 token 的本地 fixture 实现，
也支持调用大语言模型的在线实现，便于测试与生产环境切换。
"""
