# Inference-Foundry

**Qwen27 两框架对比：[中文详解HTML](framework-maps/qwen27-ascend-20261028/request-flow/report.html)**（下载后直接打开）· [GitHub直接阅读版](framework-maps/qwen27-ascend-20261028/REQUEST_FLOW_COMPARISON.md)。新版将调度、图大小和算子记录解析为中文，含11章讲解、13阶段组件差异、1,344条请求与优化借鉴；不再把JSON当正文。

## 框架对比研究归档

| 归档 | 内容 | 状态 |
|---|---|---|
| [Qwen27 昇腾双框架地图](framework-maps/qwen27-ascend-20261028/README.md) | vLLM Ascend / SGLang Ascend：28 场景、原生 profiling 索引、机制与候选优化地图、诊断代码和公开数据 | 研究快照；完整机制验收待补证，非优化采用 |
| [沐曦 C550 DeepSeek-V4.1-Flash 2P1D](tasks/sglang-deepseek-v41flash-w4a8-metax-pd/README.md) | 镜像与容量选型、四档压测合同，先参数基线再框架优化 | 部署准备，实测基线待建立 |
