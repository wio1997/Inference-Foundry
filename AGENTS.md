# 当前分支范围

本分支 `sglang-deepseek-v41flash-w4a8-910b-pd` 维护 SGLang DeepSeek-V4.1 W4A8 / 910B PD。

- 新的 vLLM 源码改动、部署、测量及 profile 写入 `vllm-deepseek-v41flash-w4a8-910b-pd`，跨框架比较使用明确 commit/证据链接。
- 继承的跨框架源码和组件为固定历史背景，保持原始来源与验收边界；不通过改名将其视作本框架结果。
- 固定模型与镜像、实际硬件、负载、原始输出/校验链应随结论留证。公开副本不得包含凭据、真实服务器地址或私有路径。
- 离线档案检查：`python3 scripts/validate_deployment_evidence.py`、`python3 scripts/validate_components.py`。离线通过不代表完整服务、模型质量或性能通过。

## 后续适配和性能提交

- 按 [优化记录模板](docs/053-optimization-record-template.md) 写清楚改动、计时边界、前后实测值、验收和源证据。每个性能值给单位并绑定实际负载。初测、失败和复现待确认的状态随轮次记录。
- 新结果改变适配链、步长或验收判断时，更新 [适配与优化路线](docs/052-adaptation-optimization-roadmap.md) 的相应条目。有新的正式成对成绩时，同步更新 [README](README.md) 的日期、对应档位及证据入口。
- 原始轮次证据是指标权威来源。源码、配置、启动参数和原始计时使用可访问的相对链接或固定提交指针。跨框架的原始部署和测量仍按分支分工维护。
