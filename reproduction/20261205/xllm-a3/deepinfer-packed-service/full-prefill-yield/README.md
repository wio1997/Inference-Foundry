# DeepInfer 910C 单机完整 Prefill 预算对照

原 4096-token 候选同时缩短 Prefill chunk 并在混跑后让出一轮 Decode。此前同机冷 64K 复验的吞吐低于对照。本候选把混跑预算设为原有的 8192 tokens，保留同步让出一轮 Decode 的行为。原生四 rank CPU/Gloo 夹具覆盖无活动 Decode、单 rank 活动及全组活动。 [既有 4096 对照](../mixed-prefill-budget/deepinfer-4096-recovered-pair-64k.json) · [原生验证](native-build-evidence.json)

构建复用同一 Linux ARM64 镜像中已缓存的原生扩展构建目录。将 `original.sha256` 对应的三份未修改源码按清单相对路径放入构建目录的 `original/` 后，运行 `build_native_mixed_prefill_budget.sh PREVIOUS_BUILD STAGE`。脚本检查源码清单，重编扩展并执行四 rank 验证。随后将扩展、配置、环境模块、退出码和摘要放入整模目录的 `bundle/`，生成供启动脚本检查的文件清单。

整模入口 `run_full_prefill_yield_128k.sh` 的最后一个参数为 8192 或 0，分别启用和关闭候选。两组固定 131072 输入、1024 输出、C16、四提案、CP4、EP16、每组 8192-token 上限、同一镜像与同一扩展。固定答案在性能测量后执行。当前阶段回执只确认原生调度行为。
