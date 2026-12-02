# K32 完整证据

状态：实验、独立重算和本地归档SHA验收全部完成。主报告：[K32.md](../../../K32.md)。

固定LF→Right-1000，50个历史校准初态、750个来源×阶段响应库、7500个完整Euler输入；20个新初态的四条件×三指令×400步，共240条完整闭环。两个共享线性算子共2080参数，只做闭式拟合，策略权重冻结。

主要结论：仅旧任务拟合恢复11/20旧句成组G，但新Right G/E/T均为0；联合保持的Right G/E/T=20/16/16，旧句成组G仍0。兼顾门槛未过，没有自动扩展实验。

- `protocol.json`、`calibration_cases.json`、`pilot_cases.json`：启动前设置、模型完整身份、历史分组与新初态。
- `fit.json`、`FIT_COMPLETE.json`、`branch_errors.json`：选模、历史评估与共同／条件项重建误差。
- `posthoc_tradeoff.json`：原实验后新增的只读分析，固定原算子比较拟合／开发／历史评估误差及响应层支路交换；不属于原196文件归档，不是新增物理回合。
- `summary.json`、`paired_uncertainty.json`：完整逐句、成组与逐初态新任务得失；bootstrap只反映固定模型下的状态不确定性。
- `pilot_*.jsonl.gz`及完成标记：全部240条完整400步轨迹。
- `calibration_*.npz`及完成标记：50份完整响应数组，包含所有7500个输入的50×32场。npz不随Git提交，已下载并保留服务器原件。
- `map_old_only.json`、`map_joint.json`：拟合算子系数，仅本地／服务器保留，不提交模型权重。
- `audit.json`、`artifact_manifest.json`、`download_verification.json`：独立验收与196文件逐项大小／SHA核对。
- `k32_results.png/.svg`：主结果图；部署源码副本及日志在原始归档中。

服务器：`/home/lzx/cl_binding/.server/k32_learnable_compensation_20261130_01`。

归档：同级`k32_learnable_compensation_20261130_01_evidence.tar.gz`，174,754,311字节；SHA256：`d8ec6d9c3b183a54774691600a9a443c21f532b89dc48a12637be48a8dd78d2c`。
