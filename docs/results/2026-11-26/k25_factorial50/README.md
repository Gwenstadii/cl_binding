# K25-factorial50 完成归档

2026-11-27 05:35（北京时间）评测完成，2026-11-29离线验收通过。9000条完整记录，7800条新执行、1200条复用，每条件每句50次。主报告：[K25-factorial50-result](../../../K25-factorial50-result.md)。

- `protocol.json`：6个检查点、5组方法、两个窗口、固定增益、模型与输入SHA。
- `cases.json`：50个共享保存初态，800–819复用，820–849新增。
- `reuse_manifest.json`：1200条完整旧记录的来源与SHA，另7800条新回合已完成。
- `STARTED.json`：服务器后台主控启动凭据，不是完成证明。
- `launch_verification.json`：启动后8路运行、6模型门禁和新回合已实际产生的核验快照，不是最终验收。

服务器：`/home/lzx/cl_binding/.server/k25_factorial50_20261126_01`。
工作区入口：`scripts/k26/factorial50.py`和`launch_factorial50.sh`；对应副本部署为服务器`factorial50.py`与`launch.sh`。

`COMPLETE.json`、`summary.json`及`audit.json`已下载验收；本地保存9000条逐回合端点`endpoints.jsonl.gz`、配对得失、20/30初态分组统计、300个分片完成标记、60个工作进程完成标记及日志。`completion_manifest.json`锁定下载归档的439个文件；本README及原`.gitattributes`不在该清单内。439项SHA全部验证通过。

完整400步原始轨迹约429 MB，保留在上述服务器目录；本地`trajectory_manifest.json`锁定其字节数和SHA。`audit_factorial50.py`离线检查所有轨迹，复算几何、终态及保持计数，验证36万个动作块哈希和4000组窗口前缀；无新仿真或模型前向。本目录内的`K25-factorial50-result.md`是服务器自动表格快照，带解释、配置与结论的主文档在`docs/K25-factorial50-result.md`。
