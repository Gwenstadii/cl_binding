# K30-2 机制分析完成记录

主报告：[K30-2](../../../K30-2.md)。原K30条件修复方案已按用户要求搁置，本批不训练、不做门控、投影或残差缩放。

模型仅为LR→Front-1000及LF→Right-1000。`protocol.json`锁定原模型身份、源程序及初态SHA，`STARTED.json`为后台启动凭据。400条新400步回合只改变μ替换的等长40步窗口；320个模型／共同输入单元各执行7种30步响应消融，共2240个短程分叉。

服务器：`/home/lzx/cl_binding/.server/k30_2_mu_mechanism_20261129_01`。原始源轨迹保留在`k25_factorial50_20261126_01`。执行入口为仓库`scripts/k30/mechanism_mu.py`，与protocol中的program_sha256一致。

北京时间2026-11-29 15:32全部完成，已验收400条阶段轨迹、160组跨模型相同状态／噪声、2240个短程分叉及参数前后指纹。离线检查22720个动作块哈希，重算阶段、在险子集、短程进度与原始场恒等式；356个下载文件的SHA全部一致。

本地保存全部phase_*.jsonl.gz、probe_*.jsonl.gz和fields_*.npz原始响应。最终解释在主报告，summary.json是阶段计数，probe_summary.json是完整源层统计，probe_subgroups.json另列抓稳未首达子集，at_risk.json记录阶段首达分母。artifact_manifest.json锁定归档文件，本README及原.gitattributes不在清单内。原K30修复方案继续搁置。
