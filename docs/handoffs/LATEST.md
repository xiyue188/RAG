# 交接 · 2026-12-16 · M4A 证据研究

[队列](../../STATUS.md) · [执行决策](../decisions/ADR-012-research-runs.md) · [验收台账](../reviews/2026-12-16-M4A.md) · [接口用法](../../README.md#证据研究接口)

M4A-15 至 17 基线 `7f5cb83`，工程代码 `347a93a`。登录后 `POST /api/v1/research`，按原追踪号读取、取消。补充条件传完整目标与父编号，保持原版本与成员代次。账号 API 已通过本地隔离验收。普通问答保持原样。[研究视图 V1](../prototypes/DeepBlue-Brain-research-v1.html) 待看稿，正式 Vue 未接入。

- 读 `rag/research/engine.py` 的执行循环、`policy.py` 的中文规则，再看 `backend/services/research_tools.py` 的 M3C 检索与同版锚点。研究两种模式都仅抽取原文，生成费用为零。
- 查 `backend/services/research.py` 的授权和调度、`backend/repositories/research.py` 的步骤占位、`backend/services/research_replay.py` 的中断回放。重启仅标记未知，回放不再执行工具。
- [三组评测](../eval/research.md)保留首次失败和同集修复结果，仍有 8 题未完成。复用既有虚拟环境、独立临时库和模型快照。独立工作并行，主线按差异复验集成路径。

下一项为 M4B-18 详规。抽取匹配、被引用、语义支持需要分别记录。未进行独立人工复标、付费生成、真实资料迁移或部署。
