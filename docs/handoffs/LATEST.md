# 交接 · 2026-12-15 · M3A-08 本地验收通过

[当前队列](../../STATUS.md) · [文档详规](../plans/M3A-08-documents.md) · [联合审查](../reviews/2026-12-15-M3A-08.md) · [版本发布](../decisions/ADR-007-document-publication.md) · [库授权](../decisions/ADR-009-library-scope.md)。

下一项为 [M3B-09 直接问答运行记录](../plans/M3B-09-run-lifecycle.md)，方案待确认。独立的[成员核验 V1](../prototypes/DeepBlue-Brain-member-confirmation-v1.html) 仅为离线样稿。正式成员仍用唯一登录名定位，按账号 ID 持有授权。新增核验交互按[项目约定](../../AGENTS.md)等所有者确认后同步实施前后端。已验收单元按授权由助手快进并推送 GitHub 主线。

## 复现与边界

按 [README](../../README.md) 在独立临时目录启动，登录 `alice` 新建库，授权 `bob` 编辑、`carol` 阅读。依次上传、阅读、同名失败、重试、问答、重启、撤权。`frontend-vue/tests/documents-browser.cjs` 可复验整条路径。SQLite、Chroma、队列、原件与浏览器真实运行，嵌入和生成使用固定替身。后端 839 项、前端 271 项、正式构建和浏览器验收通过。未使用真实资料、付费模型或公网部署。

1. `AccountWorkspace.vue` 区分同页导航与受限复核。`LibraryDirectory.vue` 组织目录、处理记录和成员。`useLibraryDocuments.ts` 跟踪授权代次、请求取消和回执，`useLibraries.ts` 按问答选区核对版本变化。
2. `backend/api/library_documents.py` 核实身份与提交参数，`library_ingest.py` 确认同次操作，`ingest_service.py` 与 `publication.py` 在短事务内验证写权限与活动版本。`library_preview.py` 从核对过摘要的原件提取节选。
3. 迁移 `af90d54315b0` → `f30913dfad3e`，17 张业务表。单机旧任务无归属，单进程重启后账号未完成任务需要重新选文件。非空元数据禁止降级。恢复需同一时点的关系库、原件与向量副本。
4. 进入 M3B 前阅读 `backend/services/chat_service.py`、`backend/api/sse.py` 和 `backend/repositories/runs.py`。对照真实会话、追踪号与库版本。保持 07 的身份检查与断流恢复。课程材料继续区分实测和模型替身。
