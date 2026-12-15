# 交接 · 2026-12-15 · M3B-09 运行记录与恢复验收通过

[当前队列](../../STATUS.md) · [M3B-09 详规](../plans/M3B-09-run-lifecycle.md) · [M3B-09 审查](../reviews/2026-12-15-M3B-09.md) · [运行决策](../decisions/ADR-010-direct-chat-runs.md) · [文档移除看稿](../plans/M3A-08-document-removal.md)。

M3B-09 方案 B 已完成。本人在账号入口复制编号，库主凭登录名和编号新增，移除重加更换授权代次。问答在检索前登记 `trace_id`，成功才写入消息与证据，断流和回执丢失只按同号查询，不重跑模型。旧版客户端不会按新协议自动恢复。

## 复现与边界

按 [README](../../README.md) 在独立临时目录启动，登录 `alice` 新建库，授权 `bob` 编辑、`carol` 阅读。依次上传、阅读、同名失败、重试、问答、断流恢复、重启、撤权。`frontend-vue/tests/identity-browser.cjs` 与 `documents-browser.cjs` 可复验整条路径。SQLite、Chroma、队列、原件与浏览器真实运行，嵌入和生成使用固定替身。后端 931 项、前端 290 项、类型、构建和浏览器验收通过。未使用真实资料、付费模型或公网部署。

1. `AccountWorkspace.vue` 区分同页导航与受限复核。`LibraryDirectory.vue` 组织目录、处理记录和成员。`useLibraryDocuments.ts` 跟踪授权代次、请求取消和回执，`useLibraries.ts` 按问答选区核对版本变化。
2. `backend/api/library_documents.py` 核实身份与提交参数，`library_ingest.py` 确认同次操作，`ingest_service.py` 与 `publication.py` 在短事务内验证写权限与活动版本。`library_preview.py` 从核对过摘要的原件提取节选。
3. 迁移 `af90d54315b0` → `f30913dfad3e`，17 张业务表。单机旧任务无归属，单进程重启后账号未完成任务需要重新选文件。非空元数据禁止降级。恢复需同一时点的关系库、原件与向量副本。
4. 进入下一项前阅读 `backend/services/chat_service.py`、`backend/api/sse.py`、`backend/api/runs.py`、`backend/services/run_lookup.py` 和 `backend/repositories/runs.py`。对照真实会话、追踪号与库版本。M3B-10 先规划检索结果、实际上下文、来源策略和引用校验的差异，涉及可见界面必须先交 HTML 样稿。课程材料继续区分实测和模型替身。

## 当前边界

- `GET /api/v1/runs/{trace_id}` 只读返回追踪号、状态、阶段和会话号，不是完整回放面板。
- 断流表示未知，不表示提供商已停止。没有远程取消写接口。
- `清空`只取消本次问答选区，不删除文档。文档移除 V1 仍是离线样稿，未进入正式工程。
- 固定模型只证明协议、权限和保存一致性，不证明回答质量。未测 PostgreSQL 并发、真机、其他浏览器、付费模型、断电和多进程。
