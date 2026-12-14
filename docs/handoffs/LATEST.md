# 交接 · 2026-12-14 · M3A-07 通过，08 文档 V1 待看稿

[当前队列](../../STATUS.md) · [07 详规](../plans/M3A-07-libraries.md) · [知识库 V1](../prototypes/DeepBlue-Brain-library-v1.html) · [审查与复验](../reviews/2026-12-14-M3A-07.md) · [ADR-009](../decisions/ADR-009-library-scope.md)。

## 下一步

所有者确认 [V5 工作区](../prototypes/DeepBlue-Brain-v5.html)、[登录 V1](../prototypes/DeepBlue-Brain-login-v1.html) 及知识库 V1。07.6 已按[正式入口复验](../reviews/2026-12-14-M3A-07-ui.md)交付。[文档 V1](../prototypes/DeepBlue-Brain-documents-v1.html) 处于[界面确认关卡](../plans/PROTOCOL.md#界面确认关卡)。`node docs/prototypes/check-documents.cjs` 八组离线验证通过，证据见 [08 详规](../plans/M3A-08-documents.md)。确认稿件与授权后从 08.2 账号任务红测开始，保留单机旧行的隔离。样稿没有调用账号上传服务。

正式入口 [App.vue](../../frontend-vue/src/App.vue) 与 [useIdentity.ts](../../frontend-vue/src/composables/useIdentity.ts) 核对模式、身份与退出状态。账号走 [AccountWorkspace.vue](../../frontend-vue/src/AccountWorkspace.vue) → [useLibraries.ts](../../frontend-vue/src/composables/useLibraries.ts) → [ReadingDesk.vue](../../frontend-vue/src/components/ReadingDesk.vue)。新建对话使用灯塔卷首。个人问答与库问答分别处理。中断只查原会话，未知 ID 仍需 M3B 历史列表。单机模式保留旧 `WorkspaceView.vue`。

## 从哪里读代码

1. 主应用 [main.py](../../backend/main.py) 根据 AUTH_ORIGIN 选择身份模式。已有账号却缺配置时不得匿名访问。登录模式暂时不启动旧摄入服务。开户命令与本机限制见 [README](../../README.md)。
2. [入口](../../backend/api/access.py) 核实身份和聊天归属。[库接口](../../backend/api/libraries.py) 只在账号模式挂载。[库服务](../../backend/services/libraries.py) 解析当前成员记录和已发布范围，角色改变保留成员 ID，移除重授生成新 ID。旧会话不能随重新加入恢复。
3. [聊天服务](../../backend/services/chat_service.py) 将范围送入[检索快照](../../backend/services/retrieval_snapshot.py)并在提交时写入会话与运行步骤。生成期间不持写锁。[流式协议](../../backend/api/sse.py) 在生成器清理后核对账号、聊天、当前授权和同一 trace_id。单实例内发送受限内容时移除返回 409，发送结束再重试。
4. 迁移版本 302abc10da25 → b391ce7a4d62 → c782ab91e405 → af90d54315b0，共 17 张业务表。仅验证隔离数据。旧资料仍保持原归属。真实迁移、线上环境与付费模型均未操作。

## 状态和复现

07.6 修复已推送至 `9a0e8a4`。后端 810、前端 Node 254、类型与构建、正式双账号浏览器、六组启动及原型适配验证通过。按 [README](../../README.md) 运行临时体验服务，再打开 `http://127.0.0.1:8765/`。`alice` 为示例库所有者，`bob` 初始无权。SQLite、Chroma、API 和 Vue 真实运行，嵌入、生成器与两份海洋资料为替身。单机可上传 PDF、DOCX、MD、TXT，账号入口暂不接收文件。不要接管单机任务或真实原件。

历史证据参见 [M2.5 审查](../reviews/2026-12-12-M2.5.md)、[版本发布决策](../decisions/ADR-007-document-publication.md)、[课程初稿](../course/DeepBlue-Brain-企业专业实务-初稿.docx)。报告继续区分本地替身、正式功能和未验证目标。
