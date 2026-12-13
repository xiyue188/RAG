# 交接 · 2026-12-13 · M3A-06 正式登录已联测

[当前队列](../../STATUS.md) · [身份详规](../plans/M3A-06-identity.md) · [登录 V1](../prototypes/DeepBlue-Brain-login-v1.html) · [审查与复验](../reviews/2026-12-13-M3A-06.md) · [ADR-008](../decisions/ADR-008-local-identity.md)。

## 下一步

所有者已确认 [V5 工作区](../prototypes/DeepBlue-Brain-v5.html) 和[登录 V1](../prototypes/DeepBlue-Brain-login-v1.html)，授权继续 M3A。下一项 07 是知识库成员、资料范围与撤权。随后 08 做预览、版本和任务管理。新界面按[工作协议](../plans/PROTOCOL.md#界面确认关卡)逐页看稿。

正式入口 [App.vue](../../frontend-vue/src/App.vue) 与 [useIdentity.ts](../../frontend-vue/src/composables/useIdentity.ts) 核对模式、身份与退出状态。登录后 [WorkspaceView.vue](../../frontend-vue/src/WorkspaceView.vue) 复用旧版深色问答与运行日志。账号模式只问通用问题，单机保留三栏。中断后按已知会话核对原结果，未知 ID 仍需 M3B 历史列表。见[登录与私聊复验](../reviews/2026-12-13-M3A-06-ui.md)。

## 从哪里读代码

1. 主应用 [main.py](../../backend/main.py) 根据 AUTH_ORIGIN 选择身份模式。已有账号却缺配置时不得匿名访问。登录模式暂时不启动旧摄入服务。开户命令与本机限制见 [README](../../README.md)。
2. [auth.py](../../backend/api/auth.py) 负责浏览器登录协议，[identity.py](../../backend/services/identity.py) 负责口令与登录记录。[access.py](../../backend/api/access.py) 在业务入口核实账号、聊天归属和来源，跟踪最后一段响应是否被清空或退出操作取消。
3. [聊天服务](../../backend/services/chat_service.py) 生成时不持写锁，写入与清空用调用方事务复核。追问不得重新建立已清空的会话。运行单独关联 owner_id。[流式协议](../../backend/api/sse.py) 在生成器清理后核对登录、聊天与同一 trace_id。
4. 迁移版本 302abc10da25 → b391ce7a4d62 → c782ab91e405，共 15 张业务表。只在隔离数据中验证。不得向已有私有库自动填充所有者。真实迁移、线上环境与模型调用均未授权。

## 状态和复现

此前 23 次中文提交已推送到 origin/codex/m2.5-trust-baseline，核对至 584bead。新提交保留本地。按[登录与私聊复验](../reviews/2026-12-13-M3A-06-ui.md)及 README 重建临时环境。联测地址随进程结束失效。

历史证据参见 [M2.5 审查](../reviews/2026-12-12-M2.5.md)、[版本发布决策](../decisions/ADR-007-document-publication.md)、[课程初稿](../course/DeepBlue-Brain-企业专业实务-初稿.docx)。报告继续区分本地替身、正式功能和未验证目标。
