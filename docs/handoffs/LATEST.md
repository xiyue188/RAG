# 交接 · 2026-12-14 · M3A-07 服务端已复验，知识库 V1 待看稿

[当前队列](../../STATUS.md) · [07 详规](../plans/M3A-07-libraries.md) · [知识库 V1](../prototypes/DeepBlue-Brain-library-v1.html) · [审查与复验](../reviews/2026-12-14-M3A-07.md) · [ADR-009](../decisions/ADR-009-library-scope.md)。

## 下一步

所有者已确认 [V5 工作区](../prototypes/DeepBlue-Brain-v5.html) 和[登录 V1](../prototypes/DeepBlue-Brain-login-v1.html)，授权继续 M3A。当前 07.6 按[界面确认关卡](../plans/PROTOCOL.md#界面确认关卡)等待知识库 V1 的目录、成员、资料选择、问答往返和异常状态确认。确认后记录意见，再用正式浏览器测试复现入口缺失，接入账号模式。完成真实交互和复审后再开始 08 版本预览与任务管理。

正式入口 [App.vue](../../frontend-vue/src/App.vue) 与 [useIdentity.ts](../../frontend-vue/src/composables/useIdentity.ts) 核对模式、身份与退出状态。登录后 [WorkspaceView.vue](../../frontend-vue/src/WorkspaceView.vue) 复用旧版深色问答与运行日志。账号模式只问通用问题，单机保留三栏。中断后按已知会话核对原结果，未知 ID 仍需 M3B 历史列表。见[登录与私聊复验](../reviews/2026-12-13-M3A-06-ui.md)。

## 从哪里读代码

1. 主应用 [main.py](../../backend/main.py) 根据 AUTH_ORIGIN 选择身份模式。已有账号却缺配置时不得匿名访问。登录模式暂时不启动旧摄入服务。开户命令与本机限制见 [README](../../README.md)。
2. [入口](../../backend/api/access.py) 核实身份和聊天归属。[库接口](../../backend/api/libraries.py) 只在账号模式挂载。[库服务](../../backend/services/libraries.py) 解析当前成员记录和已发布范围，角色改变保留成员 ID，移除重授生成新 ID。旧会话不能随重新加入恢复。
3. [聊天服务](../../backend/services/chat_service.py) 将范围送入[检索快照](../../backend/services/retrieval_snapshot.py)并在提交时写入会话与运行步骤。生成期间不持写锁。[流式协议](../../backend/api/sse.py) 在生成器清理后核对账号、聊天、当前授权和同一 trace_id。单实例内发送受限内容时移除返回 409，发送结束再重试。
4. 迁移版本 302abc10da25 → b391ce7a4d62 → c782ab91e405 → af90d54315b0，共 17 张业务表。仅验证隔离数据。旧资料仍保持原归属。真实迁移、线上环境与付费模型均未操作。

## 状态和复现

此前 23 次中文提交已推送到 origin/codex/m2.5-trust-baseline，核对至 584bead。后续提交保留本地。后端 803、前端 Node 141 通过。正式登录与私聊联测使用临时服务，服务已停止。知识库 V1 无需服务即可查看。右上角“看稿”可切换示例身份、撤权和失败状态。复现命令见[07 复审](../reviews/2026-12-14-M3A-07.md)与 [README](../../README.md)。

历史证据参见 [M2.5 审查](../reviews/2026-12-12-M2.5.md)、[版本发布决策](../decisions/ADR-007-document-publication.md)、[课程初稿](../course/DeepBlue-Brain-企业专业实务-初稿.docx)。报告继续区分本地替身、正式功能和未验证目标。
