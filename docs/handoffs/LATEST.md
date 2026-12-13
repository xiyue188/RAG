# 交接 · 2026-12-13 · M3A-06 登录 V1 待看稿

[当前队列](../../STATUS.md) · [身份详规](../plans/M3A-06-identity.md) · [登录 V1](../prototypes/DeepBlue-Brain-login-v1.html) · [审查与复验](../reviews/2026-12-13-M3A-06.md) · [ADR-008](../decisions/ADR-008-local-identity.md)。

## 先看稿

所有者已确认 [V5 工作区](../prototypes/DeepBlue-Brain-v5.html) 和[潮页视觉基线](../../DESIGN.md)。登录 V1 可直接本地打开，只输入示例数据。试用「填入示例账号」进入，检查过期、断网、退出未确认及重试。切换海图蓝和松墨绿，核对手绘开关与窄屏。样稿里的示例账号、示例欢迎页和故障模拟仅供看稿。

正式 Vue 未修改。根据所有者逐页先看稿的要求，明确确认登录 V1 的登录、帮助、过期、退出和失败恢复后，按详规 06.4 从反例开始。新工作区状态另行看稿。整体 06 联合验收后续 07 和 08。

## 从哪里读代码

1. 主应用 [main.py](../../backend/main.py) 根据 AUTH_ORIGIN 选择身份模式。已有账号却缺配置时不得匿名访问。登录模式暂时不启动旧摄入服务。开户命令与本机限制见 [README](../../README.md)。
2. [auth.py](../../backend/api/auth.py) 负责浏览器登录协议，[identity.py](../../backend/services/identity.py) 负责口令与登录记录。[access.py](../../backend/api/access.py) 在业务入口核实账号、聊天归属和来源，跟踪最后一段响应是否被清空或退出操作取消。
3. [聊天服务](../../backend/services/chat_service.py) 生成时不持写锁，写入与清空用调用方事务复核。追问不得重新建立已清空的会话。运行单独关联 owner_id。[流式协议](../../backend/api/sse.py) 在生成器清理后核对登录、聊天与同一 trace_id。
4. 迁移版本 302abc10da25 → b391ce7a4d62 → c782ab91e405，共 15 张业务表。只在隔离数据中验证。不得向已有私有库自动填充所有者。真实迁移、线上环境与模型调用均未授权。

## 状态和复现

此前 90 个文件分 23 次中文提交，最后为 584bead。当前分支为 codex/m2.5-trust-baseline。本轮 V5 定稿记录及 M3A-06 新增工程与文档在工作区，先查 git status 和未跟踪文件。没有推送或合并。按[本轮审查](../reviews/2026-12-13-M3A-06.md)复验。临时浏览器和数据库联测地址不作为运行入口。

历史证据参见 [M2.5 审查](../reviews/2026-12-12-M2.5.md)、[版本发布决策](../decisions/ADR-007-document-publication.md)、[课程初稿](../course/DeepBlue-Brain-企业专业实务-初稿.docx)。报告继续区分本地替身、正式功能和未验证目标。
