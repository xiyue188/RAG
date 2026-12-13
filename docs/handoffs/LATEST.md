# 交接 · 2026-12-13 · UI-05 潮页工作区 V5 待看稿

打开 [V5](../prototypes/DeepBlue-Brain-v5.html) 查看问答对照，点「新建对话」看两种外观的连续纸色。点击示例进入问答，核对引用，切到「分析」看同一次运行。在「知识库管理」中点击封皮试封，点击题名看原文。关闭装饰后保留文档图标与原文入口。问答、身份和运行记录均为合成示例，试封仅使用文件名，关闭即清除。

[视觉规范](../../DESIGN.md) 已接入项目协作和[界面确认关卡](../plans/PROTOCOL.md#界面确认关卡)。[V4 反馈](../plans/UI-04-atelier.md)确认手绘原画、题名方向和 A+B 封皮策略。V5 等待确认纸色、面板和目录排版。[详规与验证](../plans/UI-05-workspace.md)包括旧稿反例、原画比对、布局与交互。技术检查可运行 `node docs/prototypes/check-workspace.cjs`。本轮未改正式 Vue、后端或资料，未新增产品依赖。

### 回到主线

V5 看稿后进入 M3A-06，沿用现有规范准备登录、退出与会话过期的具体界面。先核对 [Session](../../backend/db/models.py) 和 [聊天接口](../../backend/api/routes.py)。当前 Session 第 121 行表示聊天上下文，历史与清空入口第 89、100 行仅收聊天会话 ID。登录会话需单独建模。首批反例包括两个测试账号的私人会话相互隔离、退出后旧登录凭据失效、首个账号无法自动认领旧资料。先在空库或合成副本确认恢复及归属规则。正式实现和真实迁移按范围单独授权。

## M2.5 可信基础

**本地隔离验收通过。** 旧业务起点 42bdd0a；此前审查、协作规则、产品定位、路线、报告初稿和手册已在六个中文提交中推送，远端 main 为 99efcf6。M2.5 代码与新记录仍在本地 codex/m2.5-trust-baseline 工作区，未提交、未推送。先看 git status 和新增文件，不要把 main 当成这份开发结果。

## 继续工作

1. 按 [CLAUDE](../../CLAUDE.md) 与 [协作约定](../../AGENTS.md) 启动；[STATUS](../../STATUS.md) 是唯一当前队列。定位、权限和后续研究参见[产品](../PRODUCT.md)、[总计划](../ROADMAP.md)、[研究设计](../AGENT-RESEARCH.md)及 [ADR-006](../decisions/ADR-006-product-scope.md)。旧路线不再执行。每个单元继续遵循[工作协议](../plans/PROTOCOL.md)。
2. 阅读[本轮审查](../reviews/2026-12-12-M2.5.md)及 [ADR-007](../decisions/ADR-007-document-publication.md)。调试从 upload → streaming_ingestion → publication → retrieval_snapshot → chat_service → checked_chat_events → Vue useChat 顺序读。文档绑定 document_id + version_id，活动版本及任务终态由 SQL 决定。回答成功认 trace_id，不能用 SSE 连接结束或角标数量证明。
3. 下一阶段 M3A-06 先写详规，再确认。未授权触碰旧库、个人原件、真实模型、远端服务器。优先决定旧资料无人认领时如何隔离；撤权时区分当前检索、会话与历史证据。权限开关和研究 Agent 尚未完成。

## 如何复验 M2.5

仓库根运行 venv/Scripts/python.exe -m pytest tests/ -q、node --test tests/chat_ui.mjs frontend-vue/tests/sse.test.mjs；frontend-vue 下执行本地 vue-tsc --noEmit 和 npm run build。优先复跑 tests/test_publication_integration.py、tests/test_stream_citations.py。启动新业务库需先 Alembic 升级，未验证的真实库存禁止直接迁移。

M2.5 验收时曾使用独立临时预览 127.0.0.1:17325。该地址不保证持续可用。它不依赖本机 .env，使用合成示例和固定向量、摘录型模型替身；只验证交互和数据一致性，重启预览入口另建隔离目录，不是正式演示部署。浏览器与 API 看到同一原文 ID，历史按追踪 ID 核对。实际 PG、容器、真实语义质量和付费调用未测。

[离线手册](../handbook.html)与[课程初稿](../course/DeepBlue-Brain-企业专业实务-初稿.docx)为此前记录。报告截图、模型对照和上线描述必须等后续实测，不能把本地替身当成课程最终成效。
