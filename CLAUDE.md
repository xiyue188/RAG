# CLAUDE.md — Agent 工作契约

本文件是本仓库所有 AI 会话的入口。**每次新会话必须先完整读完本文件。**

项目所有者的九条长期协作偏好与跨模块验收规则见 [AGENTS.md](AGENTS.md)，与本契约一并执行。同一会话已读过的入口无需循环读取。

## 事实来源优先级

1. **真实状态**：当前代码、未提交 diff、Git 历史与同版本验证证据。文档与现实有出入时记明缺口，不能把设计目标写成已实现。
2. **目标与范围**：所有者当前授权、[项目约定](AGENTS.md)、[产品与架构](docs/PRODUCT.md)、[总计划](docs/ROADMAP.md) 和已采纳 ADR。新旧设计冲突先核对日期与授权。研究假设、宣传文案、历史计划均不构成实施许可。
3. **执行顺序**：`STATUS.md` 是唯一当前队列，交接是导航；聊天记录不能替代仓库决策。课程是同一产品的本地发布，产品长期服务普通使用者和分析者，不另造课设版。

## 每次会话的启动清单

1. 本文件及 `AGENTS.md`，相互引用只读一次。
2. [总计划](docs/ROADMAP.md) 与 [产品与架构](docs/PRODUCT.md)；研究、追踪、评测相关任务另读 [Agent 设计](docs/AGENT-RESEARCH.md)。
3. [当前状态](STATUS.md)、[最近交接](docs/handoffs/LATEST.md)。
4. [逐部分工作协议](docs/plans/PROTOCOL.md)、STATUS 指向的生效详规、相关 ADR 与上轮审查；若无有效详规，先规划，不从历史任务跳入代码。 涉及可见改动时先读 [潮页视觉规范](DESIGN.md)，按已确认范围复用。
5. `git log --oneline -10`、`git status`、未提交 diff（包括检查新增文件）。
6. 对外交付或用户要求时核对 `README.md`。离线 [长期手册](docs/handbook.html) 用于查阅决策及案例，不作实时状态源。

## 工作循环：Plan → Implement → Validate → Review → Record

**Plan**：每一部分先写可独立审查的详规，说明目标与不做项、用户路径、数据与接口、反例、依赖、风险、验证和回退。经确认并获实施授权再开始。总路线不是任务放行单。

**Implement**：先失败用例，后最小实现。每步是可验证、可回滚的单元；提交仅在授权范围内。

**Validate** — 声明的验收标准逐条实测，贴真实输出。测不了的明说"未验证"，不写"应该可以"。

**Review**：按工作协议做深度审查，列出严重程度、代码定位、复现与复验记录。以下七问逐项回答，不适用须说明；阻断项关闭后才可推进下一部分：

1. 输入、输出、副作用是什么？
2. 异常在哪里被捕获？未捕获的会冒泡到哪？
3. 并发下是否安全？共享可变状态在哪？
4. 写入失败会不会留下半成功状态？
5. 为什么选这个组件/方案，而不是替代方案？
6. 怎么测试？
7. 线上怎么观察它出错？

**Record** — 结束前更新 `STATUS.md`、覆写 `docs/handoffs/LATEST.md`、涉及技术选型的补 `docs/decisions/ADR-*.md`、跑质量检查、给出建议提交信息。

## 架构约束

- `rag/` 是核心逻辑，**不得 import `backend/`**。依赖方向单向：`backend/` → `rag/`。
- `config.py` 是配置唯一入口，不在业务代码里读 `os.getenv`。
- 相关性分数只从 `rag/scoring.py` 取，禁止在别处重新发明归一化。
- 向量库 collection 名必须带 embedding 模型指纹，不同模型物理隔离。
- Redis 不作为事实来源，只放缓存/限流/取消信号/事件流。
- 向量留在 ChromaDB；PostgreSQL 存关系数据与可追溯轨迹。不引入 pgvector。

## 禁止事项

- 禁止 `eval` / `exec` 处理用户输入（计算器工具用 `ast` 白名单）。
- 禁止在日志、SSE、异常信息里输出 API Key 或完整系统提示词。
- 禁止把 `.env` 加入版本控制。
- 禁止 `--force` 推送、`reset --hard`、`clean -f`，除用户明确要求。
- 禁止用 `or` 链在多个数值分数间做回退（`0.0` 会被误判为缺失）。
- 禁止无声降级：检索不到就说不到，不放宽阈值凑结果。

## 提交规范

中文，小步，一个提交一件事。

```
feat: 新功能
fix: 修 bug
refactor: 重构，行为不变
perf: 性能
test: 测试
docs: 文档
chore: 构建/依赖/杂项
```

正文说清「为什么」，不复述 diff。

## 质量检查

```bash
# 后端
venv/Scripts/python.exe -m pytest tests/ -q
# 前端
cd frontend-vue && npx vue-tsc --noEmit
```
