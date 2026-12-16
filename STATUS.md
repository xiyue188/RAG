# STATUS

## 当前位置 · 2026-12-16

**M4A-15 至 17 的账号研究接口和本地对照已验收。** [接口示例](README.md#证据研究接口) · [联合审查](docs/reviews/2026-12-16-M4A.md) · [执行决策](docs/decisions/ADR-012-research-runs.md) · [对照与失败题](docs/eval/research.md)。本地规则按实际证据选择检索、邻段或版本工具。首次留出出现一次预算耗尽，修后同集回归一次检索、固定流程、自适应分别完成 14、18、22 题，共 30 题。未启用模型决策。普通问答不变。[研究视图 V1](docs/prototypes/DeepBlue-Brain-research-v1.html) 仅供看稿，正式 Vue 未接入。

## 检索基线 · 2026-12-16

**M3C-12 至 14 已通过本地分组验收。** [联合审查](docs/reviews/2026-12-16-M3C.md) · [ADR-011](docs/decisions/ADR-011-evidence-quality.md) · [重排](docs/eval/rerank.md) · [消融](docs/eval/ablation.md) · [灰区](docs/eval/gray-zone.md)。300 题固定输入的 10,166 条候选对账一致。保持混合检索，重排与多查询默认关闭，不加缓存。三态判断随成功检索记录，不影响用户答案。未进行真实生成校验和独立人工标注。

## 既有基线 · 2026-12-15

[第二版路线](docs/ROADMAP.md)生效。M3A-06 至 08、M3B-09 至 11 和[可信问答正式工作区](docs/reviews/2026-12-15-M3B-UI.md)已通过本地隔离验收。后端全量 1000 项通过，之后补充长文档区间读取，定向复验 30 项通过。前端 345 项、类型检查、生产构建与四组浏览器回归通过。生成和嵌入使用固定替身。未迁移在用库，未部署公网。

正式账号页保留 V5 灯塔和双主题。支持智能与严格回答、受权历史、原选区追问、按角标核对原版本文字和按轮查看分析。断流按追踪号只读核对。候选、实际上下文、被引与支持验证分开记录。逐句语义支持和自动冲突判别留给 M4B，原文字符位置不推断 PDF 页码。参见[M3B-09 审查](docs/reviews/2026-12-15-M3B-09.md)、[10/11 联合复验](docs/reviews/2026-12-15-M3B-10-11.md)、[本机启动](README.md)。

## 下一步：唯一当前队列

**M4B-18 逐句引用与人工标注详规**。冻结同版输入、逐条声明与真实引用，区分支持、冲突、未知、未校验，保留数字、否定、版本和适用范围反例。先确定人工标注方式、分母及模型调用边界。本次实施范围截至 M4A。

## 已验收与独立待授权事项

**M3B-09 方案 B 已验收**。[详规](docs/plans/M3B-09-run-lifecycle.md)和[ADR-010](docs/decisions/ADR-010-direct-chat-runs.md)记录受理、终态、恢复和边界。[成员核验 V1 已验收](docs/reviews/2026-12-15-MC1.md)。[文档移除 V1](docs/plans/M3A-08-document-removal.md)只完成离线样稿和详规，正式 UI 与接口仍待所有者看稿和授权。真实资料归属迁移、物理删除和公网发布另行批准。

所有者已确认 [V5](docs/prototypes/DeepBlue-Brain-v5.html)、[登录 V1](docs/prototypes/DeepBlue-Brain-login-v1.html) 和[知识库 V1](docs/prototypes/DeepBlue-Brain-library-v1.html)。知识库稿中的简化问答仅演示往返，正式新建对话保留 V5。单机 local、未归属数据和旧摄入任务均不向账号开放。

「清空」只清除本次问答的文档选择，保留目录、文件、版本、预览和历史。

**M2.5 本地隔离验收通过。** [01 恢复](docs/plans/M2.5-01-baseline.md) · [02 解析](docs/plans/M2.5-02-extraction.md) · [03 迁移](docs/plans/M2.5-03-schema.md) · [04 版本发布](docs/plans/M2.5-04-publication.md) · [05 可靠流](docs/plans/M2.5-05-stream.md) · [联合审查](docs/reviews/2026-12-12-M2.5.md)。当时后端 605、前端 90 通过。替身不代表真实模型效果。存量恢复和迁移未放行。

[产品](docs/PRODUCT.md) · [协议](docs/plans/PROTOCOL.md) · [审查基线](docs/reviews/2026-12-12.md) · [交接](docs/handoffs/LATEST.md)。以下旧编号仅供溯源。

## 历史完成记录（原编号）

| # | 做什么 | 验收 | 状态 |
|---|---|---|---|
| 1 | **T0a** 阈值单一真相源 | 改 `.env` 阈值后刷新页面，前端配色随之变 | **完成** |
| 2 | **T0b** 删可答性判断副本 | `chat_service.py` 不再出现 `ANSWERABLE_MIN_RELEVANCE` | **完成** |
| 3 | **T0c** I/O 边缘化 | `backend/api/` 不再 import `rag`，阻塞调用全部 offload | **完成** |
| 4 | **T0d** 架构约束测试 | 注入违规必失败并指出行号（已实测） | **完成** |
| 5 | **T0e** 文档更正 | ADR-004 阶段 1、本清单 | **完成** |
| 6 | **T5** 会话落库 + run 轨迹落库 | C3/C4/C5：一次问答在 `runs` 留一行，重启后数据仍在 | **完成** |
| 7 | **T4** 限流迁移（缓存部分已移出 M2） | C6/C7 | **完成** |
| 8 | **T6** 异步摄入 | C8：上传立即返回 task_id | **完成** |
| 9 | **M2 收口** | 逐项审查后补齐的 7 处问题，见下方「M2 收口」 | **完成** |
| — | **← M2 完成** | 331 passed；`vue-tsc` exit 0 | |
| 10 | **M3 A1** 可答性 v1：规则 + 评测框架 | 交叉验证识别率与 95% CI，对比基线 | **完成** —— 见 `docs/eval/answerability.md` |
| 10a | [全仓审查](docs/reviews/2026-12-12.md) | 365 项测试通过；另有切片丢尾、替换失败丢旧版等复现 | 审查完成，优先级已重排，修复未实施 |

T0 是 T3 完成后审计出五处规则漂移而插入的，详见计划书 T0 节
与 [ADR-004](docs/decisions/ADR-004-layering-and-rule-placement.md)。
**五处已全部修完**，且每一处都留下了对应的架构测试规则防复发：

| 漂移 | 形态 | 修法 | 防复发规则 |
|---|---|---|---|
| 前端两组件阈值不一致（且与后端不符） | 副本漂移，**已产生用户可见错误** | `/config/thresholds` 运行时下发 | 规则 5 |
| `chat_service` 手抄可答性判断 | 副本漂移 | 删副本，调 `assess_context` | 规则 4 |
| `routes.py` 内联 60 行分组逻辑 | 位置漂移 | 搬进 `DocumentService` | 规则 2 |
| `api/` 直接 import `rag` 并操作 ChromaDB | 位置漂移 | 经 service，全部 offload | 规则 2 |
| 每请求新建 `VectorDB()` | 资源误用 | 进程级单例 | —— |

## M2 任务状态

| 任务 | 状态 | 实际产出 |
|---|---|---|
| T1 依赖与容器 | **完成** | compose 加 PG16 + Redis7 含健康检查；requirements 补 6 个依赖；`.env.example` 同步 |
| T2 ORM 与迁移 | **完成** | 11 张表 + Alembic 初始化 + 首个迁移；修掉 SQLite 主键与时区两处缺陷 |
| T3 Repository 层 | **完成** | 4 个 Repository + 54 条测试；修掉 SQLite 外键不强制、SAVEPOINT 失效、并发写死锁三处 |
| T4 限流迁移 | **完成** | Redis 固定窗口 + 有界 LRU 内存降级 + XFF 可信代理校验。检索缓存与三大问题防御**移出 M2**（理由见计划书 T4b） |
| T5 会话落库 | **完成** | 一次问答一个事务写 sessions/runs/evidence/messages；重启后从 messages 表回填上下文，内存会话 LRU 有界 |
| T6 异步摄入 | **完成** | `asyncio.Queue` + 单 worker + 超时清扫器；PG 存状态、Redis 存进度。**单副本设计**，见 ADR-005 |

## M2 收口（2026-10-12）

T6 之后逐项审查，发现以下问题并已修复。前 4 条是"标了完成但其实没做到"：

| # | 问题 | 修法 | 提交 |
|---|---|---|---|
| 1 | service 反向 import api（`ingest_service` → `api.upload`） | 临时文件工具移到 `services/temp_files.py`；**架构规则 6**：api > services > repositories > db 下层不得 import 上层 | `2c996e3` |
| 2 | 卡在 running 的任务永不回收；启动时清掉全部 pending 会在多副本下误杀；抢占失败分支泄漏临时文件 | `fail_stale` 按年龄把超时 pending/running 标 error；清扫器启动即扫并定期扫 | `70aa425` |
| 3 | T4 被标完成，但"缓存防御"一行代码没有；`kb_version` 只有异步上传会自增 | 缓存正式移出 M2；`kb_version` 自增收拢到 `invalidate_retrieval_caches`，四条变更路径一致 | `7848f14` |
| 4 | T5 只写库不读库：重启后上下文为空、历史接口读内存，C5 后半句不满足；内存会话字典无上限 | 数据库为真相源、内存为 LRU 热缓存，首次访问回填 | `4131595` |
| 5 | 限流测试 `test_memory_table_bounded` 什么都没测；`_make_app` 传的参数从未生效 | 重写并做反向验证；中间件参数改构造注入 | `01c0784` |
| 6 | 计划书、docstring 与实现不符（降级策略、FIFO/LRU、滑动/固定窗口、T6 端点） | 文档改为与代码一致并写明理由 | 各提交 |
| 7 | `.env.example` 缺 T4/T6 新增配置；本文件多处过期 | 同步 | `01b74d3` |

## Repository 层的三条硬约束

写在 `backend/repositories/base.py`，`tests/test_repositories.py::TestNoCommit`
用行为测试 + 源码扫描双重守着：

1. **不 commit**。session 由调用方传入，事务边界归 service。
   任何方法自己提交，跨表原子性就没了。
2. **需要自增 id 时 flush 而非 commit**。
3. **查集合关系必须显式预加载**。async 下懒加载抛 `MissingGreenlet` /
   `DetachedInstanceError`，这不是性能优化是能不能跑。
   `get_by_trace` 用 `selectinload` 而非 `joinedload` —— 后者对三个
   集合会产生笛卡尔积。`list_recent` **故意不预加载**，列表页只要标量字段。

按**聚合**而非按表划分：`RunRepository` 同时管 runs / run_steps /
tool_calls，因为后两者不能脱离 run 存在。

## 验收标准进度

| # | 标准 | 状态 |
|---|---|---|
| C1 | `docker compose up` 起 4 服务且健康检查通过 | **部分** —— `postgres` 与 `redis` 已实测起来且 healthy；backend/frontend 镜像未构建（要装 torch，约 10-20 分钟，放 M5） |
| C2 | `alembic upgrade head` 建出全部表 | **通过** —— SQLite 与 **PostgreSQL 上都实测过**，`alembic check` 均无漂移，downgrade 也验过 |
| C3-C4 | 一次问答在 runs 留一行、evidence 记录证据 | **通过（单测）** —— `test_chat_persistence.py`；真实问答链路未实测 |
| C5 | 重启后 runs 仍在、会话历史可读 | **通过（单测）** —— 用新实例模拟重启验证回填；未真实重启进程实测 |
| C6 | 限流计数存 Redis | **通过（单测，mock Redis）** —— 真实 Redis 上未实测 |
| C7 | Redis 停掉后请求仍成功 | **通过（单测）** —— 降级为有界内存计数，仍按单机配额限流，不拒绝全部流量 |
| C8 | 上传立即返回 task_id | **通过（单测）** —— 上传 5MB 文件期间 `/health` 不阻塞**未实测** |
| C9 | 文档变更后 `kb_version` 自增 | **通过** —— 检索缓存部分随 T4b 移出 M2 |
| C10 | 测试通过 + 前端 `vue-tsc` 通过 | **通过** —— 331 passed；`vue-tsc --noEmit` exit 0 |

**未实测项集中在一处**：C3–C8 都只有单元测试，没有在起好的服务上走过一遍。
那需要服务 + ChromaDB + embedding 模型 + 真实 LLM，属于 M5 的集成测试
（需要 fake LLM provider 才不烧 token）。

## 测试覆盖

```
tests/test_scoring.py          37 条  分数口径
tests/test_metrics.py          35 条  检索指标
tests/test_threshold.py        17 条  阈值校准
tests/test_answerability.py    25 条  可答性判断 assess_context
tests/test_db.py               36 条  ORM/约束/级联/事务边界/并发/SQLite PRAGMA
tests/test_migrations.py        8 条  迁移与模型不漂移、升降级往返
tests/test_repositories.py     53 条  四个 Repository + 三条硬约束
tests/test_redis_client.py     41 条  降级路径（三种不可用形态）
tests/test_rate_limit.py       16 条  限流：有界 LRU、XFF、Redis/降级
tests/test_document_service.py 15 条  文档服务、事件循环不阻塞
tests/test_chat_persistence.py 11 条  问答落库与重启回填
tests/test_ingest_async.py     12 条  异步摄入状态机、清扫器、worker
tests/test_architecture.py     25 条  6 条分层规则 + 反向测试
tests/test_answerability_eval.py 31 条 可答性特征/判定/评测框架
tests/test_rerank.py            3 条  rerank 取原始 logit（双重 sigmoid 回归）
                              ----
                              365 passed（约 40s）
```

当前测试尚未贯通 API、`chat_service.answer_stream`、摄入 adapter 与完整检索链。
`test_rerank.py` 用替身覆盖了部分重排逻辑，不能证明声明的模型版本兼容。

## M2 已修掉的缺陷

**五处，全部只在 SQLite 上出现**，而 SQLite 是默认 `DATABASE_URL` 与计划书
写明的失败回退路径 —— 不是边缘情况。共同点是"开发环境静默通过、换库或
上线才暴露"，**五处全部是补测试时才查出的**，此前 DB 层零覆盖，
b67a4c2 写的代码从未被执行过。

T2 期间（`models.py`）：

1. **`BigInteger` 主键不自增**。SQLite 的隐式自增要求列类型名恰好是
   `"INTEGER"`；`BIGINT` 有整数亲和性但不是 rowid 别名，插入报
   `NOT NULL constraint failed: messages.id`。9 张表全中。
   改用 `BigInteger().with_variant(Integer, "sqlite")`，PG 上仍是 BIGINT。
2. **`DateTime(timezone=True)` 不保留时区**。SQLite 无原生时间类型，
   读回来一律 naive，`created_at > utcnow()` 在 PG 上正常、在 SQLite 上抛
   `can't compare offset-naive and offset-aware`。加 `UtcDateTime`
   TypeDecorator 在类型层抹平。

T3 期间（`session.py::_apply_sqlite_pragmas`）：

3. **SQLite 默认不强制外键**。`ondelete="CASCADE"` 写了也白写。
   需每连接 `PRAGMA foreign_keys=ON`。
   **此前的级联测试是因为错误的原因通过的** —— 它用 `session.delete(obj)`，
   走的是 SQLAlchemy 在 Python 里逐个删的 ORM 级联，即使数据库根本不强制
   外键也会通过。现已补 `TestSqlitePragmas::test_database_level_cascade_works`
   用 DELETE 语句验数据库级联。
4. **pysqlite 的隐式事务管理破坏 SAVEPOINT**。`begin_nested()` 的保存点
   无法正确回滚，`SessionRepository.get_or_create` 的并发处理会失效。
   修法是 SQLAlchemy 文档的标准方案：`isolation_level = None` +
   自己发 BEGIN。
5. **并发写死锁**。修完 4 之后并发写撞 `database is locked`。
   默认的 deferred 事务延迟申请写锁，两个事务各持读锁再同时升级即死锁，
   **`busy_timeout` 对此无效**（那是死锁不是繁忙）。需
   `journal_mode=WAL` + `busy_timeout` + **`BEGIN IMMEDIATE`**，三者缺一不可。

## PostgreSQL 实测结果（"PG 特有行为未验证"已消除）

`docker compose up -d postgres redis` 起容器后实测：

- `alembic upgrade head` → `Context impl PostgresqlImpl` + **`transactional DDL`**
  （SQLite 上是 `SQLiteImpl` + `non-transactional`），`alembic check` exit 0
- `runs.id` = `bigint DEFAULT nextval('runs_id_seq')`，SQLite 上是 `INTEGER`
  —— `with_variant` 两边都对
- `created_at` = `timestamp with time zone`；`tool_calls.args` = **`jsonb`**
  （不是 `json`），`JSONField` 的方言分支生效
- Repository 读写往返全部正确：`total_ms=0` 未被吞、`created_at.tzinfo=UTC`、
  预加载在 session 关闭后可用、JSONB 中文键往返、`relevance=0.0` 未变 NULL、
  5 并发 `get_or_create` 只产生 1 行（SAVEPOINT 在 PG 上同样工作）

**宿主机侧端口是 15432 不是 5432**：开发机上已装有本地 PostgreSQL
（`postgres.exe` 作为系统服务占着 `0.0.0.0:5432`），容器绑 5432 会报
"An attempt was made to access a socket in a way forbidden by its access
permissions" 而起不来。换端口而非停服务，还顺带避免了**静默连错库** ——
连接串写 `localhost:5432` 会连到本机那个 PG，表和数据全对不上且不报错。

## 环境坑（本轮新踩）

- **`alembic.ini` 必须纯 ASCII**。configparser 以 `encoding="locale"` 读它，
  Windows 上即 GBK，文件里有中文在 alembic 启动前就抛 `UnicodeDecodeError`，
  报错栈指向 configparser 内部，看不出是编码问题。说明写进 `alembic/README.md`。
- **`alembic.ini` 里不能有 `timezone =` 空值**。空字符串被当作已配置，
  喂给 `ZoneInfo("")` 抛 ValueError。要留空就整行删掉。
- **`env.py` 不能用 `TextIOWrapper(sys.stdout.buffer)` 切 UTF-8**。
  它替换 `sys.stdout` 对象本身，在测试里以 API 方式调 alembic 会把 pytest
  的捕获流顶掉，第二次调用报 "I/O operation on closed file"。
  用 `stream.reconfigure(encoding="utf-8")` 就地改。
- **autogenerate 不会为自定义类型加 import**。它把类型渲染成
  `backend.db.models.JSONField()` 却不加 import，直接跑 NameError。
  这是"autogenerate 产物必须人工审阅"的典型例子。
- **对着已有表的库跑 autogenerate 会生成空迁移**。首次生成必须指向空库
  （`DATABASE_URL=... alembic revision --autogenerate`），
  否则 diff 为空而看不出问题。

## 旧版遗留问题（新版去向见总计划第 4 节）

- **工具调用幂等尚未实现**。`ToolCall.idempotency_key` 字段存在但无任何写入方，
  且只有普通索引不是唯一约束 —— 靠它做"先查再写"判重在并发下两个请求会同时
  查空同时执行。键的组成已定，见
  [ADR-003](docs/decisions/ADR-003-tool-call-idempotency-key.md)：拆成 run 内
  步骤键（带 UNIQUE，先插占位行再执行）与跨 run 结果缓存键（Redis + TTL，
  只对声明只读的工具启用）。原 ROADMAP 那个全局键公式已废弃。
  旧计划的四个工具未落地；新版优先三项库内只读能力，计算与外网另评。不能宣称已解决重复扣费。
- **独立的 answerability 判断** —— M3 A1 完成规则版：`gap_bg` 有效，
  top1−top2 分差否决。未解决：单 gold 查询误拒率 26–35%（A3），
  生产接入需要候选池分数（A4）。
- **rerank 可用性改造**：历史 P50 9.8 秒来自融合并集重排，不是线上默认候选预算。
  A1 未检出明确可答性优势；A2 先核实依赖签名和实际候选数，再比较排序收益与延迟。
  待验证 GPU / 候选数削到 top-5 / 按路由选择性启用。
- ~~rerank 分数 sigmoid 了两次~~ **已修**（`4d933b8`）。修复前开启 rerank
  时所有查询都被判为不可答。
- **引用准确率与覆盖率**：M3B 先记录逐句映射，M4B 重新标注、评测与验证。
- **BM25 分层验证**：T2Ranking 无 query 类型标注，
  无法验证"BM25 在关键词类查询上更强"。

## M1 历史结果（非线上承诺）

检索层（300 条 T2Ranking）：

| variant | R@5 | MRR@10 | nDCG@10 | P50 ms |
|---|---|---|---|---|
| vector_minilm | 0.023 | 0.058 | 0.029 | 16.5 |
| vector_bge | **0.707** | 0.907 | 0.854 | 15.1 |
| bm25 | 0.586 | 0.841 | 0.721 | 42.5 |
| rrf | 0.708 | 0.902 | 0.837 | 52.1 |
| rrf_rerank | **0.747** | **0.947** | **0.900** | 9841.7 |

1. **换中文 embedding 使 Recall@5 提升约 30 倍**（0.023 → 0.707）。
   MiniLM 的 MRR@10 仅 0.058；没有随机对照，不能断言等同随机。
2. **RRF 平均召回变化很小**（0.708 vs 0.707），历史 P50 涨约 3.5 倍。
   按题 Recall@5 有 31 升、40 降、229 不变；数据缺查询类别标注，不能断言无互补空间。
3. ~~单一 relevance 阈值无法判定可答性，只能识别 19.1%~~ **M3 A1 已更正**：
   0.05 步长跨过了拐点。细网格单阈值交叉验证 58.9% / 误拒 10.0%，但极脆弱；
   top1 相对背景分（候选池 top-20）70.6% / 误拒 10.7%，未检出与 rerank 的显著差异，不代表等效。
   见 `docs/eval/answerability.md`。

生成层（50 条）：44 条有分数，均值 **0.916**；其中 10 条判决数量不足，另有 6 条无分数。不能当作引用准确率。
人工核验 20 条一致率 **85%**，不一致的 3 条全部偏紧、无偏松失效。
判分器自实现（不用 ragas，原因见报告第 7 节）。

## 向量库历史快照（不可据此清理）

```
eval_t2ranking__baai_bge_small_zh_v1_5   13536   评测（bge）
eval_t2ranking__all_minilm_l6_v2         13536   评测（MiniLM 基线）
techcorp_docs__baai_bge_small_zh_v1_5       59   生产默认
techcorp_docs__all_minilm_l6_v2             59   生产对比基线
techcorp_docs                               21   换指纹前旧库，先核对原件与恢复能力
```

评测与生产物理隔离（前缀 `eval_`）。

## 活跃决策

- 编排层手写状态机，不引入 LangGraph（节点签名对齐 StateGraph 形状）
- 向量留在 ChromaDB，不引入 pgvector；PG 只存关系数据与轨迹
- 单副本不引入分布式锁。注意：成功路径可重放不代表替换原子，
  先删后加在写入失败时会丢旧版，见 2026-12-12 审查。
- 检索指标自研；生成层判分也自研（ragas 在 GLM 上跑不通）
- 可追溯、可验证的智能知识库与研究 Agent 平台；`data/documents/` 只是示例。

## 待办观察（边界外）

- `.env` 已补 `POSTGRES_DB/USER/PASSWORD`（compose 用 `${VAR:?}` 强制必填，
  不给默认弱密码）。`DATABASE_URL` 默认注释掉走 SQLite，要连 PG 就取消注释。
- `create_all` 与 Alembic 并存的漂移风险。已在 `alembic/README.md` 写明：
  `init_models()` 只用于测试，生产路径只有 `alembic upgrade head`。
  lifespan 里**没有**调 `create_all`。
- ~~`rate_limit.py` 三个缺陷~~ **T4 已修**。原记录保留：
  **其中两个单机就存在**：
  1. 内存态 → 重启归零、多副本配额翻 N 倍（原计划已知）
  2. **`request_history` 无界增长**。`defaultdict(deque)` 为每个见过的 IP
     建一个 deque 且**永不清理** —— 只有该 IP 再次访问才会清掉它自己的
     过期条目。被换 IP 扫描就会持续吃内存。
  3. **`x-forwarded-for` 无条件信任**（`rate_limit.py:35-39`）。攻击者
     每个请求伪造一个不同的 XFF 即可完全绕过限流，同时放大第 2 条。
     修法是只在可信代理后才采信该头（配置可信代理列表或跳数）。
- ~~`streaming_ingestion.py` 的 `asyncio.sleep(0)`~~ **已修**（08ec861）。
  记住这条结论：**`sleep(0)` 不能让阻塞调用变成非阻塞** —— 它只在调用
  之前让出一次控制权，紧随其后的同步计算照样霸占事件循环。
  六处改成了 `asyncio.to_thread`。
- ~~`upload.py` 同步端点没有 offload、`routes.py` 的 ChromaDB 调用在
  `async def` 里~~ **T0c 已修**（`DocumentService` + 全部 `to_thread`）。
- **`_sync_generator_to_async` 每个流式请求占用两份线程资源**
  （`chat_service.py:22-51`）：一个专属 `threading.Thread` 跑生产者，
  外加 `asyncio.to_thread(queue.get)` **阻塞占用默认线程池的一个 worker**
  等待数据。默认池只有 `min(32, cpu+4)` 个 worker，并发流式请求多了会
  把池占满，而 `to_thread` 的其它用途（检索、指代消解）也共用这个池。
- **Redis 黑洞时每个请求多等 2 秒**。`redis_client` 的
  `socket_connect_timeout=2` 且没有熔断：Redis 宕机且端口直接拒绝时立刻
  失败，无影响；但网络黑洞（包被丢、不回 RST）时，限流中间件每个请求都会
  先等满 2 秒超时再降级。修法是熔断：失败后 N 秒内直接跳过 Redis。
  M5 做故障注入测试时一起处理。
- **`mark_done` / `mark_error` 不校验当前状态**。清扫器把一个超时但其实
  还在跑的任务标 error 后，它跑完时 `mark_done` 会改回 done。结果是对的
  （切片确实写进去了），但状态机"只能单向前进"的约定被打破。阈值 30 分钟
  远大于 10MB 上限文件的摄入时长，实际很难触发。
- **数据库里的会话从不过期**。`SessionRepository.cleanup_expired` 已实现但
  无人调用，这是有意的：保留策略（留多久、是否脱敏、runs 是否随之删）是
  产品决策，不该由清理代码隐式决定。M5 定。
- **T6 是单副本设计**。临时文件路径只在内存队列里，多副本需要共享存储 +
  数据库队列（`SELECT ... FOR UPDATE SKIP LOCKED`）。见 ADR-005。
- `test_document_service.py::test_delete_returns_count_and_removes_ids`
  会构造真实 `ChatService`（删除后刷新 BM25 缓存经由它），加载 embedding
  模型，是整套测试里唯一的慢用例与那条 FutureWarning 的来源。应注入替身。
- `Index("ix_runs_created_desc", "created_at")` 实际是升序索引，名字里的
  desc 名不副实。单列索引可反向扫描，功能上没问题，仅命名误导。
- `scripts/4_run_rag.py`、`5_test_hybrid_rag.py`、`9_test_hybrid.py` 引用已删配置；
  `7_test_rerank.py` 读取旧字段 `rerank_score`，不是同一种导入错误。需区分修订与归档。
- `chat_service.py` 的"查询 ≤20 字则注入 jieba 实体"补救逻辑，
  以及 Multi-Query 扩展，当初都是为弥补 MiniLM 失效而加的。
  换中文模型后必要性需重新评估。
- **requests 在 hf-mirror 上约 12 KB/s，curl 能跑 9 MB/s**（差 700 倍）。
  大文件必须用 curl，已在 `t2ranking.py` 实现并记入 ADR-002。
- 所有 `scripts/` 入口必须把 stdout 切 UTF-8，否则 Windows GBK 控制台
  遇中文即 UnicodeEncodeError。
- 智谱拒绝 `temperature=1e-8`（要求两位小数），但接受 `0.0` 与 `0.01`。
