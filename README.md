# DeepBlue Brain

**可追溯的智能知识库与问答工作区**。读者可以从回答回到原文，开发者可以查清哪些片段进入了模型，并用同一批问题验证检索改动。账号模式另有[证据研究接口](#证据研究接口)，可以按资料缺口继续查证。

当前以本地运行和隔离联测为准。历史演示域名 `deepblue-brain.cn` 暂停服务。

## 解决什么问题

做 RAG 的人最大的困难不是搭起来，而是**出了问题不知道该改哪里**：
答案不对，是文档没切好、embedding 选错、检索召不回、阈值太严，还是 prompt 写坏了？

多数知识库产品把这条链路做成黑盒 —— 你只看到答案，看不到它怎么来的。
本项目把整条链路摊开，并且做了两件产品化工具通常不做的事：

1. **展示的每个数值都有明确口径**。相关性分数只从
   [`rag/scoring.py`](rag/scoring.py) 取，标注了它是余弦相似度还是
   cross-encoder 的相关概率。不展示混用量纲的"综合得分"。
2. **技术选型用公开人工精标数据集验证，包括结论为负的**。
   见 [评测报告](docs/eval/report.md)。

## 与知识库产品（ima、Notion AI 等）的区别

本项目让读者核对原文，也让开发者在同一次运行里追查遗漏、比较策略。下表按使用任务说明项目的取舍，其他产品的具体能力以各自版本为准。

| | 知识库产品 | 本项目 |
|---|---|---|
| 检索路径 | 不可见 | 展示走了向量/BM25/融合，各路排名与分数 |
| 相关性分数 | 不展示，或只给"高/中/低" | 数值 + 口径标注 + 计算依据说明 |
| 方案选择 | 厂商定好 | 5 种方案的 Recall@5 / MRR / nDCG / 延迟对比 |
| 阈值 | 不可见 | 校准曲线，并说明单一阈值为何不足 |
| 引用 | 可点击查看原文 | 原文定位、逐句关联，语义支持验证留给 M4B |
| 负面结果 | 不会公开 | 报告中如实记录 |

## 已验证的结论

这些不是设计意图，是实测数据（T2Ranking，300 query / 13,536 段语料）：

**换中文 embedding 模型使 Recall@5 从 0.023 提升到 0.707（约 30 倍）。**
`all-MiniLM-L6-v2` 是英文模型，在中文语料上 MRR@10 仅 0.058 —— 等同随机排序。
唯一变量是模型：同一份语料、同一套分块、同样的召回数。

**RRF 混合检索在这批题上收益不确定。** Recall@5 从 0.70700 到 0.70829，31 题提升、40 题下降、229 题持平。配对差的 95% 区间跨零，含编号或专名等关键词的 127 题也未见稳定增益。见[分层消融](docs/eval/ablation.md)。

**排序改善有时无法增加模型可用的依据。** [重排预算实验](docs/eval/rerank.md)中，题目 `17735` 的标注片段在 20 条预算下排第一，相关性约 0.605，低于 0.75 的可答性门槛。另一题 `7086` 需要扩大预算才找得到标注。默认关闭重排。[灰区判定](docs/eval/gray-zone.md)随成功运行记录，仅供观察。

**判断"知识库里没有答案"，相对分数比绝对分数有效。**
有答案与无答案的 top1 分数分布严重重叠 —— 无答案样本的最小值（0.714）
甚至高于有答案样本的最小值（0.697）：bge 余弦的绝对值挤在一个窄区间里。
单一阈值在误拒率 10% 时能识别约 59% 的无答案查询，但阈值每动 0.01，
识别率变化约 12 个百分点，非常脆弱。改看"最相关片段比其余候选高出多少"，
识别率升到 70.6%（5 折交叉验证，相对单阈值 +11.7 [+5.7, +18.3]），
与开启 rerank（CPU 上慢约 190 倍）统计上无差别。
详见 [可答性评测](docs/eval/answerability.md)。

## 适合做什么

- 排查 RAG 项目的问题出在哪一环
- 对比检索方案，用自己的数据集复现这套评测
- 理解向量检索、BM25、RRF、rerank、citation 之间的关系
- 作品集中展示可解释性与工程严谨度

## 你能看到什么

### 实时检索日志流

右侧运行面板通过 SSE 持续展示后台事件。你不需要等整段回答结束再猜发生了什么，页面会实时告诉你：

- 问题如何进入会话
- 是否触发了指代消解
- 检索走的是向量、BM25，还是混合模式
- 命中了哪些文档，分数如何
- LLM 什么时候开始生成
- 上传文档时，解析、分块、Embedding、入库各走到哪一步

这一条“实时检索日志流”是项目最核心的白盒化入口。

### 回答来源与追踪

选中知识库后，在输入框下方设置下一问的策略。智能回答优先参考资料，允许明确标注的通用补充。严格回答要求仅据资料作答，无有效上下文时直接返回依据不足。两种策略共用资料范围。点击回答角标核对原文，在「分析」查看该轮的策略、候选、进入上下文、被引、支持验证和追踪号。引用仅用于定位，目前未做逐句语义核验。

`GET /api/v1/runs/{trace_id}/replay` 沿用原授权，新检索记录在 `context_evidence.retrieval` 下保留筛选前候选、预算、分数、筛选原因和影子判定。页面「候选」显示最终交给上下文选择的那批片段。未检索的轮次和旧记录可能没有新字段。详见 [M3C 实测与复验命令](docs/reviews/2026-12-16-M3C.md)。

回答同时标记本轮是否给模型提供了文档上下文，区分无可用文档时的通用回答和主动关闭检索。来源不是事实核验结论。保存成功后可在分析面板核对追踪 ID、来源与引用数；对外事件不回传完整提示词。

流中收到正文不等于完成。问答只认带追踪 ID 的成功终态；断流、失败或主动停止时可能保留部分文本，请先核对历史。停止接收不保证外部提供商已经停算。上传需同时核对单文件回执及批次结果。

账号问答在检索和生成前登记运行。`connected` 带本轮 `trace_id`，成功的 `done` 和非流式响应的 `metadata` 使用同一编号。接到受理号后失去回执，当前页面会先查该运行，再用会话历史核对问题和正文。恢复出的正文缺少可信来源或引用时，这些字段保留「未确认」。

刷新后可从「最近对话」重开仍有权限的会话。点击回答角标核对原版本文字，在「分析」查看候选、进入上下文和被引的片段。历史回放只读，不重跑检索或生成。旧证据缺失或损坏时显示相应状态。知识库问答可为下一问选择智能或严格回答。原全库增加文档后，旧会话保留为只读，可用当前全库新建对话。详见[可信问答验收](docs/reviews/2026-12-15-M3B-UI.md)。

本人可通过 `GET /api/v1/runs/{trace_id}` 核对新登记的直接问答。仅返回 `trace_id`、`status`、`stage`、`session_id`。`running` 表示已受理，`ok` 表示已完整保存，`error` 表示失败，`unknown` 表示执行结果未能确认。`cancelled` 保留给执行方明确确认的取消。首问成功前会话字段为空。撤权、重授、原文档换版或关联会话已清除时，原记录不可再查。清除会话会删除消息，运行记录仍可保留问题及原范围。详见[运行记录决策](docs/decisions/ADR-010-direct-chat-runs.md)。

### 原文证据卡片

回答中的来源标记可以点击。点击后会弹出对应的原文片段，展示：

- 来源文件名
- 引用顺序
- 原始 chunk 内容
- chunk ID

这样一来，答案、引用、检索命中、原始证据就连成了一条完整链路。

### 流式文档摄入

上传文档不是一个静默等待的黑盒。你会看到文档从接收、解析、分块、Embedding 到入库的全过程。支持的文件格式包括：

- `.md`
- `.txt`
- `.pdf`
- `.docx`

## 功能一览

- 账号知识库支持上传、替换、重试、预览和选择范围。文档移除目前仅在单机 local 模式提供
- 个人问答和知识库问答，知识库内可选智能或严格策略
- SSE 流式问答
- SSE 流式上传进度
- 多轮对话与简单指代消解
- 按角标对照原文、受权历史回放和按轮分析
- 实时检索质量与相似度展示
- FastAPI Swagger 接口文档
- Docker Compose 启动

## 技术栈

前端

- Vue 3
- TypeScript
- Vite
- Tailwind CSS
- lucide-vue-next

后端

- FastAPI
- Pydantic v2
- StreamingResponse

RAG 核心

- ChromaDB
- sentence-transformers
- rank-bm25
- jieba

文档解析

- Markdown / TXT
- pypdf
- python-docx

LLM

- OpenAI
- Anthropic Claude
- 智谱 GLM
- 通义千问

部署

- Docker
- Docker Compose
- Nginx

## 架构速览

```text
Browser
  |
  |  Vue 3 SPA
  v
frontend-vue/
  - AccountWorkspace / ReadingDesk: 账号会话与阅读工作区
  - SourceReader / AnswerAnalysis: 原文对照、证据去向与追踪摘要
  单机 local 模式
  - LibraryPanel: 上传、删除、查看文档 chunk
  - ChatPanel: 流式对话、引用标记、原文证据卡片
  - BrainPanel: 实时日志流、相似度仪表、回答追踪摘要
  |
  |  /api/*
  v
backend/
  - main.py: FastAPI 应用入口
  - api/sse.py: 对话 SSE 接口
  - api/upload.py: 文档上传接口
  - api/routes.py: 文档列表、删除、统计、非流式对话
  - services/chat_service.py: 会话、检索、生成编排
  - adapters/streaming_ingestion.py: 文档摄入事件流
  |
  v
rag/
  - ingestion.py: 文档读取、分块、入库
  - chunker.py: Markdown/段落感知分块
  - embedder.py: SentenceTransformer 封装
  - vectordb.py: ChromaDB 访问层
  - retriever.py: 向量检索、BM25、Hybrid、Rerank
  - citation.py: 引用 Prompt 与解析
  - llm.py: 多 LLM 提供商封装
  - conversation.py: 多轮对话和指代消解
```

## 快速开始

> **仅用于全新环境或隔离副本。** 有旧数据时，升级或启动新镜像前先停写，对关系库、
> `chroma_db/`、`data/documents/` 和 `data/originals/`（如有）做同一时点的快照备份，
> 在隔离环境验证恢复。不要把下列命令指向真实库、原卷或原目录。
> Alembic 只升级关系库结构，**未接管旧集合**，不会从 Chroma 自动认领、回填或重建文档版本。

### 1. 克隆项目

```bash
git clone https://github.com/xiyue188/RAG.git
cd RAG
```

### 2. 配置环境变量

```bash
cp -n .env.example .env
```

推荐先用智谱作为默认演示模型：

```env
LLM_PROVIDER=zhipu
ZHIPU_API_KEY=your-zhipu-api-key
ZHIPU_MODEL=glm-4-flash-250414
```

如果你想切换到 OpenAI，可以这样写：

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-openai-key
OPENAI_MODEL=gpt-4.1-mini
```

### 3. 本地开发启动

后端（项目根目录，Bash）。首次演练使用新临时 SQLite 文件。在同一终端、同一虚拟环境中，
迁移与服务都从 `config.DATABASE_URL` 取库地址；迁移失败就停下，不能跳过或另换空库启动。

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt

db_dir=$(mktemp -d) &&
export DATABASE_URL="sqlite+aiosqlite:///$db_dir/app.db" &&
python -m alembic upgrade head &&
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Windows PowerShell 可用 `.\venv\Scripts\Activate.ps1` 激活环境。装好依赖后执行：

```powershell
$db = [IO.Path]::GetTempFileName().Replace('\', '/')
$env:DATABASE_URL = "sqlite+aiosqlite:///$db"
python -m alembic upgrade head
if ($LASTEXITCODE -eq 0) { python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000 }
```

重启核对数据时保留同一个 `DATABASE_URL`，不要重新生成临时路径。使用独立工作目录，
仅切换关系库不会隔离 Chroma 和原件。

前端：

```bash
cd frontend-vue
npm install
npm run dev
```

访问地址：

- 前端: `http://localhost:3000`
- 后端接口文档: `http://localhost:8000/docs`
- 就绪: `http://localhost:8000/health`；存活: `http://localhost:8000/live`

#### 可选的 M3A 身份和知识库联测

正式 Vue 通过 `GET /api/v1/auth/mode` 区分单机与账号模式。浏览器访问的来源必须和 `AUTH_ORIGIN` 完全一致。使用隔离的全新数据库并停止旧服务，完成上文迁移后，在同一个 PowerShell 窗口运行以下命令。不要使用个人库存或真实口令。[离线样稿](docs/prototypes/DeepBlue-Brain-login-v1.html) 的示例账号不能用于真实登录。

```powershell
$env:AUTH_ORIGIN = 'http://127.0.0.1:3000'
$env:AUTH_ALLOW_LOCAL_HTTP = 'true'
python -m scripts.create_user reader
if ($LASTEXITCODE -eq 0) { python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 }
```

另开终端进入 `frontend-vue`，运行 `npm run dev -- --host 127.0.0.1 --strictPort`，访问 `http://127.0.0.1:3000`。Vite 代理 `/api` 到本机 8000 端口。终端隐藏输入两次 15 至 128 字符的口令。开户仅创建普通用户。回环 HTTP 仅供隔离本机使用。已有账号却漏配来源时，服务拒绝匿名业务访问。切换模式先停写并重启。禁用或删除配置不会授予旧资料访问权。

身份接口前缀为 `/api/v1/auth`。`POST /login` 提交 username 和 password，`GET /me` 读回当前账号，`POST /logout` 确认退出。写请求须带完全一致的浏览器 Origin，后续请求由浏览器携带 HttpOnly Cookie。未选知识库时为个人问答，发送 `use_retrieval=false`。新问题省略 session_id，追问使用服务端返回的 ID。新建对话保留本人的服务端记录。离线测试使用替身，实际启动后发送问题可能调用配置的真实模型。

正式 Vue 已接入知识库。登录后选择「知识库管理」，新建或打开库。所有者和编辑者可上传文件，在「处理记录」查看自己的结果。发布后打开原文预览，选定文档再进入问答。阅读、对照和分析使用同一次回答。新库初始为空，单机资料保持原归属。每份上限 10 MiB，支持文本 PDF、DOCX 正文与表格、UTF-8 的 MD/TXT。PDF 每页都需要文字层，未集成 OCR。

同名替换要确认当前版本。失败时旧版仍可问答，重新选择同名修正稿会生成关联的新任务。「清空」只取消本次问答的文档勾选，预览和文件继续保留，点「全选」可恢复全库范围。账号版尚未提供文档移除或物理删除。回执中断时先核对结果。个人任务不会随退出登录取消，失去写权限将终止未发布任务。当前只支持单进程，重启后未完成的账号任务需要重新选文件。预览最多返回 100 个片段或 12,000 个字符，封皮独立于原件。迁移头为 `f30913dfad3e`，仅在隔离库按前文升级。

添加成员前，请对方点侧栏底部账号，在「我的账号」中复制当前登录名和完整账号编号，经双方确认的渠道提供给库主。库主从「成员」进入「添加成员」，默认授予阅读权限。编号用于防止单项误填，两项信息同时指向错误账号时仍可能误加。确认对方身份和分享意愿后再授权。不要发送口令或登录凭据。

| 任务 | `/api/v1` 下的接口与约束 |
|---|---|
| 列库、建库 | `GET /libraries`，`POST /libraries` 收 `name`。建库人是固定 Owner。 |
| 维护成员 | Owner 用 `GET /libraries/{kb_id}/members` 查成员。`PUT` 同路径传 `username`、`role`（`editor` 或 `viewer`）与一个标识。新增只带对方 `account_id`，改角色只带原 `member_id`。两项标识同时传、缺失或为空都拒绝。`DELETE /libraries/{kb_id}/members/{member_id}` 移除一次授权。409 或回执中断时先读名单核对。 |
| 上传与核对 | `POST /libraries/{kb_id}/uploads` 接收 multipart `file` 和 UUID `operation_id`，替换另带 `document_id` 与 `expected_version`，重试带 `retry_of`。202 表示已受理。`GET /libraries/{kb_id}/tasks` 可按 `operation_id` 查询，`/tasks/{task_id}` 查单次任务。 |
| 文件预览 | `GET /libraries/{kb_id}/documents/{document_id}/versions/{version_id}/preview` 仅返回当前版提取文字。以上上传、任务及预览接口的非库主请求均须带 `X-Library-Member`，值为当前 `member_id`。 |
| 查目录与提问 | `GET /libraries/{kb_id}/documents` 只列已发布版本。`POST /chat/message` 和 `/chat/stream` 携带 `question`、`kb_id`。省略 `document_ids` 取全库已发布版本，数组只选指定文档，`[]` 表示无文档依据。变更范围需新建问答。 |

从仓库根运行 `python -m pytest tests/test_libraries.py tests/test_library_chat.py tests/test_retrieval_snapshot.py -q`，可用临时库、合成向量和模型替身验证双账号访问、引用与撤权。使用下文的浏览器环境运行 `node docs/prototypes/check-library.cjs` 可单独复验离线样稿。详见 [M3A-07](docs/plans/M3A-07-libraries.md)。

在仓库根运行 `python -m pytest tests/test_identity_access.py tests/test_readiness.py -q` 可离线验证，不需手动开户。参见 [ADR-008](docs/decisions/ADR-008-local-identity.md)。

浏览器回归使用可被 Node 加载的 Playwright 和 Chromium，按需指定 `CHROME_PATH` 和 `TEST_PYTHON`。在 `frontend-vue` 运行 `npm run build`、`node tests/startup.cjs`、`node tests/login-view.mjs`、`node tests/library-view.mjs` 和 `node tests/identity-browser.cjs`。最后一项在 `.tmp/identity-e2e-*` 中创建合成数据，启动并重启回环服务，核对授权、引用和追踪号，退出时停止服务。未确认退出时先重试，再交给下一位使用者。

在同一目录运行 `node tests/trusted-chat-browser.cjs dist`，可复验正式构建上的历史恢复、原范围追问、引用定位、手机布局和撤权。脚本核对三次提问只产生三次生成请求。

需要亲自试用时，可在完成上述构建后从仓库根运行以下 PowerShell 命令。仅供本机临时体验，绑定回环地址。使用合成账号 `alice`、`bob` 和测试口令 `only synthetic password`。前者拥有「海洋科学」，后者初始无权。SQLite、Chroma、登录、问答流和权限检查真实运行，嵌入与生成使用固定替身，无法评估模型效果。请勿导入个人资料或用于公网部署。

```powershell
$sample = New-Item -ItemType Directory -Path (Join-Path .tmp ('identity-e2e-' + [guid]::NewGuid().ToString('N'))) -Force
.\venv\Scripts\python.exe -u tests/identity_browser_server.py $sample.FullName 8765 frontend-vue/dist --library
```

打开进程打印的 `LOCAL_READY` 地址。回车停止。重启使用同一目录与端口可核对之前的操作。`carol` 可作为第三个测试账号，口令与上述相同。可在 `frontend-vue` 运行 `node tests/documents-browser.cjs dist`，自动用临时库验证所有者、编辑者与阅读者三条路径。详见[文档验收记录](docs/reviews/2026-12-15-M3A-08.md)。

#### 证据研究接口

按上文启动**账号模式**并登录，上传两份 TXT，正文分别为「北区网络补贴每月 100 元。」和「南区网络补贴每月 150 元。」。使用同一登录会话，写请求带匹配的 `Origin`。从 `GET /api/v1/libraries` 取得当前库编号，提交 `POST /api/v1/research`。

```json
{"goal":"每月网络补贴是多少？","kb_id":"替换成当前库编号","strategy":"adaptive","mode":"strict"}
```

收到 `202` 后用 `GET /api/v1/research/{trace_id}` 读状态。两份文件都进入上下文时，可观察到 `search → metadata → metadata`，报告 `reason=clarify`，并列两个地区的摘录。补充条件时向同一创建接口提交**完整问题**与父运行编号。

```json
{"goal":"北区每月网络补贴是多少？","parent_trace_id":"替换成上次的追踪号"}
```

新运行只继承原资料范围，保留父报告。也可从本人成功的知识库问答 `metadata.trace_id` 发起。省略 `document_ids` 取当前库发布版或父选区，传数组可缩小范围，`[]` 为空。本人通过 `GET /api/v1/research?limit=20` 查看列表，用 `next_before` 作为下次的 `before`。成员授权或资料版本失效后，旧报告与游标均不可用。用 `POST /api/v1/research/{trace_id}/cancel` 取消，重试另建运行。

`running` 仅表示已受理。`ok` 有完整摘录，`no_answer` 需要查看 `report.reason` 区分证据不足、冲突、澄清与预算等情况。另有 `error`、`cancelled`、`unknown`。逐步检查 `steps[].added`、`report.claims[].citations`、`report.evidence` 和 `report.cost`。回放不会触发新检索。

研究默认 `adaptive`，可选 `direct` 或 `fixed`。`strict`（默认）和 `smart` 当前都只抽取授权资料，普通问答保持原策略。研究采用本地中文规则，适用范围见[对照评测](docs/eval/research.md)。运行 `python scripts/eval_research.py --details` 可离线复验。[研究视图 V1](docs/prototypes/DeepBlue-Brain-research-v1.html) 是独立合成样稿，正式 Vue 暂无研究入口。

### 4. Docker 启动（单副本）

使用支持 `up --wait --wait-timeout` 的 Docker Compose 插件。配置独立的 `POSTGRES_PASSWORD`
和未使用过的 `COMPOSE_PROJECT_NAME`，核实 `postgres_data` 卷及以下宿主机目录均为新建或隔离副本。
项目名只隔离命名卷，不隔离绑定目录或固定容器名。确保目录可由容器用户（UID 1000）写入。

```bash
mkdir -p chroma_db data/documents data/originals logs models
docker compose up -d --build --wait --wait-timeout 240
```

也可在同样的前提下用 `bash deploy.sh --confirm-isolated` 或 `deploy.bat --confirm-isolated`。
该参数仅表示已人工核实隔离，不会自动备份或隔离数据。

Compose 把后端的 `DATABASE_URL` 指向 `postgres:5432`，覆盖本地地址。每次后端容器启动时，
镜像先用这份配置执行 `python -m alembic upgrade head`，成功才启动单进程 Uvicorn。
迁移失败则后端退出，不自动重试。检查 `docker compose logs backend`，保留失败现场，
不要删卷或绕过迁移。前端依赖后端 `/health` 就绪，不以 `/live` 代替。
旧版后端即使缺表也可能返回 200，不能用旧探针验收新版迁移。

原件目录 `./data/originals/` 持久挂载到 `/app/data/originals/`，不打入镜像，也不要提交到 Git。

启动后访问：

- 前端: `http://localhost`
- 后端接口文档: `http://localhost:8000/docs`
- 就绪: `http://localhost:8000/health`；存活: `http://localhost:8000/live`

## 文档版本与升级边界

本地工作区只列出关系库已发布的活动版本，使用带模型标识的独立 Chroma 集合。**旧脚本索引不会自动出现在工作区**，空列表不表示原件已删除。旧数据请先核对一致备份，勿直接重建或清库。实验脚本用于独立空集合，不用于替换工作区文档。

同名替换需要确认，单次只传一个文件，三个上传端点均使用查询参数 `document_id` 和 `expected_version`（来自列表的 `version_id`）。删除仅从活动列表和后续检索移除，历史切片及原件保留。中断时先刷新核对，异步任务查最终状态。详见 [版本发布决策](docs/decisions/ADR-007-document-publication.md)。

## 推荐体验路径

1. 打开页面。
2. 在左侧知识库上传文档。
3. 等待右侧日志流显示解析、分块、Embedding、入库完成。
4. 在中间对话框发问。
5. 观察右侧实时检索日志流，确认命中文档和生成状态。
6. 点击回答中的来源标记，查看原文证据卡片。
7. 在分析面板核对本轮回答来源、状态、引用数量和追踪 ID。

## 配置说明

常用配置都集中在 `.env` 中，由 `config.py` 统一读取。

```env
LLM_PROVIDER=zhipu
ZHIPU_API_KEY=your-key
ZHIPU_MODEL=glm-4-flash-250414

OPENAI_MODEL=gpt-4.1-mini
ANTHROPIC_MODEL=claude-sonnet-4-20250514
QWEN_MODEL=qwen3.6-plus

TOP_K_RESULTS=3
SIMILARITY_THRESHOLD=0.7
ENABLE_HYBRID=true
BM25_WEIGHT=0.3
VECTOR_WEIGHT=0.7
HYBRID_TOP_K=20

CHUNK_SIZE=500
CHUNK_OVERLAP=100

LOG_LEVEL=INFO
ALLOWED_ORIGINS=http://localhost,http://localhost:3000
```

### 支持的文档格式

| 格式 | 解析方式 | 限制 |
|---|---|---|
| `.md` | 直接读取 | 按标题层级切分，效果最好 |
| `.txt` | 直接读取 | 无结构信息，按段落切分 |
| `.pdf` | pypdf 文本抽取 | **扫描件（图片型 PDF）抽不出内容**，需要 OCR |
| `.docx` | python-docx | 只取段落文本，表格与图片中的文字会丢失 |

单文件上限 10 MB。

`.md` 效果最好的原因是分块器能利用标题层级：每个 chunk 携带
`h1/h2/h3` 上下文，检索命中后能知道它在文档结构中的位置。
纯文本只能按段落切，语义边界更模糊。

### 常见补充项

- `HF_ENDPOINT=https://hf-mirror.com`，适合国内环境下载模型较慢时使用。
- `.env` 不要提交到 Git。
- `chroma_db/`、`logs/`、`frontend-vue/dist/`、`node_modules/`、`venv/` 都是本地运行或构建产物。

## 主要接口

- `POST /api/v1/chat/stream`: SSE 流式问答。
- `GET /api/v1/chat/stream-get`: 兼容 EventSource 的流式问答。
- `POST /api/v1/chat/message`: 非流式问答。
- `POST /api/v1/documents/upload/stream`: SSE 流式文档上传。
- `POST /api/v1/documents/upload`: 同步文档上传。
- `GET /api/v1/documents?include_chunks=true`: 查看文档与 chunk 列表。
- `GET /api/v1/documents/{file_name}/chunks?expected_version=...`：核对版本后预览。
- `DELETE /api/v1/documents/{file_name}?expected_version=...`：退役指定版本，冲突返回 409。
- `POST /api/v1/documents/upload/async`：返回任务；`GET /api/v1/documents/tasks/{task_id}`：查询结果。
- `GET /api/v1/stats`: 查看系统统计。
- `GET /health`: M2.5-03 就绪契约，关系库不可用、结构或迁移版本不符时应返回 503。
- `GET /live`: M2.5-03 进程存活检查，不代表数据库就绪。


## 目录说明

```text
rag-project/
  backend/              FastAPI Web 层
  rag/                  RAG 核心逻辑
  frontend-vue/         Vue 前端
  data/documents/       示例/本地文档目录
  data/originals/       文档原件持久目录
  chroma_db/            本地 ChromaDB 数据目录
  scripts/              调试和验证脚本
  config.py             配置入口
  requirements.txt      Python 依赖
  docker-compose.yml    Docker 编排
  Dockerfile.backend    后端镜像
```


## License

MIT
