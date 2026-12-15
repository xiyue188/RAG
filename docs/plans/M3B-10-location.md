# M3B-10-location · 原文定位与句段关联纯函数

## 状态与范围

- 核心实现及审查记录见[联合复验](../reviews/2026-12-15-M3B-10-11.md)。可信问答 V1 HTML 待所有者确认。
- 实际范围：新增纯函数后，按 M3B 整体授权接入 `chat_service.py` 的引用回执与成功快照、`CitationOccurrenceInfo` API 契约和只读回放校验；不改数据库 schema、不读取原件、不补造 PDF 页码。
- 目标：为一次问答的引用响应与后续回放提供可复验的 chunk 原文定位事实，并把引用角标按答案文面偏移关联到句段范围。
- 不做：不调用原件、不猜 PDF 页码、不从文件名或 `doc_key` 推断身份、不判断语义支持/矛盾、不把句段锚定写成 `Citation.verified`，不复制原文到运行快照。

## 基线与事实

- `rag/chunker.py` 写入 `char_start` / `char_end`，定义为提取文本的 Python 字符坐标，区间为半开 `[char_start, char_end)`；切片正文应等于原文的同一区间，但本纯函数只接收检索结果，不能重新读取原文证明更多事实。
- 发布索引在 `backend/services/publication.py` 为每个结果写入 `document_id`、`version_id`、`doc_key`、`seq`，向量库检索结果的 chunk 身份来自结果 `id`。
- `rag/citation.py` 的 `InlineCitations` 已将角标偏移记录为格式化答案中的 UTF-16 code-unit 偏移；偏移指向 `[number]` 的起点。答案中的 emoji 可能使 Python code-point 索引和该坐标不同。
- 现行链路以 `answer_offset` 记录角标，再从已格式化的最终答案计算确定性文面句段范围；这是可重复的字符区间，不是语义句法判断或支持验证。

## 方案取舍

| 方案 | 做法 | 收益与代价 |
| --- | --- | --- |
| A · 严格元数据定位（采用） | 只接受结果 `id`、`metadata.document_id/version_id/seq/char_start/char_end` 的可验证组合；缺任一必要字段返回 `None`。 | 不制造稳定身份或坐标；旧索引会显式“无法定位”，但不能为旧结果提供假精度。 |
| B · 兼容推断 | 用 `doc_key`、`id` 前缀或文件名补齐缺失身份与版本。 | 旧数据表面可展示，但无法证明替换版本、同名文件和跨库边界，违反回放契约，退出条件是任何碰撞或撤权误绑。 |
| C · 重新读取原件校验 | 函数通过原件存储核对切片文本和页/字符坐标。 | 证明力更强，但破坏纯函数、增加 IO 与权限边界，且页映射仍未由当前索引保存；留给后续原件读取模块。 |

选择 A 的反方检验是：若实际调用方只能提供旧的 `doc_key` 和 chunk ID，严格函数会返回空定位；这应暴露数据契约缺口，而不是静默把历史结果升级为可回放事实。若未来需要兼容旧索引，应先另立版本化迁移和反向读回计划。

## 契约

### `build_locator(doc: dict) -> dict | None`

输入是一条原检索结果，至少含 `id`、`document`、`metadata`。返回值只包含可由该结果直接证明的事实：

```python
{
    "document_id": str,
    "version_id": str,
    "chunk_id": str,
    "seq": int,
    "char_start": int,
    "char_end": int,
}
```

约束：

- `document_id`、`version_id`、`chunk_id` 必须是非空字符串；三者不互相推导。`chunk_id` 来自结果 `id`，文档和版本身份只来自 metadata。
- `seq` 必须是非布尔非负整数；`char_start`、`char_end` 必须是非布尔非负整数且 `char_start <= char_end`。空区间不自动视为错误，允许后续调用方区分零长度提取；但正文存在时应由调用方/上游切片契约保证非空。
- `document` 必须是字符串，且 `char_end - char_start == len(document)`。这个检查保证返回的区间长度与检索到的提取正文一致，但不声称已重新读取原文，也不把 Python 字符坐标转换成 UTF-16。
- `page`、`page_start`、`page_end` 等页字段不在当前返回值中。即使 metadata 中偶然出现页码，也不复制，因为当前拼接提取链没有稳定的 chunk-to-page 证明。
- 输入类型、字段缺失、错误类型、空身份、负坐标、区间长度不一致均返回 `None`，不抛出业务异常，不修改输入。函数不接受额外 fallback。

### `attach_sentence_spans(answer: str, occurrences: list[dict]) -> list[dict]`

输入 `answer` 是已经格式化、可展示的答案文本，角标形如 `[1]`；`occurrences` 是按 `answer_offset` 升序提供的扁平引用 occurrence，每项至少含 `number`、`chunk_id`、`answer_offset`，其中偏移单位是 UTF-16 code units，并指向对应 `[number]` 的起点。

输出按输入顺序返回 occurrence 的浅复制，并附加：

```python
{
    "sentence_idx": int,   # 从 0 开始，按答案中句段首次出现顺序
    "start_utf16": int,    # 句段起点，含前导文本但不跨越上一句
    "end_utf16": int,      # 句段终点，半开，包含后置角标
}
```

句段规则：

- 句末边界只认文面标点 `。！？!?`、英文句号 `.`、换行，以及答案结尾；连续的句末标点和紧随其后的右引号/右括号/右方括号等闭合符号归入同一句段。换行作为边界时，空行不产生空句段。
- 后置角标前的句末标点仍属于该句，角标属于该句的尾部，因此 `answer_offset` 位于 `[start_utf16, end_utf16)` 内；同一句重复引用或多来源引用得到相同 `sentence_idx/start_utf16/end_utf16`，不会去重。
- `sentence_idx` 是文面分段编号，不是语义句法分析结果；函数不判断角标对应的 chunk 是否支持该句，也不校验内容相似度。
- 只返回能在答案中精确核对的 occurrence。非法 number、chunk_id、offset、offset 非 UTF-16 边界、offset 不指向对应 `[number]`、重复 offset 或越过答案范围的 occurrence 被忽略；合法 occurrence 的原字段保持不变。
- 句段起止以 UTF-16 code units 返回，能够覆盖 emoji 和中英文混排。内部可用 Python code-point 扫描，但必须显式转换偏移，不得把 `len(answer[:i])` 当成 UTF-16 长度。
- 同一个答案中的句段扫描确定一次；输出稳定依赖答案文本和 occurrence 偏移，不依赖输入分包、检索排序之外的共享状态。

## 影响与失败恢复

- `build_locator` 与 `attach_sentence_spans` 本身无 IO、无共享可变状态、无模型调用；生产调用方在引用生成后计算坐标，并在成功事务中与答案/证据快照一起保存。
- 定位失败只返回 `None`，由未来响应/回放层呈现“未记录/不可定位”；不能用文件名、页码或当前索引重算补齐。
- 句段关联失败 occurrence 被省略，不能扩大到附近句子；调用方仍可保留原 `answer_offset` 事实。
- 坐标函数不写库、不改变历史、不决定权限；定位字段只随已授权引用返回，历史回放仍先按运行及原库授权核对。没有 schema 迁移；若接口或快照反例出现，移除可选 locator/span 输出并保留原角标事实，不需要删除答案或旧运行。
- 最大风险是边界规则与后续答案格式化策略不一致。测试固定“角标已在展示答案中、offset 指向角标起点”的前提，并用中英句末、重复、多标、emoji、换行和非法偏移覆盖反例。

## 实施与验证顺序

1. 纯函数失败用例先于实现创建，覆盖身份缺失、错误坐标、页码不猜、UTF-16 代理对和句段边界。
2. 定向复核先发现 6 个反例：畸形回放会 503 或误标完整、strict 未检索文案失真、句段跨度未贯通、缺角标仍可提交；修后定向命令 `pytest tests/test_run_replay.py tests/test_stream_citations.py tests/test_chat_persistence.py -q` 实测 `52 passed`。
3. 后端全量 986 项通过，发生在独立审查修复之前。之后按受影响路径复验，结果单列。
4. 浏览器已在桌面和 390×844 检查可信问答 V1；该检查覆盖原文定位入口、分析集合、撤权/过期隐藏、策略不改写历史和手机无横向溢出。它是离线合成数据原型，不是正式 Vue/真实接口验证。
5. 回放会校验角标和保存答案的 UTF-16 句段范围。检测到相互矛盾的记录时隐藏证据并返回 `corrupt`。

## 验收与未测项

仅当索引提供完整文档、版本、切片标识和匹配正文长度的坐标时输出定位。缺必要字段时省略定位。未验证 PDF 页映射、PostgreSQL 并发、真实模型质量与语义支持。
