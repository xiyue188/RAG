"""Extractive, observation-only policy for bounded research."""

import re
from dataclasses import dataclass
from datetime import date
from unicodedata import normalize

from .types import Action, Assessment, Passage


_DURATION = ('工作日', '小时', '分钟', '个月', '天', '日', '周', '月', '年', '秒')
_MONEY = ('万元', '元')
_UNITS = (*_DURATION, *_MONEY, '人', '次', '份', '个', '件', '本', '张', '学分', '公里', '%')
_UNIT = '|'.join(_UNITS)
_NUMBER = re.compile(rf'(\d+(?:\.\d+)?|[零一二两三四五六七八九十百千万]+)({_UNIT})')
_FREQUENCY = re.compile(r'(?:每个?|按|/)(天|日|周|月|年|次|人)')
_BOUND = re.compile(r'(?P<upper>最多|最长|最高|至多|不超过|不得超过|上限)|至少|最少|最低|不少于|不得低于|下限')
_DENIAL = re.compile(r'并非|并不是|不是|不为')
_UNCERTAIN = re.compile(
    r'[?？]|是否|待定|未定|未明确|未确定|未通过|未执行|未生效|尚未|暂未|拟定|草案|提案|作废|已取消|已废止|假设|例如|示例|误传')
_SCOPE = re.compile(r'\d{4}年|[\u4e00-\u9fffA-Za-z]{1,4}?(?:地区|校区|分区|区|省|市|人间|类别)|兼职|全职|正式员工|实习生')
_REFERENCE = re.compile(r'(.+?)(?:适用|执行|采用|使用|参照|按照)([^，。；]{1,16}?(?:标准|方案|细则|办法|规定))')
_LINK = re.compile(r'(?:[:,]|人民币|标准|如下|金额|数额|发放|需要|应为|为|是|可|需|共|约|计|限|发|有|达|按|给|仅)*')
_SEPARATOR = re.compile(r'以及|并且|[、,;。?!和与及]')


@dataclass(frozen=True)
class _Target:
    label: str
    topic: str
    units: tuple[str, ...]
    frequency: str
    bound: str
    predicate: str


@dataclass(frozen=True)
class _Fact:
    passage: Passage
    quote: str
    value: str
    scope: str
    context: Passage | None = None


def _compact(text: str) -> str:
    return ''.join(normalize('NFKC', text).split()).replace('的', '')


def _frequency(text: str) -> str:
    periods = _FREQUENCY.findall(text.replace('每人每', '每'))
    return ''.join(dict.fromkeys(period.replace('天', '日') for period in periods))


def _bound(text: str) -> str:
    match = _BOUND.search(text)
    return (match.lastgroup or 'lower') if match else ''


def _units(question: str) -> tuple[str, ...]:
    explicit = re.search(rf'(?:多少|几)({_UNIT})', question)
    if explicit:
        return (explicit[1],)
    if '次数' in question:
        return ('次',)
    if re.search(r'多久|多长|时长|期限|[修效限]期|天数', question):
        return _DURATION
    if re.search(r'钱|费|金额|押金|津贴|补贴|补助|补(?:是|$)|价格|租金|工资|奖金|额度', question):
        return _MONEY
    return _UNITS


def _target(question: str) -> _Target:
    label = re.sub(r'^(?:请问|请列出|请说明|请给出|那么|那)', '', question).rstrip('呢吗')
    label = re.sub(r'(?:分别)?(?:需要|要交|发放|发|是|为|要|需)?(?:多少|几|多久|多长时间).*$', '', label)
    topic = _subject_text(label)
    topic = re.sub(r'^(.{2,})(?:次数|金额|数额|天数)$', r'\1', topic)
    predicate = ''
    boolean = re.search(r'是否|能否|可否|能不能|可不可以', topic)
    if boolean:
        predicate = re.sub(r'^也?(?:可以|可|能)?', '', topic[boolean.end():])
        topic = topic[:boolean.start()]
    return _Target(label, topic, _units(question), _frequency(question), _bound(question), predicate)


def _valid_cell(header: str, cell: str) -> bool:
    if not cell or _UNCERTAIN.search(cell) or cell in ('-', '无', '未知', '缺失'):
        return False
    if header.endswith(('日期', '生效日', '截止日')):
        try:
            date.fromisoformat(cell.replace('年', '-').replace('月', '-').rstrip('日'))
        except ValueError:
            return False
    units = _units(header)
    if units != _UNITS:
        number = _NUMBER.fullmatch(cell)
        return bool(number and number[2] in units)
    return True


_TABLE_PERIOD = r'(?P<period>每(?:天|日|周|月|季度|季|年))'
_LIST_REQUEST = re.compile(
    r'(?:请)?(?:列出|列举|汇总)(?P<title>《?[^，,、:;。!?《》]+表》?)(?:中|内)?(?:明确)?(?:列出|列明|记录)?的?'
    rf'(?:所有|全部|各)?地区[、,]{_TABLE_PERIOD}金额(?:、|,|和|与|以及|及)(?:各自|对应)?的?生效日(?:期)?'
    r'(?:,(?:请)?(?:逐行列出|(?:不要|不得|不能)(?:省略|遗漏)任何一行))?[。!?]?')
_REGIONAL_ROW = re.compile(
    r'(?P<region>[\u4e00-\u9fffA-Za-z]{1,16}?(?:地区|区|省|市|县|州|镇|乡|村|城))[:,]?'
    rf'{_TABLE_PERIOD}(?:金额)?[为:]?\d+(?:\.\d+)?万?元,'
    r'(?:自)?(?P<year>\d{4})年(?P<month>\d{1,2})月(?P<day>\d{1,2})日(?:起)?生效')


def _continuous_table(goal: str, passages: tuple[Passage, ...]) -> Assessment | None:
    """Validate the whole named table before normal clause splitting loses row boundaries."""
    def compact(value):
        return ''.join(normalize('NFKC', value).split())

    request = _LIST_REQUEST.fullmatch(compact(goal))
    if not request:
        return None
    title = request['title'].strip('《》')
    matches = []
    for p in passages:
        heading, separator, body = compact(p.text).partition(':')
        if separator and heading.strip('《》') == title:
            matches.append((p, body))
    gap = Assessment('insufficient', (dict(target=goal, state='gap', text='', citations=[]),),
                     (Action('search', title),))
    if len(matches) != 1:
        return gap
    p, body = matches[0]
    rows = body.removesuffix('。').split(';')
    if not p.id.strip() or not p.version_id.strip() or len(rows) < 2:
        return gap
    regions = set()
    for row in rows:
        match = _REGIONAL_ROW.fullmatch(row)
        if not match or match['period'] != request['period'] or match['region'] in regions:
            return gap
        if _UNCERTAIN.search(row) or re.search('未知|缺失|未填|未注明', match['region']):
            return gap
        try:
            date(int(match['year']), int(match['month']), int(match['day']))
        except ValueError:
            return gap
        regions.add(match['region'])
    return Assessment('sufficient', (dict(target=goal, state='found', text=p.text, citations=[p.id]),))


def _table(goal: str, passage: Passage) -> Assessment | None:
    """Only a self-contained table with explicit requested columns can close a list request."""
    request = re.match(r'^(?:请)?(?:列出|列举|汇总)(?:所有|全部|各)?(.+)', goal)
    if not request or not passage.id.strip() or not passage.version_id.strip():
        return None
    fields = [name for name in _SEPARATOR.split(request[1]) if name]
    lines = [line for line in passage.text.splitlines() if line.strip()]
    rows = [re.split(r'[|｜\t]', line.strip(' |｜')) for line in lines]
    if len(fields) < 2 or len(rows) < 2:
        return None
    headers = [_compact(c) for c in rows[0]]
    if any(headers.count(name) != 1 for name in fields):
        return None
    columns = [headers.index(name) for name in fields]
    for row in rows[1:]:
        if len(row) != len(headers) or not all(_valid_cell(headers[i], _compact(row[i])) for i in columns):
            return None
    claims = tuple(dict(target=goal, state='found', text=line, citations=[passage.id]) for line in lines[1:])
    return Assessment('sufficient', claims)


def _subject_text(text: str) -> str:
    return _FREQUENCY.sub('', _BOUND.sub('', text)).replace(',', '')


def _value(target: _Target, text: str, topic: str) -> str:
    """A number needs a local link to the subject, including any requested qualifiers."""
    if _UNCERTAIN.search(text):
        return ''
    body = _subject_text(text)
    before, matched, tail = body.partition(topic)
    if not matched or before.endswith(('非', '不含', '除外')):
        return ''
    if target.predicate:
        prefix, predicate, after = tail.partition(target.predicate)
        if not predicate or after.strip('。;!'):
            return ''
        if re.fullmatch(r'(?:也|均|同样)?(?:可以|允许|可|能|不|不能|不得|不予|禁止)?', prefix):
            return 'no' if re.search('不|禁止', prefix) else 'yes'
        return ''
    if re.search(r'不|并非|禁止|取消|未发|无权|否决', body):
        return ''
    frequency, bound = _frequency(text), _bound(text)
    if target.frequency and frequency != target.frequency:
        return ''
    if target.bound and bound != target.bound:
        return ''
    number = _NUMBER.search(tail)
    if not number or number[2] not in target.units or _NUMBER.search(tail, number.end()):
        return ''
    if number[2] in _MONEY and bound and not target.bound:
        return ''
    if not _LINK.fullmatch(tail[:number.start()]):
        return ''
    if tail[number.end():].startswith(('是', '为', '指', '属于', '对应', '用于')):
        return ''
    if number[2] == '年' and re.fullmatch(r'\d{4}', number[1]):
        return ''
    amount = number[1].rstrip('0').rstrip('.') if '.' in number[1] else number[1]
    return bound + amount + number[2] + '/' + frequency


def _clauses(passages):
    for p in passages:
        if not p.id.strip() or not p.version_id.strip():
            continue
        for sentence in re.split(r'(?<=[。！？!?；;])|(?<![：:\r])\r?\n(?![ \t]*(?:每|\d))', p.text):
            # A trailing qualification can invalidate the preceding amount.
            first = _compact(re.split('[，,]', sentence, 1)[0])
            conditional = _SCOPE.search(first) and not _NUMBER.search(first)
            parts = [sentence] if conditional or _UNCERTAIN.search(sentence) else re.split(r'(?<=[，,])', sentence)
            for part in parts:
                if part.strip():
                    yield p, part.strip(), _compact(part)


def _missing_scope(target: _Target, text: str) -> str:
    scopes = _SCOPE.findall(re.sub('仅限|适用于|针对', '', text))
    return ''.join(s for s in scopes if s not in target.label)


def _collect(target, clauses, following):
    facts, partial, references, hints = [], [], [], []
    denials = []
    for p, quote, text in clauses:
        reference = _REFERENCE.match(text)
        if reference and target.topic.startswith(reference[1]) and not _UNCERTAIN.search(text):
            references.append((p, quote, reference[2], target.topic[len(reference[1]):]))
        body = _subject_text(text)
        scope = _missing_scope(target, text)
        if target.topic not in body:
            # A shared suffix can expose competing scopes, never prove the full target.
            if scope and not _SCOPE.search(target.topic) and body.startswith(scope):
                subject = body[len(scope):].split('为')[0]
                subject = _NUMBER.split(subject, 1)[0].rstrip('是:')
                if len(subject) >= 3 and target.topic.endswith(subject):
                    value = _value(target, text, subject)
                    if value:
                        hints.append(_Fact(p, quote, value, scope))
            continue
        value = _value(target, text, target.topic)
        if value:
            facts.append(_Fact(p, quote, value, scope))
            continue
        partial.append((p, quote))
        if not target.predicate and _DENIAL.search(text):
            denied = _value(target, _DENIAL.sub('', text), target.topic)
            if denied:
                denials.append(_Fact(p, quote, denied, scope))
            continue
        # A title can license only the beginning of the immediately following block.
        if not p.text.rstrip().endswith(quote) or _NUMBER.search(text):
            continue
        next_clause = following.get((p.document_id, p.version_id, p.index + 1))
        if next_clause:
            neighbor, excerpt, continuation = next_clause
            combined = text.rstrip('。:，,') + continuation
            value = _value(target, combined, target.topic)
            if value:
                facts.append(_Fact(neighbor, excerpt, value, _missing_scope(target, combined), p))
    if not facts and len({f.scope for f in hints}) > 1:
        facts = hints
    asserted = {f.value for f in facts}
    facts.extend(_Fact(f.passage, f.quote, 'not:' + f.value, f.scope) for f in denials if f.value in asserted)
    return facts, partial, references


def _assess_target(target, clauses, following, known):
    def claim(state, text='', *ids):
        return dict(target=target.label, state=state, text=text, citations=list(ids))

    facts, partial, references = _collect(target, clauses, following)
    if len({(link, attribute) for _, _, link, attribute in references}) > 1:
        return Assessment('clarify', tuple(claim('conflict', quote, p.id) for p, quote, _, _ in references))
    if references:
        p, quote, link, attribute = references[0]
        linked = [_Fact(other, excerpt, value, _missing_scope(target, text), p) for other, excerpt, text in clauses
                  if (value := _value(target, text, link + attribute))]
        if not linked:
            return Assessment('insufficient', (claim('unverified', quote, p.id),), (Action('search', link),))
        facts.extend(linked)
    if not facts:
        actions = [Action('neighbors', anchor=p.id) for p, _ in partial]
        actions.append(Action('search', target.label))
        if partial:
            p, quote = partial[0]
            return Assessment('insufficient', (claim('unverified', quote, p.id),), tuple(actions))
        return Assessment('insufficient', (claim('gap'),), tuple(actions))

    missing_scope = any(f.scope for f in facts)
    conflict = len({f.value for f in facts}) > 1 or len({f.scope for f in facts}) > 1
    state = 'conflict' if conflict else 'unverified' if missing_scope else 'found'
    claims = []
    for fact in facts:
        ids = [fact.context.id] if fact.context and fact.context != fact.passage else []
        claims.append(claim(state, fact.quote, *ids, fact.passage.id))
    if missing_scope:
        pending = {}
        for fact in facts:
            p = fact.passage
            key = p.document_id, p.version_id
            if key not in known:
                pending.setdefault(key, Action('metadata', anchor=p.id))
        if not pending:
            return Assessment('clarify', tuple(claims))
        return Assessment('conflict' if conflict else 'insufficient', tuple(claims), tuple(pending.values()))
    return Assessment('conflict' if conflict else 'sufficient', tuple(claims))


def assess(goal: str, passages: tuple[Passage, ...], metadata: tuple[dict, ...]) -> Assessment:
    """Return only observations and candidate actions. The caller owns the loop and budget."""
    if table := _continuous_table(goal, passages):
        return table
    question = _compact(goal)
    if len(passages) == 1 and (table := _table(question, passages[0])):
        return table
    targets = [_target(q) for q in _SEPARATOR.split(question) if q]
    if not targets or any(not t.topic or t.topic in ('它', '这个', '那个', '这', '这项') for t in targets):
        return Assessment('clarify')
    clauses = tuple(_clauses(passages))
    following = {}
    for p, quote, text in clauses:
        following.setdefault((p.document_id, p.version_id, p.index), (p, quote, text))
    known = {(m.get('document_id', ''), m.get('version_id')) for m in metadata}
    parts = [_assess_target(target, clauses, following, known) for target in targets]
    claims = tuple(c for part in parts for c in part.claims)
    reasons = {part.reason for part in parts}
    for reason in ('conflict', 'clarify', 'insufficient'):
        if reason in reasons:
            options = [a for part in parts if part.reason == reason for a in part.options]
            options.sort(key=lambda a: a.tool == 'search')
            return Assessment(reason, claims, tuple(options))
    return Assessment('sufficient', claims)
