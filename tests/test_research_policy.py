"""M4A-15: exercise the same observations without a retriever or a model."""

import pytest

from rag.research.policy import assess
from rag.research.types import Action, Assessment, Passage


def passage(text, pid='p1', version='v1', index=0, document='d1'):
    return Passage(pid, version, index, text, document_id=document)


@pytest.mark.parametrize('text', [
    '每月交通补贴为 80 元。', '网络补贴每月 100。', '网络补贴每月 100 人。',
    '网络补贴每年 100 元。', '网络补贴标准待定，餐费每月 100 元。',
    '网络补贴并非每月 100 元。', '每月 100 元网络补贴的提案未通过。',
    '网络补贴每月 100 元吗？',
])
def test_never_infer_amount_from_weak_evidence(text):
    result = assess('每月网络补贴是多少？', (passage(text),), ())
    assert result.reason == 'insufficient'
    assert result.claims[0]['state'] in {'gap', 'unverified'}


def test_missing_version_is_not_citable():
    result = assess('每月网络补贴是多少？', (passage('网络补贴每月 100 元。', version=''),), ())
    assert result.reason == 'insufficient' and not result.claims[0]['citations']


def test_claims_quote_only_the_matching_sentence_and_are_not_shared():
    p = passage('编号 2025。网络补贴每月 100.50 元。工位费每月 200 元。')
    result = assess('每月网络补贴是多少？', (p,), ())
    assert isinstance(result, Assessment)
    assert result.reason == 'sufficient' and result.options == ()
    claim, = result.claims
    assert claim == dict(target='每月网络补贴', state='found', text='网络补贴每月 100.50 元。', citations=['p1'])
    claim['citations'].clear()
    assert assess('每月网络补贴是多少？', (p,), ()).claims[0]['citations'] == ['p1']


def test_heading_prompts_neighbors_then_binds_adjacent_value_in_document_order():
    heading = passage('网络补贴')
    goal = '每月补贴是多少？'
    pending = assess(goal, (heading,), ())
    assert pending.reason == 'insufficient'
    assert pending.options[0] == Action('neighbors', anchor='p1')
    value = passage('每月 100 元。', 'p2', index=1)
    result = assess(goal, (value, heading), ())
    assert result.reason == 'sufficient' and result.options == ()
    claim, = result.claims
    assert claim['text'] == value.text and claim['citations'] == ['p1', 'p2']


@pytest.mark.parametrize('other', [
    passage('每月 100 元。', 'p2', 'v2', 1), passage('每月 100 元。', 'p2', index=2),
    passage('每月 100 元。', 'p2', index=1, document='d2'),
    passage('物业费每月 100 元。', 'p2', index=1),
])
def test_never_borrow_another_topics_or_versions_number(other):
    result = assess('每月网络补贴是多少？', (passage('网络补贴'), other), ())
    assert result.reason == 'insufficient'
    assert all('p2' not in c['citations'] for c in result.claims)


def test_multiple_targets_keep_partial_result_and_search_for_missing_fact_only():
    goal = '借阅期限和续借次数分别是多少？'
    first = passage('借阅期限为 30 天。')
    result = assess(goal, (first,), ())
    assert result.reason == 'insufficient'
    assert result.claims == (
        dict(target='借阅期限', state='found', text=first.text, citations=['p1']),
        dict(target='续借次数', state='gap', text='', citations=[]),
    )
    assert any(a.tool == 'search' and '续借' in a.query and '借阅' not in a.query for a in result.options)
    second = passage('最多可续借 2 次。', 'p2', 'v2')
    done = assess(goal, (first, second), ())
    assert done.reason == 'sufficient' and done.options == ()
    assert [c['citations'] for c in done.claims] == [['p1'], ['p2']]


def test_applicability_is_a_separate_target_and_a_negative_is_an_answer():
    goal = '每月补贴是多少，兼职是否适用？'
    first = passage('补贴每月 80 元。')
    assert assess(goal, (first,), ()).reason == 'insufficient'
    negative = passage('兼职不适用。', 'p2', index=1)
    answer = assess(goal, (first, negative), ())
    assert answer.reason == 'sufficient'
    assert answer.claims[1]['state'] == 'found'
    assert answer.claims[1]['text'] == negative.text
    positive = passage('兼职也适用。', 'p3', 'v2')
    both = assess(goal, (first, negative, positive), ())
    assert both.reason == 'conflict'
    assert [c['state'] for c in both.claims] == ['found', 'conflict', 'conflict']


def test_keep_incompatible_quotes_without_voting_or_collapsing_sources():
    a = passage('保修期为 2 年。')
    b = passage('保修期为 3 年。', 'p2', 'v2')
    result = assess('保修期多久？', (a, b), ())
    assert result.reason == 'conflict'
    assert [(c['state'], c['text'], c['citations']) for c in result.claims] == [
        ('conflict', a.text, ['p1']), ('conflict', b.text, ['p2']),
    ]


def test_ask_for_scope_after_metadata_of_both_actual_versions_only():
    goal = '每月补贴是多少？'
    a = passage('甲地区每月补贴为 80 元。')
    b = passage('乙地区每月补贴为 90 元。', 'p2', 'v2', document='d2')
    observations = (a, b)
    assert assess(goal, observations, ()).options == (
        Action('metadata', anchor='p1'), Action('metadata', anchor='p2'))
    known = ({'version_id': 'v1', 'document_id': 'd1'},)
    wrong = {'version_id': 'v2', 'document_id': 'd1'}
    assert assess(goal, observations, (*known, wrong)).options == (Action('metadata', anchor='p2'),)
    result = assess(goal, observations, (*known, {'version_id': 'v2', 'document_id': 'd2'}))
    assert result.reason == 'clarify' and result.options == ()
    assert [c['text'] for c in result.claims] == [a.text, b.text]
    resolved = assess('甲地区每月补贴是多少？', observations, ())
    assert resolved.reason == 'sufficient' and resolved.claims[0]['citations'] == ['p1']


def test_missing_subject_requires_clarification_and_no_search_by_previous_topic():
    assert assess('那是多少呢？', (passage('租金每月 800 元。'),), ()).reason == 'clarify'
    result = assess('每周最多远程几天？', (passage('每周最多到岗 3 天。'),), ())
    assert result.reason == 'insufficient'
    assert result.options[0].tool == 'search' and '远程' in result.options[0].query
    assert '到岗' not in result.options[0].query


def test_follow_explicit_reference_only_and_cite_both_steps_for_the_amount():
    goal = '外派人员的住宿费上限是多少元？'
    refer = passage('外派人员执行丙类标准。')
    wrong = passage('甲类标准住宿费上限为 500 元。', 'p2', 'v2')
    result = assess(goal, (refer, wrong), ())
    assert result.reason == 'insufficient'
    assert Action('search', query='丙类标准') in result.options
    rule = passage('丙类标准住宿费上限为 260 元。', 'p3', 'v3')
    done = assess(goal, (refer, wrong, rule), ())
    assert done.reason == 'sufficient'
    claim, = done.claims
    assert claim['text'] == rule.text and claim['citations'] == ['p1', 'p3']


@pytest.mark.parametrize('goal,good,bad', [
    ('每周最多远程几天？', '每周最多远程 2 天。', '每周至少远程 2 天。'),
    ('办理要几天？', '办理需要五天。', '办理需要 5 小时。'),
    ('参会费每天多少元？', '参会费为 0 元/日。', '参会费每天 3 次。'),
    ('开放时长是多少？', '开放时长为 4 小时。', '开放时长见细则，门票 4 元。'),
    ('临时人员是否适用？', '临时人员不适用。', '临时人员是否适用尚未确定。'),
])
def test_unit_frequency_modality_and_bound_are_part_of_the_fact(goal, good, bad):
    assert assess(goal, (passage(bad),), ()).reason == 'insufficient'
    assert assess(goal, (passage(good),), ()).reason == 'sufficient'


def test_year_is_a_condition_not_a_duration_or_an_amount():
    observations = (passage('2024 年材料费 80 元。'), passage('2025 年材料费 90 元。', 'p2', 'v2'))
    result = assess('材料费多少钱？', observations, ())
    assert result.options[0].tool == 'metadata'
    assert assess('2024 年材料费多少钱？', observations, ()).claims[0]['citations'] == ['p1']
    assert assess('保管期限是多久？', (passage('2024 年保管期限待定。'),), ()).reason == 'insufficient'


def test_partial_topic_can_reveal_missing_scope_but_never_prove_an_amount():
    goal = '出差期间每月通信补贴是多少？'
    a = passage('南区通信补贴每月 45 元。')
    b = passage('北区通信补贴每月 55 元。', 'p2', 'v2')
    assert assess(goal, (a,), ()).reason != 'sufficient'
    assert assess(goal, (a, b), ()).options[0].tool == 'metadata'
    known = tuple(dict(document_id=p.document_id, version_id=p.version_id) for p in (a, b))
    result = assess(goal, (a, b), known)
    assert result.reason == 'clarify'
    assert [c['text'] for c in result.claims] == [a.text, b.text]
    assert assess('每月通信补贴是多少？', (a,), known).reason != 'sufficient'
    assert assess('西区每月通信补贴是多少？', (a, b), known).reason == 'insufficient'


def test_do_not_confuse_transcription_variants_with_conflicts():
    texts = (passage('入场费 20 元。'), passage('入场费为 20.00 元。', 'p2', 'v2'))
    assert assess('入场费是多少？', texts, ()).reason == 'sufficient'


@pytest.mark.parametrize('text', [
    '网络补贴每月 100 元或 200 元。', '网络补贴每月 100 元仅为示例。',
    '网络补贴每月 100 元，方案未通过。', '网络补贴每月 100 元属误传。',
    '网络补贴每月 100 元至 200 元。', '网络补贴每月 100 元，实际未执行。',
])
def test_do_not_pick_first_amount_without_checking_the_rest_of_the_sentence(text):
    assert assess('每月网络补贴是多少？', (passage(text),), ()).reason == 'insufficient'


def test_ambiguous_reference_does_not_silently_select_first_rule():
    observations = (passage('外派人员使用甲类标准。外派人员使用乙类标准。'),
                    passage('甲类标准住宿费 200 元。', 'p2', 'v2'))
    result = assess('外派人员住宿费多少元？', observations, ())
    assert result.reason != 'sufficient'


def test_quantity_needs_no_follow_up_when_title_and_value_share_one_passage():
    p = passage('一、服务说明。\n设备租金标准如下：\n每人每月 100 元。')
    result = assess('设备租金每月多少元？', (p,), ())
    assert result.reason == 'sufficient' and not result.options
    assert result.claims[0]['text'] == '设备租金标准如下：\n每人每月 100 元。'
    assert result.claims[0]['citations'] == ['p1']


def test_one_table_must_cover_every_requested_column_in_every_row():
    goal = '列出所有地区、金额和生效日。'
    table = '地区 | 金额 | 生效日\n北区 | 100 元 | 2025-01-01\n南区 | 80 元 | 2025-03-01'
    result = assess(goal, (passage(table),), ())
    assert result.reason == 'sufficient' and result.options == ()
    assert all(c['text'] in table and c['citations'] == ['p1'] for c in result.claims)
    assert all(row in ''.join(c['text'] for c in result.claims) for row in table.splitlines()[1:])
    for broken in (table.replace('80 元', ''), table.replace('100 元', '100'), table.replace('生效日', '截止日')):
        assert assess(goal, (passage(broken),), ()).reason == 'insufficient'


def test_preserve_leading_applicability_condition_across_comma():
    p = passage('仅限甲地区，网络补贴每月 100 元。')
    pending = assess('每月网络补贴是多少？', (p,), ())
    assert pending.reason == 'insufficient' and pending.options == (Action('metadata', anchor=p.id),)
    assert pending.claims[0]['state'] == 'unverified'
    resolved = assess('甲地区每月网络补贴是多少？', (p,), ())
    assert resolved.reason == 'sufficient' and resolved.claims[0]['text'] == p.text


def test_explicit_denial_challenges_the_matching_amount_only():
    goal = '每月网络补贴是多少？'
    positive = passage('网络补贴每月 100 元。')
    negative = passage('网络补贴并非每月 100 元。', 'p2', 'v2')
    result = assess(goal, (positive, negative), ())
    assert result.reason == 'conflict'
    assert [(c['state'], c['text']) for c in result.claims] == [
        ('conflict', positive.text), ('conflict', negative.text)]
    other = passage('网络补贴并非每月 200 元。', 'p3', 'v3')
    assert assess(goal, (positive, other), ()).reason == 'sufficient'


@pytest.mark.parametrize('text', ['非兼职适用。', '兼职适用性有待核实。', '兼职适用范围另行通知。'])
def test_a_matching_predicate_without_an_assertion_is_not_applicability(text):
    assert assess('兼职是否适用？', (passage(text),), ()).reason == 'insufficient'


def test_modal_question_can_be_answered_in_the_negative():
    negative = passage('访客不得申请。')
    result = assess('访客是否可以申请？', (negative,), ())
    assert result.reason == 'sufficient' and result.claims[0]['text'] == negative.text


def test_bare_neighbor_can_be_about_another_subject_even_when_it_starts_with_a_number():
    unrelated = passage('每月 100 元是保洁费。', 'p2', index=1)
    result = assess('每月网络补贴是多少？', (passage('网络补贴'), unrelated), ())
    assert result.reason == 'insufficient'


def test_same_passage_does_not_need_a_neighbor_to_read_the_next_line():
    p = passage('网络补贴\n每月 100 元。')
    claim, = assess('每月网络补贴是多少？', (p,), ()).claims
    assert claim['state'] == 'found' and claim['text'] == p.text


def test_question_about_each_item_is_not_truncated_after_the_first_wh_word():
    result = assess('配送费多少元，配送要几天？', (passage('配送费 20 元。'),), ())
    assert result.reason == 'insufficient'
    assert [c['state'] for c in result.claims] == ['found', 'unverified']


def test_allowance_ceiling_does_not_establish_actual_payment():
    p = passage('每月补贴不超过 100 元。')
    assert assess('每月补贴是多少？', (p,), ()).reason == 'insufficient'
    assert assess('每月补贴上限是多少？', (p,), ()).reason == 'sufficient'


def test_semicolon_table_returns_the_entire_continuous_table_as_one_exact_quote():
    text = '住房补助表：东区每月 50 元，2026年1月1日生效；西区每月 70 元，2026年2月1日生效。'
    result = assess(
        '请列出住房补助表中明确列出的所有地区、每月金额和各自生效日期，不要省略任何一行。',
        (passage(text),), ())
    assert result.reason == 'sufficient' and result.options == ()
    assert result.claims == (
        dict(target='请列出住房补助表中明确列出的所有地区、每月金额和各自生效日期，不要省略任何一行。',
             state='found', text=text, citations=['p1']),
    )


@pytest.mark.parametrize('text', [
    '住房补助表：东区每月 50 元，2026年1月1日生效。',
    '住房补助表：东区每月 50 元，2026年1月1日生效；西区每月 70 元。',
    '住房补助表：东区每月 50 元，2026年1月1日生效；西区每月 70 元，2026年2月30日生效。',
    '住房补助表：东区每月 50 元，2026年1月1日生效；西区每年 70 元，2026年2月1日生效。',
])
def test_semicolon_table_never_claims_complete_when_a_row_field_or_date_is_missing(text):
    result = assess(
        '请列出住房补助表中明确列出的所有地区、每月金额和各自生效日期，不要省略任何一行。',
        (passage(text),), ())
    assert result.reason == 'insufficient'
    assert all(claim['state'] != 'found' for claim in result.claims)


def test_semicolon_table_requires_the_requested_table_title_and_preserves_all_rows():
    text = '交通补助表：东区每月 50 元，2026年1月1日生效；西区每月 70 元，2026年2月1日生效。'
    result = assess(
        '请列出住房补助表中明确列出的所有地区、每月金额和各自生效日期。',
        (passage(text),), ())
    assert result.reason == 'insufficient'
    assert all(claim['text'] != text for claim in result.claims)


def test_continuous_table_checks_middle_row_and_requested_columns_before_quoting():
    goal = '列举《巡检津贴表》中的全部地区、每周金额及生效日。'
    text = ('巡检津贴表: 湖滨区每周 12.50 元,2024年2月29日生效; '
            '山城区每周 36 元，2025年3月18日生效；河口区每周 45 元，2025年5月5日生效。')
    result = assess(goal, (passage(text),), ())
    assert result.reason == 'sufficient' and result.options == ()
    assert result.claims == (dict(target=goal, state='found', text=text, citations=['p1']),)
    for replacement in ('', '山城区每周 36，2025年3月18日生效', '每周 36 元，2025年3月18日生效',
                        '湖滨区每周 36 元，2025年3月18日生效', '山城区每周 36 元，2025年3月18日到期'):
        broken = text.replace('山城区每周 36 元，2025年3月18日生效', replacement)
        assert assess(goal, (passage(broken),), ()).reason == 'insufficient'
    for query in (goal.replace('每周', '每年'), goal.replace('津贴', '津贴调整'), goal.replace('及', '、人数及')):
        assert assess(query, (passage(text),), ()).reason == 'insufficient'


def test_continuous_table_requires_named_regions_and_a_unique_matching_source():
    goal = '汇总供暖费表内的各地区、每年金额与生效日期，请逐行列出。'
    text = '供暖费表：北城每年 200 元，2024年10月1日生效；南城每年 180 元，2025年11月1日生效。'
    other = passage(text.replace('供暖费表', '供暖费表附表'), 'p2', 'v2')
    result = assess(goal, (other, passage(text)), ())
    assert result.claims == (dict(target=goal, state='found', text=text, citations=['p1']),)
    for region in ('未知地区', '待定区', '缺失地区'):
        assert assess(goal, (passage(text.replace('北城', region)),), ()).reason == 'insufficient'
    assert assess(goal, (passage(text), passage(text, 'p2', 'v2')), ()).reason == 'insufficient'
