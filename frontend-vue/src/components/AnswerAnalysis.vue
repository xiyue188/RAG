<script setup lang="ts">
import { computed } from 'vue';
import { ANSWER_SOURCE, ANSWER_STATUS } from '../constants';
import type { Evidence, Message } from '../types';

const props = defineProps<{ answer: Message; imprint: string }>();
const evidence = computed<Evidence | undefined>(() => {
  const { replayStatus, evidence } = props.answer;
  return !replayStatus || replayStatus === 'complete' ? evidence : undefined;
});
const source = computed(() => props.answer.source ?? evidence.value?.source);
const policy = computed(() => props.answer.policy ?? evidence.value?.source_policy);
const replayLabel = {
  loading: '正在读取证据…', corrupt: '证据记录损坏', not_recorded: '证据未记录',
  error: '证据读取失败', complete: '证据不可用',
};

const candidates = computed(() => {
  const snapshot = evidence.value;
  if (!snapshot) return [];
  const context = new Set(snapshot.context.chunk_ids);
  const cited = new Set(snapshot.cited.chunk_ids);
  return snapshot.candidate.map(row => ({
    ...row,
    stage: cited.has(row.chunk_id) ? '被引' : context.has(row.chunk_id) ? '进入上下文' : '未进入',
  }));
});

// 同一片段可被多次引用。只合并定位信息，保留每个已记录的角标偏移。
const references = computed(() => {
  const groups = new Map<string, { number: number; offsets: number[] }>();
  for (const { chunk_id, number, answer_offset } of evidence.value?.citation_occurrences ?? []) {
    const group = groups.get(chunk_id) ?? { number, offsets: [] };
    group.offsets.push(answer_offset);
    groups.set(chunk_id, group);
  }
  const details = new Map(props.answer.citationDetails?.map(c => [c.chunkId, c]));
  return Array.from(groups, ([chunkId, { number, offsets }]) => {
    const citation = details.get(chunkId);
    const detail = citation?.number == null || citation.number === number ? citation : undefined;
    const locator = detail?.locator?.chunk_id === chunkId ? detail.locator : undefined;
    return { chunkId, number, offsets, file: detail?.file, locator };
  });
});

</script>

<template>
  <div :key="answer.id" class="analysis">
    <dl v-if="evidence" class="stages">
      <dt>候选</dt><dd>{{ evidence.candidate.length }}</dd>
      <dt>进入上下文</dt><dd>{{ evidence.context.chunk_ids.length }}</dd>
      <dt>被引</dt><dd>{{ evidence.cited.chunk_ids.length }}</dd>
      <dt>支持验证</dt><dd>{{ evidence.support_verification.status === 'not_performed' ? '未执行' : '未记录' }}</dd>
    </dl>
    <p v-else role="status" :class="{ warning: answer.replayStatus === 'error' || answer.replayStatus === 'corrupt' }">
      {{ answer.replayStatus ? replayLabel[answer.replayStatus] : '证据未确认' }}
    </p>

    <details v-if="candidates.length">
      <summary>候选明细</summary>
      <table>
        <thead><tr><th>资料与片段</th><th>相关性</th><th>去向</th></tr></thead>
        <tbody v-for="row in candidates" :key="row.chunk_id">
          <tr>
            <td><bdi>{{ row.file || '文件名未记录' }}</bdi></td>
            <td>{{ row.relevance == null ? '未记录' : row.relevance.toFixed(3) }}</td>
            <td>{{ row.stage }}</td>
          </tr>
          <tr><td colspan="3"><code>{{ row.chunk_id }}</code></td></tr>
        </tbody>
      </table>
    </details>

    <details v-if="references.length">
      <summary>原文坐标</summary>
      <div v-for="item in references" :key="item.chunkId" class="reference">
        <strong>[{{ item.number }}] <bdi>{{ item.file }}</bdi></strong>
        <dl>
          <dt>片段 ID</dt><dd><code>{{ item.chunkId }}</code></dd>
          <template v-if="item.locator">
            <dt>文档 ID</dt><dd><code>{{ item.locator.document_id }}</code></dd>
            <dt>版本 ID</dt><dd><code>{{ item.locator.version_id }}</code></dd>
            <dt>片段序号</dt><dd>{{ item.locator.seq }}</dd>
            <dt>原文字符</dt><dd>[{{ item.locator.char_start }}, {{ item.locator.char_end }})</dd>
          </template>
          <template v-else><dt>原文坐标</dt><dd>未记录</dd></template>
          <dt>回答偏移</dt><dd>{{ item.offsets.join('、') }} (UTF-16)</dd>
        </dl>
      </div>
    </details>

    <dl class="receipt">
      <dt>回答状态</dt><dd>{{ answer.status ? ANSWER_STATUS[answer.status] : '未确认' }}</dd>
      <template v-if="policy"><dt>回答策略</dt><dd>{{ policy === 'strict' ? '严格回答' : '智能回答' }}</dd></template>
      <dt>资料范围</dt><dd><bdi>{{ imprint }}</bdi></dd>
      <dt>来源</dt><dd>{{ source ? ANSWER_SOURCE[source] : '未确认' }}</dd>
      <dt>追踪 ID</dt><dd><code>{{ answer.traceId || '未确认' }}</code></dd>
    </dl>
  </div>
</template>

<style scoped>
.analysis { color:var(--text); font-size:14px; line-height:1.6; font-variant-numeric:tabular-nums; overflow-wrap:anywhere }
dl { display:grid; grid-template-columns:auto minmax(0,1fr); gap:8px 16px; margin:0 }
dt,p,th { font-size:13px; font-weight:400; color:var(--muted) }
dd { margin:0 }
code { font:13px/1.6 Consolas,monospace; user-select:all }
.stages,p { margin:0 0 16px }
.stages { grid-auto-flow:column; grid-template-rows:auto auto; grid-template-columns:repeat(4,auto); justify-content:space-between; gap:2px 4px; text-align:center }
.stages dd { color:var(--spine); font-size:18px; font-weight:600; align-self:center }
.stages dd:last-child { font-size:14px; font-weight:500 }
.warning { color:var(--amber) }
.receipt,details { border-top:1px solid var(--line) }
.receipt { padding-top:16px; text-wrap:pretty }
summary { cursor:pointer; color:var(--rail-ink); padding:10px 0; font-weight:500 }
summary:hover,details[open] summary { color:var(--blue) }
summary:focus-visible { outline:2px solid var(--blue); outline-offset:2px }
table { width:100%; border-collapse:collapse; font-size:13px; margin-bottom:8px }
th,td { text-align:left; vertical-align:top; padding-top:6px }
th,td[colspan] { padding-bottom:6px }
th+th,td+td { text-align:right; white-space:nowrap; padding-left:10px }
tbody { border-top:1px solid var(--line) }
td[colspan] { padding-top:0 }
td code { display:block; color:var(--muted); font-size:12px }
.reference { padding:4px 0 16px }
.reference dl { margin-top:8px; row-gap:4px; font-size:13px }
</style>
