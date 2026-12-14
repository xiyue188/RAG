<script setup lang="ts">
defineProps<{ role: string }>();
const permissions = [
  ['owner', '所有者 Owner', '管理所有文档和成员，调整成员角色或撤销访问权限。'],
  ['editor', '编辑者 Editor', '可维护文档、阅读原文和提问，不能管理成员。'],
  ['viewer', '阅读者 Viewer', '可阅读原文、选择文档和提问，不能修改文档或管理成员。'],
];
</script>

<template>
  <dl class="permissions">
    <template v-for="[id, label, text] in permissions" :key="id">
      <dt>{{ label }}{{ role === id ? ' · 我' : '' }}</dt>
      <dd>{{ text }}</dd>
    </template>
  </dl>
  <p>问答记录仅本人可见。共享知识库不会公开任何人的对话。</p>
</template>

<style scoped>
dt { font-weight:600; color:var(--spine); }
dd { margin:6px 0 19px; color:var(--text); font-size:var(--copy); line-height:1.87; }
[data-look=pine] dd { font-family:'Songti SC','SimSun',serif; line-height:2; }
p { border-top:1px solid var(--rule); padding-top:18px; color:var(--muted); font-size:13px; line-height:1.7; }
</style>
