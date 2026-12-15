<script setup lang="ts">
import { computed } from 'vue';
import { citationNumberFromEvent, renderAnswer } from '../utils/markdown';
import type { Message } from '../types';

const props = defineProps<{ message: Message }>();
const emit = defineEmits<{ inspect: [number: number | null] }>();
const html = computed(() => renderAnswer(props.message.content, props.message.evidence?.citation_occurrences));
</script>

<template>
  <div class="answer" v-html="html" @click="emit('inspect',citationNumberFromEvent($event))" />
</template>
