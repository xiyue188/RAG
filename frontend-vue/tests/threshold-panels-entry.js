import { createApp, h } from 'vue';
import ChatPanel from '../src/components/ChatPanel.vue';
import BrainPanel from '../src/components/BrainPanel.vue';

const { privateChat, score } = window.fixture;
const mode = privateChat === undefined ? {} : { privateChat };
// Keep the same synthetic citation in both modes to catch stale score displays.
const answer = {
  id: 'a1', role: 'ai', content: 'Sample [1]', status: 'complete', traceId: 'trace-1',
  source: privateChat ? 'disabled' : 'documents', citations: ['c1'],
  citationDetails: [{ number: 1, chunkId: 'c1', file: 'sample.txt', content: 'Sample', relevance: score }],
};

createApp({
  render: () => [
    h(ChatPanel, { ...mode, active: true, messages: [answer], isThinking: false, isRagEnabled: !privateChat }),
    h(BrainPanel, { ...mode, logs: [], ragStatus: 'IDLE', currentRelevance: score, relevanceBasis: 'cosine', answer }),
  ],
}).mount('#app');
