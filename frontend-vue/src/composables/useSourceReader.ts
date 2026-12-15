import { computed, ref, shallowRef, watch } from 'vue';
import { libraryApi, LibraryError, type LibraryDocument, type LibraryPreview } from '../services/libraries.ts';
import type { CitationDetail } from '../types';
import type { Libraries } from './useLibraries';

type Input = { ownerId: string; lib: Libraries; citations: CitationDetail[]; selected?: number };
type Source = { number: number; doc: LibraryDocument; chunkId: string; locator?: CitationDetail['locator']; quote: string };
type ReadState = { status: 'loading' | 'missing' | 'error' | 'denied' | 'ready'; text?: string };

function resolveSource(c: CitationDetail, number: number, versions: Map<string, LibraryDocument>): Source | undefined {
  // Account publication and retrieval both require the full canonical version/sequence key.
  const match = /^(.+)_chunk_(0|[1-9]\d*)$/.exec(c.chunkId);
  if (!match || !Number.isSafeInteger(number) || number < 1) return;
  const doc = versions.get(match[1]);
  const seq = Number(match[2]);
  if (!doc || doc.filename !== c.file || !Number.isSafeInteger(seq) || seq >= doc.chunk_count) return;

  const { locator, content } = c;
  if (locator !== undefined) {
    if (!locator || locator.document_id !== doc.document_id || locator.version_id !== doc.version_id ||
        locator.chunk_id !== c.chunkId || locator.seq !== seq) return;
    const { char_start, char_end } = locator;
    if (!Number.isSafeInteger(char_start) || !Number.isSafeInteger(char_end) || char_start < 0 ||
        char_end <= char_start || (content && Array.from(content).length !== char_end - char_start)) return;
  }
  return { number, doc:{ ...doc }, chunkId:c.chunkId, locator:locator && { ...locator }, quote:content };
}

function excerpt({ locator, quote }: Source, preview: LibraryPreview) {
  if (locator) {
    const { text } = preview.sections[0];
    return !quote || text === quote ? text : undefined;
  }
  // Without offsets only a unique, literal match in a complete preview is usable.
  if (preview.truncated) return;
  const joined = preview.sections.map(s => s.text).join('\n\n');
  const start = joined.indexOf(quote);
  if (start >= 0 && joined.lastIndexOf(quote) === start) return joined.slice(start, start + quote.length);
}

export function useSourceReader(props: Input, notify: (event: 'invalid' | 'revoked') => void) {
  // ReadingDesk keys the reader by answer. A later membership cannot reopen that answer.
  const { ownerId } = props;
  const grant = props.lib.current && { ...props.lib.current };
  const state = shallowRef<ReadState>({ status:'missing' });
  const attempt = ref(0);
  const rechecking = computed(() => props.lib.busy && !props.lib.polling);
  const sources = computed(() => {
    const { lib, citations } = props;
    const kb = lib.current;
    if (!ownerId || props.ownerId !== ownerId || !kb || !grant || lib.blocked || rechecking.value ||
        kb.kb_id !== grant.kb_id || kb.member_id !== grant.member_id || kb.role !== grant.role) return [];
    const selection = lib.selected && new Set(lib.selected);
    const versions = new Map(lib.documents.filter(d => !selection || selection.has(d.document_id))
      .map(d => [d.version_id, d]));
    const result: Source[] = [];
    const numbers = new Set<number>();
    for (const [i, citation] of citations.entries()) {
      const row = resolveSource(citation, citation.number ?? i+1, versions);
      if (!row || numbers.has(row.number)) return [];
      numbers.add(row.number);
      result.push(row);
    }
    return result;
  });
  // A poll replaces directory objects even when the authorization and excerpt are unchanged.
  const active = computed<Source | undefined>(previous => {
    const source = props.selected === undefined ? sources.value[0] : sources.value.find(row => row.number === props.selected);
    if (source && previous && source.number === previous.number && source.quote === previous.quote &&
        source.doc.document_id === previous.doc.document_id && source.doc.version_id === previous.doc.version_id &&
        source.doc.filename === previous.doc.filename && source.chunkId === previous.chunkId &&
        source.locator?.char_start === previous.locator?.char_start && source.locator?.char_end === previous.locator?.char_end) {
      return previous;
    }
    return source;
  });
  const rows = computed(() => state.value.status === 'denied' ? [] : sources.value);

  watch([active, attempt], async ([source], _, onCleanup) => {
    if (state.value.status === 'denied') return;
    if (!grant || !source || (!source.locator && !source.quote?.trim())) {
      state.value = { status:'missing' };
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    onCleanup(() => controller.abort());
    state.value = { status:'loading' };
    try {
      const preview = await libraryApi(ownerId).preview(grant, source.doc, signal, source.locator);
      if (signal.aborted || active.value !== source) return;
      const text = excerpt(source, preview);
      state.value = text ? { status:'ready', text } : { status:'missing' };
    } catch (error) {
      if (signal.aborted || active.value !== source) return;
      if (error instanceof LibraryError && [401,403,404,409].includes(error.status)) {
        state.value = { status:'denied' };
        notify(error.status === 401 ? 'invalid' : 'revoked');
      } else state.value = { status:'error' };
    }
  }, { immediate:true });

  return { rows, active, state, rechecking, retry:() => attempt.value++ };
}
