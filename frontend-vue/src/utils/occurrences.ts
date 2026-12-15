import type { Occurrence } from '../types';

// JS string offsets already count UTF-16 code units, including surrogate pairs.
export function markOccurrences(text: string, marks: Occurrence[], render: (number: number) => string) {
  let cursor = 0;
  const pieces: string[] = [];
  for (const { answer_offset: start, number } of marks) {
    const marker = `[${number}]`;
    if (!Number.isSafeInteger(start) || start < cursor || !text.startsWith(marker, start)) {
      throw new Error('引用位置与回答不符');
    }
    pieces.push(text.slice(cursor, start), render(number));
    cursor = start + marker.length;
  }
  return pieces.join('') + text.slice(cursor);
}
