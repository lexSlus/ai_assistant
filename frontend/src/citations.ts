/** References selected by the server, never inferred from document names. */
export interface Citation {
  index: number;
  text: string;
  source: string;
  file_url: string;
  locator_type?: string;
  canonical_doc_id?: string;
  source_sha256?: string;
}

export function visibleCitations(content: string, citations: Citation[]): Citation[] {
  const usedIndices = new Set([...content.matchAll(/\[(\d+)\]/g)].map(m => Number(m[1])));
  return citations.filter(c => c.locator_type === 'file' || usedIndices.has(c.index));
}

/** Do not merge different revisions merely because their display names match. */
export function citationIdentity(citation: Citation): string {
  return JSON.stringify([
    citation.canonical_doc_id ?? citation.source,
    citation.source_sha256 ?? citation.file_url,
  ]);
}

export interface CitationGroup {
  identity: string;
  source: string;
  citations: Citation[];
}

/** Keep every selected excerpt while grouping only the same document revision. */
export function groupCitations(citations: Citation[]): CitationGroup[] {
  const groups = new Map<string, CitationGroup>();
  for (const citation of citations) {
    const identity = citationIdentity(citation);
    const group = groups.get(identity) ?? { identity, source: citation.source, citations: [] };
    if (!group.citations.some(item => item.index === citation.index)) group.citations.push(citation);
    groups.set(identity, group);
  }
  return [...groups.values()];
}

export function sourceTitle(source: string): string {
  return source.replace(/\\/g, '/').replace(/\.(docx?|pdf|xlsx?|txt|md)$/i, '')
    .split('/').filter(Boolean).join(' / ');
}
