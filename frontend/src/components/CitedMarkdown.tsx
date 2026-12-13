import { memo } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { groupCitations, type Citation, type CitationGroup } from '../citations';
import { CITATION_LINK_PREFIX, remarkCitations } from '../remarkCitations';
import { EvidenceButton } from './CitationEvidence';

// Opening a dialog must not remount its originating Markdown button: the native dialog
// returns keyboard focus there on close. Message changes still render normally.
const CitedMarkdown = memo(function CitedMarkdown({ content, citations, serverBase, onOpen }: {
  content: string;
  citations?: Citation[];
  serverBase: string;
  onOpen: (group: CitationGroup) => void;
}) {
  return <ReactMarkdown
    remarkPlugins={[remarkGfm, [remarkCitations, { indices: (citations ?? []).map(c => c.index) }]]}
    components={{
      table: ({ children }) => <div className="tw-table-wrap"><table>{children}</table></div>,
      a: ({ href, children }) => {
        if (href?.startsWith(CITATION_LINK_PREFIX)) {
          const indices = new Set(href.slice(CITATION_LINK_PREFIX.length).split(',').map(Number));
          const groups = groupCitations((citations ?? []).filter(c => indices.has(c.index)));
          if (groups.length) return <span className="tw-evidence-group">
            {groups.map(group => <EvidenceButton key={group.identity} group={group} onOpen={onOpen} />)}
          </span>;
        }
        const target = href?.startsWith('/storage/artifacts/') ? `${serverBase}${href}` : href;
        return <a href={target} target="_blank" rel="noopener noreferrer"
          onClick={async event => {
            if (target && '__TAURI_INTERNALS__' in window) {
              event.preventDefault();
              const { open } = await import('@tauri-apps/plugin-shell');
              await open(target);
            }
          }}>{children}</a>;
      },
    }}>{content}</ReactMarkdown>;
});

export default CitedMarkdown;
