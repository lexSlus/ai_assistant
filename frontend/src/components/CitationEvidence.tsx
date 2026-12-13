import { useEffect, useId, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { sourceTitle, type CitationGroup } from '../citations';
import './CitationEvidence.css';

export function EvidenceButton({ group, onOpen }: {
  group: CitationGroup;
  onOpen: (group: CitationGroup) => void;
}) {
  return <button type="button" className="tw-evidence-button" aria-haspopup="dialog"
    onClick={() => onOpen(group)} title={`Показати підтвердження: ${group.source}`}
    aria-label={`Показати підтвердження: ${sourceTitle(group.source)}` }>
    <span aria-hidden="true">📄</span>
    <span className="tw-evidence-label">
      <span className="tw-evidence-title">{sourceTitle(group.source)}</span>
      {group.citations.length > 1 && <span className="tw-evidence-action"
        title="Кількість фрагментів">{group.citations.length} фр.</span>}
    </span>
  </button>;
}

export function CitationDialog({ group, serverBase, onClose }: {
  group: CitationGroup;
  serverBase: string;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const [fileError, setFileError] = useState('');
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);
  const first = group.citations[0];
  const fileUrl = first.file_url.startsWith('/') ? `${serverBase}${first.file_url}` : first.file_url;
  const excerpts = group.citations.filter(citation => citation.locator_type !== 'file');
  const close = () => {
    dialog.current?.close();
    onClose();
  };

  return <dialog ref={dialog} className="tw-evidence-dialog" aria-labelledby={titleId}
    onCancel={event => { event.preventDefault(); close(); }} onClick={event => {
      if (event.target === event.currentTarget) close();
    }}>
    <div className="tw-evidence-dialog-content">
      <header className="tw-evidence-header">
        <h2 id={titleId}>Підтвердження з документа</h2>
        <button type="button" className="tw-evidence-close" onClick={close}
          aria-label="Закрити підтвердження" autoFocus>✕</button>
      </header>
      <p className="tw-evidence-source">{group.source}</p>
      <a className="tw-evidence-file" href={fileUrl} target="_blank" rel="noopener noreferrer"
        onClick={async event => {
          if ('__TAURI_INTERNALS__' in window) {
            event.preventDefault();
            try {
              const { open } = await import('@tauri-apps/plugin-shell');
              await open(fileUrl);
            } catch {
              setFileError('Не вдалося відкрити файл. Спробуйте ще раз.');
            }
          }
        }}>Відкрити файл документа ↗</a>
      {fileError && <p role="alert">{fileError}</p>}
      {excerpts.length > 0 ? <div className="tw-evidence-excerpts">
        {excerpts.map((citation, index) => <section key={citation.index}>
          <h3>{excerpts.length > 1 ? `Фрагмент ${index + 1} із ${excerpts.length}` : 'Уривок із джерела'}</h3>
          <div className="tw-evidence-quote">
            {citation.text ? <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {citation.text}
            </ReactMarkdown> : <p>Текст уривка недоступний. Відкрийте файл документа.</p>}
          </div>
        </section>)}
      </div> : <p>Це посилання на файл документа.</p>}
    </div>
  </dialog>;
}
