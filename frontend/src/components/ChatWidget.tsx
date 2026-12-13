import React, { useState, useRef, useEffect } from 'react';
import { getServerUrl, setServerUrl } from '../config';
import { groupCitations, visibleCitations, sourceTitle, type Citation, type CitationGroup } from '../citations';
import { CitationDialog } from './CitationEvidence';
import CitedMarkdown from './CitedMarkdown';
import { readChatResponse } from '../chatStream';
import {
  buildCandidateChatRequest,
  reserveClientTurnSequence,
} from '../chatRequestLifecycle';

interface DocumentChoice {
  choice_id: string;
  label: string;
}

interface HistoryMessage {
  id: string;
  role: string;
  content: string;
  sources?: string[] | null;
  citations?: Citation[] | null;
  document_choices?: DocumentChoice[] | null;
}

interface Message {
  id: string;
  role: 'user' | 'bot';
  content: string;
  sources?: string[];
  citations?: Citation[];
  documentChoices?: DocumentChoice[];
  isLoading?: boolean;
  progress?: string;
}

interface ChatWidgetProps {
  apiUrl?: string;
  standalone?: boolean;
}

const LS_CONV_KEY = 'tw_conversation_id';
const LS_MSGS_KEY = 'tw_messages';
const LS_USER_KEY = 'tw_user_id';

function getOrCreateUserId(): string {
  let id = localStorage.getItem(LS_USER_KEY);
  if (!id) {
    id = crypto.randomUUID();
    localStorage.setItem(LS_USER_KEY, id);
  }
  return id;
}

function isTauriRuntime(): boolean {
  return typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;
}

const ChatWidget: React.FC<ChatWidgetProps> = ({ apiUrl, standalone = false }) => {
  const [isOpen, setIsOpen] = useState(standalone);
  const [isExpanded, setIsExpanded] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const [convList, setConvList] = useState<{id: string; title: string | null; updated_at: string}[]>([]);
  const [convListLoading, setConvListLoading] = useState(false);
  const [citationPopup, setCitationPopup] = useState<CitationGroup | null>(null);
  const [resolvedApiUrl, setResolvedApiUrl] = useState('');
  const [serverBase, setServerBase] = useState('');
  const [showSettings, setShowSettings] = useState(false);
  const [showNewChatConfirm, setShowNewChatConfirm] = useState(false);
  const [settingsInput, setSettingsInput] = useState('');
  const [settingsSaved, setSettingsSaved] = useState(false);

  useEffect(() => {
    getServerUrl().then(base => {
      setResolvedApiUrl(apiUrl ?? `${base}/api/v1/chat`);
      setServerBase(base);
      setSettingsInput(base);
    });
  }, [apiUrl]);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    let unlisten: (() => void) | null = null;
    import('@tauri-apps/api/event').then(({ listen }) => {
      listen('open-settings', () => setShowSettings(true)).then(fn => { unlisten = fn; });
    });
    return () => { unlisten?.(); };
  }, []);
  const [messages, setMessages] = useState<Message[]>(() => {
    try {
      return JSON.parse(localStorage.getItem(LS_MSGS_KEY) || '[]');
    } catch {
      return [];
    }
  });
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [conversationId, setConversationId] = useState<string | null>(
    () => localStorage.getItem(LS_CONV_KEY)
  );
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
    const settled = messages.filter(m => !m.isLoading);
    if (settled.length > 0) {
      localStorage.setItem(LS_MSGS_KEY, JSON.stringify(settled));
    }
  }, [messages]);

  useEffect(() => {
    if (isOpen) {
      setTimeout(() => inputRef.current?.focus(), 300);
    }
  }, [isOpen]);

  useEffect(() => {
    if (!showNewChatConfirm) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setShowNewChatConfirm(false);
    };
    document.addEventListener('keydown', closeOnEscape);
    return () => document.removeEventListener('keydown', closeOnEscape);
  }, [showNewChatConfirm]);

  const handleSend = async (overrideText?: string | React.MouseEvent) => {
    const userText = (typeof overrideText === 'string' ? overrideText : input).trim();
    if (!userText || isLoading) return;

    setInput('');

    const userMsgId = crypto.randomUUID();
    setMessages(prev => [...prev, { id: userMsgId, role: 'user', content: userText }]);
    setIsLoading(true);

    const botMsgId = crypto.randomUUID();
    setMessages(prev => [...prev, { id: botMsgId, role: 'bot', content: '', isLoading: true }]);

    try {
      const requestId = crypto.randomUUID();
      const clientTurnSequence = reserveClientTurnSequence();
      const response = await fetch(resolvedApiUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        body: JSON.stringify(buildCandidateChatRequest(
          userText,
          conversationId,
          requestId,
          clientTurnSequence,
        )),
      });

      const data = await readChatResponse(response, progress => {
        if (progress.request_id !== requestId) return;
        if (progress.conversation_id) {
          setConversationId(progress.conversation_id);
          localStorage.setItem(LS_CONV_KEY, progress.conversation_id);
        }
        setMessages(prev => prev.map(msg => msg.id === botMsgId
          ? { ...msg, progress: progress.message } : msg));
      });
      if (
        (data.request_id && data.request_id !== requestId)
        || (data.client_turn_sequence && data.client_turn_sequence !== clientTurnSequence)
      ) {
        throw new Error('Отримано застарілу відповідь. Повторіть повідомлення.');
      }

      if (data.conversation_id) {
        setConversationId(data.conversation_id);
        localStorage.setItem(LS_CONV_KEY, data.conversation_id);
      }

      setMessages(prev => prev.map(msg =>
        msg.id === botMsgId ? {
          ...msg,
          content: data.answer,
          sources: data.sources ?? [],
          citations: data.citations ?? [],
          documentChoices: data.document_choices ?? [],
          isLoading: false,
        } : msg
      ));
    } catch (error) {
      const errorMessage = error instanceof Error
        ? error.message
        : `Не вдалося з'єднатися з сервером. Спробуйте ще раз пізніше.`;
      setMessages(prev => prev.map(msg =>
        msg.id === botMsgId ? {
          ...msg,
          content: errorMessage,
          isLoading: false,
        } : msg
      ));
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleSaveSettings = async () => {
    const url = settingsInput.trim().replace(/\/$/, '');
    await setServerUrl(url);
    setResolvedApiUrl(`${url}/api/v1/chat`);
    setServerBase(url);
    setSettingsSaved(true);
    setTimeout(() => { setSettingsSaved(false); setShowSettings(false); }, 1000);
  };

  const openHistory = async () => {
    setShowHistory(true);
    setConvListLoading(true);
    try {
      const userId = getOrCreateUserId();
      const res = await fetch(`${serverBase}/api/v1/chat/conversations?user_id=${userId}`);
      const data = await res.json();
      setConvList(data);
    } catch {
      setConvList([]);
    } finally {
      setConvListLoading(false);
    }
  };

  const loadConversation = async (convId: string) => {
    setShowHistory(false);
    try {
      const res = await fetch(`${serverBase}/api/v1/chat/conversations/${convId}/messages`);
      const data: HistoryMessage[] = await res.json();
      const mapped: Message[] = data.map(m => ({
        id: m.id,
        role: m.role === 'assistant' ? 'bot' : 'user',
        content: m.content,
        sources: m.sources ?? [],
        citations: m.citations ?? [],
        documentChoices: m.document_choices ?? [],
      }));
      setMessages(mapped);
      setConversationId(convId);
      localStorage.setItem(LS_CONV_KEY, convId);
      localStorage.setItem(LS_MSGS_KEY, JSON.stringify(mapped));
    } catch {
      // ignore
    }
  };

  const handleClose = async () => {
    if (standalone) {
      try {
        const { getCurrentWindow } = await import('@tauri-apps/api/window');
        await getCurrentWindow().hide();
      } catch {
        // ignore
      }
    } else {
      setIsOpen(false);
    }
  };

  const resetConversation = () => {
    setMessages([]);
    setConversationId(null);
    setCitationPopup(null);
    setShowNewChatConfirm(false);
    setShowHistory(false);
    localStorage.removeItem(LS_CONV_KEY);
    localStorage.removeItem(LS_MSGS_KEY);
    setTimeout(() => inputRef.current?.focus(), 0);
  };

  const startNewConversation = () => {
    if (messages.length > 0) {
      setShowNewChatConfirm(true);
      return;
    }
    resetConversation();
  };

  const renderBotContent = (msg: Message) => {
    if (!msg.content && msg.isLoading) {
      return (
        <div className="tw-typing">
          <div className="tw-typing-dot" />
          <div className="tw-typing-dot" />
          <div className="tw-typing-dot" />
          <span role="status">{msg.progress || 'Готую відповідь…'}</span>
        </div>
      );
    }

    // File delivery is independent of inline quote markers.
    const displayedCitations = visibleCitations(msg.content, msg.citations ?? []);
    const documentGroups = groupCitations(displayedCitations);

    return (
      <>
        <CitedMarkdown content={msg.content} citations={msg.citations} serverBase={serverBase}
          onOpen={setCitationPopup} />
        {displayedCitations.length > 0 && (
          <details className="tw-citations">
            <summary className="tw-citations-label">Усі джерела ({documentGroups.length})</summary>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
              {documentGroups.map(group => (
                <button
                  type="button"
                  key={group.identity}
                  className="tw-cite-chip"
                  title={group.source}
                  aria-haspopup="dialog"
                  onClick={() => setCitationPopup(group)}
                >
                  📄 {sourceTitle(group.source)}
                </button>
              ))}
            </div>
          </details>
        )}
        {(msg.documentChoices?.length ?? 0) > 0 && (
          <div className="tw-document-choices" aria-label="Вибір документа">
            {msg.documentChoices!.map(choice => {
              const isActive = messages.at(-1)?.id === msg.id && !isLoading;
              return (
                <button
                  key={choice.choice_id}
                  className="tw-document-choice"
                  disabled={!isActive}
                  onClick={() => handleSend(choice.choice_id)}
                >
                  <span className="tw-document-choice-id">{choice.choice_id}</span>
                  <span>{choice.label}</span>
                </button>
              );
            })}
          </div>
        )}
      </>
    );
  };

  return (
    <>
      <style>{`
        .tw-widget-root {
          position: fixed;
          bottom: 24px;
          right: 24px;
          z-index: 2147483647;
          font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        .tw-standalone-root {
          position: fixed;
          inset: 0;
          display: flex;
          flex-direction: column;
          overflow: hidden;
          border-radius: 0;
          background: #ffffff;
          font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        .tw-fab {
          width: 56px;
          height: 56px;
          border-radius: 16px;
          background: linear-gradient(135deg, #7C3AED, #6D28D9);
          border: none;
          color: white;
          cursor: pointer;
          display: flex;
          align-items: center;
          justify-content: center;
          box-shadow: 0 4px 14px rgba(124, 58, 237, 0.35);
          transition: transform 0.2s, box-shadow 0.2s;
        }
        .tw-fab:hover {
          transform: scale(1.05);
          box-shadow: 0 6px 20px rgba(124, 58, 237, 0.45);
        }

        .tw-window {
          position: absolute;
          bottom: 72px;
          right: 0;
          width: 420px;
          height: 620px;
          max-width: calc(100vw - 32px);
          max-height: calc(100vh - 100px);
          background: #ffffff;
          border-radius: 20px;
          box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.25);
          display: flex;
          flex-direction: column;
          overflow: hidden;
          animation: tw-slide-up 0.25s ease-out;
          transition: width 0.3s ease, height 0.3s ease;
        }
        .tw-window.expanded {
          width: 680px;
          height: min(860px, calc(100vh - 100px));
          max-width: calc(100vw - 32px);
        }

        @keyframes tw-slide-up {
          from { opacity: 0; transform: translateY(12px) scale(0.97); }
          to { opacity: 1; transform: translateY(0) scale(1); }
        }

        /* Header */
        .tw-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 16px 20px;
          background: linear-gradient(135deg, #7C3AED, #6D28D9);
          color: white;
          flex-shrink: 0;
        }
        .tw-header-title {
          font-size: 15px;
          font-weight: 600;
          letter-spacing: -0.01em;
          display: flex;
          align-items: center;
          gap: 8px;
          flex: 1;
          min-width: 0;
          overflow: hidden;
          white-space: nowrap;
          text-overflow: ellipsis;
        }
        .tw-close-btn {
          background: transparent;
          border: none;
          color: rgba(255,255,255,0.7);
          cursor: pointer;
          padding: 4px;
          border-radius: 6px;
          display: flex;
          align-items: center;
          justify-content: center;
        }
        .tw-close-btn:hover { color: white; background: rgba(255,255,255,0.15); }
        .tw-reset-chat-btn {
          display: inline-flex;
          align-items: center;
          gap: 5px;
          padding: 5px 8px;
          border: 1px solid rgba(255,255,255,0.35);
          border-radius: 7px;
          background: rgba(255,255,255,0.12);
          color: white;
          font: 500 11px/1.2 inherit;
          white-space: nowrap;
          cursor: pointer;
        }
        .tw-reset-chat-btn:hover { background: rgba(255,255,255,0.22); }
        .tw-confirm-overlay {
          position: fixed;
          inset: 0;
          z-index: 2147483647;
          display: flex;
          align-items: center;
          justify-content: center;
          padding: 20px;
          background: rgba(24, 24, 27, 0.48);
          backdrop-filter: blur(2px);
        }
        .tw-confirm-dialog {
          width: min(340px, calc(100vw - 40px));
          padding: 22px;
          border: 1px solid #e4e4e7;
          border-radius: 16px;
          background: #ffffff;
          box-shadow: 0 20px 50px rgba(24, 24, 27, 0.25);
          color: #18181b;
        }
        .tw-confirm-title {
          margin: 0 0 8px;
          font-size: 17px;
          font-weight: 700;
        }
        .tw-confirm-text {
          margin: 0;
          color: #71717a;
          font-size: 13px;
          line-height: 1.5;
        }
        .tw-confirm-actions {
          display: flex;
          justify-content: flex-end;
          gap: 8px;
          margin-top: 20px;
        }
        .tw-confirm-button {
          padding: 8px 13px;
          border: 1px solid #e4e4e7;
          border-radius: 9px;
          background: #ffffff;
          color: #3f3f46;
          font: 600 13px/1.2 inherit;
          cursor: pointer;
        }
        .tw-confirm-button:hover { background: #f4f4f5; }
        .tw-confirm-button.primary {
          border-color: #7c3aed;
          background: linear-gradient(135deg, #7c3aed, #6d28d9);
          color: #ffffff;
        }
        .tw-confirm-button.primary:hover { opacity: 0.92; }

        /* Messages */
        .tw-messages {
          flex: 1;
          min-height: 0;
          overflow-y: auto;
          padding: 20px 16px;
          display: flex;
          flex-direction: column;
          gap: 16px;
        }
        .tw-messages::-webkit-scrollbar { width: 6px; }
        .tw-messages::-webkit-scrollbar-thumb { background: #d4d4d8; border-radius: 4px; }

        .tw-msg-row {
          display: flex;
          width: 100%;
        }
        .tw-msg-row.user { justify-content: flex-end; }
        .tw-msg-row.bot { justify-content: flex-start; gap: 10px; align-items: flex-start; }

        .tw-bot-icon {
          width: 28px;
          height: 28px;
          border-radius: 50%;
          border: 1.5px solid #e4e4e7;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
          margin-top: 2px;
          background: white;
        }
        .tw-bot-icon svg { width: 14px; height: 14px; }

        .tw-bubble-user {
          background: linear-gradient(135deg, #7C3AED, #6D28D9);
          color: #ffffff;
          padding: 10px 16px;
          border-radius: 18px 18px 4px 18px;
          max-width: 80%;
          font-size: 14px;
          line-height: 1.5;
          word-wrap: break-word;
        }

        .tw-bubble-bot {
          min-width: 0;
          color: #18181b;
          font-size: 14px;
          line-height: 1.6;
          max-width: 85%;
          word-wrap: break-word;
        }
        .tw-bubble-bot p { margin: 0 0 8px 0; }
        .tw-bubble-bot p:last-child { margin-bottom: 0; }
        .tw-table-wrap { overflow-x: auto; margin: 8px 0; }
        .tw-table-wrap table { border-collapse: collapse; width: 100%; }
        .tw-table-wrap th, .tw-table-wrap td {
          border: 1px solid #e4e4e7; padding: 7px 10px; text-align: left; vertical-align: top;
        }
        .tw-table-wrap th { background: #f5f3ff; }
        .tw-bubble-bot a { color: #6d28d9; text-underline-offset: 3px; }
        .tw-bubble-bot code {
          background: #f4f4f5;
          padding: 2px 6px;
          border-radius: 4px;
          font-size: 13px;
        }
        .tw-bubble-bot pre {
          background: #1e1b4b;
          color: #e4e4e7;
          padding: 12px;
          border-radius: 8px;
          overflow-x: auto;
          margin: 8px 0;
        }
        .tw-bubble-bot pre code {
          background: transparent;
          padding: 0;
          color: inherit;
        }

        /* Typing */
        .tw-typing {
          display: flex;
          align-items: center;
          gap: 4px;
          padding: 4px 0;
        }
        .tw-typing-dot {
          flex-shrink: 0;
          width: 6px;
          height: 6px;
          background: #7C3AED;
          border-radius: 50%;
          animation: tw-bounce 1.4s infinite ease-in-out both;
        }
        .tw-typing-dot:nth-child(1) { animation-delay: -0.32s; }
        .tw-typing-dot:nth-child(2) { animation-delay: -0.16s; }
        @keyframes tw-bounce {
          0%, 80%, 100% { transform: scale(0); }
          40% { transform: scale(1); }
        }

        /* Welcome */
        .tw-welcome {
          flex: 1;
          min-height: 0;
          overflow-y: auto;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: safe center;
          padding: 32px 24px 16px;
          text-align: center;
          gap: 0;
        }
        .tw-welcome-icon {
          width: 64px;
          height: 64px;
          flex-shrink: 0;
          border-radius: 50%;
          background: linear-gradient(135deg, #7C3AED, #6D28D9);
          display: flex;
          align-items: center;
          justify-content: center;
          margin-bottom: 20px;
          box-shadow: 0 4px 16px rgba(124,58,237,0.3);
        }
        .tw-welcome h3 {
          font-size: 22px;
          font-weight: 700;
          color: #18181b;
          margin: 0 0 8px 0;
          letter-spacing: -0.02em;
        }
        .tw-welcome-sub {
          font-size: 14px;
          color: #71717a;
          margin: 0 0 28px 0;
          line-height: 1.5;
        }
        .tw-welcome-chips {
          display: flex;
          flex-direction: column;
          gap: 8px;
          width: 100%;
        }
        .tw-welcome-chip {
          background: #f4f4f5;
          border: 1px solid #e4e4e7;
          border-radius: 12px;
          padding: 10px 14px;
          font-size: 13px;
          color: #3f3f46;
          cursor: pointer;
          text-align: left;
          font-family: inherit;
          transition: background 0.15s, border-color 0.15s;
          line-height: 1.4;
        }
        .tw-welcome-chip:hover { background: #ede9fe; border-color: #c4b5fd; color: #5b21b6; }

        /* Input */
        .tw-input-area {
          padding: 12px 16px 16px;
          border-top: 1px solid #f4f4f5;
          flex-shrink: 0;
        }
        .tw-input-box {
          display: flex;
          align-items: flex-end;
          gap: 8px;
          background: #f4f4f5;
          border-radius: 16px;
          padding: 8px 8px 8px 16px;
          border: 1px solid #e4e4e7;
          transition: border-color 0.2s;
        }
        .tw-input-box:focus-within {
          border-color: #7C3AED;
          box-shadow: 0 0 0 2px rgba(124, 58, 237, 0.1);
        }
        .tw-textarea {
          flex: 1;
          min-width: 0;
          box-sizing: border-box;
          field-sizing: content;
          border: none;
          background: transparent;
          outline: none;
          resize: none;
          font-family: inherit;
          font-size: 14px;
          line-height: 1.5;
          color: #18181b;
          max-height: min(240px, 35dvh);
          min-height: 32px;
          overflow-y: auto;
          overflow-wrap: anywhere;
          padding: 4px 0;
        }
        .tw-textarea::placeholder { color: #a1a1aa; }
        .tw-textarea::-webkit-scrollbar { width: 6px; }
        .tw-textarea::-webkit-scrollbar-thumb { background: #c4c4cc; border-radius: 4px; }
        @supports not (field-sizing: content) {
          .tw-textarea { min-height: 96px; resize: vertical; }
        }
        .tw-send-btn {
          width: 32px;
          height: 32px;
          border-radius: 50%;
          border: none;
          background: linear-gradient(135deg, #7C3AED, #6D28D9);
          color: white;
          cursor: pointer;
          display: flex;
          align-items: center;
          justify-content: center;
          flex-shrink: 0;
          transition: all 0.2s;
        }
        .tw-send-btn:disabled {
          background: #d4d4d8;
          cursor: not-allowed;
        }
        .tw-send-btn:not(:disabled):hover {
          transform: scale(1.05);
          box-shadow: 0 2px 8px rgba(124, 58, 237, 0.3);
        }

        .tw-cite-badge {
          display: inline-block;
          background: rgba(124, 58, 237, 0.12);
          color: #7C3AED;
          border-radius: 3px;
          padding: 0 3px;
          font-size: 10px;
          font-weight: 700;
          line-height: 1.4;
          vertical-align: super;
          cursor: pointer;
          font-style: normal;
          transition: background 0.15s;
        }
        .tw-cite-badge:hover { background: rgba(124, 58, 237, 0.22); }

        .tw-cite-chip {
          font-size: 12px;
          color: #7C3AED;
          background: rgba(124, 58, 237, 0.08);
          border: 1px solid rgba(124, 58, 237, 0.2);
          border-radius: 6px;
          padding: 2px 7px;
          cursor: pointer;
          font-family: inherit;
          transition: background 0.15s;
        }
        .tw-cite-chip:hover { background: rgba(124, 58, 237, 0.15); }
        .tw-cite-chip { text-align: left; overflow-wrap: anywhere; }

        .tw-cite-popup {
          position: fixed;
          z-index: 2147483647;
          width: 300px;
          background: #ffffff;
          border: 1px solid #e4e4e7;
          border-radius: 12px;
          box-shadow: 0 8px 30px rgba(0,0,0,0.15);
          padding: 12px 14px;
          animation: tw-fade-in 0.15s ease-out;
        }
        @keyframes tw-fade-in {
          from { opacity: 0; transform: translateY(-4px); }
          to { opacity: 1; transform: translateY(0); }
        }
        .tw-cite-popup-header {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 8px;
        }
        .tw-cite-popup-link {
          color: #7C3AED;
          text-decoration: none;
          font-size: 13px;
          font-weight: 600;
          display: flex;
          align-items: center;
          gap: 4px;
        }
        .tw-cite-popup-link:hover { text-decoration: underline; }
        .tw-cite-popup-close {
          background: none;
          border: none;
          cursor: pointer;
          color: #a1a1aa;
          font-size: 16px;
          line-height: 1;
          padding: 0;
        }
        .tw-cite-popup-close:hover { color: #18181b; }
        .tw-cite-popup-text {
          font-size: 12px;
          color: #52525b;
          line-height: 1.5;
          border-left: 2px solid rgba(124, 58, 237, 0.3);
          padding-left: 8px;
          margin: 0;
        }

        .tw-history-panel {
          position: fixed;
          inset: 0;
          background: #ffffff;
          display: flex;
          flex-direction: column;
          z-index: 10;
          animation: tw-slide-in 0.2s ease-out;
        }
        @keyframes tw-slide-in {
          from { opacity: 0; transform: translateX(-12px); }
          to { opacity: 1; transform: translateX(0); }
        }
        .tw-history-header {
          display: flex;
          align-items: center;
          gap: 10px;
          padding: 14px 16px;
          border-bottom: 1px solid #f0f0f0;
          flex-shrink: 0;
        }
        .tw-history-back {
          background: none;
          border: none;
          cursor: pointer;
          color: #71717a;
          display: flex;
          align-items: center;
          padding: 4px;
          border-radius: 6px;
        }
        .tw-history-back:hover { background: #f4f4f5; color: #18181b; }
        .tw-history-title {
          font-size: 14px;
          font-weight: 600;
          color: #18181b;
          flex: 1;
        }
        .tw-new-chat-btn {
          display: flex;
          align-items: center;
          gap: 6px;
          padding: 6px 12px;
          background: linear-gradient(135deg, #7C3AED, #6D28D9);
          color: white;
          border: none;
          border-radius: 8px;
          font-size: 13px;
          font-weight: 500;
          cursor: pointer;
          font-family: inherit;
        }
        .tw-new-chat-btn:hover { opacity: 0.9; }
        .tw-history-list {
          flex: 1;
          overflow-y: auto;
          padding: 8px 8px;
        }
        .tw-history-list::-webkit-scrollbar { width: 4px; }
        .tw-history-list::-webkit-scrollbar-thumb { background: #d4d4d8; border-radius: 4px; }
        .tw-history-item {
          display: flex;
          flex-direction: column;
          gap: 2px;
          padding: 10px 12px;
          border-radius: 10px;
          cursor: pointer;
          border: none;
          background: none;
          width: 100%;
          text-align: left;
          font-family: inherit;
        }
        .tw-history-item:hover { background: #f4f4f5; }
        .tw-history-item.active { background: rgba(124, 58, 237, 0.08); }
        .tw-history-item-title {
          font-size: 13px;
          font-weight: 500;
          color: #18181b;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }
        .tw-history-item-date {
          font-size: 11px;
          color: #a1a1aa;
        }
        .tw-history-empty {
          flex: 1;
          display: flex;
          align-items: center;
          justify-content: center;
          color: #a1a1aa;
          font-size: 13px;
        }

        .tw-citations {
          margin-top: 10px;
          padding-top: 8px;
          border-top: 1px solid #e4e4e7;
        }
        .tw-document-choices {
          display: flex;
          flex-direction: column;
          gap: 6px;
          margin-top: 10px;
        }
        .tw-document-choice {
          display: flex;
          align-items: center;
          gap: 8px;
          width: 100%;
          padding: 8px 10px;
          border: 1px solid #ddd6fe;
          border-radius: 9px;
          background: #faf8ff;
          color: #3f3f46;
          font: 500 12px/1.35 inherit;
          text-align: left;
          cursor: pointer;
        }
        .tw-document-choice:not(:disabled):hover {
          border-color: #8b5cf6;
          background: #f3e8ff;
          color: #5b21b6;
        }
        .tw-document-choice:disabled { opacity: 0.55; cursor: default; }
        .tw-document-choice-id {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          min-width: 22px;
          height: 22px;
          border-radius: 6px;
          background: #7c3aed;
          color: white;
          font-weight: 700;
        }
        .tw-citations-label {
          font-size: 12px;
          color: #71717a;
          font-weight: 600;
          cursor: pointer;
          margin-bottom: 6px;
        }
        .tw-cite-list {
          display: flex;
          flex-direction: column;
          gap: 6px;
        }
        .tw-cite-card {
          display: flex;
          gap: 6px;
          align-items: flex-start;
        }
        .tw-cite-num {
          color: #7C3AED;
          font-size: 10px;
          font-weight: 700;
          flex-shrink: 0;
          padding-top: 1px;
          background: rgba(124, 58, 237, 0.1);
          border-radius: 3px;
          padding: 1px 4px;
          line-height: 1.5;
        }
        .tw-cite-content {
          flex: 1;
          min-width: 0;
        }
        .tw-cite-link {
          color: #7C3AED;
          text-decoration: none;
          font-size: 12px;
          font-weight: 500;
          display: inline-flex;
          align-items: center;
          gap: 3px;
        }
        .tw-cite-link:hover { text-decoration: underline; }
        .tw-cite-excerpt {
          color: #71717a;
          font-size: 11px;
          margin-top: 2px;
          line-height: 1.4;
          overflow: hidden;
          display: -webkit-box;
          -webkit-line-clamp: 2;
          -webkit-box-orient: vertical;
        }
      `}</style>

      {standalone ? (
        <div className="tw-standalone-root">
          {showHistory && (
            <div className="tw-history-panel">
              <div className="tw-history-header">
                <button className="tw-history-back" onClick={() => setShowHistory(false)}>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M19 12H5"/><path d="M12 19l-7-7 7-7"/>
                  </svg>
                </button>
                <span className="tw-history-title">Розмови</span>
                <button className="tw-new-chat-btn" onClick={startNewConversation}>
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M12 5v14"/><path d="M5 12h14"/>
                  </svg>
                  Нова
                </button>
              </div>
              {convListLoading ? (
                <div className="tw-history-empty">Завантаження...</div>
              ) : convList.length === 0 ? (
                <div className="tw-history-empty">Немає збережених розмов</div>
              ) : (
                <div className="tw-history-list">
                  {convList.map(conv => (
                    <button
                      key={conv.id}
                      className={`tw-history-item${conv.id === conversationId ? ' active' : ''}`}
                      onClick={() => loadConversation(conv.id)}
                    >
                      <span className="tw-history-item-title">{conv.title || 'Розмова'}</span>
                      <span className="tw-history-item-date">
                        {new Date(conv.updated_at).toLocaleDateString('uk-UA', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
          <div className="tw-header" data-tauri-drag-region>
            <div className="tw-header-title" data-tauri-drag-region>
              <svg width="22" height="22" viewBox="0 0 100 100" fill="none">
                <path d="M75 50C75 63.8 63.8 75 50 75C36.2 75 25 63.8 25 50C25 36.2 36.2 25 50 25C63.8 25 75 36.2 75 50Z" stroke="white" strokeWidth="10" strokeLinecap="round"/>
                <path d="M50 15C30.67 15 15 30.67 15 50C15 69.33 30.67 85 50 85C69.33 85 85 69.33 85 50L85 30" stroke="white" strokeWidth="10" strokeLinecap="round"/>
                <path d="M50 42L53 50L61 53L53 56L50 64L47 56L39 53L47 50L50 42Z" fill="white"/>
              </svg>
              ФАХІВЕЦЬ СТЕПАН — УДО України
            </div>
            <div style={{ display: 'flex', gap: '4px' }}>
              <button className="tw-close-btn" title="Історія розмов" onClick={openHistory}>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/>
                </svg>
              </button>
              {messages.length > 0 && (
                <button className="tw-reset-chat-btn" title="Скинути контекст" onClick={startNewConversation}>
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M12 5v14" /><path d="M5 12h14" />
                  </svg>
                  Нова розмова
                </button>
              )}
              <button className="tw-close-btn" onClick={handleClose}>
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M18 6L6 18" /><path d="M6 6l12 12" />
                </svg>
              </button>
            </div>
          </div>

          {messages.length === 0 ? (
            <div className="tw-welcome">
              <div className="tw-welcome-icon">
                <svg width="28" height="28" viewBox="0 0 100 100" fill="none">
                  <path d="M75 50C75 63.8 63.8 75 50 75C36.2 75 25 63.8 25 50C25 36.2 36.2 25 50 25C63.8 25 75 36.2 75 50Z" stroke="white" strokeWidth="10" strokeLinecap="round"/>
                  <path d="M50 15C30.67 15 15 30.67 15 50C15 69.33 30.67 85 50 85C69.33 85 85 69.33 85 50L85 30" stroke="white" strokeWidth="10" strokeLinecap="round"/>
                  <path d="M50 42L53 50L61 53L53 56L50 64L47 56L39 53L47 50L50 42Z" fill="white"/>
                </svg>
              </div>
              <h3>Доброго дня!</h3>
              <p className="tw-welcome-sub">Я Фахівець Степан — ваш помічник з питань УДО України. Чим можу допомогти?</p>
              <div className="tw-welcome-chips">
                {[
                  'Скільки комп\'ютерів для СВО?',
                  'Який підрозділ має найбільше ПК за табелем?',
                  'Скільки ДБЖ є загалом по всіх підрозділах?',
                ].map(q => (
                  <button key={q} className="tw-welcome-chip" onClick={() => handleSend(q)}>
                    {q}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="tw-messages">
              {messages.map((msg) => (
                <div key={msg.id} className={`tw-msg-row ${msg.role}`}>
                  {msg.role === 'bot' && (
                    <div className="tw-bot-icon">
                      <svg viewBox="0 0 24 24" fill="none" stroke="#7C3AED" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M12 3l1.5 4.5L18 9l-4.5 1.5L12 15l-1.5-4.5L6 9l4.5-1.5L12 3z" />
                      </svg>
                    </div>
                  )}
                  {msg.role === 'user' ? (
                    <div className="tw-bubble-user">{msg.content}</div>
                  ) : (
                    <div className="tw-bubble-bot">
                      {renderBotContent(msg)}
                    </div>
                  )}
                </div>
              ))}
              <div ref={messagesEndRef} />
            </div>
          )}

          <div className="tw-input-area">
            <div className="tw-input-box">
              <textarea
                ref={inputRef}
                className="tw-textarea"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Введіть повідомлення..."
                disabled={isLoading}
                rows={1}
              />
              <button className="tw-send-btn" onClick={handleSend} disabled={!input.trim() || isLoading}>
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12 19V5" /><path d="M5 12l7-7 7 7" />
                </svg>
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="tw-widget-root">
          {isOpen && (
            <div className={`tw-window${isExpanded ? ' expanded' : ''}`} style={{ position: 'relative' }}>
              {showHistory && (
                <div className="tw-history-panel">
                  <div className="tw-history-header">
                    <button className="tw-history-back" onClick={() => setShowHistory(false)}>
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M19 12H5"/><path d="M12 19l-7-7 7-7"/>
                      </svg>
                    </button>
                    <span className="tw-history-title">Розмови</span>
                    <button className="tw-new-chat-btn" onClick={startNewConversation}>
                      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M12 5v14"/><path d="M5 12h14"/>
                      </svg>
                      Нова
                    </button>
                  </div>
                  {convListLoading ? (
                    <div className="tw-history-empty">Завантаження...</div>
                  ) : convList.length === 0 ? (
                    <div className="tw-history-empty">Немає збережених розмов</div>
                  ) : (
                    <div className="tw-history-list">
                      {convList.map(conv => (
                        <button
                          key={conv.id}
                          className={`tw-history-item${conv.id === conversationId ? ' active' : ''}`}
                          onClick={() => loadConversation(conv.id)}
                        >
                          <span className="tw-history-item-title">
                            {conv.title || 'Розмова'}
                          </span>
                          <span className="tw-history-item-date">
                            {new Date(conv.updated_at).toLocaleDateString('uk-UA', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })}
                          </span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
              <div className="tw-header">
                <div className="tw-header-title">
                  <svg width="22" height="22" viewBox="0 0 100 100" fill="none">
                    <path d="M75 50C75 63.8 63.8 75 50 75C36.2 75 25 63.8 25 50C25 36.2 36.2 25 50 25C63.8 25 75 36.2 75 50Z" stroke="white" strokeWidth="10" strokeLinecap="round"/>
                    <path d="M50 15C30.67 15 15 30.67 15 50C15 69.33 30.67 85 50 85C69.33 85 85 69.33 85 50L85 30" stroke="white" strokeWidth="10" strokeLinecap="round"/>
                    <path d="M50 42L53 50L61 53L53 56L50 64L47 56L39 53L47 50L50 42Z" fill="white"/>
                  </svg>
                  ФАХІВЕЦЬ СТЕПАН — УДО України
                </div>
                <div style={{ display: 'flex', gap: '4px' }}>
                  <button className="tw-close-btn" title="Історія розмов" onClick={openHistory}>
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                      <line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/>
                    </svg>
                  </button>
                  <button className="tw-close-btn" title={isExpanded ? 'Зменшити' : 'Розширити'} onClick={() => setIsExpanded(e => !e)}>
                    {isExpanded ? (
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M8 3v3a2 2 0 0 1-2 2H3"/><path d="M21 8h-3a2 2 0 0 1-2-2V3"/>
                        <path d="M3 16h3a2 2 0 0 1 2 2v3"/><path d="M16 21v-3a2 2 0 0 1 2-2h3"/>
                      </svg>
                    ) : (
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M3 8V5a2 2 0 0 1 2-2h3"/><path d="M16 3h3a2 2 0 0 1 2 2v3"/>
                        <path d="M21 16v3a2 2 0 0 1-2 2h-3"/><path d="M8 21H5a2 2 0 0 1-2-2v-3"/>
                      </svg>
                    )}
                  </button>
                  {messages.length > 0 && (
                    <button className="tw-reset-chat-btn" title="Скинути контекст" onClick={startNewConversation}>
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M12 5v14" /><path d="M5 12h14" />
                      </svg>
                      Нова розмова
                    </button>
                  )}
                  <button className="tw-close-btn" onClick={handleClose}>
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M18 6L6 18" /><path d="M6 6l12 12" />
                    </svg>
                  </button>
                </div>
              </div>

              {messages.length === 0 ? (
                <div className="tw-welcome">
                  <div className="tw-welcome-icon">
                    <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M12 3l1.5 4.5L18 9l-4.5 1.5L12 15l-1.5-4.5L6 9l4.5-1.5L12 3z" />
                      <path d="M18 14l1 3 3 1-3 1-1 3-1-3-3-1 3-1 1-3z" />
                    </svg>
                  </div>
                  <h3>Чим можу допомогти?</h3>
                  <p>Запитайте мене про внутрішні регламенти, процедури та інші теми УДО України.</p>
                </div>
              ) : (
                <div className="tw-messages">
                  {messages.map((msg) => (
                    <div key={msg.id} className={`tw-msg-row ${msg.role}`}>
                      {msg.role === 'bot' && (
                        <div className="tw-bot-icon">
                          <svg viewBox="0 0 24 24" fill="none" stroke="#7C3AED" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                            <path d="M12 3l1.5 4.5L18 9l-4.5 1.5L12 15l-1.5-4.5L6 9l4.5-1.5L12 3z" />
                          </svg>
                        </div>
                      )}
                      {msg.role === 'user' ? (
                        <div className="tw-bubble-user">{msg.content}</div>
                      ) : (
                        <div className="tw-bubble-bot">
                          {renderBotContent(msg)}
                        </div>
                      )}
                    </div>
                  ))}
                  <div ref={messagesEndRef} />
                </div>
              )}

              <div className="tw-input-area">
                <div className="tw-input-box">
                  <textarea
                    ref={inputRef}
                    className="tw-textarea"
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder="Введіть повідомлення..."
                    disabled={isLoading}
                    rows={1}
                  />
                  <button className="tw-send-btn" onClick={handleSend} disabled={!input.trim() || isLoading}>
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M12 19V5" /><path d="M5 12l7-7 7 7" />
                    </svg>
                  </button>
                </div>
              </div>
            </div>
          )}

          <button className="tw-fab" onClick={() => setIsOpen(!isOpen)}>
            {isOpen ? (
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M18 6L6 18" /><path d="M6 6l12 12" />
              </svg>
            ) : (
              <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 8V4H8" />
                <rect width="16" height="12" x="4" y="8" rx="2" />
                <path d="M2 14h2" /><path d="M20 14h2" />
                <path d="M15 13v2" /><path d="M9 13v2" />
              </svg>
            )}
          </button>
        </div>
      )}
      {showNewChatConfirm && (
        <div
          className="tw-confirm-overlay"
          onClick={() => setShowNewChatConfirm(false)}
        >
          <div
            className="tw-confirm-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="tw-new-chat-title"
            onClick={event => event.stopPropagation()}
          >
            <h3 className="tw-confirm-title" id="tw-new-chat-title">
              Почати нову розмову?
            </h3>
            <p className="tw-confirm-text">
              Поточний контекст буде скинуто. Ця розмова залишиться доступною в історії.
            </p>
            <div className="tw-confirm-actions">
              <button
                className="tw-confirm-button"
                onClick={() => setShowNewChatConfirm(false)}
                autoFocus
              >
                Скасувати
              </button>
              <button
                className="tw-confirm-button primary"
                onClick={resetConversation}
              >
                Нова розмова
              </button>
            </div>
          </div>
        </div>
      )}
      {showSettings && (
        <div style={{
          position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.45)',
          display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 9999,
        }}>
          <div style={{
            background: '#fff', borderRadius: 16, padding: '28px 28px 24px',
            width: 360, boxShadow: '0 20px 40px rgba(0,0,0,0.2)',
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
              <span style={{ fontWeight: 700, fontSize: 15, color: '#18181b' }}>Налаштування сервера</span>
              <button onClick={() => setShowSettings(false)} style={{ background: 'none', border: 'none', cursor: 'pointer', color: '#71717a', fontSize: 18, lineHeight: 1 }}>✕</button>
            </div>
            <label style={{ fontSize: 13, color: '#71717a', display: 'block', marginBottom: 6 }}>Server URL</label>
            <input
              value={settingsInput}
              onChange={e => setSettingsInput(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && handleSaveSettings()}
              placeholder="http://192.168.1.5:8002"
              style={{
                width: '100%', boxSizing: 'border-box', padding: '9px 12px',
                border: '1px solid #e4e4e7', borderRadius: 10, fontSize: 14,
                outline: 'none', fontFamily: 'inherit', color: '#18181b',
              }}
              autoFocus
            />
            <button
              onClick={handleSaveSettings}
              style={{
                marginTop: 16, width: '100%', padding: '10px',
                background: settingsSaved ? '#22c55e' : 'linear-gradient(135deg,#7C3AED,#6D28D9)',
                color: '#fff', border: 'none', borderRadius: 10,
                fontSize: 14, fontWeight: 600, cursor: 'pointer', transition: 'background 0.2s',
              }}
            >
              {settingsSaved ? '✓ Збережено' : 'Зберегти'}
            </button>
          </div>
        </div>
      )}
      {citationPopup && <CitationDialog group={citationPopup} serverBase={serverBase}
        onClose={() => setCitationPopup(null)} />}
    </>
  );
};

export default ChatWidget;
