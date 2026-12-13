import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { FileText } from 'lucide-react';

interface ChatMessageProps {
  role: 'user' | 'bot';
  content: string;
  sources?: string[];
  isStreaming?: boolean;
}

const ChatMessage: React.FC<ChatMessageProps> = ({ role, content, sources, isStreaming }) => {
  return (
    <div className={`message-row ${role}`}>
      {role === 'bot' && (
        <div className="bot-icon-wrapper">
          <div className="bot-icon-circle">
            <div className="sparkle-icon" />
          </div>
        </div>
      )}
      <div className="message-bubble">
        <div className="message-content">
          {role === 'bot' && !content && isStreaming ? (
            <div className="typing-indicator">
              <div className="typing-dot"></div>
              <div className="typing-dot"></div>
              <div className="typing-dot"></div>
            </div>
          ) : (
            <>
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {content}
              </ReactMarkdown>
              {isStreaming && role === 'bot' && (
                <span className="inline-block w-2 h-4 ml-1 bg-white animate-pulse" style={{ backgroundColor: 'var(--text-primary)' }} />
              )}
            </>
          )}
        </div>
        
        {sources && sources.length > 0 && (
          <div className="mt-4" style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
            <div style={{ marginBottom: '0.5rem' }}>Sources:</div>
            <div className="flex" style={{ flexWrap: 'wrap', gap: '0.5rem' }}>
              {sources.map((source, index) => (
                <div key={index} className="flex items-center gap-2" style={{ background: 'var(--hover-bg)', padding: '0.25rem 0.5rem', borderRadius: '4px' }}>
                  <FileText size={12} />
                  <span>{source}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default ChatMessage;
