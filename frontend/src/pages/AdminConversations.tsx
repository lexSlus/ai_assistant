import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';

import { getApiBase } from '../config';

interface Conversation {
  id: string;
  title: string | null;
  user_id: string;
  created_at: string;
  updated_at: string;
}

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources: string[] | null;
  created_at: string;
}

const AdminConversations: React.FC = () => {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [loading, setLoading] = useState(true);
  const [selected, setSelected] = useState<Conversation | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [messagesLoading, setMessagesLoading] = useState(false);
  const [search, setSearch] = useState('');
  const [showDeleteModal, setShowDeleteModal] = useState<string | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    getApiBase().then(base => fetch(`${base}/admin/conversations`))
      .then(r => r.json())
      .then(data => setConversations(data))
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  const openConversation = async (conv: Conversation) => {
    setSelected(conv);
    setMessagesLoading(true);
    try {
      const res = await fetch(`${await getApiBase()}/admin/conversations/${conv.id}/messages`);
      const data = await res.json();
      setMessages(data);
    } catch (e) {
      console.error(e);
    } finally {
      setMessagesLoading(false);
    }
  };

  const handleDelete = async (id: string) => {
    await fetch(`${await getApiBase()}/admin/conversations/${id}`, { method: 'DELETE' });
    setConversations(prev => prev.filter(c => c.id !== id));
    if (selected?.id === id) { setSelected(null); setMessages([]); }
    setShowDeleteModal(null);
  };

  const filtered = conversations.filter(c =>
    (c.title || '').toLowerCase().includes(search.toLowerCase()) ||
    c.user_id.toLowerCase().includes(search.toLowerCase())
  );

  const fmt = (iso: string) => new Date(iso).toLocaleString('uk-UA', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
  const shortId = (id: string) => id.slice(0, 8);

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        .admin-page { min-height: 100vh; background: #f8f9fb; font-family: 'Inter', -apple-system, sans-serif; color: #18181b; }
        .admin-sidebar { position: fixed; left: 0; top: 0; bottom: 0; width: 260px; background: #18181b; color: white; padding: 24px 0; display: flex; flex-direction: column; z-index: 10; }
        .admin-sidebar-logo { padding: 0 24px 24px; display: flex; align-items: center; gap: 10px; font-size: 16px; font-weight: 700; letter-spacing: 0.02em; border-bottom: 1px solid rgba(255,255,255,0.08); margin-bottom: 16px; }
        .admin-nav-item { display: flex; align-items: center; gap: 12px; padding: 10px 24px; font-size: 14px; color: #a1a1aa; cursor: pointer; transition: all 0.15s; border: none; background: none; width: 100%; text-align: left; font-family: inherit; }
        .admin-nav-item:hover { color: white; background: rgba(255,255,255,0.05); }
        .admin-nav-item.active { color: white; background: linear-gradient(135deg, rgba(124,58,237,0.2), rgba(109,40,217,0.15)); border-right: 3px solid #7C3AED; }
        .admin-main { margin-left: 260px; padding: 32px 40px; }
        .conv-layout { display: grid; grid-template-columns: 380px 1fr; gap: 20px; height: calc(100vh - 120px); }
        .conv-list { background: white; border-radius: 14px; border: 1px solid #f0f0f0; display: flex; flex-direction: column; overflow: hidden; }
        .conv-list-header { padding: 16px 20px; border-bottom: 1px solid #f0f0f0; }
        .conv-list-header h2 { font-size: 16px; font-weight: 600; margin: 0 0 10px; }
        .conv-search { display: flex; align-items: center; gap: 8px; background: #f8f9fb; border: 1px solid #e4e4e7; border-radius: 8px; padding: 7px 12px; }
        .conv-search input { border: none; outline: none; font-size: 13px; width: 100%; background: transparent; font-family: inherit; }
        .conv-items { overflow-y: auto; flex: 1; }
        .conv-item { padding: 14px 20px; border-bottom: 1px solid #f8f8f8; cursor: pointer; transition: background 0.15s; display: flex; align-items: flex-start; gap: 12px; }
        .conv-item:hover { background: #fafafa; }
        .conv-item.active { background: rgba(124,58,237,0.06); border-left: 3px solid #7C3AED; }
        .conv-avatar { width: 36px; height: 36px; border-radius: 50%; background: linear-gradient(135deg, #7C3AED, #6D28D9); display: flex; align-items: center; justify-content: center; color: white; font-size: 12px; font-weight: 700; flex-shrink: 0; }
        .conv-info { flex: 1; min-width: 0; }
        .conv-title { font-size: 14px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-bottom: 3px; }
        .conv-meta { font-size: 12px; color: #a1a1aa; display: flex; gap: 8px; }
        .conv-delete { opacity: 0; transition: opacity 0.15s; background: none; border: none; cursor: pointer; padding: 4px; color: #a1a1aa; border-radius: 4px; }
        .conv-item:hover .conv-delete { opacity: 1; }
        .conv-delete:hover { background: rgba(239,68,68,0.1); color: #dc2626; }
        .msg-panel { background: white; border-radius: 14px; border: 1px solid #f0f0f0; display: flex; flex-direction: column; overflow: hidden; }
        .msg-panel-empty { display: flex; align-items: center; justify-content: center; flex: 1; color: #a1a1aa; font-size: 14px; }
        .msg-panel-header { padding: 16px 20px; border-bottom: 1px solid #f0f0f0; }
        .msg-panel-header h3 { font-size: 15px; font-weight: 600; margin: 0 0 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
        .msg-panel-header p { font-size: 12px; color: #a1a1aa; margin: 0; }
        .msg-list { overflow-y: auto; flex: 1; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
        .msg-bubble { max-width: 80%; padding: 10px 14px; border-radius: 12px; font-size: 14px; line-height: 1.5; }
        .msg-bubble.user { background: linear-gradient(135deg, #7C3AED, #6D28D9); color: white; align-self: flex-end; border-bottom-right-radius: 4px; }
        .msg-bubble.assistant { background: #f4f4f5; color: #18181b; align-self: flex-start; border-bottom-left-radius: 4px; }
        .msg-time { font-size: 11px; opacity: 0.6; margin-top: 4px; }
        .msg-sources { margin-top: 6px; font-size: 11px; opacity: 0.7; }
        .modal-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.4); display: flex; align-items: center; justify-content: center; z-index: 100; }
        .modal { background: white; border-radius: 16px; padding: 28px; width: 400px; max-width: 90vw; }
        .modal h3 { font-size: 17px; font-weight: 600; margin: 0 0 8px; }
        .modal p { font-size: 14px; color: #71717a; margin: 0 0 20px; }
        .modal-actions { display: flex; gap: 10px; justify-content: flex-end; }
        .modal-cancel { padding: 8px 16px; border-radius: 8px; border: 1px solid #e4e4e7; background: white; cursor: pointer; font-size: 14px; font-weight: 500; font-family: inherit; }
        .modal-delete { padding: 8px 16px; border-radius: 8px; border: none; background: #dc2626; color: white; cursor: pointer; font-size: 14px; font-weight: 500; font-family: inherit; }
      `}</style>

      <div className="admin-page">
        <nav className="admin-sidebar">
          <div className="admin-sidebar-logo">
            <svg width="24" height="24" viewBox="0 0 100 100" fill="none">
              <path d="M75 50C75 63.8 63.8 75 50 75C36.2 75 25 63.8 25 50C25 36.2 36.2 25 50 25C63.8 25 75 36.2 75 50Z" stroke="#7C3AED" strokeWidth="10"/>
              <path d="M50 15C30.67 15 15 30.67 15 50C15 69.33 30.67 85 50 85C69.33 85 85 69.33 85 50L85 30" stroke="#7C3AED" strokeWidth="10" strokeLinecap="round"/>
            </svg>
            СТЕПАН АДМІН
          </div>
          <button className="admin-nav-item" onClick={() => navigate('/admin/documents')}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
            Документи
          </button>
          <button className="admin-nav-item active">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
            Історія
          </button>
        </nav>

        <main className="admin-main">
          <div style={{ marginBottom: 24 }}>
            <h1 style={{ fontSize: 24, fontWeight: 700, margin: '0 0 4px' }}>Історія розмов</h1>
            <p style={{ fontSize: 14, color: '#71717a', margin: 0 }}>{conversations.length} розмов</p>
          </div>

          <div className="conv-layout">
            {/* List */}
            <div className="conv-list">
              <div className="conv-list-header">
                <h2>Розмови</h2>
                <div className="conv-search">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#a1a1aa" strokeWidth="2"><circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/></svg>
                  <input placeholder="Пошук за назвою або ID юзера..." value={search} onChange={e => setSearch(e.target.value)} />
                </div>
              </div>
              <div className="conv-items">
                {loading ? (
                  <div style={{ padding: 40, textAlign: 'center', color: '#a1a1aa', fontSize: 14 }}>Завантаження...</div>
                ) : filtered.length === 0 ? (
                  <div style={{ padding: 40, textAlign: 'center', color: '#a1a1aa', fontSize: 14 }}>Розмов не знайдено</div>
                ) : filtered.map(conv => (
                  <div key={conv.id} className={`conv-item ${selected?.id === conv.id ? 'active' : ''}`} onClick={() => openConversation(conv)}>
                    <div className="conv-avatar">{shortId(conv.user_id).slice(0, 2).toUpperCase()}</div>
                    <div className="conv-info">
                      <div className="conv-title">{conv.title || 'Без назви'}</div>
                      <div className="conv-meta">
                        <span>юзер: {shortId(conv.user_id)}</span>
                        <span>·</span>
                        <span>{fmt(conv.updated_at)}</span>
                      </div>
                    </div>
                    <button className="conv-delete" onClick={e => { e.stopPropagation(); setShowDeleteModal(conv.id); }} title="Delete">
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/></svg>
                    </button>
                  </div>
                ))}
              </div>
            </div>

            {/* Messages */}
            <div className="msg-panel">
              {!selected ? (
                <div className="msg-panel-empty">Оберіть розмову щоб переглянути повідомлення</div>
              ) : (
                <>
                  <div className="msg-panel-header">
                    <h3>{selected.title || 'Без назви'}</h3>
                    <p>юзер: {selected.user_id} · {fmt(selected.created_at)}</p>
                  </div>
                  <div className="msg-list">
                    {messagesLoading ? (
                      <div style={{ textAlign: 'center', color: '#a1a1aa', fontSize: 14, padding: 20 }}>Завантаження...</div>
                    ) : messages.map(msg => (
                      <div key={msg.id} style={{ display: 'flex', flexDirection: 'column', alignItems: msg.role === 'user' ? 'flex-end' : 'flex-start' }}>
                        <div className={`msg-bubble ${msg.role}`}>
                          {msg.content}
                          {msg.sources && msg.sources.length > 0 && (
                            <div className="msg-sources">Джерела: {msg.sources.join(', ')}</div>
                          )}
                        </div>
                        <div className="msg-time" style={{ textAlign: msg.role === 'user' ? 'right' : 'left' }}>{fmt(msg.created_at)}</div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          </div>
        </main>
      </div>

      {showDeleteModal && (
        <div className="modal-overlay" onClick={() => setShowDeleteModal(null)}>
          <div className="modal" onClick={e => e.stopPropagation()}>
            <h3>Видалити розмову</h3>
            <p>Розмова та всі її повідомлення будуть видалені назавжди.</p>
            <div className="modal-actions">
              <button className="modal-cancel" onClick={() => setShowDeleteModal(null)}>Скасувати</button>
              <button className="modal-delete" onClick={() => handleDelete(showDeleteModal)}>Видалити</button>
            </div>
          </div>
        </div>
      )}
    </>
  );
};

export default AdminConversations;
