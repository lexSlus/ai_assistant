import React, { useState, useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { getApiBase } from '../config';

interface DocumentInfo {
  source: string;
  doc_type: string;
  language: string;
  access_level: string;
  chunks_count: number;
  uploaded_at: string | null;
}

interface Toast {
  id: number;
  message: string;
  type: 'success' | 'error';
}

const AdminDocuments: React.FC = () => {
  const navigate = useNavigate();
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [selectedDocType, setSelectedDocType] = useState('Всі');
  const [isDragging, setIsDragging] = useState(false);
  const [showDeleteModal, setShowDeleteModal] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadDocType, setUploadDocType] = useState('hr');
  const [uploadLanguage, setUploadLanguage] = useState('uk');
  const [showUploadPanel, setShowUploadPanel] = useState(false);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const showToast = (message: string, type: 'success' | 'error') => {
    const id = Date.now();
    setToasts(prev => [...prev, { id, message, type }]);
    setTimeout(() => setToasts(prev => prev.filter(t => t.id !== id)), 4000);
  };

  const fetchDocuments = async () => {
    try {
      const res = await fetch(`${await getApiBase()}/admin/documents`);
      if (!res.ok) throw new Error('Failed to fetch');
      const data = await res.json();
      setDocuments(data.documents);
    } catch (e) {
      console.error('Failed to load documents:', e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let active = true;
    getApiBase()
      .then(base => fetch(`${base}/admin/documents`))
      .then(res => {
        if (!res.ok) throw new Error('Failed to fetch');
        return res.json();
      })
      .then(data => { if (active) setDocuments(data.documents); })
      .catch(console.error)
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, []);

  const docTypes = ['Всі', ...Array.from(new Set(documents.map(d => d.doc_type))).sort()];

  const filtered = documents.filter(doc => {
    const matchesSearch = doc.source.toLowerCase().includes(search.toLowerCase());
    const matchesType = selectedDocType === 'Всі' || doc.doc_type === selectedDocType;
    return matchesSearch && matchesType;
  });

  const handleUploadFiles = async (files: File[]) => {
    if (files.length === 0) return;
    setUploading(true);
    showToast(`Завантаження ${files.length === 1 ? files[0].name : `${files.length} файлів`}...`, 'success');
    let successCount = 0;
    const errors: string[] = [];
    for (const file of files) {
      try {
        const formData = new FormData();
        formData.append('file', file);
        const url = `${await getApiBase()}/admin/documents?doc_type=${uploadDocType}&language=${uploadLanguage}&access_level=internal&department=general`;
        const res = await fetch(url, { method: 'POST', body: formData });
        if (res.ok) {
          const data = await res.json();
          successCount++;
          showToast(`✓ ${file.name} — ${data.chunks_ingested} чанків додано`, 'success');
        } else {
          const err = await res.json().catch(() => ({}));
          errors.push(file.name);
          showToast(`✗ ${file.name}: ${err.detail || res.statusText}`, 'error');
        }
      } catch {
        errors.push(file.name);
        showToast(`✗ ${file.name}: помилка завантаження`, 'error');
      }
    }
    setUploading(false);
    if (successCount > 0) setShowUploadPanel(false);
    await fetchDocuments();
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const files = Array.from(e.dataTransfer.files);
    handleUploadFiles(files);
  };

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    handleUploadFiles(files);
    e.target.value = '';
  };

  const handleDelete = async (source: string) => {
    try {
      const res = await fetch(`${await getApiBase()}/admin/documents/${encodeURIComponent(source)}`, { method: 'DELETE' });
      if (!res.ok) throw new Error('Delete failed');
      setDocuments(prev => prev.filter(d => d.source !== source));
    } catch {
      alert('Не вдалося видалити документ');
    } finally {
      setShowDeleteModal(null);
    }
  };

  const typeIcon = (source: string) => {
    const ext = source.split('.').pop()?.toUpperCase() || 'FILE';
    const colors: Record<string, string> = { MD: '#7C3AED', PDF: '#dc2626', TXT: '#2563eb', CSV: '#16a34a', JSON: '#ca8a04', FILE: '#71717a' };
    const color = colors[ext] || colors.FILE;
    return (
      <div style={{ width: 36, height: 36, borderRadius: 8, background: color + '14', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 10, fontWeight: 700, color }}>
        {ext}
      </div>
    );
  };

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
        .admin-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 28px; }
        .admin-header h1 { font-size: 24px; font-weight: 700; color: #18181b; margin: 0; }
        .admin-header p { font-size: 14px; color: #71717a; margin: 4px 0 0; }
        .upload-btn { display: flex; align-items: center; gap: 8px; padding: 10px 20px; background: linear-gradient(135deg, #7C3AED, #6D28D9); color: white; border: none; border-radius: 10px; font-size: 14px; font-weight: 600; cursor: pointer; transition: all 0.2s; font-family: inherit; }
        .upload-btn:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(124,58,237,0.3); }
        .upload-btn:disabled { opacity: 0.6; cursor: not-allowed; transform: none; }
        .stats-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 24px; }
        .stat-card { background: white; border-radius: 14px; padding: 20px; border: 1px solid #f0f0f0; }
        .stat-card .stat-label { font-size: 13px; color: #71717a; margin-bottom: 6px; }
        .stat-card .stat-value { font-size: 28px; font-weight: 700; color: #18181b; }
        .stat-card .stat-sub { font-size: 12px; color: #a1a1aa; margin-top: 4px; }
        .upload-panel { background: white; border-radius: 14px; padding: 20px; border: 1px solid #e4e4e7; margin-bottom: 20px; }
        .upload-panel h4 { font-size: 14px; font-weight: 600; margin: 0 0 14px; }
        .upload-options { display: flex; gap: 12px; margin-bottom: 14px; align-items: center; }
        .upload-select { padding: 7px 12px; border: 1px solid #e4e4e7; border-radius: 8px; font-size: 13px; font-family: inherit; background: #fafafa; color: #18181b; }
        .upload-label { font-size: 13px; color: #71717a; }
        .dropzone { border: 2px dashed #d4d4d8; border-radius: 14px; padding: 36px; text-align: center; margin-bottom: 24px; transition: all 0.2s; background: white; cursor: pointer; }
        .dropzone.dragging { border-color: #7C3AED; background: rgba(124,58,237,0.03); }
        .dropzone-icon { width: 48px; height: 48px; border-radius: 50%; background: linear-gradient(135deg, rgba(124,58,237,0.1), rgba(109,40,217,0.08)); display: flex; align-items: center; justify-content: center; margin: 0 auto 12px; }
        .dropzone h4 { font-size: 15px; font-weight: 600; margin: 0 0 4px; color: #18181b; }
        .dropzone p { font-size: 13px; color: #71717a; margin: 0; }
        .browse-link { color: #7C3AED; font-weight: 600; cursor: pointer; text-decoration: underline; }
        .toolbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; gap: 12px; }
        .search-box { display: flex; align-items: center; gap: 8px; background: white; border: 1px solid #e4e4e7; border-radius: 10px; padding: 8px 14px; flex: 1; max-width: 360px; }
        .search-box input { border: none; outline: none; font-size: 14px; width: 100%; font-family: inherit; color: #18181b; background: transparent; }
        .search-box input::placeholder { color: #a1a1aa; }
        .category-tabs { display: flex; gap: 4px; background: white; border-radius: 10px; padding: 4px; border: 1px solid #e4e4e7; flex-wrap: wrap; }
        .category-tab { padding: 6px 14px; border-radius: 8px; border: none; font-size: 13px; font-weight: 500; cursor: pointer; background: transparent; color: #71717a; transition: all 0.15s; font-family: inherit; text-transform: uppercase; letter-spacing: 0.03em; }
        .category-tab.active { background: linear-gradient(135deg, #7C3AED, #6D28D9); color: white; }
        .doc-table { background: white; border-radius: 14px; overflow: hidden; border: 1px solid #f0f0f0; }
        .doc-table-header { display: grid; grid-template-columns: 1fr 80px 80px 80px 120px 80px; padding: 12px 20px; background: #fafafa; border-bottom: 1px solid #f0f0f0; font-size: 12px; font-weight: 600; color: #71717a; text-transform: uppercase; letter-spacing: 0.05em; }
        .doc-row { display: grid; grid-template-columns: 1fr 80px 80px 80px 120px 80px; padding: 14px 20px; border-bottom: 1px solid #f8f8f8; align-items: center; transition: background 0.15s; }
        .doc-row:last-child { border-bottom: none; }
        .doc-row:hover { background: #fafafa; }
        .doc-name-cell { display: flex; align-items: center; gap: 12px; font-size: 14px; font-weight: 500; min-width: 0; }
        .doc-name-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .doc-cell { font-size: 13px; color: #71717a; }
        .action-btn { background: none; border: none; cursor: pointer; padding: 6px; border-radius: 6px; color: #a1a1aa; transition: all 0.15s; font-family: inherit; }
        .action-btn:hover { background: #f4f4f5; color: #18181b; }
        .action-btn.delete:hover { background: rgba(239,68,68,0.1); color: #dc2626; }
        .badge { padding: 3px 9px; border-radius: 20px; font-size: 12px; font-weight: 600; }
        .modal-overlay { position: fixed; inset: 0; background: rgba(0,0,0,0.4); display: flex; align-items: center; justify-content: center; z-index: 100; animation: fadeIn 0.15s ease; }
        .modal { background: white; border-radius: 16px; padding: 28px; width: 400px; max-width: 90vw; animation: scaleIn 0.2s ease; }
        .modal h3 { font-size: 17px; font-weight: 600; margin: 0 0 8px; }
        .modal p { font-size: 14px; color: #71717a; margin: 0 0 20px; word-break: break-all; }
        .modal-actions { display: flex; gap: 10px; justify-content: flex-end; }
        .modal-cancel { padding: 8px 16px; border-radius: 8px; border: 1px solid #e4e4e7; background: white; cursor: pointer; font-size: 14px; font-weight: 500; font-family: inherit; }
        .modal-delete { padding: 8px 16px; border-radius: 8px; border: none; background: #dc2626; color: white; cursor: pointer; font-size: 14px; font-weight: 500; font-family: inherit; }
        .spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid rgba(255,255,255,0.4); border-top-color: white; border-radius: 50%; animation: spin 0.7s linear infinite; }
        .toast-container { position: fixed; bottom: 24px; right: 24px; display: flex; flex-direction: column; gap: 10px; z-index: 200; }
        .toast { display: flex; align-items: center; gap: 10px; padding: 12px 18px; border-radius: 10px; font-size: 14px; font-weight: 500; box-shadow: 0 4px 16px rgba(0,0,0,0.12); animation: slideIn 0.25s ease; max-width: 380px; }
        .toast.success { background: #18181b; color: white; border-left: 3px solid #22c55e; }
        .toast.error { background: #18181b; color: white; border-left: 3px solid #ef4444; }
        @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
        @keyframes scaleIn { from { opacity: 0; transform: scale(0.95); } to { opacity: 1; transform: scale(1); } }
        @keyframes slideIn { from { opacity: 0; transform: translateX(20px); } to { opacity: 1; transform: translateX(0); } }
        @keyframes spin { to { transform: rotate(360deg); } }
      `}</style>

      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept=".docx"
        style={{ display: 'none' }}
        onChange={handleFileInput}
      />

      <div className="admin-page">
        {/* Sidebar */}
        <nav className="admin-sidebar">
          <div className="admin-sidebar-logo">
            <svg width="24" height="24" viewBox="0 0 100 100" fill="none">
              <path d="M75 50C75 63.8 63.8 75 50 75C36.2 75 25 63.8 25 50C25 36.2 36.2 25 50 25C63.8 25 75 36.2 75 50Z" stroke="#7C3AED" strokeWidth="10"/>
              <path d="M50 15C30.67 15 15 30.67 15 50C15 69.33 30.67 85 50 85C69.33 85 85 69.33 85 50L85 30" stroke="#7C3AED" strokeWidth="10" strokeLinecap="round"/>
            </svg>
            СТЕПАН АДМІН
          </div>
          <button className="admin-nav-item active" onClick={() => navigate('/admin/documents')}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
            Документи
          </button>
          <button className="admin-nav-item" onClick={() => navigate('/admin/conversations')}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
            Історія
          </button>
        </nav>

        {/* Main Content */}
        <main className="admin-main">
          <div className="admin-header">
            <div>
              <h1>Документи</h1>
              <p>Управління базою знань Фахівця Степана</p>
            </div>
            <button
              className="upload-btn"
              onClick={() => setShowUploadPanel(prev => !prev)}
              disabled={uploading}
            >
              {uploading ? (
                <><div className="spinner" /> Завантаження...</>
              ) : (
                <>
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                  Завантажити документи
                </>
              )}
            </button>
          </div>

          {/* Stats */}
          <div className="stats-row">
            <div className="stat-card">
              <div className="stat-label">Всього документів</div>
              <div className="stat-value">{documents.length}</div>
              <div className="stat-sub">У базі знань</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Всього чанків</div>
              <div className="stat-value" style={{ color: '#7C3AED' }}>{documents.reduce((sum, d) => sum + d.chunks_count, 0)}</div>
              <div className="stat-sub">Індексованих векторів</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Мови</div>
              <div className="stat-value" style={{ color: '#2563eb' }}>{new Set(documents.map(d => d.language)).size}</div>
              <div className="stat-sub">{[...new Set(documents.map(d => d.language))].join(', ') || '—'}</div>
            </div>
          </div>

          {/* Upload Panel */}
          {showUploadPanel && (
            <div className="upload-panel">
              <h4>Параметри завантаження</h4>
              <div className="upload-options">
                <span className="upload-label">Тип:</span>
                <select className="upload-select" value={uploadDocType} onChange={e => setUploadDocType(e.target.value)}>
                  <option value="hr">HR</option>
                  <option value="it">IT</option>
                  <option value="legal">Legal</option>
                  <option value="finance">Finance</option>
                  <option value="general">General</option>
                </select>
                <span className="upload-label">Мова:</span>
                <select className="upload-select" value={uploadLanguage} onChange={e => setUploadLanguage(e.target.value)}>
                  <option value="uk">Українська</option>
                  <option value="en">English</option>
                </select>
              </div>
              <div
                className={`dropzone ${isDragging ? 'dragging' : ''}`}
                style={{ marginBottom: 0 }}
                onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
              >
                <div className="dropzone-icon">
                  <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" strokeWidth="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                </div>
                <h4>Перетягніть файли сюди</h4>
                <p>або <span className="browse-link">оберіть файли</span> — DOCX, до 20 МБ</p>
              </div>
            </div>
          )}

          {/* Toolbar */}
          <div className="toolbar">
            <div className="search-box">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#a1a1aa" strokeWidth="2"><circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/></svg>
              <input
                type="text"
                placeholder="Пошук документів..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
            <div className="category-tabs">
              {docTypes.map(type => (
                <button
                  key={type}
                  className={`category-tab ${selectedDocType === type ? 'active' : ''}`}
                  onClick={() => setSelectedDocType(type)}
                >
                  {type}
                </button>
              ))}
            </div>
          </div>

          {/* Documents Table */}
          <div className="doc-table">
            <div className="doc-table-header">
              <div>Назва</div>
              <div>Тип</div>
              <div>Мова</div>
              <div>Чанки</div>
              <div>Додано</div>
              <div>Дії</div>
            </div>
            {loading ? (
              <div style={{ padding: 40, textAlign: 'center', color: '#a1a1aa', fontSize: 14 }}>
                Завантаження...
              </div>
            ) : filtered.length === 0 ? (
              <div style={{ padding: 40, textAlign: 'center', color: '#a1a1aa', fontSize: 14 }}>
                Документів не знайдено
              </div>
            ) : (
              filtered.map(doc => (
                <div key={doc.source} className="doc-row">
                  <div className="doc-name-cell">
                    {typeIcon(doc.source)}
                    <span className="doc-name-text" title={doc.source}>{doc.source}</span>
                  </div>
                  <div className="doc-cell" style={{ textTransform: 'uppercase', fontWeight: 600, fontSize: 11, color: '#7C3AED' }}>{doc.doc_type}</div>
                  <div className="doc-cell" style={{ textTransform: 'uppercase' }}>{doc.language}</div>
                  <div className="doc-cell">{doc.chunks_count}</div>
                  <div className="doc-cell">{doc.uploaded_at || '—'}</div>
                  <div style={{ display: 'flex', gap: 4 }}>
                    <button className="action-btn delete" title="Видалити" onClick={() => setShowDeleteModal(doc.source)}>
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </main>
      </div>

      {/* Toasts */}
      <div className="toast-container">
        {toasts.map(t => (
          <div key={t.id} className={`toast ${t.type}`}>{t.message}</div>
        ))}
      </div>

      {/* Delete Confirmation Modal */}
      {showDeleteModal && (
        <div className="modal-overlay" onClick={() => setShowDeleteModal(null)}>
          <div className="modal" onClick={e => e.stopPropagation()}>
            <h3>Видалити документ</h3>
            <p>Ви впевнені що хочете видалити <strong>{showDeleteModal}</strong>? Всі його чанки будуть видалені з бази знань. Дія незворотня.</p>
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

export default AdminDocuments;
