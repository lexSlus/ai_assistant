import { BrowserRouter, Routes, Route } from 'react-router-dom';
import ChatWidget from './components/ChatWidget';
import AdminDocuments from './pages/AdminDocuments';
import AdminConversations from './pages/AdminConversations';

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/admin/documents" element={<AdminDocuments />} />
        <Route path="/admin/conversations" element={<AdminConversations />} />
        <Route path="*" element={<ChatWidget standalone={true} />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
