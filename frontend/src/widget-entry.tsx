import React from 'react';
import ReactDOM from 'react-dom/client';
import ChatWidget from './components/ChatWidget';
import { CHAT_URL } from './config';

const initWidget = () => {
  const scriptTag = document.querySelector('script[src*="tawfiq-widget"]') as HTMLScriptElement | null;
  const apiUrl = scriptTag?.getAttribute('data-api-url') || CHAT_URL;

  const container = document.createElement('div');
  container.id = 'tawfiq-chatbot-widget';
  document.body.appendChild(container);

  const root = ReactDOM.createRoot(container);
  root.render(
    <React.StrictMode>
      <ChatWidget apiUrl={apiUrl} />
    </React.StrictMode>
  );
};

if (document.readyState === 'complete') {
  initWidget();
} else {
  window.addEventListener('load', initWidget);
}
