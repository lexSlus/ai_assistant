import { EventSourceParserStream } from 'eventsource-parser/stream';
import { chatHttpError } from './chatRequestLifecycle';
import type { Citation } from './citations';

interface ChatReply {
  answer: string;
  request_id?: string;
  conversation_id?: string;
  client_turn_sequence?: number;
  sources?: string[];
  citations?: Citation[];
  document_choices?: { choice_id: string; label: string }[];
}

export interface ChatProgress {
  message: string;
  request_id: string;
  conversation_id?: string;
}

export async function readChatResponse(
  response: Response,
  onProgress: (progress: ChatProgress) => void,
): Promise<ChatReply> {
  if (!response.ok) throw new Error(await chatHttpError(response));
  if (!response.headers.get('content-type')?.includes('text/event-stream')) {
    return response.json() as Promise<ChatReply>;
  }
  if (!response.body) throw new Error('Сервер не надіслав відповідь.');
  const reader = response.body.pipeThrough(new TextDecoderStream())
    .pipeThrough(new EventSourceParserStream()).getReader();
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const payload = JSON.parse(value.data);
      if (value.event === 'progress') onProgress(payload as ChatProgress);
      if (value.event === 'result') return payload as ChatReply;
      if (value.event === 'error') {
        throw new Error(await chatHttpError(new Response(
          JSON.stringify({ detail: payload.detail }), { status: payload.status ?? 500 },
        )));
      }
    }
    throw new Error('З’єднання перервано. Перевірте історію розмови перед повторним запитом.');
  } finally {
    await reader.cancel();
    reader.releaseLock();
  }
}
