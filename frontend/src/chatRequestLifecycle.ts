export const LAST_TURN_SEQUENCE_STORAGE_KEY = 'tw_last_client_turn_sequence';

export interface SequenceStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export interface CandidateChatRequest {
  query: string;
  conversation_id: string | null;
  request_id: string;
  client_turn_sequence: number;
}

/** The candidate owns authenticated identity; clients must never assert user_id. */
export function buildCandidateChatRequest(
  query: string,
  conversationId: string | null,
  requestId: string,
  clientTurnSequence: number,
): CandidateChatRequest {
  return {
    query,
    conversation_id: conversationId,
    request_id: requestId,
    client_turn_sequence: clientTurnSequence,
  };
}

/**
 * Reserve a strictly increasing client sequence.
 *
 * The timestamp baseline deliberately upgrades legacy 0.1.2 conversations:
 * that client sent the backend default sequence ``1`` on every request, so a
 * counter starting at one would remain stuck behind the lifecycle row already
 * stored in PostgreSQL.  Millisecond timestamps are safe JavaScript integers
 * and the backend contract requires monotonicity, not contiguous values.
 */
export function reserveClientTurnSequence(
  storage: SequenceStorage = localStorage,
  now: number = Date.now(),
): number {
  const parsed = Number(storage.getItem(LAST_TURN_SEQUENCE_STORAGE_KEY) || 0);
  const previous = Number.isSafeInteger(parsed) && parsed > 0 ? parsed : 0;
  const sequence = Math.max(Math.trunc(now), previous + 1);
  storage.setItem(LAST_TURN_SEQUENCE_STORAGE_KEY, String(sequence));
  return sequence;
}

export async function chatHttpError(response: Response): Promise<string> {
  let detail = '';
  try {
    const payload = await response.json() as { detail?: unknown };
    detail = typeof payload.detail === 'string' ? payload.detail : '';
  } catch {
    // The HTTP status remains enough for a truthful user-facing message.
  }

  if (response.status === 409) {
    return (
      'Стан розмови змінився під час запиту. Повторіть повідомлення або почніть нову розмову.'
    );
  }
  if (detail === 'answer_verification_failed' || detail === 'citation_verification_failed') {
    return 'Не вдалося завершити перевірку відповіді. Ваше запитання збережено. Спробуйте повторити запит.';
  }
  const requestErrors: Record<string, string> = {
    request_budget_exhausted: 'Сервер не встиг завершити відповідь за відведений час. Ваше запитання збережено.',
    tool_call_limit_exhausted: 'Не вдалося завершити роботу з документами в межах ліміту пошуку та читання. Ваше запитання збережено.',
    model_call_limit_exhausted: 'Не вдалося завершити відповідь за дозволену кількість звернень до моделі. Ваше запитання збережено.',
    model_output_limit_exhausted: 'Модель вичерпала доступний обсяг відповіді до її завершення. Ваше запитання збережено.',
  };
  if (Object.hasOwn(requestErrors, detail)) return requestErrors[detail];
  const providerErrors: Record<string, string> = {
    retrieval_unavailable: 'Не вдалося прочитати документи. Ваше запитання збережено. Спробуйте трохи пізніше.',
    provider_quota_exhausted: 'Вичерпано квоту сервісу моделі. Адміністратору потрібно перевірити баланс або ліміт витрат. Повторення запиту зараз не допоможе.',
    provider_rate_limited: 'Сервіс моделі тимчасово обмежив частоту запитів. Спробуйте трохи пізніше.',
    provider_authentication_failed: 'Сервіс моделі відхилив доступ сервера. Повідомте адміністратора.',
    provider_timeout: 'Сервіс моделі не відповів вчасно. Спробуйте повторити запит.',
    provider_unavailable: 'Сервіс моделі зараз недоступний. Точну причину слід перевірити в діагностиці сервера.',
  };
  if (response.status === 503 && Object.hasOwn(providerErrors, detail)) {
    return providerErrors[detail];
  }
  return `Сервер повернув помилку ${response.status}${detail ? `: ${detail}` : '.'}`;
}
