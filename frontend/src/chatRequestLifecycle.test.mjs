import assert from 'node:assert/strict';
import test from 'node:test';

import {
  buildCandidateChatRequest,
  chatHttpError,
  LAST_TURN_SEQUENCE_STORAGE_KEY,
  reserveClientTurnSequence,
} from './chatRequestLifecycle.ts';

function memoryStorage(initial = {}) {
  const values = new Map(Object.entries(initial));
  return {
    getItem(key) {
      return values.has(key) ? values.get(key) : null;
    },
    setItem(key, value) {
      values.set(key, value);
    },
  };
}

test('legacy conversations jump beyond the old default sequence', () => {
  const storage = memoryStorage();
  const sequence = reserveClientTurnSequence(storage, 1_777_000_000_000);

  assert.equal(sequence, 1_777_000_000_000);
  assert.equal(
    storage.getItem(LAST_TURN_SEQUENCE_STORAGE_KEY),
    '1777000000000',
  );
});

test('provider quota and rate limits have distinct actionable explanations', async () => {
  const error = (detail) => chatHttpError(new Response(JSON.stringify({ detail }), { status: 503 }));
  assert.match(await error('provider_quota_exhausted'), /баланс або ліміт витрат/);
  assert.match(await error('provider_rate_limited'), /частоту запитів/);
  assert.doesNotMatch(await error('provider_unavailable'), /баланс|частоту/);
});

test('sequence remains strictly increasing when clock does not advance', () => {
  const storage = memoryStorage({
    [LAST_TURN_SEQUENCE_STORAGE_KEY]: '1777000000000',
  });

  assert.equal(
    reserveClientTurnSequence(storage, 1_776_999_999_000),
    1_777_000_000_001,
  );
});

test('invalid stored value is ignored safely', () => {
  const storage = memoryStorage({
    [LAST_TURN_SEQUENCE_STORAGE_KEY]: 'broken',
  });

  assert.equal(reserveClientTurnSequence(storage, 42), 42);
});

test('candidate request never asserts a client-owned identity', () => {
  const payload = buildCandidateChatRequest(
    'добрий день',
    '11111111-1111-4111-8111-111111111111',
    '22222222-2222-4222-8222-222222222222',
    42,
  );

  assert.deepEqual(payload, {
    query: 'добрий день',
    conversation_id: '11111111-1111-4111-8111-111111111111',
    request_id: '22222222-2222-4222-8222-222222222222',
    client_turn_sequence: 42,
  });
  assert.equal(Object.hasOwn(payload, 'user_id'), false);
});
