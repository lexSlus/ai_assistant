import assert from 'node:assert/strict';
import test from 'node:test';
import { citationIdentity, visibleCitations, groupCitations } from './citations.ts';

const file = { index: 1, text: 'Attachment', source: 'Attachment.docx', file_url: '/file', locator_type: 'file' };
const quote = { ...file, index: 2, locator_type: 'docx_paragraph' };

test('a delivered file remains visible without any footnote marker', () => {
  assert.deepEqual(visibleCitations('Файл документа доступний у джерелі.', [file]), [file]);
});

test('unreferenced source excerpts remain hidden, including legacy citations', () => {
  assert.deepEqual(visibleCitations('Text', [quote, { ...quote, locator_type: undefined }]), []);
});

test('mixed text and file answers retain both selected references', () => {
  assert.deepEqual(visibleCitations('Text [2]', [file, quote]), [file, quote]);
});

test('same filename does not collapse distinct document revisions', () => {
  assert.notEqual(citationIdentity({ ...file, source_sha256: 'a' }), citationIdentity({ ...file, source_sha256: 'b' }));
});

test('document groups retain every excerpt and separate revisions', () => {
  const first = { ...quote, source_sha256: 'a' };
  const second = { ...first, index: 3, text: 'Second excerpt' };
  const revised = { ...first, index: 4, source_sha256: 'b' };
  assert.deepEqual(groupCitations([first, second, first, revised]).map(g => g.citations),
    [[first, second], [revised]]);
});
