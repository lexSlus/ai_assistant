import assert from 'node:assert/strict';
import test from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import ReactMarkdown from 'react-markdown';
import { remarkCitations } from './remarkCitations.ts';

function render(children) {
  return renderToStaticMarkup(createElement(ReactMarkdown, {
    remarkPlugins: [[remarkCitations, { indices: [1, 2, 3] }]], children,
  }));
}

test('plain and already bold markers form one group without changing ordinary emphasis', () => {
  const html = render('**Порядок**\n\n[1] **[2]** **[3]** [1]');
  assert.match(html, /<strong>Порядок<\/strong>/);
  assert.match(html, /href="#tw-evidence-1,2,3"/);
  assert.equal((html.match(/<a /g) || []).length, 1);
  assert.doesNotMatch(html, /\[1\]|\[2\]|\[3\]/);
});

test('numbers in code, normal links and unknown markers remain original Markdown', () => {
  const markdown = '`[1]` [2](https://example.org) **[99]**\n\n```\n[3]\n```';
  const html = render(markdown);
  assert.equal(html, renderToStaticMarkup(createElement(ReactMarkdown, { children: markdown })));
  assert.match(html, /<code>\[1\]<\/code>/);
  assert.match(html, /href="https:\/\/example.org">2<\/a>/);
  assert.match(html, /<strong>\[99\]<\/strong>/);
  assert.match(html, /<pre><code>\[3\]/);
  assert.doesNotMatch(html, /#tw-evidence-/);
});
