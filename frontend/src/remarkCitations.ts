import type { Link, Parent, Root, Text } from 'mdast';
import { findAndReplace } from 'mdast-util-find-and-replace';
import { SKIP, visit } from 'unist-util-visit';

export const CITATION_LINK_PREFIX = '#tw-evidence-';

/** Work on parsed Markdown so code, normal links and unrelated numbers stay intact. */
export function remarkCitations(options: { indices: number[] }) {
  const known = new Set(options.indices);
  return (tree: Root) => {
    visit(tree, node => {
      if (node.type === 'link' || node.type === 'linkReference') return SKIP;
      if (!('children' in node)) return;
      const parent = node as Parent;
      const children: Parent['children'] = [];
      for (const child of parent.children) {
        // Historical answers may already contain **[1]** **[2]**. Lift citation-only
        // emphasis and merge adjacent text before replacing the complete marker group.
        let value = child;
        if ((child.type === 'strong' || child.type === 'emphasis') &&
            child.children.every(item => item.type === 'text')) {
          const text = child.children.map(item => (item as Text).value).join('');
          if (/^(?:\s*\[\d+\])+\s*$/.test(text) &&
              [...text.matchAll(/\[(\d+)\]/g)].every(match => known.has(Number(match[1])))) {
            value = { type: 'text', value: text };
          }
        }
        const previous = children.at(-1);
        if (value.type === 'text' && previous?.type === 'text') previous.value += value.value;
        else children.push(value);
      }
      parent.children = children;
    });
    findAndReplace(tree, [/\[\d+\](?:[ \t\n]*\[\d+\])*/g, (text: string) => {
      const indices = [...text.matchAll(/\[(\d+)\]/g)].map(match => Number(match[1]));
      if (!indices.every(index => known.has(index))) return false;
      const link: Link = { type: 'link', url: CITATION_LINK_PREFIX + [...new Set(indices)].join(','),
        children: [{ type: 'text', value: 'Показати підтвердження' }] };
      return link;
    }], { ignore: ['link', 'linkReference'] });
  };
}
