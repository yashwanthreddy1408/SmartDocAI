import MarkdownIt from 'markdown-it';
import renderMathInElement from 'katex/contrib/auto-render';

const markdown = new MarkdownIt({ html: false, linkify: false, breaks: true });
markdown.disable('image');
let mermaidLoader;

function loadMermaid() {
  if (!mermaidLoader) {
    mermaidLoader = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = '/assets/mermaid.bundle.js';
      script.onload = resolve;
      script.onerror = reject;
      document.head.append(script);
    });
  }
  return mermaidLoader;
}

async function renderDiagrams(element) {
  const diagrams = element.querySelectorAll('pre > code.language-mermaid');
  if (!diagrams.length) return;
  try { await loadMermaid(); } catch { return; }
  for (const [index, code] of diagrams.entries()) {
    const definition = code.textContent;
    if (definition.length > 5000) continue;
    try {
      const output = await window.renderMermaid(`diagram-${Date.now()}-${index}`, definition);
      const panel = document.createElement('div');
      panel.className = 'diagram';
      panel.setAttribute('role', 'img');
      panel.setAttribute('aria-label', 'Generated diagram');
      panel.innerHTML = output;
      code.parentElement.replaceWith(panel);
    } catch {
      // Invalid diagram syntax stays visible as a code block.
    }
  }
}

window.renderRichContent = function renderRichContent(element, text) {
  element.innerHTML = markdown.render(text);
  renderMathInElement(element, {
    delimiters: [
      { left: '$$', right: '$$', display: true },
      { left: '\\[', right: '\\]', display: true },
      { left: '\\(', right: '\\)', display: false },
      { left: '$', right: '$', display: false },
    ],
    throwOnError: false,
    trust: false,
  });
  void renderDiagrams(element);
};
