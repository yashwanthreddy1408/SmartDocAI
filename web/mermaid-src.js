import mermaid from 'mermaid';

mermaid.initialize({
  startOnLoad: false,
  securityLevel: 'strict',
  theme: 'neutral',
  flowchart: { htmlLabels: false },
});

window.renderMermaid = async (id, definition) => {
  const { svg } = await mermaid.render(id, definition);
  return svg;
};
