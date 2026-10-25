const documentsEl = document.getElementById('documents');
const messagesEl = document.getElementById('messages');
const conversationEl = document.getElementById('conversation');
const questionEl = document.getElementById('question');
const sendButton = document.getElementById('send-button');
const modelEl = document.getElementById('model-select');
const sidebarEl = document.getElementById('sidebar');
let documents = [];

function showError(error) {
  const detail = error && error.message ? error.message : String(error);
  addMessage('assistant', detail, [], true);
}

async function api(url, options = {}) {
  const response = await fetch(url, options);
  let payload;
  try { payload = await response.json(); } catch { payload = {}; }
  if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
  return payload;
}

function addMessage(role, text, sources = [], error = false, timing = null, visualRequired = false) {
  document.getElementById('empty-state').hidden = true;
  const article = document.createElement('article');
  article.className = `message ${role}${error ? ' error' : ''}`;
  const label = document.createElement('div');
  label.className = 'message-label';
  label.textContent = role === 'user' ? 'You' : 'SmartDocAI';
  const content = document.createElement('div');
  content.className = 'message-content';
  if (role === 'assistant' && !error && window.renderRichContent) {
    window.renderRichContent(content, text);
  } else {
    content.textContent = text;
  }
  article.append(label, content);
  if (timing !== null) {
    const meta = document.createElement('div');
    meta.className = 'answer-meta';
    meta.textContent = `Retrieval ${timing.retrieval_ms} ms · Total ${timing.total_ms} ms`;
    article.append(meta);
  }
  if (sources.length) {
    const details = document.createElement('details');
    details.className = 'sources';
    details.open = visualRequired;
    const summary = document.createElement('summary');
    summary.textContent = `Inspect ${sources.length} source passage${sources.length === 1 ? '' : 's'}`;
    const list = document.createElement('div');
    list.className = 'source-list';
    sources.forEach((source, index) => {
      const item = document.createElement('div');
      item.className = 'source';
      const heading = document.createElement('a');
      heading.href = `/api/documents/${encodeURIComponent(source.doc_id)}/file#page=${source.page}`;
      heading.target = '_blank';
      heading.rel = 'noopener noreferrer';
      heading.textContent = `[${index + 1}] ${source.filename} · page ${source.page}`;
      const body = document.createElement('p');
      body.textContent = source.text;
      const preview = document.createElement('details');
      preview.className = 'page-preview';
      preview.open = visualRequired && index === 0;
      const previewLabel = document.createElement('summary');
      previewLabel.textContent = 'View original page';
      const image = document.createElement('img');
      image.src = `/api/documents/${encodeURIComponent(source.doc_id)}/pages/${source.page}.png`;
      image.alt = `Original page ${source.page} of ${source.filename}`;
      image.loading = 'lazy';
      preview.append(previewLabel, image);
      item.append(heading, body, preview);
      list.append(item);
    });
    details.append(summary, list);
    article.append(details);
  }
  messagesEl.append(article);
  conversationEl.scrollTop = conversationEl.scrollHeight;
  return content;
}

function selectedDocumentIds() {
  return [...documentsEl.querySelectorAll('input[type=checkbox]:checked')].map(input => input.value);
}

function renderDocuments() {
  const previous = new Set(selectedDocumentIds());
  const hadDocumentRows = documentsEl.querySelectorAll('.document-row').length > 0;
  documentsEl.replaceChildren();
  document.getElementById('document-count').textContent = String(documents.length);
  if (!documents.length) {
    const empty = document.createElement('p');
    empty.className = 'document-empty';
    empty.textContent = 'No PDFs indexed yet. Add one to begin.';
    documentsEl.append(empty);
    return;
  }
  documents.forEach(doc => {
    const row = document.createElement('div');
    row.className = 'document-row';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.value = doc.id;
    input.checked = hadDocumentRows ? previous.has(doc.id) : true;
    input.setAttribute('aria-label', `Search ${doc.filename}`);
    const name = document.createElement('div');
    name.className = 'document-name';
    name.textContent = doc.filename;
    name.title = doc.filename;
    const meta = document.createElement('span');
    meta.className = 'document-meta';
    meta.textContent = `${doc.pages} page${doc.pages === 1 ? '' : 's'} · ${doc.chunks} chunks`;
    name.append(meta);
    const remove = document.createElement('button');
    remove.className = 'remove-document';
    remove.type = 'button';
    remove.textContent = '×';
    remove.title = `Remove ${doc.filename}`;
    remove.setAttribute('aria-label', `Remove ${doc.filename}`);
    remove.addEventListener('click', async () => {
      if (!confirm(`Remove ${doc.filename} from the local index?`)) return;
      try {
        await api(`/api/documents/${encodeURIComponent(doc.id)}`, { method: 'DELETE' });
        await refreshStatus();
      } catch (error) { showError(error); }
    });
    row.append(input, name, remove);
    documentsEl.append(row);
  });
}

async function refreshStatus() {
  const status = await api('/api/status');
  documents = status.documents;
  renderDocuments();
  const currentModel = modelEl.value;
  modelEl.replaceChildren();
  if (status.models.length) {
    status.models.forEach(model => {
      const option = new Option(model, model);
      modelEl.append(option);
    });
    const preferred = status.models.find(model => model.startsWith('qwen2.5:'));
    modelEl.value = status.models.includes(currentModel) ? currentModel : (preferred || status.models[0]);
  } else {
    modelEl.append(new Option('No local models', ''));
  }
  const ready = status.ollama_online && status.embedding_ready && status.models.length > 0;
  document.getElementById('online-dot').classList.toggle('ready', ready);
  document.getElementById('system-status').textContent = !status.ollama_online ? 'Ollama is offline' :
    !status.embedding_ready ? 'Embedding model missing' : !status.models.length ? 'Generation model missing' : 'Local models ready';
  document.getElementById('composer-note').textContent = ready ?
    'Responses are generated locally. Check cited pages before relying on an answer.' :
    'Start Ollama and install the local models listed in the setup guide.';
}

document.getElementById('pdf-file').addEventListener('change', async event => {
  const file = event.target.files[0];
  if (!file) return;
  const indicator = document.getElementById('upload-status');
  indicator.classList.remove('error');
  indicator.textContent = `Indexing ${file.name}…`;
  const form = new FormData();
  form.append('file', file);
  try {
    const documentInfo = await api('/api/documents', { method: 'POST', body: form });
    indicator.textContent = `Indexed ${documentInfo.chunks} chunks from ${documentInfo.filename}.`;
    await refreshStatus();
  } catch (error) {
    indicator.classList.add('error');
    indicator.textContent = error.message;
  } finally { event.target.value = ''; }
});

document.getElementById('chat-form').addEventListener('submit', async event => {
  event.preventDefault();
  const question = questionEl.value.trim();
  if (!question || !modelEl.value) return;
  if (!selectedDocumentIds().length) {
    showError(new Error('Select at least one indexed document.'));
    return;
  }
  addMessage('user', question);
  questionEl.value = '';
  sendButton.disabled = true;
  sendButton.textContent = 'Working…';
  const pending = addMessage('assistant', 'Searching selected documents…');
  try {
    const result = await api('/api/chat', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, model: modelEl.value, document_ids: selectedDocumentIds() }),
    });
    pending.parentElement.remove();
    addMessage('assistant', result.answer, result.sources, false, result, result.visual_required);
  } catch (error) {
    pending.parentElement.remove();
    showError(error);
  } finally {
    sendButton.disabled = false;
    sendButton.innerHTML = 'Ask <span aria-hidden="true">↗</span>';
    questionEl.focus();
  }
});

document.getElementById('new-chat').addEventListener('click', () => {
  messagesEl.replaceChildren();
  document.getElementById('empty-state').hidden = false;
  questionEl.focus();
});
document.querySelectorAll('[data-question]').forEach(button => button.addEventListener('click', () => {
  questionEl.value = button.dataset.question;
  questionEl.focus();
}));
document.getElementById('menu-button').addEventListener('click', () => sidebarEl.classList.toggle('open'));
document.querySelector('.main').addEventListener('click', event => {
  if (window.innerWidth <= 760 && sidebarEl.classList.contains('open') && !event.target.closest('#menu-button')) sidebarEl.classList.remove('open');
});
refreshStatus().catch(showError);
