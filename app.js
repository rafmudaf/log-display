// Copilot -> LLM debug log viewer
// Parses "Received request: POST to /v1/chat/completions with body {...}" blocks
// out of a raw VS Code Copilot developer log and classifies each chat message as
// System / Copilot-injected context / User / Assistant / Tool result.

const INJECTED_TAGS = [
  'environment_info', 'workspace_info', 'editorContext', 'userMemory',
  'sessionMemory', 'repoMemory', 'availableDeferredTools', 'reminderInstructions',
  'conversation-summary', 'attachments', 'context', 'securityRequirements',
  'operationalSafety', 'implementationDiscipline', 'parallelizationStrategy',
  'taskTracking', 'toolUseInstructions', 'notebookInstructions', 'outputFormatting',
  'instructions', 'skills', 'agents'
];

const TRUNCATION_MARKER = '<Truncated in logs>';
const TIMESTAMP_RE = /\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s*\[(DEBUG|INFO|WARN|ERROR)\]/g;
const REQUEST_MARKER_RE = /Received request:\s*POST to \/v1\/chat\/completions with body\s*/g;

const state = {
  requests: [],
  activeCategories: new Set(['system', 'injected', 'user', 'assistant', 'tool']),
  search: ''
};

// ---------- Parsing ----------

function findLastTimestampBefore(text, index) {
  TIMESTAMP_RE.lastIndex = 0;
  let match, last = null;
  while ((match = TIMESTAMP_RE.exec(text)) !== null) {
    if (match.index > index) break;
    last = match[0];
  }
  return last;
}

function extractBalancedJson(text, startIndex) {
  let depth = 0;
  let inString = false;
  let escape = false;
  for (let i = startIndex; i < text.length; i++) {
    const ch = text[i];
    if (inString) {
      if (escape) { escape = false; }
      else if (ch === '\\') { escape = true; }
      else if (ch === '"') { inString = false; }
      continue;
    }
    if (ch === '"') { inString = true; continue; }
    if (ch === '{') { depth++; continue; }
    if (ch === '}') {
      depth--;
      if (depth === 0) return text.slice(startIndex, i + 1);
    }
  }
  return null;
}

function parseLogText(raw) {
  const requests = [];
  REQUEST_MARKER_RE.lastIndex = 0;
  let match;
  let idx = 0;
  while ((match = REQUEST_MARKER_RE.exec(raw)) !== null) {
    const searchFrom = match.index + match[0].length;
    const braceStart = raw.indexOf('{', searchFrom);
    if (braceStart === -1) continue;
    const jsonStr = extractBalancedJson(raw, braceStart);
    if (!jsonStr) continue;
    let body;
    try {
      body = JSON.parse(jsonStr);
    } catch (e) {
      console.warn('Failed to parse a request body as JSON', e);
      continue;
    }
    const timestamp = findLastTimestampBefore(raw, match.index);
    idx += 1;
    requests.push({
      index: idx,
      timestamp,
      model: body.model,
      temperature: body.temperature,
      toolCount: Array.isArray(body.tools) ? body.tools.length : 0,
      rawMessageCount: (body.messages || []).length,
      messages: (body.messages || []).flatMap((m, i) => classifyMessage(m, i))
    });
  }
  return requests;
}

// ---------- Classification ----------

function containsTag(content, tag) {
  return content.includes('<' + tag) || content.includes(tag + '>');
}

const USER_REQUEST_OPEN = '<userRequest>';
const USER_REQUEST_CLOSE = '</userRequest>';

// Splits a user message into its real "ask" (inside <userRequest>) and the
// surrounding Copilot-injected context (attachments, memory, instructions, etc.).
function splitUserRequestTag(content) {
  const closeIdx = content.indexOf(USER_REQUEST_CLOSE);
  if (closeIdx === -1) return null;
  const openIdx = content.indexOf(USER_REQUEST_OPEN);
  let askStart;
  if (openIdx !== -1 && openIdx < closeIdx) {
    askStart = openIdx + USER_REQUEST_OPEN.length;
  } else {
    // Opening tag was cut away by log truncation; fall back to the last
    // truncation marker before the closing tag as the best-effort start.
    const truncIdx = content.lastIndexOf(TRUNCATION_MARKER, closeIdx);
    askStart = truncIdx !== -1 ? truncIdx + TRUNCATION_MARKER.length : 0;
  }
  const ask = content.slice(askStart, closeIdx).trim();
  const contextBefore = openIdx !== -1 && openIdx < closeIdx ? content.slice(0, openIdx) : content.slice(0, askStart);
  const context = (contextBefore + content.slice(closeIdx + USER_REQUEST_CLOSE.length)).trim();
  return { ask, context };
}

function makeEntry(position, role, category, content, extra) {
  return Object.assign({
    position,
    role,
    category,
    content,
    truncated: content.includes(TRUNCATION_MARKER),
    hasInjectedTags: false,
    tool_calls: null,
    tool_call_id: null
  }, extra);
}

function classifyMessage(msg, position) {
  const role = msg.role || 'other';
  const content = typeof msg.content === 'string' ? msg.content : '';

  if (role === 'system') {
    return makeEntry(position, role, 'system', content, { tool_calls: msg.tool_calls || null, tool_call_id: msg.tool_call_id || null });
  }
  if (role === 'assistant') {
    return makeEntry(position, role, 'assistant', content, { tool_calls: msg.tool_calls || null, tool_call_id: msg.tool_call_id || null });
  }
  if (role === 'tool') {
    return makeEntry(position, role, 'tool', content, { tool_call_id: msg.tool_call_id || null });
  }
  if (role === 'user') {
    const hasInjectedTags = INJECTED_TAGS.some(tag => containsTag(content, tag));
    const hasUserRequestTag = /userRequest/i.test(content);

    if (hasInjectedTags && hasUserRequestTag) {
      const split = splitUserRequestTag(content);
      if (split && split.context) {
        return [
          makeEntry(position, role, 'injected', split.context, { hasInjectedTags: true }),
          makeEntry(position, role, 'user', split.ask, {})
        ];
      }
    }
    const category = hasUserRequestTag || !hasInjectedTags ? 'user' : 'injected';
    return makeEntry(position, role, category, content, { hasInjectedTags });
  }
  return makeEntry(position, role, 'tool', content, { tool_call_id: msg.tool_call_id || null });
}

// ---------- Rendering ----------

function escapeHtml(str) {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function highlightContent(text, searchTerm) {
  let escaped = escapeHtml(text).split(escapeHtml(TRUNCATION_MARKER)).join(
    `<span class="truncated-marker">${escapeHtml(TRUNCATION_MARKER)}</span>`
  );
  if (searchTerm) {
    const re = new RegExp(searchTerm.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'ig');
    escaped = escaped.replace(re, (m) => `<mark>${m}</mark>`);
  }
  return escaped;
}

// Splits content into labeled sections at top-level tag boundaries (open or
// close, not just complete pairs) plus at truncation markers, so multi-tagged
// messages render as distinct sub-blocks even when VS Code's log truncation
// has destroyed some of the interior tags. Tags nested inside another tag
// (e.g. <skill><name>...</name></skill>) are left as plain text inside their
// enclosing section instead of each spawning their own section.
const ANY_TAG_RE = /<\/?([A-Za-z][\w-]*)>/g;

function tokenizeTagsAndGaps(content) {
  const events = [];
  let m;
  ANY_TAG_RE.lastIndex = 0;
  while ((m = ANY_TAG_RE.exec(content)) !== null) {
    events.push({ start: m.index, end: m.index + m[0].length, name: m[1], type: m[0][1] === '/' ? 'close' : 'open' });
  }
  let idx = content.indexOf(TRUNCATION_MARKER);
  while (idx !== -1) {
    events.push({ start: idx, end: idx + TRUNCATION_MARKER.length, name: null, type: 'trunc' });
    idx = content.indexOf(TRUNCATION_MARKER, idx + TRUNCATION_MARKER.length);
  }
  events.sort((a, b) => a.start - b.start);
  return events;
}

// Walks all tag/gap events tracking nesting depth, keeping only the ones
// that occur at depth 0 (i.e. actually delimit a top-level section).
function findTopLevelEvents(events) {
  const stack = [];
  const topEvents = [];
  for (const ev of events) {
    const atTopLevel = stack.length === 0;
    if (ev.type === 'open') {
      if (atTopLevel) topEvents.push(ev);
      stack.push(ev.name);
    } else if (ev.type === 'close') {
      if (atTopLevel) {
        topEvents.push(ev); // orphaned close with nothing open (truncation artifact)
      } else {
        const pos = stack.lastIndexOf(ev.name);
        stack.length = pos !== -1 ? pos : 0; // unmatched name: force back to top level
        if (stack.length === 0) topEvents.push(ev);
      }
    } else if (ev.type === 'trunc' && atTopLevel) {
      topEvents.push(ev);
    }
  }
  return topEvents;
}

function parseTaggedSections(content) {
  const topEvents = findTopLevelEvents(tokenizeTagsAndGaps(content));
  if (topEvents.length === 0) return [{ tag: null, content }];

  const sections = [];
  // Merge consecutive chunks that share the same label (e.g. a section only
  // interrupted by a truncation gap) instead of showing a duplicate header.
  const pushChunk = (text, label) => {
    if (!text.trim()) return;
    const last = sections[sections.length - 1];
    if (last && last.tag === label) {
      last.content += text;
    } else {
      sections.push({ tag: label, content: text });
    }
  };

  let currentLabel = null;
  pushChunk(content.slice(0, topEvents[0].start), currentLabel);

  for (let i = 0; i < topEvents.length; i++) {
    const ev = topEvents[i];
    let prefix = '';
    if (ev.type === 'trunc') {
      // Content right after a truncation gap belongs to whatever tag context
      // is nearest (the next boundary), since the original section that was
      // open here has had its content destroyed by the log truncation.
      const next = topEvents[i + 1];
      currentLabel = next ? next.name : currentLabel;
      prefix = TRUNCATION_MARKER;
    } else if (ev.type === 'open') {
      currentLabel = ev.name;
    }

    const nextStart = i + 1 < topEvents.length ? topEvents[i + 1].start : content.length;
    pushChunk(prefix + content.slice(ev.end, nextStart), currentLabel);

    if (ev.type === 'close') currentLabel = null;
  }

  return sections;
}

function humanizeTag(tag) {
  const spaced = tag.replace(/[_-]+/g, ' ').replace(/([a-z0-9])([A-Z])/g, '$1 $2');
  return spaced.replace(/\b\w/g, c => c.toUpperCase());
}

function renderTaggedSections(sections, searchTerm) {
  return sections.map(sec => {
    const trimmed = sec.content.trim();
    if (!trimmed) return '';
    const label = sec.tag ? `<div class="section-label">${escapeHtml(humanizeTag(sec.tag))}</div>` : '';
    return `<div class="content-section${sec.tag ? '' : ' untagged'}">
      ${label}
      <div class="section-body">${highlightContent(trimmed, searchTerm)}</div>
    </div>`;
  }).join('');
}

const CATEGORY_LABELS = {
  system: 'System',
  injected: 'Copilot-injected',
  user: 'User',
  assistant: 'Assistant',
  tool: 'Tool result'
};
const CATEGORY_ORDER = ['system', 'injected', 'user', 'assistant', 'tool'];

function renderToolCalls(toolCalls) {
  if (!toolCalls || !toolCalls.length) return '';
  return toolCalls.map(tc => {
    const fn = tc.function || {};
    let args = fn.arguments || '';
    try { args = JSON.stringify(JSON.parse(args), null, 2); } catch (e) { /* leave raw */ }
    return `<div class="tool-call">
      <span class="fn-name">${escapeHtml(fn.name || 'unknown')}</span>()
      <pre>${escapeHtml(args)}</pre>
    </div>`;
  }).join('');
}

function renderMessage(msg, searchTerm) {
  const sections = msg.content ? parseTaggedSections(msg.content) : [];
  const taggedCount = sections.filter(s => s.tag).length;
  const contentHtml = taggedCount >= 2
    ? `<div class="msg-content sectioned">${renderTaggedSections(sections, searchTerm)}</div>`
    : (msg.content ? `<div class="msg-content">${highlightContent(msg.content, searchTerm)}</div>` : '');
  const toolCallsHtml = renderToolCalls(msg.tool_calls);
  const meta = [];
  meta.push(`#${msg.position + 1}`);
  if (msg.truncated) meta.push('<span class="flag-truncated">truncated</span>');
  if (msg.category === 'user' && msg.hasInjectedTags) meta.push('<span class="flag-truncated">mixed w/ context</span>');
  if (taggedCount >= 2) meta.push(`${taggedCount} sections`);
  if (msg.tool_call_id) meta.push(`tool_call_id: ${escapeHtml(msg.tool_call_id)}`);
  meta.push(`${msg.content.length.toLocaleString()} chars`);

  const colIndex = CATEGORY_ORDER.indexOf(msg.category) + 1;
  const gridStyle = `grid-column:${colIndex}; grid-row:${msg.position + 2};`;

  return `
  <div class="msg-card cat-${msg.category}" data-category="${msg.category}" data-position="${msg.position}" style="${gridStyle}">
    <div class="msg-head" data-toggle>
      <span class="toggle-icon">&#9660;</span>
      <span class="role-badge cat-${msg.category}">${escapeHtml(msg.role)}</span>
      <span class="msg-meta">${meta.join(' &middot; ')}</span>
    </div>
    <div class="msg-body">
      ${contentHtml}
      ${toolCallsHtml}
    </div>
  </div>`;
}

function renderColumnHeader(category, count) {
  const colIndex = CATEGORY_ORDER.indexOf(category) + 1;
  return `
  <div class="column-header cat-${category}" data-category="${category}" style="grid-column:${colIndex}; grid-row:1;">
    <span>${CATEGORY_LABELS[category]}</span>
    <span class="column-count">${count}</span>
  </div>`;
}

function renderRequest(req, searchTerm) {
  const countsByCategory = { system: 0, injected: 0, user: 0, assistant: 0, tool: 0 };
  for (const m of req.messages) countsByCategory[m.category]++;
  const headersHtml = CATEGORY_ORDER.map(cat => renderColumnHeader(cat, countsByCategory[cat])).join('');
  const cardsHtml = req.messages.map(m => renderMessage(m, searchTerm)).join('');
  const rowCount = req.messages.reduce((max, m) => Math.max(max, m.position + 1), 0);

  return `
  <div class="request-block">
    <div class="request-header">
      <strong>Request #${req.index}</strong>
      <span>${req.timestamp || 'unknown time'}</span>
      <span>model: ${escapeHtml(req.model || 'n/a')}</span>
      <span>${req.rawMessageCount} messages</span>
      <span>${req.toolCount} tools available</span>
    </div>
    <div class="category-columns" style="grid-template-rows: auto repeat(${rowCount}, auto);">
      ${headersHtml}
      ${cardsHtml}
    </div>
  </div>`;
}

function updateCounts() {
  const counts = { system: 0, injected: 0, user: 0, assistant: 0, tool: 0 };
  for (const req of state.requests) {
    for (const m of req.messages) counts[m.category] = (counts[m.category] || 0) + 1;
  }
  for (const cat of Object.keys(counts)) {
    const el = document.getElementById('count-' + cat);
    if (el) el.textContent = counts[cat];
  }
}

function applyFilters() {
  const search = state.search.trim().toLowerCase();
  const activeList = CATEGORY_ORDER.filter(cat => state.activeCategories.has(cat));
  const colIndexOf = {};
  activeList.forEach((cat, i) => { colIndexOf[cat] = i + 1; });

  document.querySelectorAll('.category-columns').forEach(grid => {
    grid.style.gridTemplateColumns = `repeat(${activeList.length || 1}, minmax(220px, 1fr))`;
  });

  document.querySelectorAll('[data-category]').forEach(el => {
    const cat = el.dataset.category;
    const active = state.activeCategories.has(cat);
    if (active) el.style.gridColumn = String(colIndexOf[cat]);
    el.classList.toggle('hidden', !active);
  });

  document.querySelectorAll('.msg-card').forEach(card => {
    if (card.classList.contains('hidden')) return;
    let visible = true;
    if (search) {
      const text = card.querySelector('.msg-content');
      visible = text ? text.textContent.toLowerCase().includes(search) : card.textContent.toLowerCase().includes(search);
    }
    card.classList.toggle('hidden', !visible);
  });
}

function render() {
  const app = document.getElementById('app');
  if (!state.requests.length) {
    app.innerHTML = '<p class="empty-state">No chat completion requests found in this file.</p>';
    return;
  }
  app.innerHTML = state.requests.map(req => renderRequest(req, state.search.trim())).join('');
  updateCounts();
  attachCardHandlers();
  applyFilters();
}

function attachCardHandlers() {
  document.querySelectorAll('.msg-head[data-toggle]').forEach(head => {
    head.addEventListener('click', () => {
      head.closest('.msg-card').classList.toggle('collapsed');
    });
  });
}

// ---------- Loading ----------

function loadText(text) {
  state.requests = parseLogText(text);
  render();
}

async function loadSample() {
  try {
    const res = await fetch('sample_log1.json');
    if (!res.ok) throw new Error('fetch failed: ' + res.status);
    const text = await res.text();
    loadText(text);
  } catch (e) {
    alert('Could not fetch sample_log1.json directly (likely blocked by the browser for local files). ' +
      'Serve this folder with a local web server (e.g. "python3 -m http.server") and reload, ' +
      'or use "Open log file..." to pick it manually.');
  }
}

function loadFile(file) {
  const reader = new FileReader();
  reader.onload = () => loadText(reader.result);
  reader.readAsText(file);
}

// ---------- Wiring ----------

document.getElementById('loadSampleBtn').addEventListener('click', loadSample);

document.getElementById('fileInput').addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) loadFile(file);
});

document.getElementById('searchInput').addEventListener('input', (e) => {
  state.search = e.target.value;
  render();
});

document.querySelectorAll('.chip').forEach(chip => {
  chip.addEventListener('click', () => {
    const cat = chip.dataset.category;
    if (state.activeCategories.has(cat)) {
      state.activeCategories.delete(cat);
      chip.classList.remove('active');
    } else {
      state.activeCategories.add(cat);
      chip.classList.add('active');
    }
    applyFilters();
  });
});

document.getElementById('expandAllBtn').addEventListener('click', () => {
  document.querySelectorAll('.msg-card').forEach(c => c.classList.remove('collapsed'));
});
document.getElementById('collapseAllBtn').addEventListener('click', () => {
  document.querySelectorAll('.msg-card').forEach(c => c.classList.add('collapsed'));
});

const dropZone = document.getElementById('dropZone');
['dragenter', 'dragover'].forEach(evt => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });
});
['dragleave', 'drop'].forEach(evt => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
  });
});
dropZone.addEventListener('drop', (e) => {
  const file = e.dataTransfer.files[0];
  if (file) loadFile(file);
});

// Auto-attempt to load the sample on first paint.
loadSample();
