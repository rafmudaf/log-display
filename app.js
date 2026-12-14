// LLM chat log viewer
// Loads chat requests from OpenAI-style or Anthropic-style JSON (single body,
// array, or JSON Lines), from raw VS Code Copilot developer logs
// ("Received request: POST to /v1/chat/completions with body {...}"), or from
// Copilot CLI session event logs (events.jsonl) and classifies
// each message as System / Injected context / User / Assistant / Tool result.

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

const SAMPLE_URL = 'sample.json';

const state = {
  requests: [],
  activeCategories: new Set(['system', 'injected', 'user', 'assistant', 'tool']),
  search: ''
};

// ---------- Log text helpers ----------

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

// ---------- Normalization ----------
// Converts OpenAI chat, Anthropic messages, and Copilot payloads into one
// OpenAI-style message list: { role, content: string, tool_calls?, tool_call_id? }.

function blockToText(part) {
  if (typeof part === 'string') return part;
  if (!part || typeof part !== 'object') return '';
  switch (part.type) {
    case 'text':
    case 'input_text':
    case 'output_text':
      return part.text || '';
    case 'image':
    case 'image_url':
    case 'input_image':
      return '[image]';
    case 'thinking':
      return part.thinking ? '[thinking] ' + part.thinking : '';
    case 'tool_result':
      return contentToText(part.content);
    default:
      return typeof part.text === 'string' ? part.text : JSON.stringify(part);
  }
}

function contentToText(content) {
  if (content == null) return '';
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) return content.map(blockToText).filter(Boolean).join('\n');
  return blockToText(content);
}

function normalizeMessage(msg) {
  const role = msg.role || 'other';
  if (!Array.isArray(msg.content)) {
    return [{ ...msg, role, content: contentToText(msg.content) }];
  }
  const blocks = msg.content;
  const toolUses = blocks.filter(b => b && b.type === 'tool_use');
  const toolResults = blocks.filter(b => b && b.type === 'tool_result');
  const others = blocks.filter(b => b && b.type !== 'tool_use' && b.type !== 'tool_result');
  const text = contentToText(others);
  const out = [];

  toolResults.forEach(b => out.push({
    role: 'tool',
    content: contentToText(b.content),
    tool_call_id: b.tool_use_id || null
  }));
  if (text || toolUses.length || !toolResults.length) {
    const entry = { ...msg, role, content: text };
    if (toolUses.length) {
      entry.tool_calls = (msg.tool_calls || []).concat(toolUses.map(b => ({
        id: b.id,
        type: 'function',
        function: { name: b.name, arguments: JSON.stringify(b.input ?? {}) }
      })));
    }
    out.push(entry);
  }
  return out;
}

function normalizeMessages(body) {
  const messages = [];
  const system = body.system != null ? body.system : body.instructions;
  const systemText = contentToText(system);
  if (systemText) messages.push({ role: 'system', content: systemText });
  for (const m of body.messages || []) {
    if (m && typeof m === 'object') messages.push(...normalizeMessage(m));
  }
  return messages;
}

function buildRequest(index, body, timestamp) {
  const rawMessages = normalizeMessages(body);
  return {
    index,
    timestamp: timestamp || body.timestamp || null,
    model: body.model,
    temperature: body.temperature,
    toolCount: Array.isArray(body.tools) ? body.tools.length : 0,
    rawMessageCount: rawMessages.length,
    messages: rawMessages.flatMap((m, i) => classifyMessage(m, i))
  };
}

// ---------- Parsing ----------

function parseCopilotLog(raw) {
  const requests = [];
  REQUEST_MARKER_RE.lastIndex = 0;
  let match;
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
    requests.push(buildRequest(requests.length + 1, body, findLastTimestampBefore(raw, match.index)));
  }
  return requests;
}

const WRAPPER_KEYS = ['body', 'request', 'payload', 'data'];

// Walks parsed JSON and collects every chat request body it can find:
// a { messages } object, a bare array of messages, or arrays/wrappers of those.
function collectBodies(value, out, depth = 0) {
  if (!value || typeof value !== 'object' || depth > 4) return;
  if (Array.isArray(value)) {
    const isMessageList = value.length > 0 && value.every(v => v && typeof v === 'object' && 'role' in v);
    if (isMessageList) out.push({ messages: value });
    else value.forEach(v => collectBodies(v, out, depth + 1));
    return;
  }
  if (Array.isArray(value.messages)) {
    out.push(value);
    return;
  }
  for (const key of WRAPPER_KEYS) {
    if (value[key] && typeof value[key] === 'object') {
      const before = out.length;
      collectBodies(value[key], out, depth + 1);
      if (out.length > before) return;
    }
  }
}

function parseGenericJson(raw) {
  const text = raw.trim();
  const bodies = [];
  try {
    collectBodies(JSON.parse(text), bodies);
  } catch (e) {
    // Not a single JSON document; try JSON Lines.
    for (const line of text.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try { collectBodies(JSON.parse(trimmed), bodies); } catch (err) { /* skip non-JSON line */ }
    }
  }
  return bodies.map((body, i) => buildRequest(i + 1, body, null));
}

// ---------- Copilot CLI session events (events.jsonl) ----------
// Rebuilds one conversation per agent (main agent and each subagent) from the
// event stream. A new request starts whenever that agent receives a
// system.message, i.e. whenever its prompt is (re)built.

const CLI_EVENT_TYPE_RE = /^(session|user|assistant|tool|system|subagent|hook)\./;
const DATETIME_TAG_RE = /^\s*<current_datetime>[^<]*<\/current_datetime>\s*/;
const SKILL_CONTEXT_RE = /<skill-context\b[\s\S]*?<\/skill-context>/g;

function parseCliEvent(line) {
  const trimmed = line.trim();
  if (!trimmed.startsWith('{')) return null;
  try {
    const ev = JSON.parse(trimmed);
    return ev && typeof ev.type === 'string' && CLI_EVENT_TYPE_RE.test(ev.type) && ev.data && typeof ev.data === 'object' ? ev : null;
  } catch (e) {
    return null;
  }
}

function cliToolResultText(data) {
  const result = data.result;
  let text = '';
  if (typeof result === 'string') text = result;
  else if (result && typeof result === 'object') text = contentToText(result.content);
  if (data.success === false) {
    const err = data.error;
    const message = typeof err === 'string' ? err : (err && err.message) || '';
    text = '[error] ' + message + (text ? '\n' + text : '');
  }
  return text;
}

function cliUserMessages(data) {
  const text = (data.transformedContent || data.content || '').replace(DATETIME_TAG_RE, '');
  const injected = [];
  const ask = text.replace(SKILL_CONTEXT_RE, (block) => {
    injected.push({ role: 'user', category: 'injected', content: block });
    return '';
  }).trim();
  return ask ? [...injected, { role: 'user', content: ask }] : injected;
}

function parseCliEventLog(raw) {
  const lines = raw.split(/\r?\n/);
  const first = lines.find(l => l.trim());
  if (!first || !parseCliEvent(first)) return [];

  const requests = [];
  const current = new Map();   // agent key -> request being built
  const pending = new Map();   // agent key -> messages waiting for the request's system message
  const agentNames = new Map();
  const toolNames = new Map();
  let mainToolCount = 0;

  const startRequest = (key, timestamp) => {
    const req = {
      index: requests.length + 1,
      timestamp,
      model: null,
      toolCount: key === 'main' ? mainToolCount : 0,
      label: key === 'main' ? 'main agent' : (agentNames.get(key) || 'subagent') + ' subagent',
      rawMessages: []
    };
    requests.push(req);
    current.set(key, req);
    return req;
  };
  const addMessages = (key, timestamp, messages) => {
    const req = current.get(key) || startRequest(key, timestamp);
    const queued = pending.get(key) || [];
    pending.delete(key);
    req.rawMessages.push(...queued, ...messages);
    return req;
  };
  const queue = (key, messages) => {
    pending.set(key, (pending.get(key) || []).concat(messages));
  };

  for (const line of lines) {
    const ev = parseCliEvent(line);
    if (!ev) continue;
    const { data } = ev;
    const key = ev.agentId || 'main';
    switch (ev.type) {
      case 'subagent.started':
        if (ev.agentId) agentNames.set(ev.agentId, data.agentDisplayName || data.agentName);
        break;
      case 'session.tool_baseline':
        if (Array.isArray(data.tools)) {
          mainToolCount = data.tools.length;
          const req = current.get('main');
          if (req) req.toolCount = mainToolCount;
        }
        break;
      case 'session.compaction_complete':
        if (data.summaryContent) {
          queue(key, [{ role: 'user', category: 'injected', content: '<conversation-summary>\n' + data.summaryContent + '\n</conversation-summary>' }]);
        }
        break;
      case 'user.message':
        queue(key, cliUserMessages(data));
        break;
      case 'system.message': {
        const req = startRequest(key, ev.timestamp);
        req.rawMessages.push({ role: 'system', content: contentToText(data.content) });
        addMessages(key, ev.timestamp, []);
        break;
      }
      case 'assistant.message': {
        const toolCalls = (data.toolRequests || []).map(t => {
          toolNames.set(t.toolCallId, t.name);
          return { id: t.toolCallId, type: 'function', function: { name: t.name, arguments: JSON.stringify(t.arguments ?? {}) } };
        });
        const thinking = data.reasoningText ? '[thinking] ' + data.reasoningText + '\n\n' : '';
        const msg = { role: 'assistant', content: thinking + (data.content || '') };
        if (toolCalls.length) msg.tool_calls = toolCalls;
        const req = addMessages(key, ev.timestamp, [msg]);
        if (data.model) req.model = data.model;
        break;
      }
      case 'tool.execution_complete':
        addMessages(key, ev.timestamp, [{
          role: 'tool',
          content: cliToolResultText(data),
          tool_call_id: data.toolCallId,
          name: toolNames.get(data.toolCallId) || null
        }]);
        break;
      default:
        break;
    }
  }

  for (const key of Array.from(pending.keys())) addMessages(key, null, []);

  return requests
    .filter(req => req.rawMessages.length)
    .map((req, i) => ({
      index: i + 1,
      timestamp: req.timestamp,
      model: req.model,
      toolCount: req.toolCount,
      label: req.label,
      rawMessageCount: req.rawMessages.length,
      messages: req.rawMessages.flatMap((m, p) => classifyMessage(m, p))
    }));
}

function parseLogText(raw) {
  const cli = parseCliEventLog(raw);
  if (cli.length) return cli;
  const copilot = parseCopilotLog(raw);
  return copilot.length ? copilot : parseGenericJson(raw);
}

// ---------- Classification ----------

function containsTag(content, tag) {
  return content.includes('<' + tag) || content.includes(tag + '>');
}

const USER_REQUEST_OPEN = '<userRequest>';
const USER_REQUEST_CLOSE = '</userRequest>';

// Splits a user message into its real "ask" (inside <userRequest>) and the
// surrounding injected context (attachments, memory, instructions, etc.).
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

  if (msg.category) {
    return makeEntry(position, role, msg.category, content, {});
  }
  if (role === 'system') {
    return makeEntry(position, role, 'system', content, { tool_calls: msg.tool_calls || null, tool_call_id: msg.tool_call_id || null });
  }
  if (role === 'assistant') {
    return makeEntry(position, role, 'assistant', content, { tool_calls: msg.tool_calls || null, tool_call_id: msg.tool_call_id || null });
  }
  if (role === 'tool') {
    return makeEntry(position, role, 'tool', content, { tool_call_id: msg.tool_call_id || null, tool_name: msg.name || null });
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
  injected: 'Injected context',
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
  if (msg.tool_name) meta.push(escapeHtml(msg.tool_name));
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
      ${req.label ? `<span>${escapeHtml(req.label)}</span>` : ''}
      ${req.timestamp ? `<span>${escapeHtml(String(req.timestamp))}</span>` : ''}
      <span>model: ${escapeHtml(req.model || 'n/a')}</span>
      <span>${req.rawMessageCount} messages</span>
      ${req.toolCount ? `<span>${req.toolCount} tools available</span>` : ''}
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
    grid.style.gridTemplateColumns = `repeat(${activeList.length || 1}, max-content)`;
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
    app.innerHTML = '<p class="empty-state">No chat requests found. Supported: OpenAI/Anthropic request JSON (object, array, or JSONL), VS Code Copilot logs, and Copilot CLI events.jsonl.</p>';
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

async function loadSample(silent) {
  try {
    const res = await fetch(SAMPLE_URL);
    if (!res.ok) throw new Error('fetch failed: ' + res.status);
    loadText(await res.text());
  } catch (e) {
    if (silent) return;
    alert('Could not fetch ' + SAMPLE_URL + ' (browsers block fetch for local files). ' +
      'Serve this folder with a local web server (e.g. "python3 -m http.server") ' +
      'or use "Open log file..." instead.');
  }
}

function loadFile(file) {
  const reader = new FileReader();
  reader.onload = () => loadText(reader.result);
  reader.readAsText(file);
}

// ---------- Wiring ----------

document.getElementById('loadSampleBtn').addEventListener('click', () => loadSample(false));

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
loadSample(true);
