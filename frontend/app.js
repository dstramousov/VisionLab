'use strict';
const $ = id => document.getElementById(id);
let photoRevision=Date.now(), photoName="", photoUploading=false;
let initialized = false, previousEvents = '', polling = false;
async function api(path, body) {
  const res = await fetch('/api/'+path, body === undefined ? {cache:'no-store'} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if (!res.ok) { const data = await res.json().catch(()=>({})); throw Error(typeof data.detail === 'string' ? data.detail : `HTTP ${res.status}`); }
  return res.json();
}
function actionButton(id, active, on, off, a, b) {
  const el=$(id); el.textContent=active?off:on; el.dataset.action=active?b:a; el.classList.toggle('active',active);
}
let cameraCatalogKey = '', cameraEditing = false;
function cameraFor(s, id) {
  return (s.camera_devices || []).find(c=>c.id===id || c.device===id);
}
function cameraModes(camera, preferred) {
  const modes = camera?.modes?.length ? camera.modes : [preferred];
  const sizes = [...new Set(modes.map(m=>`${m.width}x${m.height}`))];
  const requested = `${preferred.width}x${preferred.height}`;
  const size = sizes.includes(requested) ? requested : sizes.includes('640x480') ? '640x480' : sizes[0];
  $('resolution').replaceChildren(...sizes.map(v=>new Option(v,v)));
  $('resolution').value=size;
  const rates = [...new Set(modes.filter(m=>`${m.width}x${m.height}`===size).map(m=>m.fps))].sort((a,b)=>a-b);
  $('fps').replaceChildren(...rates.map(v=>new Option(String(v),String(v))));
  $('fps').value=String(rates.includes(Number(preferred.fps))?preferred.fps:rates.includes(30)?30:rates[0]);
}
function renderCameras(s, force=false) {
  if(cameraEditing && !force)return;
  const devices=s.camera_devices||[], selected=cameraFor(s,s.settings.camera);
  const key=JSON.stringify([devices,s.settings.camera,s.settings.width,s.settings.height,s.settings.fps]);
  if(!force && key===cameraCatalogKey)return;
  cameraCatalogKey=key;
  const options=devices.map(c=>new Option(c.name,c.id));
  if(!selected)options.unshift(new Option(devices.length?'Выбранная камера недоступна':'Камеры не обнаружены',s.settings.camera));
  $('camera').replaceChildren(...options);
  // Retain the saved device instead of silently switching when USB is removed.
  $('camera').value=selected?.id||s.settings.camera;
  cameraModes(selected,s.settings);
}
async function changeCameraMode() {
  if(cameraEditing||!currentStatus||currentStatus.camera_active)return;
  const s=currentStatus, camera=cameraFor(s,$('camera').value);
  const [width,height]=$('resolution').value.split('x').map(Number);
  cameraModes(camera,{width,height,fps:Number($('fps').value)});
  if(!camera?.modes?.length){$('error').textContent=camera?.error||'Камера недоступна';return;}
  cameraEditing=true;
  for(const id of ['camera','resolution','fps','cam','launch-start']) $(id).disabled=true;
  try {
    await save();
    $('error').textContent='';
  } catch(e) { $('error').textContent=e.message; }
  finally {cameraEditing=false; cameraCatalogKey=''; await refreshAfterAction();}
}
for(const id of ['camera','resolution','fps']) $(id).onchange=changeCameraMode;
function loadSettings(s) {
  $('model_id').replaceChildren(...s.models.filter(m=>m.id!=='yoloe').map(m=>{const o=new Option(m.name+(m.supported?(m.installed?'':' — нет весов'):' — позже'),m.id);o.disabled=!m.supported||!m.installed;return o;}));
  $('model_id').value=s.settings.model_id;
  $('thinking-control').hidden=s.settings.model_id!=='qwen';
  $('fusion-control').hidden=s.settings.model_id!=='qwen';
  renderCameras(s,true);
  for(const k of ['interval','max_tokens','temperature','change_threshold','repeat_penalty','repeat_last_n']) $(k).value=s.settings[k];
  for(const k of ['save_observations','save_frames','save_motion_frames','changes_only','show_unchanged','mirror','vertical_flip','thinking','sensor_fusion']) $(k).checked=s.settings[k];
}
function settingsBody() {
  const [width,height]=$('resolution').value.split('x').map(Number);
  return {model_id:$('model_id').value,camera:currentStatus?.camera_active?currentStatus.settings.camera:$('camera').value,width:currentStatus?.camera_active?currentStatus.settings.width:width,height:currentStatus?.camera_active?currentStatus.settings.height:height,fps:currentStatus?.camera_active?currentStatus.settings.fps:Number($('fps').value),interval:Number($('interval').value),save_observations:$('save_observations').checked,save_frames:$('save_frames').checked,save_motion_frames:$('save_motion_frames').checked,changes_only:$('changes_only').checked,show_unchanged:$('show_unchanged').checked,change_threshold:Number($('change_threshold').value),max_tokens:Number($('max_tokens').value),temperature:Number($('temperature').value),repeat_penalty:Number($('repeat_penalty').value),repeat_last_n:Number($('repeat_last_n').value),thinking:$('thinking').checked,sensor_fusion:$('sensor_fusion').checked,mirror:$('mirror').checked,vertical_flip:$('vertical_flip').checked};
}
async function save() { await api('settings',settingsBody()); }
// Panel preference is browser-local; neither switch changes the backend session.
const panelStorageKey = 'visionlab.right-panel';
let expandedPanel = 'chat';
let unreadObservations = 0;
let previousObservations = null;
let expandedChatScroll = null;
let eventsFollow = true, eventsScrollTop = 0;
const observationsVisible = () => expandedPanel !== 'chat';
let followEnabled = true;
let selectedEventSource = 'all';
function visibleEvent(event) {
  if (event.kind === 'question') return false;
  const source = eventSource(event);
  return selectedEventSource === 'all' || (selectedEventSource === 'model'
    ? !['YOLOE', 'Motion', 'Tracking', 'Dispatcher', 'System'].includes(source)
    : source === selectedEventSource);
}
const eventsAtEnd = pane => pane.scrollHeight - pane.scrollTop - pane.clientHeight < 4;
$('events').addEventListener('scroll', () => {
  if (!observationsVisible() || $('events').hidden) return;
  eventsScrollTop = $('events').scrollTop;
  eventsFollow = followEnabled && eventsAtEnd($('events'));
  if (eventsFollow && !document.hidden) { unreadObservations = 0; updateUnreadBadge(); }
});

function updateUnreadBadge() {
  const badge = $('observations-unread');
  badge.dataset.state = unreadObservations ? 'unread' : 'read';
  const label = unreadObservations ? `Новых событий: ${unreadObservations}` : 'Все события просмотрены';
  badge.title = label;
  badge.setAttribute('aria-label', label);
}

function selectPanel(panel, persist = true) {
  if (!['chat', 'events', 'both'].includes(panel)) return;
  const chat = $('chat');
  const changed = panel !== expandedPanel;
  if (changed && expandedPanel === 'chat') {
    expandedChatScroll = {
      top: chat.scrollTop,
      follow: chat.scrollHeight - chat.scrollTop - chat.clientHeight < 4,
    };
  }
  expandedPanel = panel;
  $('right-panels').dataset.expanded = panel;
  $('events-toggle').setAttribute('aria-expanded', String(panel !== 'chat'));
  $('chat-toggle').setAttribute('aria-expanded', String(panel !== 'events'));
  $('events').hidden = panel === 'chat';
  $('event-options').hidden = panel === 'chat';
  $('right-divider').hidden = panel !== 'both';
  $('right-split-mode').setAttribute('aria-pressed', String(panel === 'both'));
  if (panel !== 'chat') {
    if (eventsFollow && !document.hidden) unreadObservations = 0;
    $('events').scrollTop = eventsFollow ? $('events').scrollHeight : eventsScrollTop;
    if (changed) chat.scrollTop = chat.scrollHeight;
  } else if (changed && expandedChatScroll) {
    chat.scrollTop = expandedChatScroll.follow ? chat.scrollHeight : expandedChatScroll.top;
  }
  updateUnreadBadge();
  if (persist) {
    try { localStorage.setItem(panelStorageKey, panel); } catch (_) { /* Storage can be disabled. */ }
  }
}

function initializePanels() {
  let saved = 'chat';
  try { saved = localStorage.getItem(panelStorageKey) || 'chat'; } catch (_) { /* Use default. */ }
  selectPanel(['events','both'].includes(saved) ? saved : 'chat', false);
  $('events-toggle').onclick = () => selectPanel('events');
  $('chat-toggle').onclick = () => selectPanel('chat');
  $('right-split-mode').onclick = () => selectPanel(expandedPanel === 'both' ? 'chat' : 'both');
}

// Optional simultaneous view; existing compact accordion remains the default.
function resizeEventPane(height) {
  const column = $('right-panels');
  const total = column.clientHeight;
  if (window.innerWidth <= 850 || total < 260) return;
  const limit = Math.max(85, total - 190);
  const value = Math.max(85, Math.min(limit, height));
  column.style.setProperty('--events-height', `${100 * value / total}%`);
  $('right-divider').setAttribute('aria-valuenow', String(Math.round(100 * value / total)));
}
const rightDivider = $('right-divider');
rightDivider.addEventListener('pointerdown', e => {
  if (e.button !== 0) return;
  e.preventDefault();
  rightDivider.setPointerCapture(e.pointerId);
});
rightDivider.addEventListener('pointermove', e => {
  if (rightDivider.hasPointerCapture(e.pointerId)) {
    resizeEventPane(e.clientY - $('right-panels').getBoundingClientRect().top);
  }
});
rightDivider.addEventListener('keydown', e => {
  if (!['ArrowUp','ArrowDown'].includes(e.key)) return;
  e.preventDefault();
  resizeEventPane($('observations-panel').clientHeight + (e.key === 'ArrowUp' ? -24 : 24));
});
rightDivider.addEventListener('dblclick', () => $('right-panels').style.removeProperty('--events-height'));


// Settings sections are independent; keep unsaved controls mounted.
const settingsPanelKey = 'visionlab.settings-panels';
const settingsPanels = ['source', 'model', 'detector', 'motion', 'tracking', 'dispatcher', 'storage'];

function setSettingsPanels(panels, persist = true) {
  for (const key of settingsPanels) {
    const expanded = panels.includes(key);
    $(`settings-${key}-toggle`).setAttribute('aria-expanded', String(expanded));
    $(`settings-${key}`).hidden = !expanded;
  }
  if (persist) {
    try { localStorage.setItem(settingsPanelKey, JSON.stringify(panels)); } catch (_) { /* Storage can be disabled. */ }
  }
}

function toggleSettingsPanel(panel) {
  const open = settingsPanels.filter(key => !$(`settings-${key}`).hidden);
  setSettingsPanels(open.includes(panel) ? open.filter(key => key !== panel) : [...open, panel]);
}

function initializeSettingsPanels() {
  let saved;
  try { saved = JSON.parse(localStorage.getItem(settingsPanelKey)); } catch (_) { /* Use default. */ }
  const legacy = {analysis: ['model', 'storage'], instruction: ['model'], engineering: ['tracking'], diagnostics: []};
  const valid = Array.isArray(saved) && saved.every(key => typeof key === 'string' && (settingsPanels.includes(key) || Object.hasOwn(legacy, key)));
  setSettingsPanels(valid ? [...new Set(saved.flatMap(key => legacy[key] || [key]))] : ['source'], false);
  for (const key of settingsPanels) {
    $(`settings-${key}-toggle`).onclick = () => toggleSettingsPanel(key);
  }
}

function followNewQuestion() {
  // Explicit submission resumes following, even after reading older messages.
  const chat = $('chat');
  chat.scrollTop = chat.scrollHeight;
  if (expandedPanel === 'events') expandedChatScroll = {top: 0, follow: true};
}

// Render a small, safe Markdown subset using text nodes only.
function appendInlineMarkdown(parent, text) {
  const pattern = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g;
  let offset = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(document.createTextNode(text.slice(offset, match.index)));
    const token = match[0];
    const length = token.startsWith('**') ? 2 : 1;
    const node = document.createElement(token[0] === '`' ? 'code' : length === 2 ? 'strong' : 'em');
    node.textContent = token.slice(length, -length);
    parent.append(node);
    offset = match.index + token.length;
  }
  parent.append(document.createTextNode(text.slice(offset)));
}
function appendMarkdown(parent, text) {
  let list = null, code = null;
  for (const line of text.split('\n')) {
    if (/^\s*```/.test(line)) {
      list = null;
      if (code) { code = null; continue; }
      const pre = document.createElement('pre');
      code = document.createElement('code');
      pre.append(code); parent.append(pre); continue;
    }
    if (code) { code.append(document.createTextNode(line + '\n')); continue; }
    const item = line.match(/^\s*([-*+] |\d+\. )(.*)$/);
    if (item) {
      const type = /^\d/.test(item[1]) ? 'ol' : 'ul';
      if (!list || list.tagName.toLowerCase() !== type) {
        list = document.createElement(type); parent.append(list);
      }
      const li = document.createElement('li'); appendInlineMarkdown(li, item[2]); list.append(li);
      continue;
    }
    list = null;
    const heading = line.match(/^#{1,6}\s+(.+)$/);
    const paragraph = document.createElement('p');
    if (heading) {
      const strong = document.createElement('strong'); appendInlineMarkdown(strong, heading[1]); paragraph.append(strong);
    } else appendInlineMarkdown(paragraph, line);
    parent.append(paragraph);
  }
}

function messageBubble(role, text, pending = false, event = null) {
  const bubble = document.createElement('div');
  bubble.className = `message message-${role}`;
  const system = role === 'model' && !pending && !event?.model_id;
  if (system) bubble.classList.add('message-system');
  const head = document.createElement('div');
  head.className = 'message-head';
  const copy = document.createElement('button');
  copy.type = 'button';
  copy.className = 'message-copy';
  const label = role === 'user' ? 'Копировать запрос' : 'Копировать ответ';
  copy.title = label;
  copy.setAttribute('aria-label', label);
  copy.textContent = '⧉';
  copy.disabled = !text;
  const name = document.createElement('span');
  name.textContent = role === 'user' ? 'Вы' : pending ? 'VisionLab · обработка' : system ? 'VisionLab · система' : eventSource(event);
  const feedback = document.createElement('span');
  feedback.className = 'copy-feedback';
  feedback.setAttribute('role', 'status');
  let timer;
  copy.onclick = async () => {
    clearTimeout(timer);
    try {
      await navigator.clipboard.writeText(text);
      feedback.textContent = 'Скопировано';
      copy.textContent = '✓';
    } catch (_) {
      feedback.textContent = 'Не удалось скопировать';
      copy.textContent = '⧉';
    }
    timer = setTimeout(() => {
      feedback.textContent = '';
      copy.textContent = '⧉';
    }, 1800);
  };
  head.append(copy, name, feedback);
  const body = document.createElement('div');
  body.className = 'message-text';
  if (role === 'model' && !system && !pending && text) appendMarkdown(body, text);
  else body.textContent = text || (pending ? 'Анализируется…' : '');
  bubble.append(head, body);
  return bubble;
}

function appendReasoning(parent, e, key, opened) {
  if (!e.reasoning) return;
  const details = document.createElement('details');
  details.dataset.key = key;
  details.open = opened.has(key);
  const summary = document.createElement('summary');
  summary.textContent = 'Рассуждения';
  details.append(summary, document.createTextNode(e.reasoning));
  parent.append(details);
}

function eventStamp(e) {
  const stamp = document.createElement('small');
  const captured = String(e.captured || '');
  stamp.title = captured;
  const clock = captured.match(/T(\d{2}:\d{2}:\d{2})/);
  stamp.textContent = `${clock ? clock[1] : captured} · ${e.seconds} сек.`;
  if (e.model_id) stamp.textContent += ' · ' + e.model_id +
    (e.tokens_per_second == null ? '' : ' · ' + Number(e.tokens_per_second).toFixed(1) + ' ток/с');
  return stamp;
}

function countObservations(events) {
  // Count completed entries only; streaming updates are not additional observations.
  const current = new Map();
  for (const event of events) {
    if (!visibleEvent(event) || event.pending) continue;
    const key = JSON.stringify(event);
    current.set(key, (current.get(key) || 0) + 1);
  }
  if (current.size === 0) unreadObservations = 0;
  if (previousObservations !== null && (!observationsVisible() || document.hidden || !eventsFollow || !eventsAtEnd($('events')))) {
    for (const [key, count] of current) {
      unreadObservations += Math.max(0, count - (previousObservations.get(key) || 0));
    }
  }
  previousObservations = current;
  updateUnreadBadge();
}

const renderedFeeds = new Map();
let dialogueEvents = [];
let clearingDialogue = false;
let dialogueBusy = false;
let dialogueRevision = 0;

function updateChatTools() {
  $('chat-copy').disabled = !dialogueEvents.length || clearingDialogue;
  $('chat-bottom').disabled = !dialogueEvents.length;
  $('chat-clear').disabled = !dialogueEvents.length || clearingDialogue || dialogueBusy || dialogueEvents.some(e => e.pending);
}

function dialogueText(items) {
  return items.map(e => {
    const meta = [e.captured, e.model_id, e.seconds == null ? '' : `${e.seconds} сек.`,
      e.tokens_per_second == null ? '' : `${Number(e.tokens_per_second).toFixed(1)} ток/с`].filter(Boolean).join(' · ');
    return `Вы: ${e.question || ''}\nVisionLab${meta ? ' [' + meta + ']' : ''}: ${e.answer || ''}`;
  }).join('\n\n');
}

$('chat-copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(dialogueText(dialogueEvents));
    $('error').textContent = 'Диалог скопирован';
  } catch (_) { $('error').textContent = 'Не удалось скопировать диалог'; }
};
$('chat-bottom').onclick = followNewQuestion;
$('chat-clear').onclick = async () => {
  if (clearingDialogue) return;
  clearingDialogue = true;
  dialogueRevision++;
  updateChatTools();
  try {
    await api('dialog/clear', {});
    dialogueRevision++;
    // Do not resurrect stale results from a poll already in flight.
    renderEvents(JSON.parse(previousEvents || '[]').filter(e => e.kind !== 'question'), true);
    followNewQuestion();
    $('error').textContent = '';
  } catch (e) { $('error').textContent = e.message; }
  finally { clearingDialogue = false; updateChatTools(); await refresh(); }
};
let journalEvents = [], clearingJournal = false, journalHasCompleted = false;
let archiveCursor = null, archiveLoading = false, evidenceRequest = 0;

function eventSource(event) {
  if (event.kind === 'dispatcher') return 'Dispatcher';
  if (event.kind === 'motion') return 'Motion';
  if (event.kind === 'detection') return 'YOLOE';
  if (event.kind === 'tracking') return 'Tracking';
  if (event.model_id) return ({qwen:'Qwen', smol500:'SmolVLM2 500M', smol22:'SmolVLM2 2.2B'})[event.model_id] || event.model_id;
  return ['auto','snapshot','focus','track','refine'].includes(event.kind) ? 'Модель' : 'System';
}
function eventMessage(event) {
  const answer = event.answer || (event.pending ? 'Анализируется…' : '');
  const prefix = eventSource(event) + ':';
  return answer.startsWith(prefix) ? answer.slice(prefix.length).trimStart() : answer;
}
function eventCard(event, key, opened = new Set()) {
  const card = document.createElement('article');
  card.className = 'entry';
  card.append(eventStamp(event));
  appendReasoning(card, event, key, opened);
  const body = document.createElement('div');
  const source = document.createElement('span');
  source.className = 'event-source';
  source.textContent = eventSource(event) + ': ';
  body.append(source, document.createTextNode(eventMessage(event)));
  card.append(body);
  if (event.motion_duration != null) {
    const duration = document.createElement('small');
    duration.textContent = `Длительность: ${event.motion_duration} сек.`;
    card.append(duration);
  }
  if (event.evidence_id) {
    const view = document.createElement('button');
    view.type = 'button'; view.className = 'event-evidence-button';
    view.textContent = 'Кадры события';
    view.onclick = () => openEvidence(event.evidence_id);
    card.append(view);
  }
  return card;
}
function updateJournalTools() {
  $('events-copy').disabled = !journalEvents.length;
  $('events-clear').disabled = clearingJournal || !journalHasCompleted;
}
$('events-copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(journalEvents.map(e => `${e.captured} · ${eventSource(e)}: ${eventMessage(e)}${e.motion_duration == null ? '' : ` · ${e.motion_duration} сек.`}`).join('\n'));
    $('error').textContent = 'Журнал скопирован';
  } catch (_) { $('error').textContent = 'Не удалось скопировать журнал'; }
};
$('events-clear').onclick = async () => {
  if (clearingJournal) return;
  clearingJournal = true; dialogueRevision++; updateJournalTools();
  try {
    await api('events/clear', {});
    dialogueRevision++;
    unreadObservations = 0;
    eventsFollow = followEnabled; eventsScrollTop = 0;
    renderEvents(JSON.parse(previousEvents || '[]').filter(e => e.kind === 'question' || e.pending), true);
    updateUnreadBadge();
  } catch (e) { $('error').textContent = e.message; }
  finally { clearingJournal = false; updateJournalTools(); await refresh(); }
};
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && observationsVisible() && eventsFollow) {
    $('events').scrollTop = $('events').scrollHeight;
    unreadObservations = 0; updateUnreadBadge();
  }
});
async function loadArchive(reset = false) {
  if (archiveLoading) return;
  archiveLoading = true; $('archive-more').disabled = true;
  if (reset) { archiveCursor = null; $('archive-items').replaceChildren(); }
  try {
    const result = await api('events/archive?limit=50' + (archiveCursor == null ? '' : '&before=' + archiveCursor));
    $('archive-items').append(...result.items.map(e => eventCard(e, String(e.archive_id))));
    if (reset && !result.items.length) $('archive-items').textContent = 'Архив пуст';
    archiveCursor = result.next_before;
    $('archive-more').hidden = archiveCursor == null;
  } catch (e) { $('archive-items').append(document.createTextNode(e.message)); }
  finally { archiveLoading = false; $('archive-more').disabled = false; }
}
$('events-archive').onclick = () => { $('event-archive-dialog').showModal(); loadArchive(true); };
$('archive-close').onclick = () => $('event-archive-dialog').close();
$('archive-more').onclick = () => loadArchive();
$('evidence-close').onclick = () => $('event-evidence-dialog').close();
$('event-evidence-dialog').addEventListener('close', () => { evidenceRequest++; $('evidence-image').removeAttribute('src'); });
$('evidence-boxes').onchange = () => { $('evidence-overlay').style.visibility = $('evidence-boxes').checked ? 'visible' : 'hidden'; };
async function openEvidence(id) {
  const request = ++evidenceRequest;
  const dialog = $('event-evidence-dialog');
  $('evidence-view').hidden = true; $('evidence-phases').replaceChildren();
  $('evidence-meta').textContent = ''; $('evidence-status').textContent = 'Загрузка…';
  if (!dialog.open) dialog.showModal();
  try {
    const evidence = await api('events/motion/' + encodeURIComponent(id));
    if (request !== evidenceRequest) return;
    const labels = {start:'Начало', peak:'Максимум', end:'Окончание'};
    const states = {active:'Начало записано; окончание не сохранено', complete:'Движение завершено', interrupted:'Наблюдение прервано'};
    $('evidence-status').textContent = (states[evidence.state] || evidence.state) + (evidence.duration == null ? '' : ` · ${evidence.duration} сек.`);
    function showPhase(phase) {
      const frame = evidence.frames[phase];
      $('evidence-view').hidden = false;
      const wrapper = $('evidence-image').parentElement;
      wrapper.style.aspectRatio = `${frame.size[0]} / ${frame.size[1]}`;
      const image = $('evidence-image'), svg = $('evidence-overlay');
      const url = `/api/events/motion/${encodeURIComponent(id)}/${phase}`;
      image.removeAttribute('src'); svg.style.display = 'none';
      image.onload = () => { if (image.getAttribute('src') === url) svg.style.display = ''; };
      image.onerror = () => { if (image.getAttribute('src') === url) $('evidence-meta').textContent = 'Не удалось загрузить кадр'; };
      svg.replaceChildren();
      for (const box of frame.boxes) {
        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        for (const [key, value] of Object.entries({x:box[0]*1000,y:box[1]*1000,width:(box[2]-box[0])*1000,height:(box[3]-box[1])*1000})) rect.setAttribute(key,value);
        svg.append(rect);
      }
      $('evidence-meta').textContent = `${frame.captured} · изменение ${frame.intensity}% · областей: ${frame.boxes.length}` + (frame.video_position == null ? '' : ` · видео ${frame.video_position.toFixed(2)} сек.`);
      for (const button of $('evidence-phases').children) button.classList.toggle('active', button.dataset.phase === phase);
      image.src = url;
    }
    for (const phase of ['start','peak','end']) {
      if (!evidence.frames[phase]) continue;
      const button = document.createElement('button'); button.type = 'button';
      button.dataset.phase = phase; button.textContent = labels[phase];
      button.onclick = () => showPhase(phase); $('evidence-phases').append(button);
    }
    showPhase(evidence.frames.peak ? 'peak' : 'start');
  } catch (e) { if (request === evidenceRequest) $('evidence-status').textContent = e.message; }
}

$('event-filter').onchange = () => {
  selectedEventSource = $('event-filter').value;
  previousObservations = null; unreadObservations = 0;
  eventsFollow = followEnabled; eventsScrollTop = 0;
  renderEvents(JSON.parse(previousEvents || '[]'), true);
  if (followEnabled) $('events').scrollTop = $('events').scrollHeight;
};
$('events-follow').onchange = () => {
  followEnabled = $('events-follow').checked;
  eventsFollow = followEnabled;
  if (followEnabled) {
    $('events').scrollTop = $('events').scrollHeight;
    unreadObservations = 0; updateUnreadBadge();
  }
};
function renderEvents(events, force = false) {
  if ((clearingDialogue || clearingJournal) && !force) return;
  journalEvents = events.filter(visibleEvent);
  journalHasCompleted = events.some(e => e.kind !== 'question' && !e.pending);
  updateJournalTools();
  dialogueEvents = events.filter(e => e.kind === 'question');
  updateChatTools();
  updateDialogueProgress();
  const key = JSON.stringify(events);
  if (key === previousEvents && !force) return;
  previousEvents = key;
  countObservations(events);
  for (const id of ['events', 'chat']) {
    const pane = $(id);
    const items = events.filter(e => id === 'chat' ? e.kind === 'question' : visibleEvent(e));
    const feedKey = JSON.stringify(items);
    if (renderedFeeds.get(id) === feedKey) continue;
    renderedFeeds.set(id, feedKey);
    const opened = new Set([...pane.querySelectorAll('details[open]')].map(d => d.dataset.key));
    const follow = pane.scrollHeight - pane.scrollTop - pane.clientHeight < (id === 'chat' ? 4 : 40);
    const oldScroll = pane.scrollTop;
    // Preserve a visible entry even when the bounded journal evicts older rows.
    const eventFollow = id === 'events' && followEnabled && eventsFollow && (pane.hidden || !pane.children.length || eventsAtEnd(pane));
    const anchor = id === 'events' && !eventFollow && !pane.hidden
      ? [...pane.children].find(el => el.getBoundingClientRect().bottom > pane.getBoundingClientRect().top) : null;
    const anchorKey = anchor?.dataset.eventKey;
    const anchorOffset = anchor ? anchor.getBoundingClientRect().top - pane.getBoundingClientRect().top : 0;
    const occurrences = new Map();
    const entries = items.map((e, index) => {
      const card = document.createElement('article');
      card.className = 'entry';
      const reasoningKey = `${index}:${e.captured}:${e.kind}`;
      if (id === 'chat') {
        card.classList.add('chat-exchange');
        const question = messageBubble('user', e.question || '');
        const answer = messageBubble('model', e.answer || '', e.pending, e);
        const stamp = eventStamp(e);
        answer.insertBefore(stamp, answer.lastElementChild);
        appendReasoning(answer, e, reasoningKey, opened);
        card.append(question, answer);
      } else {
        const entry = eventCard(e, reasoningKey, opened);
        const identity = JSON.stringify(e);
        const occurrence = (occurrences.get(identity) || 0) + 1;
        occurrences.set(identity, occurrence);
        entry.dataset.eventKey = identity + ':' + occurrence;
        return entry;
      }
      return card;
    });
    pane.replaceChildren(...entries);
    if (id === 'events') {
      if (!pane.hidden) {
        eventsFollow = followEnabled && (eventFollow || entries.length === 0);
        const restored = anchorKey && entries.find(el => el.dataset.eventKey === anchorKey);
        pane.scrollTop = eventsFollow ? pane.scrollHeight : oldScroll;
        if (restored) pane.scrollTop += restored.getBoundingClientRect().top - pane.getBoundingClientRect().top - anchorOffset;
        eventsScrollTop = pane.scrollTop;
      }
    } else pane.scrollTop = follow ? pane.scrollHeight : oldScroll;
  }
}
let focusKey = '', showFocus = false, viewRevision = 0, snapshotRevision = null;
function snapshotVisible(s) { return !!s?.search_result && snapshotRevision === s.search_result.revision; }
function renderFocus(s) {
  const f = s.focus;
  const key = f ? `${f.captured}:${f.state}:${JSON.stringify(f.box)}:${f.refinement}` : '';
  if (key !== focusKey) {
    focusKey = key;
    if (f && f.state === 'found' && !(f.directed && (s.camera || s.video_file?.playing))) {showFocus = true; if(!f.directed)showDetection = false;}
    if (f?.directed && (s.camera || s.video_file?.playing)) showFocus = false;
    if (s.tracking) {showFocus = false;}
    if (!f) showFocus = false;
    if (f && (!s.tracking || showFocus)) $('focus-image').src = '/api/focus/frame?t=' + Date.now();
    else $('focus-image').removeAttribute('src');
  }
  if (s.view_revision !== viewRevision) {
    viewRevision = s.view_revision;
    snapshotRevision = s.requested_view === 'snapshot' ? s.search_result?.revision ?? null : null;
    if (snapshotRevision !== null) showDetection = true;
    showFocus = s.requested_view === 'search' && !!f;
    if(showFocus) $('focus-image').src='/api/focus/frame?t='+Date.now();
    if(s.requested_view === 'live' && ['ALL','EXCLUDE'].includes(s.tracking_diagnostics?.attention_mode))showDetection=true;
  }
  if (!s.search_result) snapshotRevision = null;
  $('snapshot-view').hidden = !s.search_result;
  $('snapshot-view').textContent = snapshotVisible(s) ? 'Вернуться к наблюдению' : 'Кадр поиска';
  const states = {searching:'поиск…',found:'рамка получена (проверьте)',missing:'не найден',invalid:'некорректный ответ',error:'ошибка',limit:'лимит генерации',initializing:'инициализация трекера',tracking:'отслеживается',lost:f?.directed?'потерян — новый поиск по команде':'потерян — повторный поиск',ambiguous:'уточните объект'};
  $('focus-status').textContent = f ? `${f.target} · ${states[f.state]} · ${f.live_box ? ' · px: '+f.live_box.join(', ') : ''}${s.tracking ? ' · потери: '+s.losses+' · повторы: '+s.retries : ''}` : 'Фокус не задан';
  const badge = $('focus-indicator');
  const mode=s.tracking_diagnostics?.attention_mode || 'ALL';
  badge.hidden = !f?.directed && mode !== 'NONE';
  badge.textContent = mode === 'NONE' ? 'Focus: NONE' : f?.directed ? `Focus: ${mode === 'EXCLUDE' ? 'кроме ' : ''}${f.target} · ${states[f.state] || f.state}` : '';
  badge.title = badge.textContent;
  $('focus-view').disabled = !f;
  $('focus-clear').disabled = !f;
  $('trajectory').checked=s.attention.trajectory;
  if (![...$('verify-interval').options].some(o=>Number(o.value)===s.attention.verify_interval)) $('verify-interval').add(new Option(s.attention.verify_interval+' сек.',s.attention.verify_interval));
  $('verify-interval').value=String(s.attention.verify_interval);
  $('refine').disabled = !s.source_ready || !s.model || s.busy || s.auto || !s.models.find(m=>m.id===s.settings.model_id)?.grounding || s.tracking || !f?.box || !!f?.directed;
  if (f?.refinement) $('focus-status').textContent += ' · уточнение: '+(states[f.refinement] || f.refinement);
  if (s.tracking) $('focus-status').textContent += ' · проверок: '+s.verifications+(f?.verification?' · '+f.verification:'');
  $('focus-view').textContent = showFocus ? (s.static_image?'Исходное фото':s.video_file?'Воспроизведение':'Живое видео') : 'Кадр поиска';
  $('focus-image').hidden = !showFocus || !f;
  $('video').hidden = showFocus && !!f;
  if (showFocus && f) $('live').textContent = 'КАДР ПОИСКА';
}
// Dialogue readiness follows the language engine, not the detector or accordion.
function updateDialogueProgress() {
  const pending = dialogueEvents.some(e => e.pending);
  const queued = currentStatus?.llm?.queued || 0;
  const progress = $('dialog-progress');
  progress.hidden = !(commandSending || pending || queued);
  progress.textContent = commandSending ? 'Отправка запроса…' : pending ? 'Обработка запроса…' : `В очереди: ${queued}`;
}
function renderChatReadiness(s) {
  const title = $('chat-title');
  const ready = !!s?.model;
  title.dataset.state = ready ? 'ready' : 'off';
  title.title = ready ? (s.llm?.queued ? `Модель готова · в очереди: ${s.llm.queued}` : 'Модель готова') : s?.model_active ? 'Модель загружается' : 'Локальные команды доступны без модели';
}

// Use existing status fields; indicators never change engine or source state.
function setSettingsIndicator(id, state, text, detail = text) {
  const indicator = $(`${id}-indicator`);
  indicator.dataset.state = state;
  indicator.textContent = text;
  indicator.title = detail;
}

function renderSettingsIndicators(s) {
  if (workspaceMode === 'photo') {
    setSettingsIndicator('source', s.static_image || s.video_file ? 'ready' : 'off',
      s.video_file ? (s.video_file.playing?'Видео ▶':'Видео ‖') : s.static_image ? 'Фото' : 'Нет файла');
  } else {
    setSettingsIndicator('source', s.camera ? 'ready' : s.camera_active ? 'loading' : 'off',
      s.camera ? 'LIVE' : s.camera_active ? 'Ожидание' : 'Выкл.');
  }
  setSettingsIndicator('analysis', s.auto ? (s.video_file&&!s.video_file.playing?'loading':'ready') : 'off', s.auto ? (s.video_file&&!s.video_file.playing?'Пауза':'Авто') : 'Выкл.');
  const modelId = s.settings.model_id;
  const spec = s.models.find(model => model.id === modelId);
  const shortName = {qwen: 'Qwen', smol500: 'SmolVLM2', smol22: 'SmolVLM2'}[modelId];
  $('model-panel-title').textContent = `${shortName || 'LLM'} · Языковая модель`;
  // Readiness and activity are separate; a loaded model need not be generating.
  const llmState = s.model ? (s.llm?.state === 'busy' || s.busy ? 'busy' : 'idle') : s.model_active ? 'loading' : 'off';
  const modelStates = {
    idle: ['ready', 'IDLE', 'загружена, ожидание запроса'],
    busy: ['busy', 'BUSY', 'обрабатывает задачу'],
    loading: ['loading', 'Загрузка', 'загружается'],
    off: ['off', 'OFF', 'выключена'],
  };
  const [color, label, description] = modelStates[llmState];
  setSettingsIndicator('model', color, label, `${spec?.name || modelId} — ${description}`);
  setSettingsIndicator('detector', s.detector_error ? 'error' : s.detector_ready ? 'ready' : s.detector_active ? 'loading' : 'off',
    s.detector_error ? 'Ошибка' : s.detector_ready ? 'YOLOE' : s.detector_active ? 'Загрузка' : 'Выкл.',
    s.detector_error || (s.detector_ready ? 'YOLOE готов' : s.detector_active ? 'YOLOE загружается' : 'YOLOE выключен'));
}

// Highlight only measured numeric values, without interpreting backend text as HTML.
function renderMetrics(s, media) {
  const groups = [];
  function metric(key, label, value, unit='', fullLabel=label) {
    const group = document.createElement('span');
    group.className = 'metric';
    group.dataset.key = key;
    const text = String(value ?? '—');
    group.title = `${fullLabel}: ${text}${unit ? ' ' + unit : ''}`;
    group.append(label + ': ');
    for (const part of text.split(/(\d+(?:\.\d+)?)/)) {
      if (!part) continue;
      if (/^\d+(?:\.\d+)?$/.test(part)) {
        const number = document.createElement('span');
        number.className = 'metric-number';
        number.textContent = part;
        group.append(number);
      } else group.append(part);
    }
    if (unit) group.append(' ' + unit);
    groups.push(group);
  }
  // Inactive measurements keep their slots but display a dash instead of a number.
  metric('fps', 'FPS', workspaceMode==='video'||media ? s.fps : null);
  metric('ram', 'RAM', s.ram, 'GiB', 'RAM свободно');
  metric('vram', 'VRAM', s.gpu, 'MiB', 'VRAM занято / всего');
  metric('analysis', 'Анализ', s.busy?s.elapsed:s.duration, 'с');
  metric('yoloe', 'YOLOE', s.detector_busy?'анализ…':(s.detector_duration??0), s.detector_busy?'':'с');
  metric('detector', 'Det FPS', s.detector_auto ? s.detector_fps??0 : null, '', 'Детектор FPS');
  metric('tracker', 'Track FPS', s.detector_auto ? s.tracker_fps??0 : null, '', 'Трекер FPS');
  metric('motion', 'Motion', s.motion?.enabled ? s.motion.intensity : null, '%');
  metric('tokens', 'ток/с', s.tokens_per_second == null?'—':Number(s.tokens_per_second).toFixed(1));
  $('metrics').replaceChildren(...groups);
}

// Independent heartbeat: a slow inference or telemetry request must not block it.
let healthPolling = false;
async function checkBackend() {
  if (healthPolling) return;
  healthPolling = true;
  const indicator = $('backend-health');
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 2000);
  let online = false;
  try {
    const response = await fetch('/api/health', {cache:'no-store', signal:controller.signal});
    online = response.ok && (await response.json()).ok === true;
  } catch (_) {
    // Network failure, invalid response or timeout means the backend is unavailable.
  } finally {
    clearTimeout(timeout);
    indicator.dataset.state = online?'online':'offline';
    if (!online) {markQuickUnavailable();renderChatReadiness(null);$('question').querySelector('button').disabled=true;}
    const message = online?'Backend: доступен':'Backend: нет связи';
    indicator.title = message;
    indicator.setAttribute('aria-label', message);
    healthPolling = false;
    updateDebugBanner();
  }
}
async function refresh() {
  if(polling)return; polling=true;
  const revision = dialogueRevision;
  try {
    const s=await api('status'); if(!initialized){loadSettings(s);$('trajectory').checked=s.attention.trajectory;$('verify-interval').value=String(s.attention.verify_interval);initialized=true;}
    actionButton('cam',s.camera_active,'Включить камеру','Выключить камеру','camera-on','camera-off');
    $('cam').disabled=cameraEditing;
    actionButton('model',s.model_active,'Включить модель','Выключить модель','model-on','model-off');
    currentStatus = s;
    renderCameras(s);
    for(const id of ['camera','resolution','fps']) $(id).disabled=s.camera_active||cameraEditing;
    renderLaunch(s);
    if(!modeSwitching && (s.static_image||s.video_file) && workspaceMode!=='photo') setMode('photo');
    else if(!modeSwitching && s.camera_active && workspaceMode!=='video') setMode('video');
    updateSourceVisibility();
    renderPlayer(s.video_file);
    dialogueBusy = s.busy;
    updateChatTools();
    $('compare-frame').disabled=debugFrozen||!s.source_ready||!s.model||s.settings.model_id!=='qwen'||!s.detector_ready||s.busy||s.detector_busy||!!s.event_rule?.manual_pending;
    $('question').querySelector('button').disabled=commandSending;
    renderDetectorConfig(s.detector_config);
    $('live').textContent=s.video_file?(s.video_file.playing?'PLAY':'ПАУЗА'):s.static_image?'ФОТО':s.camera?'LIVE':'OFF';$('placeholder').hidden=s.source_ready;
    $('placeholder').textContent=workspaceMode==='photo'?'Откройте фото или видео':'Камера выключена';
    $('photo-clear').disabled=(!s.static_image&&!s.video_file)||s.busy||photoUploading;
    const media=s.video_file;
    const source=media?(media.playing?'/api/stream?file='+media.id:'/api/video/frame?id='+media.id+'&frame='+media.frame):s.static_image?'/api/image?v='+photoRevision:'';
    const displaySource = liveKey && liveReady && realtimeWanted(s) ? '' : source;
    if(!s.camera || displaySource)stopCameraPreview();
    if(displaySource && $('video').getAttribute('src')!==displaySource) $('video').src=displaySource;
    if(!displaySource&&!s.camera)$('video').removeAttribute('src');
    $('model_id').disabled=s.model_active||s.busy;
    $('photo').disabled=$('photo-pick').disabled=s.camera_active||s.busy||photoUploading;
    if(!s.static_image && !s.video_file && !photoUploading) photoName='';
    $('photo-name').textContent=media?`${media.name} · ${media.size.join(' × ')} px · ${formatTime(media.duration)} · ${Number(media.fps.toFixed(2))} FPS · рабочий кадр ${media.working_size.join(' × ')} px`:s.static_image?(photoName||'Фотография загружена')+(s.photo_size?' · рабочий кадр '+s.photo_size.join(' × ')+' px':''):'Файл не загружен';
    $('source-title').textContent=media?'Видеофайл':workspaceMode==='photo'?'Фотография':'Видеопоток';
    renderSettingsIndicators(s);
    renderChatReadiness(s);
    const spec=s.models.find(m=>m.id===$('model_id').value);
    $('model-info').textContent=spec?`${spec.engine} · ${spec.grounding?'поиск экспериментальный':'описание / вопросы'} · контекст ${spec.context}`:'';
    actionButton('detector-power',s.detector_active,'Включить детектор','Выключить детектор','detector-on','detector-off');
    $('detector-state').textContent=s.detector_error|| (s.detector_ready?'Готов':s.detector_active?'Загрузка…':'Выключен');
    $('detect-run').disabled=!s.source_ready||!s.detector_ready||!!s.event_rule?.manual_pending||(s.detector_busy&&!s.event_rule?.rule_job);
    $('detect-clear').disabled=!s.detection&&!s.detector_busy&&!s.detector_auto&&!s.event_rule?.enabled;
    $('detect-auto').disabled=!!s.event_rule?.enabled||(!s.detector_auto&&(!(s.camera||s.video_file)||!s.detector_ready));
    $('detect-auto').textContent=s.event_rule?.enabled?'Управляет диспетчер':s.detector_auto?(media&&!media.playing?'Автодетекция · пауза (остановить)':'Остановить автодетекцию'):'Начать автодетекцию';
    $('detect-auto').classList.toggle('active',!!s.detector_auto);
    const continuous=!!s.detector_auto&&(s.camera||media?.playing);
    $('detect-view').disabled=!s.detection&&!continuous;
    $('detect-view').textContent=continuous?(showDetection?'Без рамок':'Рамки LIVE'):(showDetection?(media?'Воспроизведение':'Живое видео'):'Кадр детекции');
    $('detect-result').textContent=s.detection?Object.entries(s.detection.counts).map(([label,n])=>`${label}: ${n}`).join(' · ')+` | ${s.detection.seconds} сек. · ${s.detection.device}`+(s.detection.video_position==null?'':` · кадр ${s.detection.video_frame+1} · ${formatTime(s.detection.video_position,true)}`)+(s.detector_busy?' · обновление…':''):s.detector_busy?'Детекция…':(s.detector_error||'');
    renderQuickControls(s);
    renderMetrics(s, media);
    updateDebug(s);
    lockLaunchControls(s);
    if(s.error)$('error').textContent=s.error;
    renderFocus(s);
    renderDetection(s);
    renderCameraPreview(s);
    const events = await api('events');
    if (revision === dialogueRevision) renderEvents(events);
  }catch(e){markQuickUnavailable();renderChatReadiness(null);$('error').textContent=e.message; markDebugUnavailable();launchRevision=null;}finally{polling=false;}
}
for(const id of ['cam','model']) $(id).onclick=async()=>{try{$('error').textContent='';if(['camera-on','model-on','auto-on'].includes($(id).dataset.action))await save();await api('control/'+$(id).dataset.action,{});await refresh();}catch(e){$('error').textContent=e.message;}};
$('save').onclick=async()=>{try{await save();$('error').textContent='Настройки применены';}catch(e){$('error').textContent=e.message;}};
$('compare-frame').onclick=async()=>{
  if($('compare-frame').disabled)return;
  $('compare-frame').disabled=true;
  $('compare-error').textContent='';
  followNewQuestion();
  try {
    await save();
    await api('compare-frame',{classes:$('detect-classes').value.split(',').map(s=>s.trim()).filter(Boolean),confidence:Number($('detect-confidence').value)});
  } catch(e) { $('compare-error').textContent=e.message; }
  finally { await refresh(); }
};
let commandSending = false;
$('question').onsubmit=async e=>{
  e.preventDefault();
  const text = $('text').value.trim();
  if (!text || clearingDialogue || commandSending || $('question').querySelector('button').disabled) return;
  commandSending=true; updateDialogueProgress();
  $('question').querySelector('button').disabled=true;
  followNewQuestion();
  try {
    $('error').textContent='';
    await api('question', {text});
    if($('text').value.trim()===text)$('text').value = '';
  } catch(e) { $('error').textContent = e.message; }
  finally { commandSending=false; updateDialogueProgress(); await refreshAfterAction(); }
};
for (const id of ['mirror','vertical_flip']) $(id).onchange=async()=>{try{await save();await refresh();}catch(e){$('error').textContent=e.message;}};
$('focus-clear').onclick=async()=>{try{await api('focus/clear',{});await refresh();}catch(e){$('error').textContent=e.message;}};
$('snapshot-view').onclick=()=>{snapshotRevision=snapshotVisible(currentStatus)?null:currentStatus?.search_result?.revision??null;showFocus=false;showDetection=true;refresh();};
$('focus-view').onclick=()=>{snapshotRevision=null;showDetection=false;showFocus=!showFocus;if(showFocus)$('focus-image').src='/api/focus/frame?t='+Date.now();refresh();};
$('refine').onclick=async()=>{try{await api('focus/refine',{});await refresh();}catch(e){$('error').textContent=e.message;}};
for(const id of ['trajectory','verify-interval']) $(id).onchange=async()=>{try{await api('attention/settings',{trajectory:$('trajectory').checked,verify_interval:Number($('verify-interval').value)});await refresh();}catch(e){$('error').textContent=e.message;}};

$('text').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!$('question').querySelector('button').disabled)$('question').requestSubmit();}});

$('photo-pick').onclick=()=>$('photo').click();
$('photo').onchange=async()=>{try{const file=$('photo').files[0];if(!file)return;photoUploading=true;stopLiveView();$('photo-pick').disabled=true;$('error').textContent='';const isVideo=file.name.toLowerCase().endsWith('.mp4')||file.type==='video/mp4';const res=await fetch(isVideo?'/api/video?name='+encodeURIComponent(file.name):'/api/image',{method:'POST',body:file});if(!res.ok){const data=await res.json();throw Error(data.detail||res.status);}photoName=file.name;photoRevision=Date.now();showFocus=false;showDetection=true;setMode('photo');await refreshAfterAction();}catch(e){$('error').textContent=e.message;}finally{photoUploading=false;$('photo').value='';await refreshAfterAction();}};
$('model_id').onchange=async()=>{try{await save();loadSettings(await api('status'));await refresh();}catch(e){$('error').textContent=e.message;initialized=false;await refresh();}};

$('detect-run').onclick=async()=>{try{
  const classes=$('detect-classes').value.split(',').map(s=>s.trim()).filter(Boolean);
  if(!classes.length)throw Error('Укажите хотя бы один класс');
  $('error').textContent='';
  showDetection=true;
  await api('detect',{classes,confidence:Number($('detect-confidence').value)});
  await refresh();
}catch(e){$('error').textContent=e.message;}};
$('detect-clear').onclick=async()=>{try{await api('detect/clear',{});await refresh();}catch(e){$('error').textContent=e.message;}};

// Browser-local workspace state. Switching sources never changes the engines.
let workspaceMode = 'video', currentStatus = null, modeSwitching = false;
let showDetection = true, detectionKey = '', visibleDetection = null, selectedDetection = null;
let liveKey='', liveReady=false, liveController=null, liveURL=null, hoverBox=null;
// Camera preview uses bounded latest-frame requests instead of a persistent MJPEG image.
let cameraPreview = null;
const cameraWait = ms => new Promise(resolve => setTimeout(resolve, ms));
function stopCameraPreview() {
  const preview = cameraPreview;
  if (!preview) return;
  cameraPreview = null;
  preview.controller.abort();
  if (preview.url) {
    if ($('video').getAttribute('src') === preview.url) $('video').removeAttribute('src');
    URL.revokeObjectURL(preview.url);
  }
}
function cameraPreviewWanted(s) {
  return !!(s?.camera && !s.static_image && !s.video_file && workspaceMode === 'video' && !$('video').hidden);
}
function cameraPreviewMessage(preview) {
  if (!preview.url) {
    $('placeholder').textContent = preview.stalled ? 'Нет новых кадров камеры · повтор подключения…' : 'Получение кадра камеры…';
    $('placeholder').hidden = false;
  }
  if (preview.stalled) $('live').textContent = 'НЕТ КАДРОВ';
}
async function cameraPreviewLoop(preview) {
  const {controller, epoch} = preview;
  const valid = () => cameraPreview === preview && !controller.signal.aborted &&
    currentStatus?.source_epoch === epoch && cameraPreviewWanted(currentStatus);
  let after = -1, lastFrame = performance.now();
  while (valid()) {
    const started = performance.now();
    try {
      const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(2000)]);
      const res = await fetch(`/api/camera/frame?epoch=${epoch}&after=${after}`, {cache:'no-store', signal});
      if (!valid()) break;
      if (res.status !== 204) {
        if (!res.ok) throw Error('Camera frame HTTP '+res.status);
        const header = res.headers.get('X-Frame-Sequence');
        const sequence = Number(header);
        if (header === null || !Number.isSafeInteger(sequence) || sequence < 0 || sequence === after) throw Error('Invalid camera frame sequence');
        const blob = await res.blob();
        if (!valid()) break;
        const url = URL.createObjectURL(blob);
        const image = new Image();
        image.src = url;
        try { await image.decode(); } catch (error) { URL.revokeObjectURL(url); throw error; }
        if (!valid()) { URL.revokeObjectURL(url); break; }
        $('video').src = url;
        if (preview.url) URL.revokeObjectURL(preview.url);
        preview.url = url;
        after = sequence;
        lastFrame = performance.now();
        preview.stalled = false;
        $('placeholder').hidden = true;
        $('live').textContent = 'LIVE';
      }
    } catch (_) {
      if (!valid()) break;
      await cameraWait(100);
    }
    if (!valid()) break;
    if (performance.now() - lastFrame >= 2000) {
      preview.stalled = true;
      if (preview.url) {
        $('video').removeAttribute('src');
        URL.revokeObjectURL(preview.url);
        preview.url = null;
      }
      cameraPreviewMessage(preview);
    }
    // At most one request in flight; skip older frames instead of queuing them.
    await cameraWait(Math.max(5, 1000 / Math.max(1, currentStatus?.settings?.fps || 30) - (performance.now() - started)));
  }
  if (cameraPreview === preview) stopCameraPreview();
}
function renderCameraPreview(s) {
  if (!cameraPreviewWanted(s)) { stopCameraPreview(); return; }
  if (!cameraPreview || cameraPreview.epoch !== s.source_epoch) {
    stopCameraPreview();
    $('video').removeAttribute('src');
    cameraPreview = {epoch:s.source_epoch, controller:new AbortController(), url:null, stalled:false};
    cameraPreviewLoop(cameraPreview);
  }
  cameraPreviewMessage(cameraPreview);
}
function storePreference(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); } catch (_) { /* Optional storage. */ }
}
function readPreference(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch (_) { return fallback; }
}
function updateSourceVisibility() {
  const fileVideo=workspaceMode==='photo'&&!!currentStatus?.video_file;
  for(const element of document.querySelectorAll('[data-video-only]')) element.hidden=workspaceMode!=='video'&&!fileVideo;
  $('debug-photo-hint').hidden=workspaceMode==='video'||fileVideo;
  for(const element of document.querySelectorAll('[data-camera-only]')) element.hidden=workspaceMode!=='video';
  for(const element of document.querySelectorAll('[data-photo-only]')) element.hidden=workspaceMode!=='photo';
  $('file-player').hidden=!fileVideo;
}
function formatTime(seconds, precise=false) {
  const whole=Math.max(0,Math.floor(seconds||0));
  const minutes=String(Math.floor(whole/60)).padStart(2,'0'), rest=String(whole%60).padStart(2,'0');
  return `${minutes}:${rest}`+(precise?`.${Math.floor((seconds-whole)*10+0.000001)}`:'');
}
let playerChanging=false, timelineEditing=false, playerState=null, playerPolling=false, playerRevision=0;
function renderPlayer(media) {
  playerState=media||null;
  if(!media||workspaceMode!=='photo')return;
  const seek=$('video-seek');
  seek.max=Math.max(0,media.frames-1);
  if(!timelineEditing&&!playerChanging)seek.value=media.frame;
  if(!timelineEditing)$('video-time').textContent=`${formatTime(media.position,true)} / ${formatTime(media.duration)} · ${media.frame+1}/${media.frames}`;
  const busy=!!currentStatus?.busy;
  for(const id of ['video-seek','video-previous','video-next','video-stop']) $(id).disabled=busy||playerChanging;
  $('video-previous').disabled ||= media.frame===0;
  $('video-next').disabled ||= media.frame>=media.frames-1;
  $('video-play').textContent=media.playing?'‖':'▶';
  $('video-play').title=media.playing?'Пауза':'Воспроизведение';
  $('video-play').setAttribute('aria-label',$('video-play').title);
  $('video-play').disabled=playerChanging||(!media.playing&&media.frame>=media.frames-1&&busy);
  $('video-rate').value=String(media.rate);
  $('video-rate').disabled=playerChanging;
}
async function refreshAfterAction() {
  while(polling)await new Promise(resolve=>setTimeout(resolve,20));
  await refresh();
}
async function playerCommand(action,value={}) {
  if(playerChanging)return;
  playerChanging=true;
  if(action!=='rate')stopLiveView();
  playerRevision++;
  try {
    $('error').textContent='';
    if(action!=='rate') {showFocus=false;showDetection=true;}
    await api('video/control/'+action,value);
    // An outstanding status poll must not restore the previous snapshot after a seek.
    await refreshAfterAction();
  }catch(e){$('error').textContent=e.message;}
  finally{playerChanging=false;timelineEditing=false;renderPlayer(currentStatus?.video_file);}
}
$('video-play').onclick=()=>playerCommand(playerState?.playing?'pause':'play');
for(const action of ['previous','next','stop']) $('video-'+action).onclick=()=>playerCommand(action);
$('video-rate').onchange=()=>playerCommand('rate',{rate:Number($('video-rate').value)});
$('video-seek').oninput=()=>{timelineEditing=true;const media=playerState;if(media)$('video-time').textContent=`${formatTime(Number($('video-seek').value)/media.fps,true)} / ${formatTime(media.duration)}`;};
$('video-seek').onchange=()=>playerCommand('seek',{frame:Number($('video-seek').value)});
$('video-seek').onblur=()=>{if(!playerChanging)timelineEditing=false;};
async function pollPlayer() {
  if(!currentStatus?.video_file||playerChanging||playerPolling||modeSwitching||photoUploading)return;
  playerPolling=true;
  const revision=playerRevision;
  try {
    const media=await api('video/state');
    if(!media||revision!==playerRevision||media.id!==currentStatus?.video_file?.id||playerChanging||modeSwitching||photoUploading)return;
    const changed=playerState?.playing!==media.playing;
    renderPlayer(media);
    if(changed)await refreshAfterAction();
  }catch(_) { /* The normal status refresh reports errors. */ }
  finally{playerPolling=false;}
}
function setMode(mode) {
  workspaceMode=mode;
  updateSourceVisibility();
  $('mode-photo').setAttribute('aria-pressed',String(mode==='photo'));
  $('mode-video').setAttribute('aria-pressed',String(mode==='video'));
  storePreference('visionlab.workspace-mode',mode);
}
async function switchMode(mode) {
  if(mode===workspaceMode||modeSwitching||photoUploading)return;
  modeSwitching=true;stopLiveView();
  try {
    const s=await api('status');
    if(s.busy)throw Error('Дождитесь завершения запроса');
    if(mode==='photo'&&s.camera_active)await api('control/camera-off',{});
    if(mode==='video'&&s.static_image)await api('image/clear',{});
    if(mode==='video'&&s.video_file)await api('video/clear',{});
    showFocus=false;showDetection=true;setMode(mode);
    // Wait for any earlier status poll before applying the new source state.
    while(polling)await new Promise(resolve=>setTimeout(resolve,20));
    await refresh();
  }catch(e){$('error').textContent=e.message;}finally{modeSwitching=false;}
}
$('mode-photo').onclick=()=>switchMode('photo');
$('mode-video').onclick=()=>switchMode('video');
$('photo-clear').onclick=async()=>{try{await api(currentStatus?.video_file?'video/clear':'image/clear',{});photoName='';showFocus=false;await refreshAfterAction();}catch(e){$('error').textContent=e.message;}};
$('detector-power').onclick=async()=>{try{$('error').textContent='';await api('control/'+$('detector-power').dataset.action,{});await refresh();}catch(e){$('error').textContent=e.message;}};
$('detect-auto').onclick=async()=>{try{
  if(currentStatus?.detector_auto)await api('detect/auto/stop',{});
  else {showDetection=true;await api('detect/auto',{request:{classes:$('detect-classes').value.split(',').map(s=>s.trim()).filter(Boolean),confidence:Number($('detect-confidence').value)},interval:Number($('detect-interval').value)});}
  await refresh();
}catch(e){$('error').textContent=e.message;}};
$('detect-view').onclick=()=>{snapshotRevision=null;showDetection=!showDetection;if(showDetection)showFocus=false;refresh();};

// Fast controls are views of backend state, not independent engine state.
let quickBusy = false;
function renderQuickControls(s) {
  const temporal = !!(s.camera || s.video_file), motion = s.motion;
  const playing = !!(s.camera || s.video_file?.playing);
  const rule = s.event_rule || {};
  const states = {
    motion: [!!motion?.enabled && temporal, !temporal,
      motion?.enabled && temporal ? (playing ? 'active' : 'idle') : 'off',
      'Обнаружение движения OpenCV'],
    yolo: [temporal ? !!s.detector_auto : !!s.detection && showDetection,
      !s.source_ready || !s.detector_ready || !!rule.enabled,
      s.detector_error ? 'error' : s.detector_busy ? 'busy' :
        s.detector_ready ? (s.detector_auto && playing ? 'active' : 'idle') : s.detector_active ? 'idle' : 'off',
      s.detector_error || 'YOLOE: автодетекция на видео; для фото — детекция кадра'],
    track: [!!s.detector_auto && s.multi_tracking_enabled !== false, !temporal || !s.detector_auto,
      s.detector_auto && s.multi_tracking_enabled !== false ? (playing ? 'active' : 'idle') : 'off',
      'Многообъектное сопровождение YOLOE между детекциями'],
    analyze: [!!s.auto, !s.auto && (!playing || !s.model || s.tracking),
      s.llm?.role === 'auto' ? 'busy' : s.auto ? (playing ? 'active' : 'idle') : 'off',
      'Периодический смысловой анализ кадров Qwen; отчёты в Событиях'],
    auto: [!!rule.enabled, !rule.enabled && (!temporal || !s.source_ready || !motion?.enabled || !s.detector_ready || !!s.detector_auto || !!s.detector_busy || !$('rule-motion-yolo').checked),
      rule.enabled ? (rule.running ? 'active' : 'idle') : 'off',
      'Dispatcher: Motion → YOLOE; опционально YOLOE → Qwen'],
  };
  const labels = {off:'выключено', idle:'ожидание / пауза', active:'активно', busy:'выполняет запрос', error:'ошибка'};
  for (const [name,[checked,disabled,state,description]] of Object.entries(states)) {
    const control=$('quick-'+name), label=control.closest('label');
    control.checked=checked;control.disabled=quickBusy||disabled;
    label.dataset.state=state;
    label.title=`${description} · ${labels[state]}`;
    control.setAttribute('aria-label',`${label.querySelector('span').textContent}: ${labels[state]}`);
  }
  setSettingsIndicator('analysis',s.auto?'ready':'off',s.auto?'Активен':'Выкл.');
  setSettingsIndicator('motion', motion?.enabled&&temporal?'ready':'off',motion?.enabled&&temporal?(motion.active?'Движение':'Активен'):'Выкл.');
  $('rule-motion-yolo').disabled=!!rule.enabled;
  $('rule-quiet').disabled=!!rule.enabled;
  $('rule-scene-analysis').disabled=!!rule.enabled;
  $('rule-scene-cooldown').disabled=!!rule.enabled;
  if(rule.enabled){$('rule-scene-analysis').checked=!!rule.analyze_changes;if(rule.analysis_cooldown!=null)$('rule-scene-cooldown').value=rule.analysis_cooldown;}
  $('detect-classes').readOnly=true;
  const ruleText=rule.enabled?(rule.running?(rule.moving?'Детекция':'Детекция · задержка'):'Ожидание движения'):'Выкл.';
  setSettingsIndicator('dispatcher',rule.enabled?'ready':'off',ruleText);
  const formatCounts=values=>Object.entries(values||{}).map(([label,n])=>`${label}: ${n}`).join(' · ');
  $('rule-summary').textContent=rule.last_measurement ? `Последнее измерение: ${formatCounts(rule.last_measurement.counts)||'—'}` : '';
  $('motion-result').textContent=motion?.enabled&&temporal?`Изменение: ${motion.intensity}% · областей: ${motion.boxes?.length||0}`:'';
}
// Failed telemetry must not leave active-looking controls usable.
function markQuickUnavailable() {
  for(const control of document.querySelectorAll('.quick-controls input')) {
    control.disabled=true;
    const label=control.closest('label');
    label.dataset.state='unknown';
    label.title='Нет актуальных данных от backend';
    control.setAttribute('aria-label',`${label.querySelector('span').textContent}: нет связи`);
  }
}
function motionBody(enabled) {
  return {enabled,threshold:Number($('motion-threshold').value),min_area:Number($('motion-area').value),quiet_seconds:Number($('motion-quiet').value)};
}
async function quickAction(name,checked) {
  if(quickBusy||!currentStatus)return;
  quickBusy=true;
  for(const control of document.querySelectorAll('.quick-controls input')) control.disabled=true;
  try {
    $('error').textContent='';
    if(name==='motion') {if(checked){showFocus=false;showDetection=true;} await api('motion',motionBody(checked));}
    if(name==='yolo') {
      if(currentStatus.static_image) {if(checked)await $('detect-run').onclick();else await $('detect-clear').onclick();}
      else if(checked!==!!currentStatus.detector_auto)await $('detect-auto').onclick();
    }
    if(name==='auto') {
      if(checked){showDetection=true;showFocus=false;}
      await api('rules/motion-yolo',checked?{enabled:true,quiet_seconds:Number($('rule-quiet').value),analyze_changes:$('rule-scene-analysis').checked,analysis_cooldown:Number($('rule-scene-cooldown').value),schedule:{request:{classes:$('detect-classes').value.split(',').map(s=>s.trim()).filter(Boolean),confidence:Number($('detect-confidence').value)},interval:Number($('detect-interval').value)}}:{enabled:false});
    }
    if(name==='track')await api('track/multi/'+checked,{});
    if(name==='analyze'&&checked!==!!currentStatus.auto){if(checked)await save();await api('control/auto-'+(checked?'on':'off'),{});}
  }catch(e){$('error').textContent=e.message;}
  finally{quickBusy=false;await refreshAfterAction();}
}
for(const name of ['motion','yolo','track','analyze','auto']) $('quick-'+name).onchange=e=>quickAction(name,e.target.checked);
$('rule-motion-yolo').checked=readPreference('visionlab.rule-motion-yolo',true);
$('rule-motion-yolo').onchange=()=>{storePreference('visionlab.rule-motion-yolo',$('rule-motion-yolo').checked);if(currentStatus)renderQuickControls(currentStatus);};
$('rule-quiet').value=readPreference('visionlab.rule-quiet',$('rule-quiet').value);
$('rule-quiet').onchange=()=>storePreference('visionlab.rule-quiet',$('rule-quiet').value);
$('rule-scene-analysis').checked=readPreference('visionlab.rule-scene-analysis',false);
$('rule-scene-analysis').onchange=()=>storePreference('visionlab.rule-scene-analysis',$('rule-scene-analysis').checked);
$('rule-scene-cooldown').value=readPreference('visionlab.rule-scene-cooldown',15);
$('rule-scene-cooldown').onchange=()=>storePreference('visionlab.rule-scene-cooldown',$('rule-scene-cooldown').value);
for(const id of ['motion-threshold','motion-area','motion-quiet']) {
  $(id).value=readPreference('visionlab.'+id,$(id).value);
  $(id).onchange=async()=>{storePreference('visionlab.'+id,$(id).value);if(currentStatus?.motion?.enabled){try{await api('motion',motionBody(true));await refreshAfterAction();}catch(e){$('error').textContent=e.message;}}};
}
$('motion-boxes').checked=readPreference('visionlab.motion-boxes',true);
$('motion-boxes').onchange=()=>{storePreference('visionlab.motion-boxes',$('motion-boxes').checked);layoutMotion();};
function layoutMotion() {
  const img=$('detection-image'),svg=$('motion-overlay'),view=$('viewport');
  const boxes=visibleDetection?.live&&visibleDetection?.motion?.enabled?visibleDetection.motion.boxes:[];
  if((focusPriority(currentStatus)&&currentStatus?.tracking_diagnostics?.attention_mode!=='NONE')||visibleDetection?.focus_active||!boxes?.length||img.hidden||!img.naturalWidth||!$('motion-boxes').checked){svg.setAttribute('hidden','');svg.replaceChildren();return;}
  const scale=Math.min(view.clientWidth/img.naturalWidth,view.clientHeight/img.naturalHeight);
  const w=img.naturalWidth*scale,h=img.naturalHeight*scale;
  Object.assign(svg.style,{left:(view.clientWidth-w)/2+'px',top:(view.clientHeight-h)/2+'px',width:w+'px',height:h+'px'});
  svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
  svg.replaceChildren(...boxes.map(([x1,y1,x2,y2])=>{const rect=document.createElementNS(svgNS,'rect');for(const [key,value] of Object.entries({x:x1*w,y:y1*h,width:(x2-x1)*w,height:(y2-y1)*h}))rect.setAttribute(key,value);return rect;}));
  svg.removeAttribute('hidden');
}


const colorPool=['#f9dc55','#5dcaff','#65e39a','#ec94ff','#ff8869','#b8a3ff','#ff9dd1','#a4ed63','#54efdc','#ffbb66'];
const classColors=new Map();
function classColor(label) {
  if(!classColors.has(label)){
    const n=classColors.size;
    classColors.set(label,colorPool[n]||`hsl(${(n*137.508)%360} 85% 68%)`);
  }
  return classColors.get(label);
}
const svgNS='http://www.w3.org/2000/svg';
function hideTooltip(){ $('detection-tooltip').hidden=true; }
function showTooltip(item,index,event,rect) {
  if(!$('show-tooltips').checked)return;
  const tooltip=$('detection-tooltip'), img=$('detection-image'), viewport=$('viewport').getBoundingClientRect();
  const [x1,y1,x2,y2]=item.box;
  tooltip.textContent=`${item.track_id==null?'Объект №'+(index+1):'Трек #'+item.track_id} · YOLOE-11s\nКласс: ${item.label}\n${item.tracked?'Последняя детекция':'Уверенность'}: ${(item.confidence*100).toFixed(1)}%\nX: ${Math.round(x1*img.naturalWidth)} · Y: ${Math.round(y1*img.naturalHeight)}\nРазмер: ${Math.round((x2-x1)*img.naturalWidth)} × ${Math.round((y2-y1)*img.naturalHeight)} px`;
  tooltip.hidden=false;
  const bounds=rect.getBoundingClientRect();
  const x=(event.type==='focus'?bounds.left:event.clientX)-viewport.left+12;
  const y=(event.type==='focus'?bounds.top:event.clientY)-viewport.top+12;
  tooltip.style.left=Math.max(0,Math.min(x,viewport.width-tooltip.offsetWidth-5))+'px';
  tooltip.style.top=Math.max(0,Math.min(y,viewport.height-tooltip.offsetHeight-5))+'px';
}
function layoutOverlay() {
  const img=$('detection-image'), svg=$('detection-overlay'), view=$('viewport');
  if((!visibleDetection?.snapshot_search&&((currentStatus?.tracking_diagnostics?.attention_mode==='EXCLUDE'&&visibleDetection?.attention_mode!=='EXCLUDE')||focusPriority(currentStatus)))||visibleDetection?.focus_active||!visibleDetection||img.hidden||!img.complete||!img.naturalWidth||!$('show-boxes').checked||!showDetection){svg.setAttribute('hidden','');hideTooltip();return;}
  const scale=Math.min(view.clientWidth/img.naturalWidth,view.clientHeight/img.naturalHeight);
  const w=img.naturalWidth*scale,h=img.naturalHeight*scale;
  Object.assign(svg.style,{left:(view.clientWidth-w)/2+'px',top:(view.clientHeight-h)/2+'px',width:w+'px',height:h+'px'});
  svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
  const realtime=!!visibleDetection.live;
  if(!realtime){svg.replaceChildren();hideTooltip();hoverBox=null;}
  const existing=new Map([...svg.querySelectorAll('rect')].map(rect=>[rect.dataset.key,rect]));
  const keep=new Set();
  for(const [index,item] of (visibleDetection.detections||[]).entries()){
    const [x1,y1,x2,y2]=item.box, color=classColor(item.label);
    const key=String(item.track_id??index); keep.add(key);
    let rect=existing.get(key);
    if(!rect){
      rect=document.createElementNS(svgNS,'rect');rect.dataset.key=key;
      rect.addEventListener('pointerenter',e=>{hoverBox={key,event:e};showTooltip(rect.item,rect.index,e,rect);});
      rect.addEventListener('pointermove',e=>{hoverBox={key,event:e};showTooltip(rect.item,rect.index,e,rect);});
      rect.addEventListener('pointerleave',()=>{hoverBox=null;hideTooltip();});
      rect.addEventListener('focus',e=>{hoverBox={key,event:e};showTooltip(rect.item,rect.index,e,rect);});
      rect.addEventListener('blur',()=>{hoverBox=null;hideTooltip();});
      rect.addEventListener('click',()=>{selectedDetection=selectedDetection===key?null:key;for(const box of svg.querySelectorAll('rect'))box.classList.toggle('selected',box.dataset.key===selectedDetection);});
      svg.append(rect);
    }
    rect.item=item;rect.index=index;
    for(const [name,value] of Object.entries({x:x1*w,y:y1*h,width:(x2-x1)*w,height:(y2-y1)*h,stroke:color,tabindex:0,'aria-label':`${item.label} ${(item.confidence*100).toFixed(1)}%`}))rect.setAttribute(name,value);
    rect.classList.toggle('selected',selectedDetection===key);
    if(hoverBox?.key===key){if(rect.matches(':hover,:focus'))showTooltip(item,index,hoverBox.event,rect);else{hoverBox=null;hideTooltip();}}
  }
  for(const [key,rect] of existing)if(!keep.has(key)){rect.remove();if(hoverBox?.key===key){hoverBox=null;hideTooltip();}}
  for(const text of svg.querySelectorAll('text'))text.remove();
  if($('show-labels').checked)for(const item of visibleDetection.detections||[]){
    const [x,y]=item.box,text=document.createElementNS(svgNS,'text');text.setAttribute('x',x*w+3);text.setAttribute('y',Math.min(h-2,y*h+14));text.setAttribute('fill',classColor(item.label));text.textContent=item.label+($('show-confidence').checked?` ${(item.confidence*100).toFixed(0)}%`:'');svg.append(text);
  }
  svg.removeAttribute('hidden');
}
function focusPriority(s) {
  if(s?.tracking_diagnostics?.attention_mode === 'EXCLUDE')return false;
  if(s?.tracking_diagnostics?.attention_mode === 'NONE')return true;
  return !!(s?.tracking || (s?.focus?.directed && ['found','lost','initializing','tracking'].includes(s.focus.state)));
}
function realtimeWanted(s) {
  return !snapshotVisible(s) && !!((s?.tracking || s?.motion?.enabled || (s?.detector_auto && showDetection)) && s.source_ready && (s.camera||s.video_file?.playing) && !showFocus);
}
function layoutFocus() {
  const img=$('detection-image'), svg=$('focus-overlay'), view=$('viewport');
  const focus=visibleDetection?.live && visibleDetection.focus;
  svg.replaceChildren(); svg.setAttribute('hidden','');
  if (!focus || ['NONE','EXCLUDE'].includes(currentStatus?.tracking_diagnostics?.attention_mode) || !focusPriority(currentStatus) || img.hidden || !img.naturalWidth) return;
  const scale=Math.min(view.clientWidth/img.naturalWidth,view.clientHeight/img.naturalHeight);
  const w=img.naturalWidth*scale,h=img.naturalHeight*scale;
  Object.assign(svg.style,{left:(view.clientWidth-w)/2+'px',top:(view.clientHeight-h)/2+'px',width:w+'px',height:h+'px'});
  svg.setAttribute('viewBox',`0 0 ${w} ${h}`);
  const [x1,y1,x2,y2]=focus.box;
  if (focus.trajectory?.length > 1) {
    const line=document.createElementNS(svgNS,'polyline');
    line.setAttribute('points',focus.trajectory.map(([x,y])=>`${x*w},${y*h}`).join(' ')); svg.append(line);
  }
  const rect=document.createElementNS(svgNS,'rect');
  for(const [key,value] of Object.entries({x:x1*w,y:y1*h,width:(x2-x1)*w,height:(y2-y1)*h}))rect.setAttribute(key,value);
  svg.append(rect); svg.removeAttribute('hidden');
}
function stopLiveView() {
  if(!liveKey)return;
  liveKey='';liveReady=false;liveController?.abort();liveController=null;
  if(liveURL)URL.revokeObjectURL(liveURL);liveURL=null;
  const img=$('detection-image');img.hidden=true;img.removeAttribute('src');
  visibleDetection=null;selectedDetection=null;hoverBox=null;detectionKey='';
  $('detection-overlay').replaceChildren();$('detection-overlay').setAttribute('hidden','');$('motion-overlay').setAttribute('hidden','');$('focus-overlay').setAttribute('hidden','');hideTooltip();
}
async function liveFrames(key,controller,source,epoch) {
  let after=-1;
  const valid=()=>liveKey===key && liveController===controller && realtimeWanted(currentStatus) && !photoUploading && !playerChanging && !modeSwitching;
  try {
    while(liveKey===key && liveController===controller){
      if(!valid()){await new Promise(resolve=>setTimeout(resolve,25));continue;}
      const res=await fetch('/api/detect/live?after='+after,{cache:'no-store',signal:controller.signal});
      if(res.status===204){await new Promise(resolve=>setTimeout(resolve,18));continue;}
      if(!res.ok)throw Error('Live frame HTTP '+res.status);
      const data=await res.arrayBuffer(), length=new DataView(data).getUint32(0);
      if(length>data.byteLength-4)throw Error('Invalid live frame');
      const packet=JSON.parse(new TextDecoder().decode(data.slice(4,4+length)));
      after=packet.revision;
      if(!valid()||packet.source!==source||packet.epoch!==epoch)continue;
      const url=URL.createObjectURL(new Blob([data.slice(4+length)],{type:'image/jpeg'}));
      const image=new Image();image.id='detection-image';image.alt='Видео с сопровождением';image.src=url;
      try {await image.decode();}catch(e){URL.revokeObjectURL(url);throw e;}
      if(!valid()){URL.revokeObjectURL(url);continue;}
      $('detection-image').replaceWith(image);
      if(liveURL)URL.revokeObjectURL(liveURL);liveURL=url;
      liveReady=true;visibleDetection={...packet,live:true};
      $('video').hidden=true;$('video').removeAttribute('src');$('focus-image').hidden=true;
      $('placeholder').hidden=true;setLiveLabel(packet);layoutOverlay();layoutMotion();layoutFocus();
      $('detect-result').textContent=Object.entries(packet.counts).map(([label,n])=>`${label}: ${n}`).join(' · ')+(packet.video_frame==null?'':` | кадр ${packet.video_frame+1}`);
      await new Promise(resolve=>setTimeout(resolve,8));
    }
  }catch(e){if(controller.signal.aborted)return;stopLiveView();$('error').textContent='Поток трекинга: '+e.message;}
}
function renderLiveView(s) {
  const source=s.video_file?.id||'camera',epoch=s.source_epoch,key=`${source}:${epoch}`;
  if(liveKey!==key){
    stopLiveView();detectionKey='';visibleDetection=null;selectedDetection=null;hoverBox=null;
    $('detection-image').hidden=true;$('detection-image').removeAttribute('src');
    $('detection-overlay').replaceChildren();$('detection-overlay').setAttribute('hidden','');$('motion-overlay').setAttribute('hidden','');$('focus-overlay').setAttribute('hidden','');hideTooltip();
    liveKey=key;liveController=new AbortController();liveFrames(key,liveController,source,epoch);
  }
  if(liveReady){$('detection-image').hidden=false;$('video').hidden=true;$('focus-image').hidden=true;setLiveLabel(visibleDetection);layoutOverlay();layoutMotion();layoutFocus();}
}
function setLiveLabel(packet) {
  if(currentStatus?.tracking_diagnostics?.attention_mode==='EXCLUDE'){ $('live').textContent='LIVE · EXCLUDE';return;}
  if(focusPriority(currentStatus)){ $('live').textContent=currentStatus.tracking?'LIVE · FOCUS':'LIVE';return;}
  $('live').textContent=packet?.tracking_enabled!==false && currentStatus?.detector_auto ? 'LIVE · ТРЕКИНГ' : 'LIVE';
}
function renderDetection(s) {
  if(realtimeWanted(s)){renderLiveView(s);return;}
  stopLiveView();
  const snapshot=snapshotVisible(s), detection=snapshot?s.search_result:s.detection,img=$('detection-image');
  // Directed focus uses the original focus/CSRT stream, not the general detector overlay.
  if((!snapshot && (showFocus || focusPriority(s) || s.tracking_diagnostics?.attention_mode === 'EXCLUDE')) || !detection || !showDetection){
    detectionKey='';visibleDetection=null;selectedDetection=null;img.hidden=true;img.removeAttribute('src');$('detection-overlay').setAttribute('hidden','');hideTooltip();return;
  }
  const url=(snapshot?'/api/search/frame?r=':'/api/detect/frame?r=')+detection.revision;
  if(detectionKey!==url){
    detectionKey=url;visibleDetection=null;selectedDetection=null;$('detection-overlay').setAttribute('hidden','');hideTooltip();
    img.hidden=true;
    img.onload=()=>{
      if(detectionKey!==url||!showDetection||snapshot!==snapshotVisible(currentStatus)||(!snapshot&&(showFocus||focusPriority(currentStatus)))||img.getAttribute('src')!==url)return;
      visibleDetection=detection;$('live').textContent=snapshot?'КАДР ПОИСКА':'КАДР ДЕТЕКЦИИ';img.hidden=false;$('video').hidden=true;$('focus-image').hidden=true;layoutOverlay();layoutMotion();layoutFocus();
    };
    img.onerror=()=>{if(detectionKey===url){detectionKey='';visibleDetection=null;selectedDetection=null;img.hidden=true;$('video').hidden=false;}};
    img.src=url;
  }
  if(visibleDetection){img.hidden=false;$('video').hidden=true;$('focus-image').hidden=true;}
  $('live').textContent=visibleDetection?(snapshot?'КАДР ПОИСКА':'КАДР ДЕТЕКЦИИ'):'ЗАГРУЗКА КАДРА';
}
new ResizeObserver(()=>{layoutOverlay();layoutMotion();layoutFocus();}).observe($('viewport'));
for(const id of ['show-boxes','show-tooltips','show-labels','show-confidence']){
  $(id).checked=readPreference('visionlab.'+id,$(id).checked);
  $(id).onchange=()=>{storePreference('visionlab.'+id,$(id).checked);layoutOverlay();};
}
let tuningPending = false;
let tuningDirty = false;
function renderDetectorConfig(schedule) {
  if(!schedule)return;
  $('detect-classes').value=schedule.request.classes.join(', ');
  storePreference('visionlab.detect-classes',$('detect-classes').value);
  if(tuningPending||tuningDirty)return;
  for(const [id,value] of [['detect-confidence',schedule.request.confidence],['detect-interval',schedule.interval]]) {
    if(document.activeElement!==$(id))$(id).value=value;
    storePreference('visionlab.'+id,String(value));
  }
}
for(const id of ['detect-classes','detect-confidence','detect-interval']) {
  $(id).value=readPreference('visionlab.'+id,$(id).value);
}
async function applyDetectorTuning() {
  tuningDirty=true;
  if(tuningPending)return;
  tuningPending=true;
  try {
    while(tuningDirty) {
      tuningDirty=false;
      const confidence=$('detect-confidence'), interval=$('detect-interval');
      if(!confidence.value||!interval.value||!confidence.checkValidity()||!interval.checkValidity())throw Error('Проверьте параметры детекции');
      await api('detect/config',{confidence:Number(confidence.value),interval:Number(interval.value)});
    }
  } catch(e) { $('error').textContent=e.message; }
  finally { tuningPending=false; tuningDirty=false; await refreshAfterAction(); }
}
for(const id of ['detect-confidence','detect-interval']) $(id).onchange=applyDetectorTuning;

// Splitters use constrained pixel tracks and remember the side widths.
const main=document.querySelector('main');
function applyWidths(left,right,persist=true){
  const available=main.clientWidth-16-12-14;
  if(available<730)return;
  left=Math.max(210,Math.min(left,available-280-240));
  right=Math.max(240,Math.min(right,available-280-left));
  main.style.setProperty('--left-width',left+'px');main.style.setProperty('--right-width',right+'px');main.classList.add('custom-split');
  if(persist)storePreference('visionlab.split-widths',[left,right]);
}
function resetWidths(){main.classList.remove('custom-split');storePreference('visionlab.split-widths',null);}
function measureWidths(){return [$('settings-panels').getBoundingClientRect().width,$('right-panels').getBoundingClientRect().width];}
for(const [id,side] of [['split-left',0],['split-right',1]]){
  const bar=$(id);
  bar.addEventListener('pointerdown',e=>{
    if(e.button!==0)return;e.preventDefault();bar.setPointerCapture(e.pointerId);bar.classList.add('dragging');document.body.classList.add('resizing');
    const start=e.clientX, widths=measureWidths();
    const move=event=>{const next=[...widths];next[side]+= (event.clientX-start)*(side===0?1:-1);const available=main.clientWidth-42;next[side]=Math.min(next[side],available-280-next[1-side]);applyWidths(...next);};
    const done=()=>{bar.removeEventListener('pointermove',move);bar.removeEventListener('lostpointercapture',done);bar.classList.remove('dragging');document.body.classList.remove('resizing');};
    bar.addEventListener('pointermove',move);bar.addEventListener('lostpointercapture',done);
  });
  bar.ondblclick=resetWidths;
  bar.onkeydown=e=>{if(!['ArrowLeft','ArrowRight'].includes(e.key))return;e.preventDefault();const widths=measureWidths();widths[side]+=(e.key==='ArrowRight'?16:-16)*(side===0?1:-1);applyWidths(...widths);};
}
const savedWidths=readPreference('visionlab.split-widths',null);
if(Array.isArray(savedWidths)&&savedWidths.length===2&&savedWidths.every(Number.isFinite))applyWidths(...savedWidths,false);
window.addEventListener('resize',()=>{const widths=readPreference('visionlab.split-widths',null);if(Array.isArray(widths)&&widths.length===2&&widths.every(Number.isFinite))applyWidths(...widths,false);});
setMode(readPreference('visionlab.workspace-mode','video')==='photo'?'photo':'video');
// Diagnostic snapshots are independent of live controls and video rendering.
const debugTabs = ['system', 'dispatcher', 'sensors', 'memory', 'testing'];
let debugTab = 'system', debugFrozen = false, debugRaw = false;
let debugLatest = null, debugView = null, debugUnavailable = true;
let debugFrameStamp = '', debugRenderKey = '';

function diagnosticPacket(s) {
  return {
    sampled_at: new Date().toISOString(), source_epoch: s.source_epoch,
    system: {
      source: s.video_file ? 'Видеофайл' : s.static_image ? 'Фото' : s.camera ? 'Камера' : 'Нет кадра',
      source_ready: s.source_ready, camera_active: s.camera_active, fps: s.fps,
      cpu_percent: s.cpu_percent, ram_available_gib: s.ram, vram_mib: s.gpu,
      model: s.models?.find(m => m.id === s.settings.model_id)?.name || s.settings.model_id,
      model_ready: s.model, model_active: s.model_active, detector_ready: s.detector_ready,
      detector_active: s.detector_active, busy: s.busy, elapsed: s.elapsed,
      duration: s.duration, tokens_per_second: s.tokens_per_second, error: s.error,
      detector_error: s.detector_error, backend: 'online',
    },
    dispatcher: s.event_rule || {},
    sensors: {search: s.search_diagnostics, route: s.llm?.last_route, detector_config: s.detector_config, cameras: s.camera_devices, camera_actual: s.camera_actual, motion: s.motion, yoloe: s.detection, tracking: s.tracking_diagnostics,
      focus: s.focus, focus_tracking: s.tracking, detector_fps: s.detector_fps,
      tracker_fps: s.tracker_fps, last_fusion: s.last_fusion},
    memory: s.scene_memory || {state: 'unavailable'},
    testing: {last_frame: s.last_time || null, last_structured: s.last_structured,
      periodic: {enabled: s.auto, interval: s.settings.interval,
        changes_only: s.settings.changes_only, threshold: s.settings.change_threshold,
        change_score: s.change_score, unchanged_suppressed: s.unchanged_suppressed, stats: s.periodic_stats}},
  };
}
function debugValue(value) {
  return value == null || value === '' ? '—' : typeof value === 'boolean' ? (value ? 'Да' : 'Нет') :
    Array.isArray(value) ? value.map(v=>typeof v==='number'?Number(v.toFixed(3)):v).join(' · ') : typeof value==='number' ? String(Number(value.toFixed(2))) : String(value);
}
function debugCounts(value) {
  return Object.entries(value || {}).map(([key, count]) => `${key}: ${count}`).join(' · ') || 'Нет данных';
}
function debugState(value) {
  return {same_frame:'Тот же кадр', nearby:'Близкий кадр', recent:'Актуально', historical:'Исторические данные',
    unavailable:'Нет данных', observed:'Наблюдается', tentative:'Первичное', missing:'Пропуск',
    stale:'Устарело', lost:'Потерян'}[value] || debugValue(value);
}
function debugTone(value) {
  return ['same_frame','nearby','recent','observed','online','ready'].includes(value) ? 'good' :
    ['historical','tentative','missing','stale'].includes(value) ? 'warn' : value==='lost'||value==='error' ? 'bad' : 'muted';
}
function debugCell(value, tone = '') {
  const span = document.createElement('span');
  span.textContent = debugValue(value);
  span.className = tone ? `debug-${tone}` : typeof value === 'number' ? 'debug-number' : '';
  return span;
}
function debugCard(parent, title, rows, wide = false) {
  const card = document.createElement('section'); card.className = 'debug-card' + (wide ? ' debug-wide' : '');
  const heading = document.createElement('h2'); heading.textContent = title; card.append(heading);
  const list = document.createElement('dl'); list.className = 'debug-pairs';
  for (const [label, value, tone] of rows) {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = label; dd.append(debugCell(value, tone)); list.append(dt, dd);
  }
  card.append(list); parent.append(card); return card;
}
function debugTable(parent, title, columns, rows) {
  const card = debugCard(parent, title, [], true);
  if (!rows.length) { const p = document.createElement('p'); p.className='muted'; p.textContent='Нет записей'; card.append(p); return; }
  const scroll = document.createElement('div'); scroll.className='debug-table-scroll';
  const table = document.createElement('table'), head = table.createTHead().insertRow(), body = table.createTBody();
  for (const column of columns) { const th=document.createElement('th'); th.scope='col'; th.textContent=column; head.append(th); }
  for (const row of rows) { const tr=body.insertRow(); for (const value of row) tr.insertCell().append(value instanceof Node ? value : debugCell(value)); }
  scroll.append(table); card.append(scroll);
}
function debugReady(ready, active) {
  return ready ? ['Готово','good'] : active ? ['Загрузка','warn'] : ['Выкл.','muted'];
}
function renderDebugCards(packet) {
  const target=$(`debug-${debugTab}-cards`); target.replaceChildren();
  if (!packet) { debugCard(target,'Диагностика',[['Данные','Недоступны','muted']]); return; }
  const data=packet[debugTab];
  if (debugTab==='system') {
    debugCard(target,'Ресурсы',[['CPU, %',data.cpu_percent],['RAM свободно, GiB',data.ram_available_gib],['VRAM, MiB',data.vram_mib,'number'],['FPS',data.fps]]);
    debugCard(target,'Источник и подсистемы',[['Backend в момент снимка','Доступен','good'],['Источник',data.source],['Кадр доступен',data.source_ready],['Камера запущена',data.camera_active],['Поколение источника',packet.source_epoch],['Модель',data.model],['Языковая модель',...debugReady(data.model_ready,data.model_active)],['YOLOE',...debugReady(data.detector_ready,data.detector_active)]]);
    debugCard(target,'Запросы и ошибки',[['Запрос',data.busy?'Выполняется':'Ожидание',data.busy?'warn':'muted'],['Время запроса, сек.',data.elapsed],['Последний анализ, сек.',data.duration],['Токенов/сек.',data.tokens_per_second],['Ошибка приложения',data.error||'Нет',data.error?'bad':'muted'],['Ошибка детектора',data.detector_error||'Нет',data.detector_error?'bad':'muted']],true);
  } else if(debugTab==='dispatcher') {
    const c=data.cycle, m=data.last_measurement;
    debugCard(target,'Правила и очередь',[['Состояние',data.enabled?(data.running?(data.moving?'Детекция':'Задержка'):'Ожидание движения'):'Выкл.',data.enabled?'good':'muted'],['Очередь детекции',data.queued],['Ручной запрос',data.manual_pending],['Правило Qwen',data.analyze_changes],['Запрос Qwen ожидает',data.analysis_pending],['Задержка, сек.',data.quiet_seconds],['Интервал Qwen, сек.',data.analysis_cooldown]]);
    debugCard(target,'Сеанс Auto',[['Выполнено',data.completed],['Отправлено',data.submitted],['Ошибки',data.failed,data.failed?'bad':'number'],['Последнее измерение',debugCounts(m?.counts)],['Возраст кадра, сек.',m?.age_seconds],['Кадр',m?.sequence],['Подтверждённое (не текущий кадр)',debugCounts(data.last_confirmed)]]);
    debugCard(target,'Последний цикл',[['Номер',c?.number],['Выполнено',c?.completed],['Отправлено',c?.submitted],['Ошибки',c?.failed],['Незавершено / отброшено',c?.unaccepted],['Последнее измерение',c?.last?debugCounts(c.last.counts):'Нет успешных измерений'],['Минимум',debugCounts(c?.minimum)],['Максимум',debugCounts(c?.maximum)]],true);
  } else if(debugTab==='sensors') {
    const m=data.motion, y=data.yoloe, t=data.tracking, f=data.last_fusion;
    debugTable(target,'Камеры V4L2',['Название','Устройство','ID','USB ID','Драйвер','Режимов','Ошибка'],(data.cameras||[]).map(c=>[c.name,c.device,c.id,c.usb_id,c.driver,c.modes.map(m=>`${m.width}×${m.height} @ ${m.fps} ${m.format}`).join(' · '),c.error]));
    const cam=data.camera_actual;
    debugCard(target,'Активная камера',[['Название',cam?.name],['ID',cam?.id],['Формат',cam?.format],['Размер',cam?`${cam.width} × ${cam.height}`:null],['FPS драйвера',cam?.fps]]);
    debugCard(target,'Motion · OpenCV',[['Включён',m?.enabled],['Движение',m?.active],['Изменение, %',m?.intensity],['Областей',m?.boxes?.length],['Номер измерения',m?.sample_sequence]]);
    debugCard(target,'YOLOE · настройки',[['Классы',data.detector_config?.request?.classes],['Порог',data.detector_config?.request?.confidence],['Интервал',data.detector_config?.interval]]);
    debugCard(target,'YOLOE · последнее измерение',[['Кадр',y?.captured],['Количество',debugCounts(y?.counts)],['Порог',y?.confidence],['Время, сек.',y?.seconds],['Устройство',y?.device],['FPS детектора',data.detector_fps]]);
    debugTable(target,'Рамки YOLOE',['Класс','Уверенность, %','XYXY (0–1)'],(y?.detections||[]).map(o=>[o.label,Math.round(o.confidence*1000)/10,o.box]));
    debugCard(target,'Разовый поиск',[['Последняя команда',data.route?.selected],['Механизм',data.search?.mode],['Состояние',data.search?.state],['Классы',data.search?.classes],['Порог',data.search?.confidence],['Резервный Qwen',data.search?.fallback]]);
    debugCard(target,'Tracking',[['Состояние',debugState(t?.state),debugTone(t?.state)],['FPS',data.tracker_fps],['MultiTracker, мс',t?.multi_update_ms],['CSRT, мс',t?.focus_update_ms],['Возраст рамки CSRT, сек.',t?.focus_age_seconds],['Кадр',t?.sequence],['Режим внимания',t?.attention_mode],['Ожидает YOLOE',t?.visual_pending],['Фокус',data.focus?.target],['Сопровождение фокуса',data.focus_tracking],['Направленный поиск',data.focus?.directed],['Состояние фокуса',debugState(data.focus?.state),debugTone(data.focus?.state)],['Класс поиска',data.focus?.object_class],['Кандидатов',data.focus?.candidate_count],['Уведомление о потере',data.focus?.notify_loss]]);
    debugTable(target,'Текущие рамки трекера',['ID','Класс','Уверенность, %','XYXY (0–1)'],(t?.objects||[]).map(o=>[o.track_id,o.label,Math.round(o.confidence*1000)/10,o.box]));
    debugCard(target,'Sensor Fusion · последний запрос',[['Кадр',f?.frame?.sequence],['Время',f?.frame?.captured],['YOLOE',debugState(f?.yoloe?.state),debugTone(f?.yoloe?.state)],['Возраст YOLOE, сек.',f?.yoloe?.age_seconds],['Количество',debugCounts(f?.yoloe?.counts)],['Motion',debugState(f?.motion?.state),debugTone(f?.motion?.state)],['Tracking',debugState(f?.tracking?.state),debugTone(f?.tracking?.state)],['Память',debugState(f?.scene_memory?.state),debugTone(f?.scene_memory?.state)]]);
  } else if(debugTab==='memory') {
    debugCard(target,'Память сцены',[['Состояние',debugState(data.state),debugTone(data.state)],['Последнее измерение',data.last_measurement],['Возраст, сек.',data.age_seconds],['Записей',data.objects?.length],['Не показано',data.objects_omitted]],true);
    debugTable(target,'Гипотезы объектов (не личности)',['ID','Класс','Уверенность, %','Состояние','Возраст, сек.','Положение','XYXY (0–1)','Первый кадр','Последний кадр','Попадания / пропуски'],(data.objects||[]).map(o=>[o.scene_id,o.label,Math.round(o.last_confidence*1000)/10,debugCell(debugState(o.state),debugTone(o.state)),o.age_seconds,o.last_position,o.last_box,o.first_seen,o.last_seen,`${o.hits} / ${o.misses}`]));
    const l=data.last_language_observation;
    debugCard(target,'Последнее наблюдение Qwen',[['Время',l?.captured],['Состояние',debugState(l?.state),debugTone(l?.state)],['Возраст, сек.',l?.age_seconds],['Описание',l?.result?.description]],true);
  } else {
    const a=data.last_structured, r=a?.result;
    const p=data.periodic, counts=p?.stats;
    debugCard(target,'Фильтр событий · с запуска backend',[
      ['Проверено кадров',counts?.checked],['Пропущено до Qwen',counts?.skipped],
      ['Запущено анализов',counts?.submitted],['Получено отчётов',counts?.completed],
      ['Скрыто отчётов без изменений',p?.unchanged_suppressed],['Опубликовано отчётов',counts?.published],
      ['Некорректных ответов',counts?.invalid],['Ошибок сравнения кадров',counts?.comparison_errors],
      ['Сэкономлено вызовов, %',counts?.saved_percent],['Изменение яркости, %',p?.change_score]]);
    debugCard(target,'Структурированный анализ',[['Кадр',a?.frame_sequence],['Время',a?.captured],['Автоматический',a?.automatic],['Совпадение',r?.agreement,r?.agreement==null?'muted':r.agreement?'good':'warn'],['Описание',r?.description],['Неопределённость',r?.uncertainty],['Ошибка',a?.error,a?.error?'bad':'muted']],true);
    debugTable(target,'Сравнение по классам',['Класс','Qwen','YOLOE','Разница'],Object.entries(r?.differences||{}).map(([label,diff])=>[label,r.visual_counts?.[label],r.detector_counts?.[label],debugCell(diff,diff?'warn':'good')]));
  }
}
function debugReport() {
  const packet=debugView;
  return {version: document.querySelector('.version').textContent.split(' · ')[0],
    tab: debugTab, sampled_at: packet?.sampled_at??null, source_epoch: packet?.source_epoch??null,
    frozen: debugFrozen, connection_now: $('backend-health').dataset.state,
    status_poll_failed: debugUnavailable, data: packet?.[debugTab]??null};
}
function debugText() { return JSON.stringify(debugReport(),null,2); }
function updateDebugBanner() {
  const banner=$('debug-snapshot');
  const offline=debugUnavailable||$('backend-health').dataset.state!=='online';
  banner.textContent=(debugFrozen?'Заморожено':offline?'Нет связи · последние данные':'Live')+
    (debugView?' · '+new Date(debugView.sampled_at).toLocaleTimeString('ru-RU'):' · нет данных')+
    (debugFrozen&&offline?' · связь потеряна':'');
  banner.dataset.state=offline?'bad':debugFrozen?'warn':debugView?'good':'muted';
}
function updateDebugFrame(packet) {
  const stamp=packet?.testing.last_frame||'';
  if(stamp===debugFrameStamp)return;
  debugFrameStamp=stamp;
  $('last').hidden=true; $('last-placeholder').hidden=false;
  $('last-placeholder').textContent=stamp?'Загрузка кадра…':'Нет кадра';
  $('stamp').textContent=stamp;
  if(stamp) $('last').src='/api/last?captured='+encodeURIComponent(stamp);
  else $('last').removeAttribute('src');
}
function renderDebug(force=false) {
  if(!$('debug-dialog').open)return;
  updateDebugBanner();
  const key=JSON.stringify([debugTab,debugRaw,debugView?.[debugTab],debugView?.source_epoch,debugRaw?debugView?.sampled_at:null,debugUnavailable,debugFrozen,$('backend-health').dataset.state]);
  if(force||key!==debugRenderKey){
    debugRenderKey=key;
    if(debugRaw)$('debug-raw').textContent=debugText();
    else renderDebugCards(debugView);
  }
  updateDebugFrame(debugView);
}
function updateDebug(s) {
  debugLatest=structuredClone(diagnosticPacket(s)); debugUnavailable=false;
  if(!debugFrozen)debugView=debugLatest;
  renderDebug();
}
function markDebugUnavailable(){debugUnavailable=true;renderDebug();}
function selectDebugTab(tab) {
  debugTab=tab;
  for(const name of debugTabs){
    const selected=name===tab, button=$(`debug-tab-${name}`);
    button.setAttribute('aria-selected',String(selected));button.tabIndex=selected?0:-1;
    $(`debug-panel-${name}`).hidden=!selected||debugRaw;
  }
  $('debug-raw').hidden=!debugRaw;
  $('debug-body').scrollTop=0; renderDebug(true);
}
function initializeDebug() {
  $('debug-open').onclick=()=>{debugFrozen=false;debugView=debugLatest;debugRaw=false;$('debug-json').setAttribute('aria-pressed','false');$('debug-freeze').setAttribute('aria-pressed','false');$('debug-freeze').textContent='Freeze';$('debug-feedback').textContent='';$('debug-dialog').showModal();selectDebugTab('system');};
  $('debug-close').onclick=()=>$('debug-dialog').close();
  $('debug-dialog').addEventListener('close',()=>{debugFrozen=false;debugView=debugLatest;});
  for(const name of debugTabs)$(`debug-tab-${name}`).onclick=()=>selectDebugTab(name);
  $('debug-tabs').onkeydown=event=>{
    const index=debugTabs.indexOf(debugTab), key=event.key;
    if(!['ArrowLeft','ArrowRight','Home','End'].includes(key))return;
    event.preventDefault(); const next=key==='Home'?0:key==='End'?debugTabs.length-1:(index+(key==='ArrowRight'?1:-1)+debugTabs.length)%debugTabs.length;
    selectDebugTab(debugTabs[next]);$(`debug-tab-${debugTab}`).focus();
  };
  $('debug-json').onclick=()=>{debugRaw=!debugRaw;$('debug-json').setAttribute('aria-pressed',String(debugRaw));selectDebugTab(debugTab);};
  $('debug-freeze').onclick=()=>{
    if(!debugView)return;
    debugFrozen=!debugFrozen;if(!debugFrozen)debugView=debugLatest;
    $('debug-freeze').setAttribute('aria-pressed',String(debugFrozen));$('debug-freeze').textContent=debugFrozen?'Resume':'Freeze';
    $('compare-frame').disabled=debugFrozen||!currentStatus?.source_ready||!currentStatus?.model||currentStatus?.settings.model_id!=='qwen'||!currentStatus?.detector_ready||currentStatus?.busy||currentStatus?.detector_busy||!!currentStatus?.event_rule?.manual_pending;
    renderDebug(true);
  };
  $('debug-copy').onclick=async()=>{try{await navigator.clipboard.writeText(debugText());$('debug-feedback').textContent='JSON скопирован';}catch(e){$('debug-feedback').textContent='Не удалось скопировать: '+e.message;}};
  $('debug-export').onclick=()=>{
    const url=URL.createObjectURL(new Blob([debugText()],{type:'application/json'})), link=document.createElement('a');
    link.href=url;link.download=`VisionLab-debug-${debugTab}-${new Date().toISOString().replace(/[:.]/g,'-')}.json`;
    document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
    $('debug-feedback').textContent='JSON экспортирован (без кадра)';
  };
  $('debug-save').onclick=async()=>{try{await save();$('debug-feedback').textContent='Настройки применены';}catch(e){$('debug-feedback').textContent=e.message;}};
  $('last').onload=()=>{$('last').hidden=false;$('last-placeholder').hidden=true;};
  $('last').onerror=()=>{$('last').hidden=true;$('last-placeholder').hidden=false;$('last-placeholder').textContent='Кадр недоступен или уже заменён';};
}

// Launch profiles are backend-owned; browser controls only display and edit them.
let launchRevision = null, launchNames = '', launchRequest = false, launchLocked = new Map();
const launchBuiltin = new Set(['camera','detection','autonomous','command']);
function loadProfileOptions(options) {
  if(!options)return;
  $('detect-classes').value=options.schedule.request.classes.join(', ');
  $('detect-confidence').value=options.schedule.request.confidence;
  $('detect-interval').value=options.schedule.interval;
  $('motion-threshold').value=options.motion_settings.threshold;
  $('motion-area').value=options.motion_settings.min_area;
  $('motion-quiet').value=options.motion_settings.quiet_seconds;
  $('rule-motion-yolo').checked=true;
  $('rule-quiet').value=options.quiet_seconds;
  $('rule-scene-analysis').checked=options.analyze_changes;
  $('rule-scene-cooldown').value=options.analysis_cooldown;
  for(const id of ['show-boxes','show-tooltips','show-labels','show-confidence','motion-boxes']) {
    if(id in options.overlays)$(id).checked=options.overlays[id];
    else if(id==='show-boxes'||id==='motion-boxes')$(id).checked=true;
    storePreference('visionlab.'+id,$(id).checked);
  }
  for(const id of ['detect-classes','detect-confidence','detect-interval','motion-threshold','motion-area','motion-quiet'])storePreference('visionlab.'+id,$(id).value);
  for(const id of ['rule-motion-yolo','rule-scene-analysis'])storePreference('visionlab.'+id,$(id).checked);
  for(const id of ['rule-quiet','rule-scene-cooldown'])storePreference('visionlab.'+id,$(id).value);
  showDetection=true;showFocus=false;
}
function renderLaunch(s) {
  const state=s.startup;
  if(!state)return;
  const names=JSON.stringify(state.profiles);
  if(names!==launchNames) {
    const select=$('launch-profile'), previous=select.value;
    select.replaceChildren(...Object.entries(state.profiles).map(([id,name])=>new Option(name,id)));
    select.value=state.active||readPreference('visionlab.launch-profile',state.last||previous);
    if(!select.value)select.value='command' in state.profiles?'command':'autonomous';
    launchNames=names;
  }
  if(!state.active&&state.phase==='idle'&&$('launch-profile').disabled) {
    const preferred=readPreference('visionlab.launch-profile',state.last||('command' in state.profiles?'command':'autonomous'));
    if(preferred in state.profiles)$('launch-profile').value=preferred;
  }
  if(state.revision!==launchRevision) {
    launchRevision=state.revision;
    if(state.applied) {
      loadSettings(s);loadProfileOptions(state.applied);
      $('trajectory').checked=s.attention.trajectory;
      $('verify-interval').value=String(s.attention.verify_interval);
    }
  }
  const transitioning=['starting','stopping'].includes(state.phase);
  const running=!!(s.camera_active||s.model_active||s.detector_active||s.source_ready);
  const active=state.phase==='running'&&running;
  if(active&&state.active in state.profiles&&$('launch-profile').value!==state.active)$('launch-profile').value=state.active;
  $('launch-profile').disabled=transitioning||active||launchRequest;
  $('launch-start').textContent=active?'■ Стоп':'▶ Старт';
  $('launch-start').classList.toggle('active',active);
  $('launch-start').disabled=transitioning||launchRequest||cameraEditing;
  $('launch-stop').hidden=active||(!running&&!transitioning);
  $('launch-stop').disabled=launchRequest||state.phase==='stopping'||(!running&&state.phase!=='starting');
  $('launch-manage').disabled=transitioning||launchRequest;
  const label=$('launch-status');
  label.textContent=state.phase==='error'?state.error:transitioning?state.step:active?'Активен':'';
  label.title=label.textContent;label.dataset.state=state.phase;
}
function lockLaunchControls(s) {
  const transitioning=['starting','stopping'].includes(s.startup?.phase);
  if(transitioning) {
    for(const el of document.querySelectorAll('main button, main input, main select, main textarea, #debug-dialog button, #debug-dialog input, #debug-dialog select')) {
      if(!launchLocked.has(el))launchLocked.set(el,el.disabled);
      el.disabled=true;
    }
    // Debug must remain closable during a startup operation.
    $('debug-close').disabled=false;
  } else if(launchLocked.size) {
    // Restore only controls that are not recomputed on every status refresh.
    for(const [el,disabled] of launchLocked)el.disabled=disabled;
    launchLocked.clear();
    queueMicrotask(refreshAfterAction);
  }
}
async function launchAction(path,body={}) {
  if(launchRequest)return;
  launchRequest=true;
  $('launch-error').textContent='';
  try {return await api('profiles/'+path,body);}
  catch(e){$('launch-error').textContent=e.message;$('error').textContent=e.message;}
  finally{launchRequest=false;await refreshAfterAction();}
}
$('launch-profile').onchange=()=>storePreference('visionlab.launch-profile',$('launch-profile').value);
$('launch-start').onclick=()=>{
  const s=currentStatus;
  if(s?.startup?.phase==='running'&&(s.camera_active||s.model_active||s.detector_active||s.source_ready))return launchAction('stop');
  if(s?.static_image||s?.video_file){$('error').textContent='Закройте файл перед запуском профиля Live Cam';return;}
  return launchAction('start',{profile_id:$('launch-profile').value});
};
$('launch-stop').onclick=()=>launchAction('stop');
$('launch-manage').onclick=()=>{
  const state=currentStatus?.startup;if(!state)return;
  $('launch-fixed').replaceChildren(...Object.entries(state.profiles).map(([id,name])=>new Option(name,id)));
  $('launch-fixed').value=state.preference.profile_id;
  if(!$('launch-fixed').value)$('launch-fixed').value=$('launch-profile').value;
  $('launch-mode').value=state.preference.mode;
  $('launch-fixed').disabled=state.preference.mode!=='fixed';
  $('launch-delete').disabled=launchBuiltin.has($('launch-profile').value)||state.active===$('launch-profile').value;
  $('launch-save').disabled=!currentStatus.camera_active;
  $('launch-error').textContent='';$('launch-dialog').showModal();
};
$('launch-close').onclick=()=>$('launch-dialog').close();
$('launch-mode').onchange=()=>$('launch-fixed').disabled=$('launch-mode').value!=='fixed';
$('launch-preference').onclick=async()=>{
  const result=await launchAction('preference',{mode:$('launch-mode').value,profile_id:$('launch-fixed').value});
  if(result)$('launch-dialog').close();
};
$('launch-delete').onclick=async()=>{
  const result=await launchAction('delete',{profile_id:$('launch-profile').value});
  if(result)$('launch-dialog').close();
};
$('launch-save').onclick=async()=>{
  const s=currentStatus,name=$('launch-name').value.trim();
  if(!name){$('launch-error').textContent='Введите название профиля';return;}
  if(!s?.camera_active){$('launch-error').textContent='Включите Live Cam';return;}
  const rule=s.event_rule||{};
  const options={language:!!s.model_active,detector:rule.enabled?'event':s.detector_auto?'continuous':s.detector_active?'ready':'off',
    motion:!!s.motion?.enabled,tracking:s.multi_tracking_enabled!==false,periodic:!!s.auto,
    schedule:{request:{classes:$('detect-classes').value.split(',').map(x=>x.trim()).filter(Boolean),confidence:Number($('detect-confidence').value)},interval:Number($('detect-interval').value)},
    motion_settings:{threshold:Number($('motion-threshold').value),min_area:Number($('motion-area').value),quiet_seconds:Number($('motion-quiet').value)},
    quiet_seconds:Number($('rule-quiet').value),analyze_changes:!!rule.enabled&&$('rule-scene-analysis').checked,analysis_cooldown:Number($('rule-scene-cooldown').value),
    overlays:Object.fromEntries(['show-boxes','show-tooltips','show-labels','show-confidence','motion-boxes'].map(id=>[id,$(id).checked]))};
  const result=await launchAction('save',{name,settings:{...s.settings,...settingsBody()},options,attention:{trajectory:$('trajectory').checked,verify_interval:Number($('verify-interval').value)}});
  if(result){storePreference('visionlab.launch-profile',result.profile_id);$('launch-dialog').close();}
};

initializeDebug();initializePanels();initializeSettingsPanels();refresh();setInterval(refresh,1000);setInterval(pollPlayer,200);checkBackend();setInterval(checkBackend,1000);
