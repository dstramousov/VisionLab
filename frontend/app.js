'use strict';
const $ = id => document.getElementById(id);
let photoRevision=Date.now(), photoName="", photoUploading=false;
let initialized = false, lastStamp = '', previousEvents = '', polling = false;
async function api(path, body) {
  const res = await fetch('/api/'+path, body === undefined ? {cache:'no-store'} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if (!res.ok) { const data = await res.json().catch(()=>({})); throw Error(typeof data.detail === 'string' ? data.detail : `HTTP ${res.status}`); }
  return res.json();
}
function actionButton(id, active, on, off, a, b) {
  const el=$(id); el.textContent=active?off:on; el.dataset.action=active?b:a; el.classList.toggle('active',active);
}
function loadSettings(s) {
  $('model_id').replaceChildren(...s.models.map(m=>{const o=new Option(m.name+(m.supported?(m.installed?'':' — нет весов'):' — позже'),m.id);o.disabled=!m.supported||!m.installed;return o;}));
  $('model_id').value=s.settings.model_id;
  $('camera').replaceChildren(...[...new Set([s.settings.camera,...s.devices])].map(v=>new Option(v,v)));
  $('camera').value=s.settings.camera; $('resolution').value=`${s.settings.width}x${s.settings.height}`;
  for(const k of ['fps','interval','prompt','max_tokens','temperature','change_threshold','repeat_penalty','repeat_last_n']) $(k).value=s.settings[k];
  for(const k of ['save_observations','save_frames','changes_only','mirror','vertical_flip']) $(k).checked=s.settings[k];
}
async function save() {
  const [width,height]=$('resolution').value.split('x').map(Number);
  await api('settings',{model_id:$('model_id').value,camera:$('camera').value,width,height,fps:Number($('fps').value),interval:Number($('interval').value),prompt:$('prompt').value,save_observations:$('save_observations').checked,save_frames:$('save_frames').checked,changes_only:$('changes_only').checked,change_threshold:Number($('change_threshold').value),max_tokens:Number($('max_tokens').value),temperature:Number($('temperature').value),repeat_penalty:Number($('repeat_penalty').value),repeat_last_n:Number($('repeat_last_n').value),mirror:$('mirror').checked,vertical_flip:$('vertical_flip').checked});
}
// Panel preference is browser-local; neither switch changes the backend session.
const panelStorageKey = 'visionlab.right-panel';
let expandedPanel = 'chat';
let unreadObservations = 0;
let previousObservations = null;
let expandedChatScroll = null;

function updateUnreadBadge() {
  const badge = $('observations-unread');
  badge.hidden = unreadObservations === 0;
  badge.textContent = unreadObservations > 99 ? '99+' : String(unreadObservations);
  badge.setAttribute('aria-label', `Новых наблюдений: ${unreadObservations}`);
}

function selectPanel(panel, persist = true) {
  if (panel !== 'chat' && panel !== 'events') return;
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
  $('events-toggle').setAttribute('aria-expanded', String(panel === 'events'));
  $('chat-toggle').setAttribute('aria-expanded', String(panel === 'chat'));
  $('events').hidden = panel !== 'events';
  if (panel === 'events') {
    unreadObservations = 0;
    $('events').scrollTop = $('events').scrollHeight;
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
  selectPanel(saved === 'events' ? 'events' : 'chat', false);
  $('events-toggle').onclick = () => selectPanel('events');
  $('chat-toggle').onclick = () => selectPanel('chat');
}

// Settings sections are independent; keep unsaved controls mounted.
const settingsPanelKey = 'visionlab.settings-panels';
const settingsPanels = ['source', 'analysis', 'model', 'instruction'];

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
  const valid = Array.isArray(saved) && saved.every(key => settingsPanels.includes(key));
  setSettingsPanels(valid ? saved : ['source'], false);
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

function messageBubble(role, text, pending = false) {
  const bubble = document.createElement('div');
  bubble.className = `message message-${role}`;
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
  name.textContent = role === 'user' ? 'Вы' : 'Модель';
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
  body.textContent = text || (pending ? 'Анализируется…' : '');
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
  stamp.textContent = `${e.captured} · ${e.seconds} сек.`;
  if (e.model_id) stamp.textContent += ' · ' + e.model_id +
    (e.tokens_per_second == null ? '' : ' · ' + Number(e.tokens_per_second).toFixed(1) + ' ток/с');
  return stamp;
}

function countObservations(events) {
  // Count completed entries only; streaming updates are not additional observations.
  const current = new Map();
  for (const event of events) {
    if (event.kind === 'question' || event.pending) continue;
    const key = JSON.stringify(event);
    current.set(key, (current.get(key) || 0) + 1);
  }
  if (current.size === 0) unreadObservations = 0;
  if (previousObservations !== null && expandedPanel !== 'events') {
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
    return `Вы: ${e.question || ''}\nМодель${meta ? ' [' + meta + ']' : ''}: ${e.answer || ''}`;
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
function renderEvents(events, force = false) {
  if (clearingDialogue && !force) return;
  dialogueEvents = events.filter(e => e.kind === 'question');
  updateChatTools();
  const key = JSON.stringify(events);
  if (key === previousEvents) return;
  previousEvents = key;
  countObservations(events);
  for (const id of ['events', 'chat']) {
    const pane = $(id);
    const items = events.filter(e => id === 'chat' ? e.kind === 'question' : e.kind !== 'question');
    const feedKey = JSON.stringify(items);
    if (renderedFeeds.get(id) === feedKey) continue;
    renderedFeeds.set(id, feedKey);
    const opened = new Set([...pane.querySelectorAll('details[open]')].map(d => d.dataset.key));
    const follow = pane.scrollHeight - pane.scrollTop - pane.clientHeight < (id === 'chat' ? 4 : 40);
    const oldScroll = pane.scrollTop;
    const entries = items.map((e, index) => {
      const card = document.createElement('article');
      card.className = 'entry';
      const reasoningKey = `${index}:${e.captured}:${e.kind}`;
      if (id === 'chat') {
        card.classList.add('chat-exchange');
        const question = messageBubble('user', e.question || '');
        const answer = messageBubble('model', e.answer || '', e.pending);
        const stamp = eventStamp(e);
        answer.insertBefore(stamp, answer.lastElementChild);
        appendReasoning(answer, e, reasoningKey, opened);
        card.append(question, answer);
      } else {
        card.append(eventStamp(e));
        appendReasoning(card, e, reasoningKey, opened);
        const answer = document.createElement('div');
        answer.textContent = e.answer || (e.pending ? 'Анализируется…' : '');
        card.append(answer);
      }
      return card;
    });
    pane.replaceChildren(...entries);
    pane.scrollTop = follow ? pane.scrollHeight : oldScroll;
  }
}
let focusKey = '', showFocus = false, viewRevision = 0;
function renderFocus(s) {
  const f = s.focus;
  const key = f ? `${f.captured}:${f.state}:${JSON.stringify(f.box)}:${f.refinement}` : '';
  if (key !== focusKey) {
    focusKey = key;
    if (f && f.state === 'found') showFocus = true;
    if (s.tracking) showFocus = false;
    if (!f) showFocus = false;
    if (f && (!s.tracking || showFocus)) $('focus-image').src = '/api/focus/frame?t=' + Date.now();
    else $('focus-image').removeAttribute('src');
  }
  if (s.view_revision !== viewRevision) {
    viewRevision = s.view_revision;
    showFocus = s.requested_view === 'search' && !!f;
    if(showFocus) $('focus-image').src='/api/focus/frame?t='+Date.now();
  }
  const states = {searching:'поиск…',found:'рамка получена (проверьте)',missing:'не найден',invalid:'некорректный ответ',error:'ошибка',limit:'лимит генерации',initializing:'инициализация трекера',tracking:'отслеживается',lost:'потерян — повторный поиск'};
  $('focus-status').textContent = f ? `${f.target} · ${states[f.state]} · ${f.live_box ? ' · px: '+f.live_box.join(', ') : ''}${s.tracking ? ' · потери: '+s.losses+' · повторы: '+s.retries : ''}` : 'Фокус не задан';
  $('focus-view').disabled = !f;
  $('focus-clear').disabled = !f;
  $('emergency-clear').disabled = !f && !s.auto && !s.busy;
  $('trajectory').checked=s.attention.trajectory;
  if (![...$('verify-interval').options].some(o=>Number(o.value)===s.attention.verify_interval)) $('verify-interval').add(new Option(s.attention.verify_interval+' сек.',s.attention.verify_interval));
  $('verify-interval').value=String(s.attention.verify_interval);
  $('find').disabled = !s.source_ready || !s.model || s.busy || s.auto || !s.models.find(m=>m.id===s.settings.model_id)?.grounding;
  $('track').disabled = $('find').disabled || !s.camera;
  $('refine').disabled = $('find').disabled || s.tracking || !f?.box;
  if (f?.refinement) $('focus-status').textContent += ' · уточнение: '+(states[f.refinement] || f.refinement);
  if (s.tracking) $('focus-status').textContent += ' · проверок: '+s.verifications+(f?.verification?' · '+f.verification:'');
  $('track').classList.toggle('active',s.tracking);
  $('focus-view').textContent = showFocus ? 'Живое видео' : 'Кадр поиска';
  $('focus-image').hidden = !showFocus || !f;
  $('video').hidden = showFocus && !!f;
  if (showFocus && f) $('live').textContent = 'КАДР ПОИСКА';
}
async function refresh() {
  if(polling)return; polling=true;
  const revision = dialogueRevision;
  try {
    const s=await api('status'); if(!initialized){loadSettings(s);$('trajectory').checked=s.attention.trajectory;$('verify-interval').value=String(s.attention.verify_interval);initialized=true;}
    actionButton('cam',s.camera_active,'Включить камеру','Выключить камеру','camera-on','camera-off');
    actionButton('model',s.model_active,'Включить модель','Выключить модель','model-on','model-off');
    actionButton('auto',s.auto,'Начать анализ','Остановить анализ','auto-on','auto-off');
    dialogueBusy = s.busy;
    updateChatTools();
    $('observations-live').hidden = !s.auto;
    $('auto').disabled=!s.auto&&(!s.camera||!s.model||s.tracking||s.settings.model_id==='yoloe'); $('snapshot').disabled=!s.source_ready||!s.model||s.busy||s.settings.model_id==='yoloe';
    $('question').querySelector('button').disabled=!s.source_ready||!s.model||s.busy||s.settings.model_id==='yoloe';
    $('live').textContent=s.static_image?'ФОТО':s.camera?'LIVE':'OFF';$('placeholder').hidden=s.source_ready;
    const source=s.static_image?'/api/image?v='+photoRevision:s.camera?'/api/stream':'';
    if(source && $('video').getAttribute('src')!==source) $('video').src=source;
    if(!source)$('video').removeAttribute('src');
    $('model_id').disabled=s.model_active||s.busy;
    $('photo').disabled=$('photo-pick').disabled=s.camera_active||s.busy||photoUploading;
    if(!s.static_image && !photoUploading) photoName='';
    $('photo-name').textContent=s.static_image?(photoName||'Фотография загружена'):'Фотография не загружена';
    $('source-title').textContent=s.static_image?'Тестовая фотография':'Живое изображение';
    const spec=s.models.find(m=>m.id===$('model_id').value);
    const detectorMode=s.settings.model_id==='yoloe';
    $('model-info').textContent=spec?`${spec.engine} · ${detectorMode?'детекция / подсчёт':(spec.grounding?'поиск экспериментальный':'описание / вопросы')+' · контекст '+spec.context}`:'';
    for(const id of ['max_tokens','temperature','repeat_penalty','repeat_last_n','prompt']) $(id).disabled=detectorMode;
    $('detector').hidden=!detectorMode;
    $('detect-run').disabled=!detectorMode||!s.source_ready||!s.model||s.busy;
    $('detect-clear').disabled=!s.detection;
    $('detect-result').textContent=s.detection?Object.entries(s.detection.counts).map(([label,n])=>`${label}: ${n}`).join(' · ')+` | ${s.detection.seconds} сек. · ${s.detection.device}`:s.busy&&detectorMode?'Детекция…':'';
    if(s.last_time&&s.last_time!==lastStamp){lastStamp=s.last_time;$('last').src='/api/last?t='+Date.now();$('stamp').textContent=s.last_time;$('last-placeholder').hidden=true;}
    $('status').textContent=`Источник: ${s.static_image?'фото':s.camera?'камера':'выключен'}\nМодель: ${s.model?'готова':s.model_active?'загрузка…':'выключена'}\nАвтоанализ: ${s.auto?'включён':'выключен'}\nЗапрос: ${s.busy?`выполняется (${s.elapsed} сек.)`:'ожидание'}\nПоследний анализ: ${s.duration} сек.\nРазница кадров: ${s.change_score}%`;
    $('metrics').textContent=`FPS: ${s.fps}   ·   RAM свободно: ${s.ram} GiB   ·   VRAM занято / всего: ${s.gpu} MiB   ·   Анализ: ${s.busy?s.elapsed:s.duration} сек. · ток/с: ${s.tokens_per_second == null?'—':Number(s.tokens_per_second).toFixed(1)}`;
    if(s.error)$('error').textContent=s.error;
    renderFocus(s);
    const detection=s.detection;
    $('detection-image').hidden=!detection;
    if(detection){
      const url='/api/detect/frame?r='+detection.revision;
      if($('detection-image').getAttribute('src')!==url) $('detection-image').src=url;
      $('video').hidden=true; $('focus-image').hidden=true; $('live').textContent='КАДР ДЕТЕКЦИИ';
    }else $('detection-image').removeAttribute('src');
    const events = await api('events');
    if (revision === dialogueRevision) renderEvents(events);
  }catch(e){$('error').textContent=e.message;}finally{polling=false;}
}
for(const id of ['cam','model','auto','snapshot']) $(id).onclick=async()=>{try{$('error').textContent='';if(['camera-on','model-on','auto-on','snapshot'].includes($(id).dataset.action))await save();await api('control/'+$(id).dataset.action,{});await refresh();}catch(e){$('error').textContent=e.message;}};
$('save').onclick=async()=>{try{await save();$('error').textContent='Настройки применены';}catch(e){$('error').textContent=e.message;}};
$('question').onsubmit=async e=>{
  e.preventDefault();
  const text = $('text').value.trim();
  if (!text || clearingDialogue || $('question').querySelector('button').disabled) return;
  followNewQuestion();
  try {
    await save();
    await api('question', {text});
    $('text').value = '';
    await refresh();
  } catch(e) { $('error').textContent = e.message; }
};
for (const id of ['mirror','vertical_flip']) $(id).onchange=async()=>{try{await save();await refresh();}catch(e){$('error').textContent=e.message;}};
$('find').onclick=async()=>{try{const text=$('target').value.trim();if(!text)throw Error('Введите название объекта');await save();await api('focus',{text});await refresh();}catch(e){$('error').textContent=e.message;}};
$('track').onclick=async()=>{try{const text=$('target').value.trim();if(!text)throw Error('Введите название объекта');await save();await api('track',{text});showFocus=false;await refresh();}catch(e){$('error').textContent=e.message;}};
$('emergency-clear').onclick=async()=>{try{await api('control/auto-off',{});await api('focus/clear',{});await refresh();}catch(e){$('error').textContent=e.message;}};
$('focus-clear').onclick=async()=>{try{await api('focus/clear',{});await refresh();}catch(e){$('error').textContent=e.message;}};
$('focus-view').onclick=()=>{showFocus=!showFocus;if(showFocus)$('focus-image').src='/api/focus/frame?t='+Date.now();refresh();};
$('refine').onclick=async()=>{try{await api('focus/refine',{});await refresh();}catch(e){$('error').textContent=e.message;}};
for(const id of ['trajectory','verify-interval']) $(id).onchange=async()=>{try{await api('attention/settings',{trajectory:$('trajectory').checked,verify_interval:Number($('verify-interval').value)});await refresh();}catch(e){$('error').textContent=e.message;}};
$('help').onclick=()=>$('manual').showModal();initializePanels();initializeSettingsPanels();refresh();setInterval(refresh,1000);

$('text').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!$('question').querySelector('button').disabled)$('question').requestSubmit();}});

$('photo-pick').onclick=()=>$('photo').click();
$('photo').onchange=async()=>{try{const file=$('photo').files[0];if(!file)return;photoUploading=true;$('photo-pick').disabled=true;$('error').textContent='';const res=await fetch('/api/image',{method:'POST',body:file});if(!res.ok){const data=await res.json();throw Error(data.detail||res.status);}photoName=file.name;photoRevision=Date.now();showFocus=false;await refresh();}catch(e){$('error').textContent=e.message;}finally{photoUploading=false;$('photo').value='';await refresh();}};
$('model_id').onchange=async()=>{try{await save();loadSettings(await api('status'));await refresh();}catch(e){$('error').textContent=e.message;initialized=false;await refresh();}};

$('detect-run').onclick=async()=>{try{
  const classes=$('detect-classes').value.split(',').map(s=>s.trim()).filter(Boolean);
  if(!classes.length)throw Error('Укажите хотя бы один класс');
  $('error').textContent='';
  await api('detect',{classes,confidence:Number($('detect-confidence').value)});
  await refresh();
}catch(e){$('error').textContent=e.message;}};
$('detect-clear').onclick=async()=>{try{await api('detect/clear',{});await refresh();}catch(e){$('error').textContent=e.message;}};
