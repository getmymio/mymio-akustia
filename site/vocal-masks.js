import { t } from './locale.js';

const api = '/api/akustia';
const maskLimit = 100;
const playable = /^(?:singer-(?:0[1-9]|1[0-2])|singers-shared)\.wav$/;
const actions = ['keep', 'mute', 'move'];
const colors = { keep: '#5dd6b6', mute: '#ff9f89', move: '#91abff' };
const timeValue = value => Number(value.toFixed(6));
const clamp = (number, max) => Math.min(max, Math.max(0, number));

export function editableVocalStems(job) {
  if (job?.kind !== 'split' || job.status !== 'completed' || !Array.isArray(job.artifacts)) return [];
  return job.artifacts.filter(track => typeof track?.name === 'string' && playable.test(track.name));
}

export function vocalMaskRevision(job, parent) {
  if (!parent?.id || parent.id !== job?.assignment?.source_job) return null;
  const stems = new Set(editableVocalStems(parent).map(track => track.name));
  if (!stems.size) return null;
  const assignment = job.assignment;
  const masks = assignment.vocal_mask_requests ?? assignment.vocal_masks?.map(mask => {
    if (mask.action !== 'move' || stems.has(mask.target)) return mask;
    const label = assignment.mask_tracks?.[mask.target];
    return label ? { ...mask, target: 'new:' + label } : null;
  });
  if (!masks?.length || masks.some(mask => !mask || !stems.has(mask.source) ||
      (mask.action === 'move' && !stems.has(mask.target) && !mask.target?.startsWith('new:')))) return null;
  return { job: parent, masks };
}

export function maskDraft({ source, action, start, end, target, name }, duration, existing, editing = -1) {
  if (!Number.isFinite(duration) || !Number.isFinite(start) || !Number.isFinite(end) ||
      start < 0 || end > duration + .000001 || end <= start) return { error: 'mask.invalidRange' };
  const range = { source, action, start: timeValue(start), end: timeValue(Math.min(end, duration)) };
  if (range.end <= range.start) return { error: 'mask.invalidRange' };
  if (!playable.test(source) || !actions.includes(action)) return { error: 'mask.chooseStem' };
  if (action === 'move') {
    if (target === 'new') {
      const label = typeof name === 'string' ? name.trim().replace(/\s+/gu, ' ').normalize('NFC') : '';
      if (!label || [...label].length > 48 || /\p{C}/u.test(label)) return { error: 'mask.chooseName' };
      const duplicate = existing.find(mask => mask.target?.startsWith('new:') &&
        mask.target.slice(4).toLowerCase() === label.toLowerCase());
      range.target = duplicate?.target ?? 'new:' + label;
    } else if (typeof target === 'string' && target !== source &&
        (playable.test(target) || target.startsWith('new:'))) range.target = target;
    else return { error: 'mask.chooseTarget' };
  }
  if (existing.some((mask, index) => index !== editing && mask.source === source &&
      range.start < mask.end && range.end > mask.start)) return { error: 'mask.overlap' };
  if (editing < 0 && existing.length >= maskLimit) return { error: 'mask.limit' };
  return { mask: range };
}

function element(name, content, className) {
  const node = document.createElement(name);
  if (content) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function rowButton(label, handler) {
  const node = element('button', label, 'text-button');
  node.type = 'button';
  node.addEventListener('click', handler);
  return node;
}

function clock(seconds) {
  const milliseconds = Math.round(seconds * 1000);
  const minute = Math.floor(milliseconds / 60000);
  const second = Math.floor(milliseconds / 1000) % 60;
  const fraction = milliseconds % 1000;
  return `${minute}:${String(second).padStart(2, '0')}.${String(fraction).padStart(3, '0')}`;
}

export function bindVocalMasks({ request, available, onQueued, localizeRequestError, artifactLabel }) {
  const get = id => document.getElementById(id ? `vocal-masks-${id}` : 'vocal-masks');
  const dialog = get();
  const audio = get('audio');
  const canvas = get('waveform');
  const context = canvas.getContext('2d');
  const seek = get('seek');
  const stem = get('stem');
  const start = get('start');
  const end = get('end');
  const action = get('action');
  const target = get('target');
  const name = get('new-name');
  const version = get('version');
  const add = get('add');
  const apply = get('apply');
  const play = get('play');
  const playRange = get('play-range');
  const savedDrafts = new Map();
  const waveformCache = new Map();
  let job, track, drag, waveRequest;
  let editingContext, mode, draftKey;
  let tracks = [];
  let masks = [];
  let editing = -1;
  let duration = 0;
  let peaks = [];
  let rangeStop = null;
  let busy = false;
  let submitted = false;
  let restoreSelection = false;
  let frame;

  const trackName = id => job?.assignment?.mask_tracks?.[id] || artifactLabel?.(id) ||
    tracks.find(candidate => candidate.name === id)?.label || id;
  const targetName = id => id.startsWith('new:') ? id.slice(4) : trackName(id);
  const endpoint = (kind, name) => `/jobs/${encodeURIComponent(job.id)}/${kind}/${encodeURIComponent(name)}`;
  const selection = () => [start.valueAsNumber, end.valueAsNumber];
  const inRange = ([a, b]) => duration > 0 && Number.isFinite(a) && Number.isFinite(b) &&
    a >= 0 && b <= duration + .000001 && b > a;

  function setNotice(id, message, error = false) {
    const status = get(id);
    status.hidden = !message;
    status.textContent = message;
    status.classList.toggle('error', error);
  }

  function draw() {
    if (!dialog.open || !context) return;
    const width = Math.round(canvas.clientWidth);
    const height = Math.round(canvas.clientHeight);
    if (!width || !height) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const half = height / 2;
    if (duration > 0) {
      const pixel = seconds => width * clamp(seconds, duration) / duration;
      context.globalAlpha = .19;
      for (const mask of masks.filter(item => item.source === track?.name)) {
        const left = pixel(mask.start);
        context.fillStyle = colors[mask.action];
        context.fillRect(left, 0, Math.max(1, pixel(mask.end) - left), height);
      }
      const current = selection();
      if (inRange(current)) {
        const left = pixel(current[0]);
        context.globalAlpha = .12;
        context.fillStyle = '#e4ebfb';
        context.fillRect(left, 0, Math.max(1, pixel(current[1]) - left), height);
      }
      context.globalAlpha = 1;
    }
    context.strokeStyle = '#adb9d3';
    context.globalAlpha = .85;
    context.beginPath();
    for (let i = 0; i < peaks.length; i++) {
      const pair = peaks[i];
      if (!Array.isArray(pair) || !Number.isFinite(pair[0]) || !Number.isFinite(pair[1])) continue;
      const x = i / Math.max(1, peaks.length - 1) * width;
      context.moveTo(x, half - Math.max(-1, Math.min(1, pair[0])) * half * .92);
      context.lineTo(x, half - Math.max(-1, Math.min(1, pair[1])) * half * .92);
    }
    if (!peaks.length) {
      context.moveTo(0, half);
      context.lineTo(width, half);
    }
    context.stroke();
    context.globalAlpha = 1;
    if (duration > 0) {
      context.fillStyle = '#f5f7ff';
      context.fillRect(clamp(audio.currentTime / duration, 1) * (width - 1), 0, 1, height);
    }
  }

  function refreshControls() {
    const validSelection = inRange(selection());
    const ready = audio.readyState >= 1 && duration > 0;
    stem.disabled = busy;
    start.disabled = end.disabled = action.disabled = !duration || busy;
    target.disabled = name.disabled = busy;
    version.disabled = busy;
    get('add-mode').disabled = busy || !editableVocalStems(editingContext?.job).length;
    get('revise-mode').disabled = busy;
    get('source').hidden = mode !== 'revise' || masks.length > 0;
    get('source').disabled = busy;
    add.disabled = busy || !duration;
    apply.disabled = busy || !masks.length || editing >= 0;
    play.disabled = seek.disabled = busy || !ready;
    playRange.disabled = busy || !ready || (!validSelection && audio.paused);
    get('target-fields').hidden = action.value !== 'move';
    get('new-field').hidden = target.value !== 'new';
    get('cancel-edit').hidden = editing < 0;
    add.textContent = t(editing < 0 ? 'mask.add' : 'mask.update');
    add.dataset.i18n = editing < 0 ? 'mask.add' : 'mask.update';
    const active = !audio.paused;
    play.textContent = t(active && rangeStop == null ? 'mask.pause' : 'mask.playStem');
    playRange.textContent = t(active && rangeStop != null ? 'mask.pause' : 'mask.playRange');
    play.setAttribute('aria-pressed', String(active && rangeStop == null));
    playRange.setAttribute('aria-pressed', String(active && rangeStop != null));
    get('action-help').textContent = t(`mask.${action.value}Help`);
  }

  function updateTargets(selected = target.value) {
    const planned = [...new Set(masks.map(mask => mask.target).filter(key => key?.startsWith('new:')))];
    target.replaceChildren(...tracks.filter(item => item.name !== track?.name)
      .map(item => new Option(trackName(item.name), item.name)),
    ...planned.map(id => new Option(targetName(id), id)), new Option(t('mask.newStem'), 'new'));
    if ([...target.options].some(option => option.value === selected)) target.value = selected;
  }

  function setSelection(from, until) {
    start.value = duration ? timeValue(clamp(from, duration)) : '';
    end.value = duration ? timeValue(clamp(until, duration)) : '';
    refreshControls();
    draw();
  }

  function updateDuration(seconds) {
    if (!(seconds > 0) || !Number.isFinite(seconds)) return;
    duration = seconds;
    seek.max = String(duration);
    start.max = end.max = String(timeValue(duration));
    if (!restoreSelection && !Number.isFinite(end.valueAsNumber)) setSelection(0, Math.min(2, duration));
    refreshControls();
    updatePlayback();
  }

  function updatePlayback() {
    if (rangeStop != null && !audio.paused && audio.currentTime >= rangeStop) {
      const endOfRange = rangeStop;
      rangeStop = null;
      audio.pause();
      audio.currentTime = endOfRange;
    }
    if (!seek.matches(':active')) seek.value = String(clamp(audio.currentTime, duration));
    get('clock').textContent = duration ? `${clock(audio.currentTime)} / ${clock(duration)}` : '';
    draw();
  }

  async function loadWaveform() {
    waveRequest?.abort();
    const path = endpoint('waveform', track.name);
    const controller = new AbortController();
    waveRequest = controller;
    peaks = [];
    draw();
    setNotice('waveform-status', t('resultsWorkspace.loadingWaveform'));
    try {
      const wave = waveformCache.get(path) || await request(path, { signal: controller.signal });
      if (controller.signal.aborted) return;
      if (!Array.isArray(wave.peaks) || !wave.peaks.length || !Number.isFinite(wave.duration)) throw new Error();
      if (waveformCache.size >= 24) waveformCache.delete(waveformCache.keys().next().value);
      waveformCache.set(path, wave);
      setNotice('waveform-status', '');
      peaks = wave.peaks;
      updateDuration(wave.duration);
    } catch {
      if (!controller.signal.aborted) setNotice('waveform-status', t('resultsWorkspace.waveformUnavailable'));
    }
  }

  function chooseStem(id, range) {
    const next = tracks.find(item => item.name === id);
    if (!next) return;
    if (track !== next) {
      audio.pause();
      rangeStop = null;
      track = next;
      restoreSelection = false;
      stem.value = id;
      const info = track.audio_format;
      duration = info?.frames > 0 && info.sample_rate > 0 ? info.frames / info.sample_rate : 0;
      seek.value = '0';
      start.value = range && Number.isFinite(range.start) ? timeValue(range.start) : '';
      end.value = range && Number.isFinite(range.end) ? timeValue(range.end) : '';
      audio.src = api + endpoint('assets', track.name);
      void loadWaveform();
      if (duration) updateDuration(duration);
      else refreshControls();
    } else if (range && Number.isFinite(range.start) && Number.isFinite(range.end)) {
      setSelection(range.start, range.end);
    }
    updateTargets();
  }

  function saveDraft() {
    if (savedDrafts.size >= 20 && !savedDrafts.has(draftKey)) savedDrafts.delete(savedDrafts.keys().next().value);
    if (!track) return;
    savedDrafts.set(draftKey, { masks: [...masks], version: version.value,
      editor: { stem: track.name, start: start.value, end: end.value, action: action.value,
        target: target.value, name: name.value, editing } });
  }

  function renderPlan() {
    get('empty').hidden = Boolean(masks.length);
    get('list').replaceChildren(...masks.map((mask, index) => {
      const row = element('li');
      if (index === editing) row.setAttribute('aria-current', 'true');
      const text = element('div', '', 'vocal-mask-row-text');
      const operation = mask.action === 'move' ? t('mask.movingTo', { target: targetName(mask.target) }) : t(`mask.${mask.action}`);
      const title = element('strong', operation);
      title.style.color = colors[mask.action];
      text.append(title, element('span', `${trackName(mask.source)} · ${clock(mask.start)} – ${clock(mask.end)}`));
      const edit = rowButton(t('mask.edit'), () => {
        editing = index;
        chooseStem(mask.source, mask);
        action.value = mask.action;
        updateTargets(mask.target);
        name.value = '';
        setNotice('form-error', '');
        renderPlan();
        start.focus();
      });
      const remove = rowButton(t('mask.remove'), () => {
        masks.splice(index, 1);
        if (editing === index) editing = -1;
        else if (editing > index) editing--;
        saveDraft();
        updateTargets();
        renderPlan();
        (get('list').children[index]?.querySelector('button') || add).focus();
      });
      edit.disabled = remove.disabled = busy;
      edit.setAttribute('aria-label', t('mask.editRegion', { source: trackName(mask.source), time: clock(mask.start) }));
      remove.setAttribute('aria-label', t('mask.removeRegion', { source: trackName(mask.source), time: clock(mask.start) }));
      row.append(text, edit, remove);
      return row;
    }));
    refreshControls();
    draw();
  }

  function startPlayback(range = false) {
    if (audio.readyState < 1) return;
    if (!audio.paused && range === (rangeStop != null)) {
      audio.pause();
      rangeStop = null;
      return;
    }
    if (range) {
      const selected = selection();
      if (!inRange(selected)) return;
      audio.currentTime = selected[0];
      rangeStop = Math.min(duration, selected[1]);
    } else {
      rangeStop = null;
      if (audio.ended) audio.currentTime = 0;
    }
    refreshControls();
    const activeTrack = track;
    void audio.play().catch(error => {
      if (error.name !== 'AbortError' && dialog.open && activeTrack === track) {
        setNotice('waveform-status', t('results.playError'), true);
      }
    });
  }

  function animate() {
    updatePlayback();
    if (!audio.paused && dialog.open) frame = requestAnimationFrame(animate);
  }

  audio.addEventListener('loadedmetadata', () => updateDuration(audio.duration));
  audio.addEventListener('timeupdate', updatePlayback);
  audio.addEventListener('play', () => {
    refreshControls();
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(animate);
  });
  audio.addEventListener('pause', () => {
    refreshControls();
    cancelAnimationFrame(frame);
    updatePlayback();
  });
  audio.addEventListener('error', () => {
    if (dialog.open) {
      refreshControls();
      setNotice('waveform-status', t('results.playError'), true);
    }
  });
  seek.addEventListener('input', () => {
    if (audio.readyState >= 1) audio.currentTime = seek.valueAsNumber;
  });
  play.addEventListener('click', () => startPlayback());
  playRange.addEventListener('click', () => startPlayback(true));
  new ResizeObserver(draw).observe(canvas);

  const pointerTime = event => clamp((event.clientX - canvas.getBoundingClientRect().left) / canvas.clientWidth, 1) * duration;
  canvas.addEventListener('pointerdown', event => {
    if (!duration || busy || drag || event.button !== 0) return;
    drag = { id: event.pointerId, time: pointerTime(event), x: event.clientX };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (drag?.id !== event.pointerId || Math.abs(drag.x - event.clientX) < 4) return;
    const time = pointerTime(event);
    setSelection(Math.min(drag.time, time), Math.max(drag.time, time));
  });
  canvas.addEventListener('pointerup', event => {
    if (drag?.id !== event.pointerId) return;
    if (Math.abs(drag.x - event.clientX) < 4) {
      if (audio.readyState >= 1) audio.currentTime = pointerTime(event);
    } else {
      const time = pointerTime(event);
      setSelection(Math.min(drag.time, time), Math.max(drag.time, time));
    }
    drag = null;
  });
  for (const event of ['pointercancel', 'lostpointercapture']) canvas.addEventListener(event, () => { drag = null; });

  stem.addEventListener('change', () => {
    const [from, until] = selection();
    editing = -1;
    chooseStem(stem.value, { start: from, end: until });
    setNotice('form-error', '');
    renderPlan();
  });
  for (const field of [start, end, action, target, name]) field.addEventListener('input', () => {
    setNotice('form-error', '');
    refreshControls();
    draw();
  });
  version.addEventListener('input', saveDraft);
  get('cancel-edit').addEventListener('click', () => {
    editing = -1;
    setNotice('form-error', '');
    renderPlan();
    add.focus();
  });
  get('editor').addEventListener('submit', event => {
    event.preventDefault();
    if (busy || !track) return;
    const [from, until] = selection();
    const draft = maskDraft({ source: track.name, action: action.value, start: from, end: until,
      target: target.value, name: name.value }, duration, masks, editing);
    if (draft.error) return setNotice('form-error', t(draft.error), true);
    if (editing >= 0) masks[editing] = draft.mask;
    else masks.push(draft.mask);
    editing = -1;
    saveDraft();
    updateTargets(draft.mask.target);
    name.value = '';
    setNotice('form-error', '');
    renderPlan();
  });
  get('close').addEventListener('click', () => { if (!busy) dialog.close(); });
  dialog.addEventListener('cancel', event => { if (busy) event.preventDefault(); });
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    if (!submitted) saveDraft();
    waveRequest?.abort();
    audio.pause();
    audio.removeAttribute('src');
    audio.load();
  });
  apply.addEventListener('click', async () => {
    if (apply.disabled || !job) return;
    busy = true;
    audio.pause();
    get('close').disabled = true;
    setNotice('submit-status', t('mask.applying'));
    renderPlan();
    try {
      const body = { masks };
      if (version.value.trim()) body.version_name = version.value.trim();
      const queued = await request(`/jobs/${encodeURIComponent(job.id)}/vocal-masks`, { method: 'POST', body });
      submitted = true;
      savedDrafts.delete(draftKey);
      dialog.close();
      await onQueued?.(queued);
    } catch (error) {
      setNotice('submit-status', localizeRequestError(error), true);
    } finally {
      get('close').disabled = busy = false;
      renderPlan();
    }
  });

  function activate(next) {
    const { job: current, revision, candidate, range } = editingContext;
    job = next === 'revise' ? revision.job : current;
    tracks = editableVocalStems(job);
    mode = next;
    draftKey = mode === 'revise' ? current.id + ':revise' : current.id;
    const draft = savedDrafts.get(draftKey);
    masks = [...(draft?.masks ?? (mode === 'revise' ? revision.masks : []))];
    version.value = draft?.version || '';
    editing = -1;
    track = null;
    action.value = 'keep';
    name.value = '';
    stem.replaceChildren(...tracks.map(item => new Option(trackName(item.name), item.name)));
    setNotice('form-error', '');
    setNotice('submit-status', '');
    get('mode').hidden = !revision;
    get('add-mode').setAttribute('aria-pressed', String(mode === 'add'));
    get('revise-mode').setAttribute('aria-pressed', String(mode === 'revise'));
    const modeHelp = mode === 'revise' ? 'mask.reviseHelp' : 'mask.addMoreHelp';
    setNotice('mode-help', revision ? t(modeHelp) : '');
    const editor = draft?.editor;
    const focus = tracks.find(item => item.name === (editor?.stem ?? candidate.name)) || tracks[0];
    chooseStem(focus.name, range ?? candidate.region ?? candidate.range);
    if (editor && focus.name === editor.stem) {
      restoreSelection = true;
      start.value = editor.start;
      end.value = editor.end;
      action.value = editor.action;
      updateTargets(editor.target);
      name.value = editor.name;
      if (masks[editor.editing]?.source === focus.name) editing = editor.editing;
    }
    renderPlan();
  }

  for (const key of ['add', 'revise']) get(key + '-mode').addEventListener('click', () => {
    if (!busy && mode !== key) {
      saveDraft();
      activate(key);
    }
  });
  get('source').addEventListener('click', () => {
    const revision = editingContext?.revision;
    if (busy || !revision) return;
    dialog.close();
    editingContext.useSource?.(revision.job.id);
  });

  return (candidate, range, { revision, useSource } = {}) => {
    if (!available() || busy || dialog.open) return false;
    const selected = candidate?.job ?? candidate;
    const eligible = editableVocalStems(selected);
    if (!selected?.id || (!eligible.length && !revision)) return false;
    submitted = false;
    editingContext = { job: selected, candidate, range, revision, useSource };
    dialog.showModal();
    activate(eligible.length ? 'add' : 'revise');
    stem.focus();
    return true;
  };
}
