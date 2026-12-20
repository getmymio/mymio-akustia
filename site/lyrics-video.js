import { getLanguage, t } from './locale.js';

const byId = id => document.getElementById(id);
const maxLines = 240;
const maxLineLength = 240;
const maxWords = 3000;
const maxTextLength = 12000;
const markerLimit = 2 * 1024 * 1024;
const prefix = 'lyricVideo.';
const tr = (key, values) => t(prefix + key, values);
const bounded = (value, min, max) => Math.max(min, Math.min(max, value));
const seconds = value => Math.round(value * 1000) / 1000;

function timeLabel(value) {
  if (!Number.isFinite(value)) return '–:––';
  const whole = Math.floor(value);
  return Math.floor(whole / 60) + ':' + String(whole % 60).padStart(2, '0');
}

function timedWords(line) {
  const tokens = line.text.match(/\S+/gu) ?? [];
  const stamped = line.words ?? [];
  const words = [];
  let cursor = 0;
  let time = line.start;
  function fill(endIndex, endTime) {
    const gap = tokens.slice(cursor, endIndex);
    const weights = gap.map(token => token.match(/[\p{L}\p{N}]/gu)?.length || 0);
    const step = Math.max(0, endTime - time) / Math.max(1, weights.reduce((sum, weight) => sum + weight, 0));
    for (const [i, text] of gap.entries()) {
      const end = Math.min(endTime, time + step * weights[i]);
      words.push({ text, start: time, end });
      time = end;
    }
  }
  for (const word of stamped) {
    const index = tokens.indexOf(word.text, cursor);
    if (index < 0) continue;
    fill(index, word.start);
    words.push(word);
    time = word.end;
    cursor = index + 1;
  }
  fill(tokens.length, line.end);
  return words;
}

function retimeWords(previous, text, start, end) {
  if (!previous.words?.length || previous.end <= previous.start) return [];
  const matches = text.match(/\S+/gu) ?? [];
  const original = text === previous.text ? previous.words : timedWords(previous);
  if (text !== previous.text && matches.length !== original.length) return [];
  const factor = (end - start) / (previous.end - previous.start);
  return original.map((word, i) => ({
    text: text === previous.text ? word.text : matches[i],
    start: bounded(start + (word.start - previous.start) * factor, start, end),
    end: bounded(start + (word.end - previous.start) * factor, start, end),
  })).filter(word => word.end > word.start);
}

function selectedStyle() {
  return {
    effect: byId('video-lyric-effect').value,
    position: byId('video-lyric-position').value,
    color: byId('video-lyric-color').value,
    accent: byId('video-lyric-accent').value,
    font_size: Number(byId('video-lyric-size').value),
    box: byId('video-lyric-box').checked,
  };
}

function restoreStyle({ box, font_size, ...choices }) {
  for (const [id, value] of Object.entries({ ...choices, size: font_size })) byId('video-lyric-' + id).value = value;
  byId('video-lyric-box').checked = box;
}

async function prepareMarker(file) {
  const bitmap = await createImageBitmap(file);
  try {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    let ratio = Math.min(1, 1024 / Math.max(bitmap.width, bitmap.height));
    for (let attempt = 0; attempt < 5; attempt += 1) {
      canvas.width = Math.max(1, Math.round(bitmap.width * ratio));
      canvas.height = Math.max(1, Math.round(bitmap.height * ratio));
      ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
      if (blob && blob.size <= markerLimit) return blob;
      ratio *= .7;
    }
  } finally {
    bitmap.close();
  }
  throw new Error(tr('badMarker'));
}

export function bindLyricsVideo({ request, localizeRequestError, available = () => false, lrcAvailable = () => false,
  lyricIsolation = () => false, lyricDrafts = () => false,
  uploadedSoundtrack = () => null, draftScope = () => '', stageSoundtrack, onChange = () => {} }) {
  const section = byId('video-lyrics');
  const fields = byId('video-lyrics-fields');
  const enabled = byId('video-lyrics-enabled');
  const flag = byId('video-lyrics-accept');
  const lyrics = byId('video-lyrics-text');
  const language = byId('video-lyrics-language');
  const generate = byId('video-lyrics-generate');
  const manual = byId('video-lyrics-manual');
  const cancel = byId('video-lyrics-cancel');
  const status = byId('video-lyrics-status');
  const setup = byId('video-lyrics-setup');
  const progress = byId('video-lyrics-progress');
  const list = byId('video-lyrics-lines');
  const review = byId('video-lyrics-review');
  const filter = byId('video-lyrics-filter');
  const addLine = byId('video-lyrics-add-line');
  const editor = byId('video-lyrics-editor');
  const lineText = byId('video-lyric-line-text');
  const lineStart = byId('video-lyric-line-start');
  const lineEnd = byId('video-lyric-line-end');
  const lineEffect = byId('video-lyric-line-effect');
  const wordEditor = byId('video-lyric-word-editor');
  const wordSelect = byId('video-lyric-word');
  const wordStart = byId('video-lyric-word-start');
  const wordEnd = byId('video-lyric-word-end');
  const discard = byId('video-lyric-line-discard');
  const listen = byId('video-lyric-line-listen');
  const player = byId('video-audio-player');
  const marker = byId('video-lyric-marker');
  const markerReset = byId('video-lyric-marker-reset');
  const overlay = byId('video-lyrics-overlay');
  const overlayLine = byId('video-lyrics-overlay-line');
  const lrcFile = byId('video-lyrics-lrc-file');
  const importLrc = byId('video-lyrics-import-lrc');
  const savedTiming = byId('video-lyrics-use-timing');
  const saveTiming = byId('video-lyrics-save-timing');
  const granularity = byId('video-lyrics-granularity');
  const isolate = byId('video-lyrics-isolate');
  const updateRegion = byId('video-lyrics-detect-region');
  const regionStart = byId('video-lyrics-partial-start');
  const regionEnd = byId('video-lyrics-partial-end');

  let source = null;
  let inputKey = '';
  let active = false;
  let sequence = 0;
  let detectionJob = '';
  let lastTimingJob = '';
  let latestTiming;
  let lookedUpKey;
  let transferring = false;
  let detecting = false;
  let cancelling = false;
  let lines = [];
  let selected = -1;
  let dirty = false;
  let estimatesOnly = false;
  let duration;
  let legacyUnplaced = 0;
  let timedAgainstSavedVocal = false;
  let markerFile;
  let markerBlob;
  let markerUrl;
  let markerPending = false;
  let markerSequence = 0;
  let frame;
  let previewCue;
  let previewEffect;
  let previewStyle = selectedStyle();
  let previewWords = [];
  let paintedWords = [];
  let previewMarker;
  let previewCursor = -1;
  let editorWords = [];
  const drafts = new Map();
  const timingJobs = new Map();
  const stagedAudio = new WeakMap();
  const soundtrackKeys = new WeakMap();
  let soundtrackSequence = 0;

  const notice = (message, error = false, showSetup = false) => {
    status.textContent = message || '';
    status.hidden = !message;
    status.classList.toggle('error', error);
    setup.hidden = !showSetup;
  };
  const detectionError = error => {
    const text = String(error?.detail || error?.message || '');
    if (/(?:transcription|speech recognition|whisper).*(?:install|set up|missing|unavailable)|(?:install|set up|missing|unavailable).*(?:transcription|speech recognition|whisper)/i.test(text)) {
      notice(tr('needsSetup'), true, true);
    } else notice(localizeRequestError(error), true);
  };
  const soundtrackAvailable = () => Boolean(source || player.getAttribute('src'));
  const isFullMix = name => /^(?:unmastered-)?mix\.wav$/.test(name || '');
  const automaticAvailable = () => Boolean(source?.jobId &&
    (source.hasVocals === true || isFullMix(source.name) && lrcAvailable()) ||
    lrcAvailable() && (source?.uploadId || uploadedSoundtrack()));
  const playerDuration = () => Number.isFinite(player.duration) && player.duration > 0 ? player.duration : null;
  const possibleDuration = () => source?.alternateSoundtrack ? playerDuration() || duration :
    duration || source?.duration || playerDuration();

  function valid(line) {
    return Boolean(line.text.trim() && line.text.length <= maxLineLength && Number.isFinite(line.start) &&
      Number.isFinite(line.end) && line.start >= 0 && line.end > line.start &&
      (!possibleDuration() || line.end <= possibleDuration() + .001));
  }

  const intersects = (line, range) => Number.isFinite(line?.start) && Number.isFinite(line.end) &&
    line.start < range.end && line.end > range.start;
  const visibleLines = range => range ? lines.filter(line => !line.unplaced && intersects(line, range)) : lines;
  const sortedLines = (range) => [...visibleLines(range)].sort((a, b) => a.start - b.start);

  function timelineIssue({ saving = false, range = null } = {}) {
    if (!range && legacyUnplaced) return tr('retimeUnplaced');
    if (!lines.length) return range ? '' : tr('needsDraft');
    if (source?.alternateSoundtrack && timedAgainstSavedVocal && duration && playerDuration() &&
      Math.abs(playerDuration() - duration) > .25) return tr('soundtrackMismatch');
    const cues = visibleLines(range);
    if (!range && !saving && cues.some(line => line.unplaced)) return tr('placeLyrics');
    const placed = cues.filter(line => !line.unplaced);
    if (placed.some(line => !valid(line))) return tr('invalidTiming');
    if (!textOkay(cues.map(line => line.text))) return tr('textLimit');
    const sorted = placed.sort((a, b) => a.start - b.start);
    if (sorted.some((line, i) => i && line.start + .001 < sorted[i - 1].end)) return tr('overlap');
    return '';
  }

  const needsReview = (range) => !flag.checked && visibleLines(range).some(line => line.needs_review);

  function problem(range = null) {
    if (!active || !enabled.checked) return '';
    if (detecting) return tr('stillDetecting');
    if (markerPending) return tr('readingMarker');
    if (dirty && (!range || intersects(lines[selected], range) ||
        intersects({ start: lineStart.valueAsNumber, end: lineEnd.valueAsNumber }, range))) return tr('saveEdits');
    return timelineIssue({ range }) || (needsReview(range) ? tr('needsReview') : '');
  }

  function preview() {
    if (!active || !enabled.checked || !lines.length) {
      overlay.hidden = true;
      return;
    }
    const time = player.currentTime;
    const cue = lines.find(line => time >= line.start && time < line.end);
    if (!cue?.text) {
      overlay.hidden = true;
      return;
    }
    const effect = cue.effect || previewStyle.effect;
    overlay.hidden = false;
    if (cue !== previewCue || effect !== previewEffect) {
      previewCue = cue;
      previewEffect = effect;
      previewWords = timedWords(cue);
      paintedWords = [];
      previewMarker = null;
      previewCursor = -1;
      overlayLine.textContent = '';
      if (['karaoke', 'highlight', 'typewriter'].includes(effect)) {
        for (const [i, word] of previewWords.entries()) {
          if (i) overlayLine.append(' ');
          const span = document.createElement('span');
          span.className = 'lyric-overlay-word';
          span.textContent = word.text;
          if (effect === 'typewriter') span.style.visibility = 'hidden';
          paintedWords.push(span);
          overlayLine.append(span);
        }
        if (effect === 'karaoke') {
          previewMarker = document.createElement(markerUrl ? 'img' : 'span');
          previewMarker.className = markerUrl ? 'lyric-overlay-marker' : 'lyric-overlay-marker lyric-default-dot';
          if (markerUrl) {
            previewMarker.src = markerUrl;
            previewMarker.alt = '';
          }
        }
      } else overlayLine.textContent = cue.text;
    }
    overlayLine.style.opacity = effect === 'fade' && !player.paused ?
      String(bounded(Math.min(time - cue.start, cue.end - time) / .18, 0, 1)) : '1';
    if (!paintedWords.length) return;
    if (effect === 'typewriter') {
      const visible = previewWords.findLastIndex(word => word.start <= time);
      if (visible !== previewCursor) {
        for (const [i, span] of paintedWords.entries()) span.style.visibility = i <= visible ? '' : 'hidden';
        previewCursor = visible;
      }
      return;
    }
    const current = previewWords.findIndex(word => word.start <= time && word.end > time);
    if (current !== previewCursor) {
      paintedWords[previewCursor]?.classList.remove('active');
      paintedWords[current]?.classList.add('active');
      if (current >= 0 && previewMarker) paintedWords[current].append(previewMarker);
      else previewMarker?.remove();
      previewCursor = current;
    }
    if (current >= 0 && previewMarker) {
      const word = previewWords[current];
      const phase = bounded((time - word.start) / Math.max(.08, word.end - word.start), 0, 1);
      previewMarker.style.setProperty('--lyric-hop', String(-.63 * Math.sin(Math.PI * phase)) + 'em');
    }
  }

  function fitPreview() {
    const figure = overlay.parentElement;
    overlay.style.fontSize = `${Math.min(figure.clientWidth, figure.clientHeight) * previewStyle.font_size / 100}px`;
  }

  function paintAppearance() {
    previewStyle = selectedStyle();
    overlay.dataset.position = previewStyle.position;
    overlay.dataset.box = String(previewStyle.box);
    overlay.style.setProperty('--lyric-color', previewStyle.color);
    overlay.style.setProperty('--lyric-accent', previewStyle.accent);
    fitPreview();
  }

  function tick() {
    preview();
    frame = player.paused || !active || !enabled.checked ? undefined : requestAnimationFrame(tick);
  }

  player.addEventListener('play', () => { if (frame == null) tick(); });
  for (const event of ['pause', 'seeked', 'timeupdate']) player.addEventListener(event, preview);
  player.addEventListener('loadedmetadata', () => { if (active) paintControls(); });
  new ResizeObserver(fitPreview).observe(overlay.parentElement);

  function paintControls() {
    fields.hidden = !enabled.checked;
    const optedIn = enabled.checked;
    const canAuto = automaticAvailable();
    byId('video-lyrics-isolate-field').hidden = !lyricIsolation() || !canAuto ||
      Boolean(source?.jobId && !isFullMix(source.name));
    isolate.disabled = detecting || transferring;
    byId('video-lyrics-paste-hint').hidden = !canAuto;
    byId('video-lyrics-help').textContent = canAuto ? tr(source?.hasVocals ? 'guide' : 'fullMix') :
      tr(soundtrackAvailable() ? 'noVocals' : 'chooseTrack');
    byId('video-lyrics-language-field').hidden = !canAuto;
    generate.hidden = !canAuto;
    generate.disabled = detecting || dirty || transferring;
    manual.disabled = !soundtrackAvailable() || detecting || dirty;
    cancel.hidden = !detectionJob;
    cancel.disabled = cancelling;
    byId('video-lyrics-progress-wrap').hidden = !detecting;
    review.hidden = !lines.length;
    const canTransfer = Boolean(lrcAvailable());
    const locked = detecting || dirty || transferring;
    byId('video-lyrics-file-actions').hidden = !canTransfer;
    importLrc.disabled = locked || !soundtrackAvailable();
    savedTiming.hidden = !(latestTiming || source?.hasTiming && !source.alternateSoundtrack);
    savedTiming.disabled = locked;
    byId('video-lyrics-sync-options').hidden = !canTransfer || !(canAuto || lines.length);
    byId('video-lyrics-partial').hidden = !lastTimingJob || !canAuto || Boolean(source?.alternateSoundtrack);
    updateRegion.disabled = locked;
    byId('video-lyrics-export').hidden = !canTransfer;
    const cannotSave = locked || !possibleDuration() || Boolean(timelineIssue());
    saveTiming.hidden = !lyricDrafts();
    saveTiming.disabled = locked || !possibleDuration() || Boolean(timelineIssue({ saving: true }));
    for (const id of ['video-lyrics-download-lrc', 'video-lyrics-download-json']) {
      byId(id).disabled = cannotSave || needsReview();
    }
    const estimated = lines.filter(line => line.needs_review).length;
    byId('video-lyrics-accept-field').hidden = !estimated;
    filter.hidden = !estimated;
    filter.setAttribute('aria-pressed', String(estimatesOnly));
    filter.textContent = estimatesOnly ? tr('showAll') : tr('showReview', { count: number(estimated) });
    byId('video-lyrics-summary').textContent =
      estimated ? tr('reviewCount', { count: number(lines.length), review: number(estimated) }) :
        tr('lineCount', { count: number(lines.length) });
    byId('video-lyric-marker-controls').hidden = !(
      previewStyle.effect === 'karaoke' || lines.some(line => line.effect === 'karaoke') ||
      lineEffect.value === 'karaoke' && selected >= 0
    );
    markerReset.hidden = !markerFile;
    const markerName = byId('video-lyric-marker-name');
    markerName.hidden = !markerFile;
    markerName.textContent = markerFile?.name ?? '';
    discard.hidden = !dirty;
    byId('video-lyric-line-save').disabled = detecting;
    byId('video-lyric-line-remove').disabled = detecting;
    wordEditor.hidden = detecting || !editorWords.length || dirty;
    addLine.disabled = !soundtrackAvailable() || lines.length >= maxLines || detecting || dirty;
    listen.disabled = !player.getAttribute('src') || !Number.isFinite(lines[selected]?.start);
    if (optedIn) preview();
    else overlay.hidden = true;
    onChange();
  }

  function number(value) {
    return new Intl.NumberFormat(getLanguage()).format(value);
  }

  function showWord() {
    const word = editorWords[Number(wordSelect.value)];
    wordStart.value = word ? seconds(word.start) : '';
    wordEnd.value = word ? seconds(word.end) : '';
  }

  function select(index, focus = false) {
    if (selected !== index) wordEditor.open = false;
    selected = index;
    const line = lines[index];
    dirty = false;
    editor.hidden = !line;
    if (line) {
      lineText.value = line.text;
      lineStart.value = Number.isFinite(line.start) ? seconds(line.start) : '';
      lineEnd.value = Number.isFinite(line.end) ? seconds(line.end) : '';
      lineEffect.value = line.effect || '';
    }
    editorWords = line && valid(line) ? timedWords(line).filter(word => word.end > word.start) : [];
    wordSelect.replaceChildren(...editorWords.map((word, i) => new Option(word.text, String(i))));
    showWord();
    drawList();
    if (focus && line) lineText.focus();
  }

  function drawList() {
    const focused = list.contains(document.activeElement) ? document.activeElement.dataset.index : null;
    list.replaceChildren();
    for (const [i, line] of lines.entries()) {
      if (estimatesOnly && !line.needs_review && i !== selected) continue;
      const row = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.index = String(i);
      button.setAttribute('aria-pressed', String(i === selected));
      for (const [value, className] of [[line.unplaced ? tr('unplaced') : timeLabel(line.start), 'lyric-cue-time'],
        [line.text || tr('untitledLine'), 'lyric-cue-text'], [line.needs_review ? tr('estimate') : '', 'lyric-review-badge']]) {
        if (!value) continue;
        const part = document.createElement('span');
        part.className = className;
        part.textContent = value;
        button.append(part);
      }
      button.addEventListener('click', () => {
        if (dirty && i !== selected) notice(tr('saveEdits'), true);
        else if (!dirty) select(i, true);
      });
      row.append(button);
      list.append(row);
      if (focused === String(i)) button.focus({ preventScroll: true });
    }
    paintControls();
  }

  function applyDraft(draft, detected = false) {
    const unplaced = Array.isArray(draft.unplaced) ? draft.unplaced : [];
    if (!Array.isArray(draft.lines) || !draft.lines.length && !unplaced.length && !draft.instrumental_region) {
      throw new Error(tr('noLyrics'));
    }
    legacyUnplaced = Math.max(0, (draft.unplaced_lines || 0) - unplaced.length);
    lines = [...draft.lines.map(line => ({ ...line })), ...unplaced.map(line => ({
      ...line, start: null, end: null, words: [], needs_review: true, unplaced: true,
    }))];
    duration = draft.duration;
    if (['line_level', 'word_level'].includes(draft.granularity)) granularity.value = draft.granularity;
    if (draft.language && [...language.options].some(option => option.value === draft.language)) language.value = draft.language;
    if (draft.style) {
      restoreStyle(draft.style);
      paintAppearance();
    }
    timedAgainstSavedVocal = detected;
    estimatesOnly = false;
    flag.checked = false;
    previewCue = undefined;
    const firstUnplaced = lines.findIndex(line => line.unplaced);
    select(firstUnplaced >= 0 ? firstUnplaced : Math.max(0, lines.findIndex(line => line.needs_review)));
  }

  const rawLines = () => lyrics.value.split(/\r?\n/u).map(line => line.trim()).filter(Boolean);
  const textOkay = rows => rows.length <= maxLines && rows.every(line => line.length <= maxLineLength) &&
    rows.reduce((length, line) => length + line.length, 0) <= maxTextLength &&
    rows.reduce((count, line) => count + (line.match(/\S+/gu)?.length ?? 0), 0) <= maxWords;

  async function monitorTiming(record) {
    const token = ++sequence;
    detecting = true;
    progress.removeAttribute('value');
    notice(tr('starting'));
    paintControls();
    try {
      let job = await record.started;
      if (token !== sequence) return;
      detectionJob = job.id;
      while (job.status === 'queued' || job.status === 'running' || job.status === 'cancelling') {
        if (Number.isFinite(job.progress)) progress.value = job.progress;
        else progress.removeAttribute('value');
        const phase = job.status === 'queued' ? 'waiting' : cancelling ? 'stopping' : 'detecting';
        if (status.textContent !== tr(phase)) notice(tr(phase));
        paintControls();
        await new Promise(resolve => setTimeout(resolve, 850));
        if (token !== sequence) return;
        job = await request('/lyric-timing/' + encodeURIComponent(detectionJob));
        if (token !== sequence) return;
      }
      timingJobs.delete(record.key);
      if (job.status === 'cancelled') {
        notice(tr('cancelled'));
      } else if (job.status === 'failed') {
        const error = Object.assign(new Error(job.message || tr('failed')), { detail: job.message });
        detectionError(error);
      } else {
        applyDraft(job, true);
        lastTimingJob = job.id;
        if (!source?.alternateSoundtrack) latestTiming = { saved: job.id };
        notice(tr(job.instrumental_region && !job.lines.length ? 'instrumentalReady' : 'draftReady'));
      }
    } catch (error) {
      if (token === sequence) {
        timingJobs.delete(record.key);
        detectionError(error);
      }
    } finally {
      if (token === sequence) {
        detecting = cancelling = false;
        detectionJob = '';
        paintControls();
      }
    }
  }

  function audioTarget(selected, file) {
    if (selected?.jobId && !selected.alternateSoundtrack) return { job_id: selected.jobId, name: selected.name };
    const uploadId = selected?.uploadId || (file && stagedAudio.get(file));
    return uploadId ? { upload_id: uploadId } : undefined;
  }

  async function stageTimingAudio(file) {
    if (!file) throw new Error(tr('chooseTrack'));
    const identifier = stagedAudio.get(file) || await stageSoundtrack(file);
    stagedAudio.set(file, identifier);
    return { upload_id: identifier };
  }

  function startDetection(region) {
    if (detecting || !automaticAvailable()) return;
    if (!textOkay(rawLines())) {
      notice(tr('textLimit'), true);
      lyrics.focus();
      return;
    }
    const selected = source;
    const audio = uploadedSoundtrack();
    const body = { lyrics: lyrics.value, language: language.value };
    if (lrcAvailable()) body.granularity = granularity.value;
    if (!byId('video-lyrics-isolate-field').hidden && isolate.checked) body.isolate = true;
    if (region) {
      body.previous_job = lastTimingJob;
      body.region = region;
    }
    const record = { key: inputKey, started: (async () => {
      Object.assign(body, selected?.jobId ? { job_id: selected.jobId, name: selected.name } :
        audioTarget(selected, audio) || await stageTimingAudio(audio));
      return request('/lyric-timing', { method: 'POST', body });
    })() };
    timingJobs.set(inputKey, record);
    void monitorTiming(record);
  }

  generate.addEventListener('click', () => startDetection());
  updateRegion.addEventListener('click', () => {
    const start = Number(regionStart.value);
    const end = Number(regionEnd.value);
    if (!regionStart.value || !regionEnd.value || start < 0 || end <= start || end > (possibleDuration() || 600)) {
      notice(tr('invalidTiming'), true);
      regionStart.focus();
      return;
    }
    startDetection({ start_time: start, end_time: end });
  });

  async function transferTiming(action) {
    if (transferring || detecting || dirty) return;
    const key = inputKey;
    const token = sequence;
    transferring = true;
    paintControls();
    try {
      const result = await action();
      if (inputKey !== key || token !== sequence || !active || !result) return;
      if (result.lines) {
        applyDraft(result, Boolean(result.saved));
        lastTimingJob = result.saved || '';
        lyrics.value = result.lines.map(line => line.text).join('\n');
        notice(tr(result.inherited ? 'inheritedTiming' : result.edited ? 'timingSaved' : 'lrcReady'));
      }
    } catch (error) {
      if (inputKey === key && token === sequence && active) notice(localizeRequestError(error) || tr('failed'), true);
    } finally {
      transferring = false;
      if (active) paintControls();
    }
  }

  importLrc.addEventListener('click', () => lrcFile.click());
  lrcFile.addEventListener('change', () => {
    const file = lrcFile.files[0];
    lrcFile.value = '';
    if (!file) return;
    if (file.size > 240000) return notice(tr('lrcTooLarge'), true);
    void transferTiming(async () => {
      const length = playerDuration() || source?.duration;
      return request('/lyric-timing/import', { method: 'POST',
        body: { text: await file.text(), ...(length && { duration: length }) } });
    });
  });
  function loadSavedTiming() {
    const saved = latestTiming;
    const id = saved?.saved || source?.jobId;
    if (!id) return;
    void transferTiming(async () => {
      const draft = saved?.lines ? saved : await request(`/jobs/${encodeURIComponent(id)}/assets/lyrics-timing.json`);
      return { ...draft, saved: id };
    });
  }

  savedTiming.addEventListener('click', loadSavedTiming);
  saveTiming.addEventListener('click', () => {
    const choice = source;
    const file = uploadedSoundtrack();
    const unplaced = lines.filter(line => line.unplaced).map(({ text, section }) => ({
      text, ...(section && { section }),
    }));
    const timeline = { lines: sortedLines().filter(line => !line.unplaced), style: selectedStyle(),
      granularity: granularity.value, language: language.value, accept_estimates: flag.checked,
      ...(unplaced.length && { unplaced }) };
    const token = sequence;
    void transferTiming(async () => {
      const target = audioTarget(choice, file) || await stageTimingAudio(file);
      const saved = await request('/lyric-timing/saved', { method: 'POST', body: { ...target, ...timeline } });
      if (token === sequence) latestTiming = saved;
      return { ...saved, edited: true };
    });
  });

  async function discoverSavedTiming(openSaved = false) {
    if (!active || !inputKey || lookedUpKey === inputKey) return;
    const choice = source;
    const target = audioTarget(choice, uploadedSoundtrack());
    if (!target) return;
    lookedUpKey = inputKey;
    const token = sequence;
    try {
      if (choice?.timingJobId) {
        latestTiming = { saved: choice.timingJobId };
      } else if (lyricDrafts()) {
        const discovered = await request('/lyric-timing/saved?' + new URLSearchParams(target));
        if (token !== sequence || !active) return;
        if (discovered.found) latestTiming = discovered;
        if (!lyrics.value.trim() && typeof discovered.lyrics === 'string') lyrics.value = discovered.lyrics;
        if (language.value === 'auto' && [...language.options].some(option => option.value === discovered.language)) {
          language.value = discovered.language;
        }
      }
      if (token !== sequence || !active) return;
      paintControls();
      if (openSaved && !lines.length && !dirty && !detecting && (latestTiming || choice?.hasTiming)) loadSavedTiming();
    } catch {
      if (token === sequence) lookedUpKey = undefined;
    }
  }

  function exportTiming(format) {
    void transferTiming(async () => {
      const result = await request('/lyric-timing/export', { method: 'POST',
        body: { lines: sortedLines(), duration: possibleDuration(), granularity: granularity.value,
          ...(flag.checked && { accept_estimates: true }) } });
      const json = format === 'json';
      const contents = json ? JSON.stringify(result.timestamps, null, 2) + '\n' : result.lrc;
      const url = URL.createObjectURL(new Blob([contents], { type: json ? 'application/json' : 'text/plain;charset=utf-8' }));
      const download = document.createElement('a');
      download.href = url;
      download.download = json ? 'lyric-timestamps.json' : 'lyrics.lrc';
      download.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }
  byId('video-lyrics-download-lrc').addEventListener('click', () => exportTiming('lrc'));
  byId('video-lyrics-download-json').addEventListener('click', () => exportTiming('json'));

  cancel.addEventListener('click', async () => {
    if (!detectionJob || cancelling) return;
    const token = sequence;
    cancelling = true;
    notice(tr('stopping'));
    paintControls();
    try {
      await request('/jobs/' + encodeURIComponent(detectionJob) + '/cancel', { method: 'POST' });
    } catch (error) {
      if (token !== sequence) return;
      cancelling = false;
      notice(localizeRequestError(error), true);
      paintControls();
    }
  });

  manual.addEventListener('click', () => {
    const text = rawLines();
    if (!text.length || !textOkay(text)) {
      notice(tr(!text.length ? 'manualNeedsText' : 'textLimit'), true);
      lyrics.focus();
      return;
    }
    const limit = possibleDuration();
    const step = limit ? limit / text.length : 3;
    if (step < .001) {
      notice(tr('invalidTiming'), true);
      return;
    }
    applyDraft({ duration: limit, lines: text.map((line, i) => ({
      text: line, start: seconds(i * step), end: seconds((i + 1) * step), words: [], needs_review: true,
    })) });
    notice(tr('manualReady'));
  });

  filter.addEventListener('click', () => { estimatesOnly = !estimatesOnly; drawList(); });
  flag.addEventListener('change', paintControls);
  addLine.addEventListener('click', () => {
    if (dirty || lines.length >= maxLines) return;
    const limit = possibleDuration();
    const tail = Math.max(0, ...lines.map(line => line.end));
    const end = limit ? Math.min(limit, tail + 2) : tail + 2;
    const existingGap = limit && tail >= limit;
    lines.push({ text: '', start: existingGap ? null : seconds(tail), end: existingGap ? null : seconds(end), words: [] });
    select(lines.length - 1, true);
  });

  for (const control of [lineText, lineStart, lineEnd, lineEffect]) {
    control.addEventListener('input', () => {
      dirty = true;
      paintControls();
    });
  }
  discard.addEventListener('click', () => {
    notice('');
    select(selected, true);
  });

  byId('video-lyric-line-save').addEventListener('click', () => {
    const previous = lines[selected];
    if (!previous) return;
    const text = lineText.value.trim().replace(/\r?\n/gu, ' ');
    const start = lineStart.valueAsNumber;
    const end = lineEnd.valueAsNumber;
    const updated = { text, start, end, words: retimeWords(previous, text, start, end), needs_review: false };
    if (previous.section) updated.section = previous.section;
    if (lineEffect.value) updated.effect = lineEffect.value;
    if (!valid(updated)) {
      notice(tr('invalidTiming'), true);
      (text ? lineEnd : lineText).focus();
      return;
    }
    if (lines.some((line, i) => i !== selected && line.start !== null && line.end !== null &&
      line.end > start + .001 && line.start + .001 < end)) {
      notice(tr('overlap'), true);
      lineEnd.focus();
      return;
    }
    lines[selected] = updated;
    notice(tr('lineSaved'));
    select(selected);
  });

  byId('video-lyric-line-remove').addEventListener('click', () => {
    if (selected < 0) return;
    lines.splice(selected, 1);
    notice('');
    select(Math.min(selected, lines.length - 1));
    (document.querySelector('#video-lyrics-lines button[aria-pressed="true"]') || manual).focus();
  });

  wordSelect.addEventListener('change', showWord);
  byId('video-lyric-word-now').addEventListener('click', () => {
    wordStart.value = seconds(player.currentTime);
    wordStart.focus();
  });
  byId('video-lyric-word-save').addEventListener('click', () => {
    const line = lines[selected];
    const index = Number(wordSelect.value);
    const word = editorWords[index];
    if (!line || !word || dirty) return;
    const lower = editorWords[index - 1]?.end ?? line.start;
    const upper = editorWords[index + 1]?.start ?? line.end;
    const start = Math.max(lower, wordStart.valueAsNumber);
    const end = Math.min(upper, wordEnd.valueAsNumber);
    if (!(start < end) || wordStart.valueAsNumber < lower - .001 || wordEnd.valueAsNumber > upper + .001) {
      notice(tr('wordRange'), true);
      wordStart.focus();
      return;
    }
    editorWords[index] = { ...word, start, end };
    lines[selected] = { ...line, words: editorWords.slice() };
    showWord();
    notice(tr('wordSaved'));
    paintControls();
  });

  listen.addEventListener('click', async () => {
    if (!Number.isFinite(lines[selected]?.start) || !player.getAttribute('src')) return;
    try {
      player.currentTime = lines[selected].start;
      await player.play();
    } catch {
      notice(tr('listenFailed'), true);
    }
  });

  for (const id of ['effect', 'position', 'size', 'color', 'accent', 'box']) {
    byId('video-lyric-' + id).addEventListener('input', () => { paintAppearance(); paintControls(); });
  }
  marker.addEventListener('change', async () => {
    const file = marker.files[0];
    if (!file) return;
    const tick = ++markerSequence;
    markerPending = true;
    paintControls();
    try {
      if (file.size > 12 * 1024 * 1024 || !/\.(png|jpe?g|webp)$/iu.test(file.name)) throw new Error();
      const blob = await prepareMarker(file);
      if (tick !== markerSequence) return;
      if (markerUrl) URL.revokeObjectURL(markerUrl);
      markerBlob = blob;
      markerFile = file;
      markerUrl = URL.createObjectURL(blob);
      previewCue = undefined;
      if (active) notice('');
    } catch {
      if (tick !== markerSequence) return;
      marker.value = '';
      if (active) notice(tr('badMarker'), true);
    } finally {
      if (tick === markerSequence) {
        markerPending = false;
        if (active) paintControls();
      }
    }
  });
  markerReset.addEventListener('click', () => {
    markerSequence += 1;
    markerPending = false;
    marker.value = '';
    if (markerUrl) URL.revokeObjectURL(markerUrl);
    markerFile = markerBlob = markerUrl = previewCue = undefined;
    marker.focus();
    paintControls();
  });

  enabled.addEventListener('change', () => {
    player.preload = enabled.checked ? 'metadata' : 'none';
    paintControls();
    if (enabled.checked) {
      void discoverSavedTiming();
      if (!player.paused && frame == null) tick();
    }
  });

  function rememberDraft() {
    if (!inputKey) return;
    drafts.delete(inputKey);
    drafts.set(inputKey, {
      lines, duration, legacyUnplaced, timedAgainstSavedVocal, selected, accepted: flag.checked,
      text: lyrics.value, language: language.value,
      enabled: enabled.checked, open: section.open, style: selectedStyle(), look: byId('video-lyric-look').open,
      lastTimingJob, latestTiming, granularity: granularity.value, markerFile, markerBlob,
      editing: dirty ? [lineText.value, lineStart.value, lineEnd.value, lineEffect.value] : null,
    });
    if (drafts.size > 8) drafts.delete(drafts.keys().next().value);
  }

  function rememberedSource(next) {
    const revision = next?.timingJobId ? `/timing/${next.timingJobId}` : '';
    if (next?.uploadId) return `upload/${next.uploadId}${revision}`;
    const file = uploadedSoundtrack();
    if (file && (!next || next.alternateSoundtrack)) {
      if (!soundtrackKeys.has(file)) soundtrackKeys.set(file, ++soundtrackSequence);
      const local = `file/${soundtrackKeys.get(file)}`;
      return next ? `${next.jobId}/${next.name}${revision}/${local}` : local;
    }
    if (next) return `${next.jobId}/${next.name}${revision}`;
    return player.getAttribute('src') || `draft/${draftScope()}`;
  }

  function setSource(next, openSaved = false) {
    if (!active) return;
    source = next;
    const key = rememberedSource(next);
    if (key !== inputKey) {
      const pendingText = inputKey.startsWith('draft/') ? lyrics.value : '';
      rememberDraft();
      inputKey = key;
      sequence += 1;
      lookedUpKey = undefined;
      detectionJob = '';
      detecting = cancelling = false;
      const saved = drafts.get(key);
      lastTimingJob = saved?.lastTimingJob || '';
      latestTiming = saved?.latestTiming;
      granularity.value = saved?.granularity || 'word_level';
      regionStart.value = regionEnd.value = '';
      lines = saved?.lines || [];
      duration = saved?.duration;
      legacyUnplaced = saved?.legacyUnplaced || 0;
      timedAgainstSavedVocal = saved?.timedAgainstSavedVocal ?? false;
      lyrics.value = saved?.text ?? (pendingText || next?.lyrics || '');
      const nextLanguage = saved?.language || next?.language;
      language.value = [...language.options].some(option => option.value === nextLanguage) ? nextLanguage : 'auto';
      markerSequence += 1;
      markerPending = false;
      marker.value = '';
      if (markerUrl) URL.revokeObjectURL(markerUrl);
      markerFile = saved?.markerFile;
      markerBlob = saved?.markerBlob;
      markerUrl = markerBlob ? URL.createObjectURL(markerBlob) : undefined;
      if (saved?.style) {
        restoreStyle(saved.style);
        paintAppearance();
      }
      flag.checked = saved?.accepted ?? false;
      estimatesOnly = false;
      previewCue = undefined;
      notice('');
      select(saved?.selected ?? (lines.length ? 0 : -1));
      if (saved?.editing) {
        for (const [index, field] of [lineText, lineStart, lineEnd, lineEffect].entries()) field.value = saved.editing[index];
        dirty = true;
        paintControls();
      }
      const record = timingJobs.get(inputKey);
      if (record) void monitorTiming(record);
      else if (enabled.checked) void discoverSavedTiming(openSaved);
    } else paintControls();
  }

  return {
    open(next) {
      active = Boolean(available());
      section.hidden = !active;
      const saved = drafts.get(rememberedSource(next));
      section.open = Boolean(saved?.open || next?.lyricFocus);
      enabled.checked = Boolean(saved?.enabled || next?.lyricFocus);
      byId('video-lyric-look').open = Boolean(saved?.look);
      paintAppearance();
      if (active) {
        player.preload = enabled.checked ? 'metadata' : 'none';
        setSource(next, Boolean(next?.lyricFocus));
      }
    },
    close() {
      rememberDraft();
      sequence += 1;
      active = detecting = cancelling = false;
      detectionJob = '';
      lastTimingJob = '';
      latestTiming = lookedUpKey = undefined;
      inputKey = '';
      enabled.checked = flag.checked = false;
      source = null;
      lines = [];
      duration = undefined;
      timedAgainstSavedVocal = false;
      selected = -1;
      marker.value = '';
      markerSequence += 1;
      markerPending = false;
      if (markerUrl) URL.revokeObjectURL(markerUrl);
      markerFile = markerBlob = markerUrl = undefined;
      player.preload = 'none';
      cancelAnimationFrame(frame);
      frame = undefined;
      overlay.hidden = true;
    },
    setSource,
    discardDraft() {
      drafts.delete(inputKey);
      inputKey = '';
    },
    issue: problem,
    preview,
    async appendTo(body, range = null) {
      if (!active || !enabled.checked) return;
      const issue = problem(range);
      if (issue) throw new Error(issue);
      const style = selectedStyle();
      const cues = sortedLines(range);
      if (!cues.length) return;
      body.append('lyrics', JSON.stringify({ lines: cues, style, accept_estimates: flag.checked }));
      if (markerBlob && (style.effect === 'karaoke' || cues.some(cue => cue.effect === 'karaoke'))) {
        body.append('lyric_marker', markerBlob, 'karaoke-marker.png');
      }
    },
  };
}
