import { getLanguage, t } from './locale.js';
import { canRecover, queueRecovery, recoveryModes, recoveryPending } from './recovery.js';
import { remixSources } from './mix-controls.js';
import { savedGuidePitch } from './pre-swap-pitch.js';
import { renderVersionRecipe, versionRecipe } from './version-recipe.js';

const api = '/api/akustia';
const get = id => document.getElementById('results-' + id);
const clamp = (number, max) => Math.min(Math.max(number, 0), max);
const trackPriority = ['mix.wav', 'pitch-adjusted.wav', 'vocals.wav', 'quick-video.mp4'];
const stageOrder = ['original-vocals.wav', 'vocal-stage-input.wav', 'vocal-stage-high-pass.wav',
  'vocal-stage-dereverb.wav', 'vocal-stage-denoise.wav', 'vocal-stage-low-pass.wav',
  'vocal-stage-restoration.wav', 'vocal-stage-auto-gain.flac', 'vocal-stage-gain-rider.flac',
  'vocal-stage-dynamics.flac', 'vocal-stage-pre-swap-pitch.flac', 'vocal-stage-converted.flac'];
const stageRank = name => stageOrder.includes(name) ? stageOrder.indexOf(name) : stageOrder.length;
const singer = /^(singer-\d{2}|singers-shared)\.wav$/;
const mediaStage = /^(vocal-stage-|original-vocals\.wav|guide\.wav|dry-vocals\.wav|mix-pitched-vocals\.wav|(?:prepared|pitched|converted)-)/;
const active = new Set(['queued', 'running', 'cancelling']);
const outputKind = job => job?.kind === 'video' ? 'video' : 'audio';

export const safeFileName = value => value.replace(/[<>:"/\\|?*\u0000-\u001f]/g, '-').replace(/[.\s]+$/, '').trim();

export function versionTime(job) {
  const raw = job.created_at;
  const value = new Date(typeof raw === 'number' && raw < 1e12 ? raw * 1000 : raw);
  return raw != null && Number.isFinite(value.getTime()) ? value : null;
}

export function latestVersion(jobs, media) {
  return jobs.filter(job => job.status === 'completed' && job.kind !== 'lyric-timing' && job.artifacts?.length &&
    (!media || outputKind(job) === media))
    .sort((a, b) => (versionTime(b)?.getTime() || 0) - (versionTime(a)?.getTime() || 0))
    .at(0);
}

function mediaFor(job) {
  return (job.artifacts || []).flatMap(artifact => {
    if (typeof artifact.name !== 'string' || !/\.(wav|flac|mp3|mp4)$/i.test(artifact.name)) return [];
    if (typeof artifact.url !== 'string') return [];
    let url;
    try { url = new URL(artifact.url, location.href); } catch { return []; }
    if (url.origin !== location.origin || !url.pathname.startsWith(api + '/')) return [];
    return [{ ...artifact, url: url.href, key: job.id + '/' + artifact.name, job }];
  });
}

function node(tag, label, className) {
  const item = document.createElement(tag);
  if (label) item.textContent = label;
  if (className) item.className = className;
  return item;
}

function button(label, handler, className = 'button secondary') {
  const item = node('button', label, className);
  item.type = 'button';
  item.addEventListener('click', handler);
  return item;
}

export function bindResults(options) {
  const { getJobs, getCatalog, jobTitle, versionName, versionChange, artifactLabel, renderLog, openQuickVideo,
    openPitch, assignSingers, openRemix, openPreSwapRetake, openRerun, request, refreshJobs, localizeRequestError,
    phaseLabel, failureInfo, sourceLabel } = options;
  const dialog = get('dialog');
  const audio = get('audio');
  const video = get('video');
  const canvas = get('waveform');
  const seek = get('seek');
  const play = get('play');
  const startField = get('start');
  const endField = get('end');
  const repeat = get('loop');
  const context = canvas.getContext('2d');
  const waveformCache = new Map();
  const renameForm = get('name-form');
  const renameField = get('name');
  const renameSubmit = renameForm.querySelector('[type=submit]');
  const viewTabs = [...dialog.querySelectorAll('[data-results-view]')];
  const compare = get('compare');
  let history = [];
  let historyRequest = 0;
  let recoveryBusy = false;
  let waveformRequest;
  let waveform;
  let rootId;
  let openedId;
  let selected;
  let previousTrack;
  let preferredTrack;
  let view = 'details';
  let stageTracksOpen = false;
  let historyState;
  let trackListState;
  let trackActionsState;
  let songActionsState;
  let recoveryState;
  let jobLogState;
  let recipeState;
  let recipeJobId;
  let signature;
  let duration = 0;
  let position = 0;
  let ready = false;
  let playing = false;
  let loopStart = 0;
  let loopEnd = null;
  let drag;
  let animation;

  function family() {
    const jobs = new Map(history.map(job => [job.id, job]));
    for (const job of getJobs()) {
      if (job.id !== rootId && job.song_job_id !== rootId) continue;
      const cached = jobs.get(job.id);
      if (!cached || (job.updated_at || '') >= (cached.updated_at || '')) {
        jobs.set(job.id, !job.render_details && cached?.render_details
          ? { ...job, render_details: cached.render_details } : job);
      }
    }
    return [...jobs.values()].sort((a, b) =>
      Number(b.id === rootId) - Number(a.id === rootId)
      || (versionTime(a)?.getTime() || 0) - (versionTime(b)?.getTime() || 0));
  }

  async function loadHistory(selectLatest = false) {
    const sequence = ++historyRequest;
    const root = rootId;
    const initialVersion = openedId;
    try {
      const payload = await request('/jobs/' + encodeURIComponent(root) + '/versions');
      if (!dialog.open || root !== rootId || sequence !== historyRequest) return;
      if (Array.isArray(payload.jobs)) history = payload.jobs;
      get('history-error').hidden = true;
      if (selectLatest && openedId === initialVersion) {
        const versions = family();
        const media = outputKind(versions.find(job => job.id === initialVersion));
        openedId = latestVersion(versions, media)?.id || openedId;
      }
      update();
    } catch (error) {
      if (!dialog.open || root !== rootId || sequence !== historyRequest) return;
      const notice = get('history-error');
      notice.textContent = t('results.historyError');
      notice.hidden = false;
    }
  }

  function chooseView(next, focus = false) {
    const tab = get('tab-' + next);
    if (tab.hidden) return;
    if (view === 'listen' && next !== 'listen') pause();
    if (view !== next) dialog.scrollTop = 0;
    view = next;
    for (const item of viewTabs) {
      const isActive = item === tab;
      item.tabIndex = isActive ? 0 : -1;
      item.setAttribute('aria-selected', String(isActive));
      document.getElementById(item.getAttribute('aria-controls')).hidden = !isActive;
    }
    if (focus) tab.focus({ preventScroll: true });
  }

  for (const tab of viewTabs) {
    tab.addEventListener('click', () => chooseView(tab.dataset.resultsView));
    tab.addEventListener('keydown', event => {
      const available = viewTabs.filter(item => !item.hidden);
      const index = available.indexOf(tab);
      const target = ({
        ArrowLeft: available[(index + available.length - 1) % available.length],
        ArrowRight: available[(index + 1) % available.length],
        Home: available[0], End: available.at(-1),
      })[event.key];
      if (!target) return;
      event.preventDefault();
      chooseView(target.dataset.resultsView, true);
    });
  }

  function pickVersion(id, { track, focus = false } = {}) {
    const job = family().find(item => item.id === id);
    if (!job) return;
    if (openedId === id) {
      if (track) showTrack(mediaFor(job).find(item => item.name === track));
      chooseView(mediaFor(job).length ? 'listen' : 'details', focus);
      return;
    }
    openedId = id;
    preferredTrack = track;
    renameForm.hidden = true;
    get('recovery-message').hidden = true;
    signature = undefined;
    update();
    chooseView(mediaFor(job).length ? 'listen' : 'details', focus);
  }

  function paintHistory(jobs) {
    const tree = get('tree');
    const latest = latestVersion(jobs, outputKind(jobs.find(job => job.id === openedId)));
    const latestButton = get('latest');
    latestButton.hidden = !latest || latest.id === openedId;
    const byId = new Map(jobs.map(job => [job.id, job]));
    const next = JSON.stringify([getLanguage(), openedId, latest?.id, rootId, jobs.map(job =>
      [job.id, job.parent_job_id, job.status, versionName(job, byId.get(job.parent_job_id))])]);
    if (historyState === next) return;
    historyState = next;
    const focused = tree.contains(document.activeElement) ? document.activeElement.dataset.version : null;
    const children = new Map([[null, []]]);
    for (const job of jobs) {
      const parent = byId.has(job.parent_job_id) ? job.parent_job_id : job.id === rootId ? null : rootId;
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent).push(job);
    }
    function branch(parent, depth = 0) {
      const list = node('ul', '', 'results-branches');
      for (const job of children.get(parent) || []) {
        const row = node('li');
        const control = button('', () => pickVersion(job.id, { focus: true }), 'results-version-button');
        const source = byId.get(job.parent_job_id);
        control.dataset.version = job.id;
        if (openedId === job.id) control.setAttribute('aria-current', 'true');
        control.style.setProperty('--version-depth', String(Math.min(depth, 4)));
        control.append(node('strong', versionName(job, source)));
        const badges = node('span', '', 'results-version-badges');
        if (job.id === rootId) badges.append(node('span', t('results.original')));
        badges.append(node('span', t(latest?.id === job.id ? 'results.latestCompleted' : 'queue.status.' + job.status),
          'badge ' + job.status));
        control.append(badges);
        row.append(control);
        if (children.has(job.id)) row.append(branch(job.id, depth + 1));
        list.append(row);
      }
      return list;
    }
    tree.replaceChildren(branch(null));
    if (focused) [...tree.querySelectorAll('button')]
      .find(item => item.dataset.version === focused)?.focus({ preventScroll: true });
  }

  get('latest').addEventListener('click', () => {
    const versions = family();
    const latest = latestVersion(versions, outputKind(versions.find(job => job.id === openedId)));
    if (latest) pickVersion(latest.id, { focus: true });
  });
  get('last-playable').addEventListener('click', () => {
    const versions = family();
    const media = outputKind(versions.find(job => job.id === openedId));
    const latest = latestVersion(versions.filter(job => job.id !== openedId), media);
    if (latest) pickVersion(latest.id, { focus: true });
  });
  get('listen-ready').addEventListener('click', () => chooseView('listen', true));
  compare.addEventListener('click', () => {
    if (!previousTrack) return;
    if (openedId === previousTrack.job.id) showTrack(previousTrack);
    else pickVersion(previousTrack.job.id, { track: previousTrack.name });
  });
  get('rename').addEventListener('click', () => {
    const jobs = family();
    const job = jobs.find(item => item.id === openedId);
    if (!job || renameSubmit.disabled) return;
    renameField.value = job.version_name || '';
    renameField.placeholder = versionName({ ...job, version_name: '' }, jobs.find(item => item.id === job.parent_job_id));
    get('name-error').hidden = true;
    renameForm.hidden = false;
    renameField.focus();
  });
  get('cancel-rename').addEventListener('click', () => {
    renameForm.hidden = true;
    get('rename').focus();
  });
  renameForm.addEventListener('submit', async event => {
    event.preventDefault();
    const id = openedId;
    renameSubmit.disabled = true;
    get('name-error').hidden = true;
    try {
      const value = await request('/jobs/' + encodeURIComponent(id) + '/version-name', {
        method: 'PATCH', body: { name: renameField.value.trim() },
      });
      history = history.map(job => job.id === id ? { ...job, version_name: value.version_name } : job);
      if (id === openedId) {
        renameForm.hidden = true;
        get('rename').focus();
      }
      await refreshJobs();
      await loadHistory();
    } catch (error) {
      if (id === openedId) {
        get('name-error').textContent = localizeRequestError(error);
        get('name-error').hidden = false;
      }
    } finally {
      renameSubmit.disabled = false;
    }
  });

  function formatTime(value) {
    const seconds = Math.floor(Math.max(0, value));
    return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
  }

  function draw() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!context || !width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    const pixels = [Math.round(width * ratio), Math.round(height * ratio)];
    if (canvas.width !== pixels[0] || canvas.height !== pixels[1]) [canvas.width, canvas.height] = pixels;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const styles = getComputedStyle(canvas);
    const accent = styles.getPropertyValue('--accent');
    const scale = width / (duration || 1);
    const from = drag?.active ? Math.min(drag.from, drag.to) : loopStart;
    const to = drag?.active ? Math.max(drag.from, drag.to) : loopEnd;
    if (to !== null && to > from) {
      context.fillStyle = accent;
      context.globalAlpha = 0.18;
      context.fillRect(from * scale, 0, (to - from) * scale, height);
      context.globalAlpha = 1;
    }
    context.strokeStyle = styles.getPropertyValue('--muted');
    context.beginPath();
    const middle = height / 2;
    if (waveform?.peaks?.length) {
      waveform.peaks.forEach(([low, high], index, peaks) => {
        const x = ((index + 0.5) / peaks.length) * waveform.duration * scale;
        context.moveTo(x, middle - Math.min(1, high) * middle * 0.92);
        context.lineTo(x, middle - Math.max(-1, low) * middle * 0.92);
      });
    } else {
      context.moveTo(0, middle);
      context.lineTo(width, middle);
    }
    context.stroke();
    context.fillStyle = accent;
    context.fillRect(Math.min(width - 2, position * scale), 0, 2, height);
  }

  function updateClock() {
    seek.max = String(duration);
    seek.value = String(position);
    seek.setAttribute('aria-valuetext', formatTime(position) + ' / ' + formatTime(duration));
    get('clock').textContent = formatTime(position) + ' / ' + formatTime(duration);
    draw();
  }

  function updateControls() {
    const unavailable = !ready || !duration;
    play.disabled = unavailable;
    play.textContent = t(playing ? 'results.pause' : 'results.play');
    seek.disabled = startField.disabled = endField.disabled = repeat.disabled = unavailable;
    get('clear-loop').disabled = unavailable || !repeat.checked && loopEnd === null;
    seek.setAttribute('aria-label', t('results.position'));
    startField.max = endField.max = String(duration);
  }

  function selection(from, to) {
    loopStart = clamp(from, duration);
    loopEnd = clamp(to, duration);
    startField.value = String(Math.round(loopStart * 1000) / 1000);
    endField.value = String(Math.round(loopEnd * 1000) / 1000);
    draw();
    updateControls();
  }

  function bounds() {
    const length = audio.duration;
    if (!repeat.checked || !Number.isFinite(length)) return null;
    const end = Math.min(loopEnd ?? length, length);
    return end - loopStart >= 0.05 ? [loopStart, end] : null;
  }

  function go(time) {
    position = clamp(time, duration);
    if (ready) audio.currentTime = clamp(position, audio.duration);
    updateClock();
  }

  function advance() {
    if (!playing || !ready || audio.paused) return;
    const loop = bounds();
    if (loop && audio.currentTime >= loop[1]) audio.currentTime = loop[0];
    position = audio.currentTime;
    updateClock();
    animation = requestAnimationFrame(advance);
  }

  function pause() {
    playing = false;
    cancelAnimationFrame(animation);
    audio.pause();
    video.pause();
    updateControls();
  }

  function resume() {
    const loop = bounds();
    if (loop && (audio.currentTime < loop[0] || audio.currentTime >= loop[1])) go(loop[0]);
    else if (audio.currentTime >= audio.duration) go(0);
    playing = true;
    updateControls();
    const key = selected?.key;
    audio.play().catch(error => {
      if (error.name !== 'AbortError' && selected?.key === key && playing) {
        pause();
        get('play-error').textContent = t('results.playError');
      }
    });
  }

  async function loadWaveform(track) {
    waveformRequest?.abort();
    waveform = waveformCache.get(track?.key);
    draw();
    const status = get('waveform-message');
    status.hidden = true;
    if (!track || waveform || track.name.endsWith('.mp4')) return;
    const controller = new AbortController();
    waveformRequest = controller;
    status.textContent = t('resultsWorkspace.loadingWaveform');
    status.hidden = false;
    try {
      const response = await fetch(api + '/jobs/' + encodeURIComponent(track.job.id)
        + '/waveform/' + encodeURIComponent(track.name), { signal: controller.signal });
      if (!response.ok) throw new Error('Waveform unavailable');
      const data = await response.json();
      if (!(data.duration > 0) || !Array.isArray(data.peaks) || !data.peaks.length) throw new Error('Waveform unavailable');
      if (waveformCache.size >= 32) waveformCache.delete(waveformCache.keys().next().value);
      waveformCache.set(track.key, data);
      if (controller.signal.aborted || selected?.key !== track.key || !dialog.open) return;
      status.hidden = true;
      waveform = data;
      duration = Math.max(duration, data.duration);
      updateControls();
      updateClock();
    } catch {
      if (!controller.signal.aborted && selected?.key === track.key && dialog.open) {
        status.textContent = t('resultsWorkspace.waveformUnavailable');
      }
    }
  }

  function showTrack(track) {
    if (!track || selected?.key === track.key) return;
    const continuePlaying = playing;
    if (selected && !selected.name.endsWith('.mp4') && !track.name.endsWith('.mp4')) previousTrack = selected;
    pause();
    ready = false;
    selected = track;
    const isVideo = track.name.endsWith('.mp4');
    get('audio-panel').hidden = video.hidden = true;
    get('play-error').textContent = '';
    if (isVideo) {
      video.src = track.url;
      video.hidden = false;
    } else {
      video.removeAttribute('src');
      video.load();
      audio.src = track.url;
      get('audio-panel').hidden = false;
      playing = continuePlaying;
    }
    loadWaveform(track);
    paintTracks(true);
    paintSongActions(family());
    updateControls();
    updateClock();
  }

  function paintTracks(revealStage = false) {
    const buttons = get('tracks').querySelectorAll('button');
    for (const item of buttons) {
      item.setAttribute('aria-pressed', String(item.dataset.track === selected?.key));
      if (revealStage && item.dataset.track === selected?.key) {
        const stages = item.closest('details');
        if (stages) stages.open = true;
      }
    }
    compare.hidden = !selected || selected.name.endsWith('.mp4') || !previousTrack || previousTrack.key === selected.key;
    if (!compare.hidden) {
      const label = artifactLabel(previousTrack.name);
      const version = previousTrack.job.id === openedId ? '' : ' · ' + versionName(previousTrack.job);
      compare.textContent = t('resultsWorkspace.compare', { track: label + version });
    }
    const actions = get('actions');
    const catalog = getCatalog();
    const next = JSON.stringify([selected?.key, getLanguage(), selected?.job.version_name,
      Boolean(catalog?.engines?.['vocal-pitch']), catalog?.quick_video, catalog?.ffmpeg_available]);
    if (trackActionsState === next) return;
    trackActionsState = next;
    actions.replaceChildren();
    if (!selected) return;
    const track = selected;
    const { job, name } = track;
    const label = artifactLabel(name);
    get('track-title').textContent = label;
    const download = node('a', t(track.name.endsWith('.mp4') ? 'resultsWorkspace.exportVideo' : 'resultsWorkspace.exportAudio'),
      'button secondary');
    download.href = track.url;
    const extension = name.slice(name.lastIndexOf('.'));
    const title = safeFileName(job.version_name || sourceLabel?.(job) || jobTitle(job));
    const stem = safeFileName(label);
    download.download = (title && title !== stem ? title.slice(0, 110) + ' - ' : '') + stem.slice(0, 90) + extension;
    actions.append(download);
    if (openPitch && catalog?.engines?.['vocal-pitch']
        && (singer.test(name) || ['vocals.wav', 'original-vocals.wav', 'pitch-adjusted.wav'].includes(name))) {
      actions.append(button(t('pitch.title'), () => {
        pause();
        openPitch(job, track, label, position);
      }));
    }
    if (openQuickVideo && catalog?.quick_video && catalog.ffmpeg_available && /\.(wav|mp3)$/i.test(name)) {
      actions.append(button(t('video.title'), () => {
        pause();
        const versions = family();
        const parent = versions.find(item => item.id === job.parent_job_id);
        const mixStems = ['dry-vocals.wav', 'vocals.wav', 'original-vocals.wav', 'vocal-stage-input.wav', 'guide.wav'];
        const hasVocals = name === 'mix.wav' ? job.artifacts?.some(artifact => mixStems.includes(artifact.name)) :
          mixStems.includes(name) || /^(?:vocal-stage-(?:high-pass|dereverb|denoise|low-pass|restoration)|(?:replacement-)?(?:singer-\d+|singers-shared)|pitch-adjusted|mix-pitched-vocals)\.wav$/.test(name);
        openQuickVideo({ jobId: job.id, name, hasVocals,
          label: [job.version_name || sourceLabel?.(job) || versionName(job, parent), label].join(' · ') });
      }));
    }
  }

  function paintTrackList(tracks) {
    const next = JSON.stringify([getLanguage(), tracks.map(track => [track.key, track.url])]);
    if (trackListState === next) return;
    trackListState = next;
    const trackList = get('tracks');
    const focused = trackList.contains(document.activeElement) ? document.activeElement.dataset.track : null;
    const groups = { outputs: [], singers: [], stages: [] };
    for (const track of tracks) {
      const kind = mediaStage.test(track.name) ? 'stages' :
        singer.test(track.name.replace(/^replacement-/, '')) ? 'singers' : 'outputs';
      groups[kind].push(track);
    }
    trackList.replaceChildren();
    for (const [kind, group] of Object.entries(groups)) {
      if (!group.length) continue;
      const advanced = kind === 'stages' && (groups.outputs.length || groups.singers.length);
      const section = node(advanced ? 'details' : 'section', '', 'results-track-group');
      const title = node(advanced ? 'summary' : 'h3', t('resultsWorkspace.' + kind));
      const items = node('div', '', 'results-track-items');
      section.append(title, items);
      if (advanced) {
        section.open = stageTracksOpen || group.some(track => selected?.key === track.key);
        section.addEventListener('toggle', () => {
          if (section.isConnected) stageTracksOpen = section.open;
        });
      }
      for (const track of group) {
        const select = button(artifactLabel(track.name), () => showTrack(track), 'results-track');
        select.dataset.track = track.key;
        items.append(select);
        if (track.key === focused) requestAnimationFrame(() => {
          if (select.isConnected) select.focus({ preventScroll: true });
        });
      }
      trackList.append(section);
    }
  }

  function actionCard(parent, label, description, action, primary = false) {
    const card = node('div', '', 'results-edit-card');
    const control = button(t(label), action, primary ? 'button primary' : 'button secondary');
    control.dataset.resultAction = label;
    card.append(control, node('p', t(description), 'input-note'));
    parent.append(card);
  }

  function paintSongActions(jobs) {
    const actions = get('song-actions');
    const analysis = get('analysis-actions');
    const repair = get('repair-actions');
    const byId = new Map(jobs.map(item => [item.id, item]));
    const job = byId.get(openedId);
    const remixable = getCatalog()?.mix_remix_available && remixSources(job, jobs);
    const guidePitch = getCatalog()?.pre_swap_pitch_available ? savedGuidePitch(job, jobs) : undefined;
    const next = JSON.stringify([getLanguage(), openedId, job?.status, job?.retry_available, job?.mix_settings,
      remixable, guidePitch, jobs.filter(item => item.status === 'completed').map(item => [item.id, item.parent_job_id])]);
    if (songActionsState === next) return;
    songActionsState = next;
    const containers = [actions, analysis, repair];
    const focused = containers.some(container => container.contains(document.activeElement))
      ? document.activeElement.dataset.resultAction : null;
    for (const container of containers) container.replaceChildren();
    get('edit').hidden = analysis.hidden = true;
    if (openRemix && remixable) actionCard(actions, 'mix.remix', 'resultsWorkspace.remixCard', () => {
      pause();
      openRemix(job, remixable, job.kind === 'split' ? selected?.name : undefined);
    });
    if (openPreSwapRetake && guidePitch !== undefined) {
      actionCard(actions, 'mix.changePreSwap', 'resultsWorkspace.pitchCard', () => {
        pause();
        openPreSwapRetake(job, remixable, guidePitch);
      });
    }
    get('edit').hidden = !actions.children.length;
    if (focused) requestAnimationFrame(() => {
      for (const container of containers) {
        const target = [...container.querySelectorAll('button')].find(control => control.dataset.resultAction === focused);
        if (target && [dialog, document.body].includes(document.activeElement)) target.focus({ preventScroll: true });
      }
    });
    let split = job;
    const legacyReplacement = job?.kind === 'split-replace' && !job.retry_available
      && ['failed', 'cancelled'].includes(job.status);
    if (split?.status !== 'completed' && !legacyReplacement) return;
    let base = null;
    const visited = new Set();
    while (split && split.kind !== 'split' && !visited.has(split.id)) {
      visited.add(split.id);
      if (!base && split.kind === 'split-replace' && split.status === 'completed') base = split;
      split = byId.get(split.pitch_origin?.split_id || split.parent_job_id);
    }
    if (split?.kind !== 'split') return;
    if (assignSingers && split.artifacts?.some(artifact => singer.test(artifact.name))) {
      const adjustments = jobs.filter(item => item.kind === 'pitch' && item.status === 'completed'
        && item.pitch_origin?.split_id === split.id).reverse();
      const assign = () => {
        pause();
        const focusStem = selected?.job.pitch_origin?.stem ||
          selected?.name.replace(/^(?:replacement-|prepared-|pitched-|converted-)/, '').replace(/\.flac$/, '.wav');
        const available = selected?.job.pitch_origin?.split_id === split.id ? [...adjustments]
          .sort((a, b) => Number(b.id === selected.job.id) - Number(a.id === selected.job.id)) : adjustments;
        assignSingers(split, split.artifacts.filter(artifact => singer.test(artifact.name)),
          position, available, focusStem, base, job.mix_settings, family());
      };
      if (legacyReplacement) repair.append(button(t('results.reopenAssignment'), assign, 'button primary'));
      else actionCard(actions, base ? 'split.changeSelected' : 'split.assign', 'resultsWorkspace.singerCard', assign, !base);
    }
    if (openRerun && !legacyReplacement) {
      const rerun = button(t('split.rerun'), () => {
        pause();
        openRerun(split);
      }, 'text-button');
      rerun.dataset.resultAction = 'split.rerun';
      analysis.append(rerun);
      analysis.hidden = false;
    }
    get('edit').hidden = !actions.children.length && analysis.hidden;
  }

  function paintRecovery(job, jobs) {
    const actions = get('recovery');
    const pending = recoveryPending(job, jobs);
    const next = JSON.stringify([getLanguage(), job.id, job.status, job.retry_available, job.resume_stage,
      job.failed_stage, recoveryBusy, pending]);
    if (recoveryState === next) return;
    recoveryState = next;
    actions.replaceChildren();
    if (!['completed', 'failed', 'cancelled'].includes(job.status)) return;
    if (!canRecover(job)) {
      if (job.kind === 'split-replace' && job.status !== 'completed') {
        actions.append(node('p', t('results.noSavedAssignments'), 'input-note'));
      }
      return;
    }
    const modes = recoveryModes(job);
    for (const mode of modes) {
      const control = button(t(job.status === 'completed' ? 'results.runAgain' : 'results.' + mode), async () => {
        if (recoveryBusy) return;
        recoveryBusy = true;
        paintRecovery(job, jobs);
        const notice = get('recovery-message');
        notice.hidden = true;
        try {
          const queued = await queueRecovery(request, job, mode);
          await refreshJobs();
          if (dialog.open && openedId === job.id) pickVersion(queued.id);
        } catch (error) {
          if (openedId === job.id) {
            notice.textContent = localizeRequestError(error);
            notice.hidden = false;
          }
        } finally {
          recoveryBusy = false;
          if (openedId === job.id) paintRecovery(job, family());
        }
      }, mode === 'resume' || mode === modes[0] && job.status !== 'completed' ? 'button primary' :
        mode === 'retry' && modes.length > 1 ? 'text-button' : 'button secondary');
      control.disabled = recoveryBusy || pending;
      actions.append(control);
    }
    if (job.resume_stage) {
      const key = 'results.checkpoint.' + job.resume_stage;
      actions.append(node('p', t('results.checkpoint', { stage: t(key) }), 'input-note'));
    }
  }

  function paintJobState(job, jobs, tracks) {
    const inProgress = active.has(job.status);
    const guide = get('job-guide');
    const previous = get('last-playable');
    const progress = get('job-progress');
    const bar = get('progress-bar');
    const details = get('job-state');
    const phase = get('job-phase');
    const needsAttention = ['failed', 'cancelled'].includes(job.status);
    const failure = job.status === 'failed' && failureInfo?.(job);
    const label = failure?.stage || (inProgress && phaseLabel?.(job.phase));
    if (phase.textContent !== (label || '')) phase.textContent = label || '';
    phase.hidden = !label;
    details.hidden = !inProgress && !needsAttention && tracks.length > 0;
    details.dataset.status = job.status;
    guide.textContent = failure?.advice || t(inProgress ? 'resultsWorkspace.working' :
      needsAttention ? 'resultsWorkspace.stopped' : 'resultsWorkspace.noAudio');
    previous.hidden = !inProgress && !needsAttention ||
      !latestVersion(jobs.filter(item => item.id !== openedId), outputKind(job));
    get('listen-ready').hidden = !tracks.length;
    progress.hidden = !inProgress;
    const percent = inProgress && Number.isFinite(job.progress) ? clamp(job.progress, 100) : null;
    if (percent === null) bar.removeAttribute('value');
    else bar.value = percent;
    get('progress-number').textContent = percent === null ? '' : new Intl.NumberFormat(getLanguage(), {
      style: 'percent', maximumFractionDigits: 0,
    }).format(percent / 100);
  }

  function paintJobLog(job) {
    const next = JSON.stringify([getLanguage(), job.id, job.status, job.phase, job.stage_log,
      job.vocal_levels, job.assignment, job.failure]);
    if (jobLogState === next) return;
    jobLogState = next;
    const logList = get('logs');
    const oldLog = logList.querySelector('[data-job-log]');
    const section = node('section', '', 'results-log');
    section.dataset.job = job.id;
    renderLog(section, job);
    const details = section.querySelector('[data-job-log]');
    const scroll = oldLog?.querySelector('.job-log-list')?.scrollTop ?? 0;
    if (details) {
      if (oldLog && logList.firstElementChild.dataset.job === job.id) {
        details.open = oldLog.open;
        const assignment = details.querySelector('.job-assignment');
        if (assignment) assignment.open = Boolean(oldLog.querySelector('.job-assignment')?.open);
      } else {
        details.open = true;
      }
    }
    logList.replaceChildren(...(section.children.length ? [section] : []));
    const logBody = details?.querySelector('.job-log-list');
    if (logBody) logBody.scrollTop = scroll;
    get('no-log').hidden = Boolean(section.children.length);
  }

  function paintRecipe(job, jobs) {
    const container = get('recipe');
    const recipe = versionRecipe(job, jobs);
    container.hidden = job.kind === 'setup' || !(recipe.source || recipe.input || recipe.replacement ||
      recipe.voices?.length || Object.keys(recipe.processing || {}).length);
    if (container.hidden) return;
    const input = jobs.find(item => item.id === recipe.input?.job_id && item.id !== job.id);
    const inputDate = recipe.input && versionTime(recipe.input)?.toLocaleString(getLanguage(), {
      dateStyle: 'medium', timeStyle: 'short',
    });
    const inputName = recipe.input?.version_name || (input
      ? versionName(input, jobs.find(item => item.id === input.parent_job_id)) : inputDate);
    const next = JSON.stringify([getLanguage(), job.id, job.kind, recipe, inputName, Boolean(input)]);
    if (recipeState === next) return;
    recipeState = next;
    const settings = get('recipe-settings');
    if (recipeJobId !== job.id) settings.open = false;
    recipeJobId = job.id;
    const processing = get('recipe-processing');
    renderVersionRecipe(get('recipe-summary'), processing, recipe, artifactLabel, inputName,
      input && (() => pickVersion(input.id, { track: recipe.input.stem, focus: true })), job);
    settings.hidden = !processing.childElementCount;
  }

  function update() {
    if (!dialog.open) return;
    const jobs = family();
    const job = jobs.find(item => item.id === openedId);
    if (!job) return;
    const catalog = getCatalog();
    const nextSignature = JSON.stringify([openedId, getLanguage(), jobs, catalog?.quick_video,
      catalog?.ffmpeg_available, catalog?.mix_remix_available, catalog?.pre_swap_pitch_available,
      Boolean(catalog?.engines?.['vocal-pitch'])]);
    if (nextSignature === signature) return;
    signature = nextSignature;
    const root = jobs.find(item => item.id === rootId) || job;
    const parent = jobs.find(item => item.id === job.parent_job_id);
    const songName = root.version_name || sourceLabel?.(root) || jobTitle(root);
    const selectedName = versionName(job, parent);
    get('title').textContent = songName;
    const status = get('status');
    status.textContent = t('queue.status.' + job.status);
    status.className = 'badge ' + job.status;
    const showHistory = job.kind !== 'setup';
    get('tab-versions').hidden = get('version-header').hidden = !showHistory;
    get('version-title').textContent = job.id === root.id && selectedName === songName
      ? t('resultsWorkspace.originalVersion') : selectedName;
    get('version-change').textContent = [
      (job.version_name || parent) && versionChange(job, parent),
      (job.version_name || !parent) && versionTime(job)?.toLocaleString(getLanguage(), {
        dateStyle: 'medium', timeStyle: 'short',
      }),
      parent && t('results.branchedFrom', {
        version: versionName(parent, jobs.find(item => item.id === parent.parent_job_id)),
      }),
    ].filter(Boolean).join(' · ');
    if (showHistory) paintHistory(jobs);
    const tracks = mediaFor(job).sort((a, b) => stageRank(a.name) - stageRank(b.name));
    get('tab-listen').hidden = get('body').hidden = !tracks.length;
    if (get('tab-' + view).hidden) view = 'details';
    chooseView(view);
    paintTrackList(tracks);
    if (!selected || !tracks.some(track => track.key === selected.key)) {
      if (tracks.length) {
        showTrack(tracks.find(track => track.name === (preferredTrack || selected?.name))
          || trackPriority.map(name => tracks.find(track => track.name === name)).find(Boolean)
          || tracks[0]);
      } else {
        pause();
        selected = null;
      }
    }
    preferredTrack = undefined;
    paintTracks();
    paintSongActions(jobs);
    paintRecovery(job, jobs);
    paintJobState(job, jobs, tracks);
    paintRecipe(job, jobs);
    paintJobLog(job);
    updateControls();
  }

  audio.addEventListener('loadedmetadata', () => {
    if (!selected || audio.currentSrc !== selected.url || !Number.isFinite(audio.duration)) return;
    duration = Math.max(duration, audio.duration);
    const previous = clamp(position, audio.duration);
    ready = true;
    audio.currentTime = previous;
    if (playing && previous < audio.duration) resume();
    else pause();
    updateClock();
  });
  audio.addEventListener('playing', () => {
    cancelAnimationFrame(animation);
    advance();
  });
  audio.addEventListener('ended', () => {
    const loop = bounds();
    if (playing && loop) {
      go(loop[0]);
      resume();
    } else {
      position = audio.duration;
      pause();
      updateClock();
    }
  });
  audio.addEventListener('error', () => {
    if (audio.getAttribute('src') && selected && !selected.name.endsWith('.mp4')) {
      pause();
      get('play-error').textContent = t('results.playError');
    }
  });
  play.addEventListener('click', () => playing ? pause() : resume());
  seek.addEventListener('input', () => go(seek.valueAsNumber));
  function updateLoop() {
    const from = startField.valueAsNumber;
    const to = endField.value ? endField.valueAsNumber : duration;
    const valid = Number.isFinite(from) && Number.isFinite(to) && from >= 0 && to <= duration && to - from >= 0.05;
    if (valid) selection(from, to);
    else {
      repeat.checked = false;
      if (to - from < 0.05) endField.setCustomValidity(t('results.loopError'));
      endField.reportValidity();
    }
  }
  for (const field of [startField, endField]) {
    field.addEventListener('input', () => endField.setCustomValidity(''));
    field.addEventListener('change', updateLoop);
  }
  repeat.addEventListener('change', () => {
    if (repeat.checked) updateLoop();
    updateControls();
  });
  get('clear-loop').addEventListener('click', () => {
    loopStart = 0;
    loopEnd = null;
    repeat.checked = false;
    startField.value = '0';
    endField.value = '';
    endField.setCustomValidity('');
    updateControls();
    draw();
  });
  const point = event => {
    const rect = canvas.getBoundingClientRect();
    return clamp((event.clientX - rect.left) / rect.width * duration, duration);
  };
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || !ready) return;
    canvas.setPointerCapture(event.pointerId);
    drag = { from: point(event), x: event.clientX };
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag) return;
    drag.active ||= Math.abs(event.clientX - drag.x) >= 5;
    drag.to = point(event);
    draw();
  });
  canvas.addEventListener('pointerup', event => {
    if (!drag) return;
    const from = Math.min(drag.from, point(event));
    const to = Math.max(drag.from, point(event));
    if (drag.active && to - from >= 0.05) {
      selection(from, to);
      repeat.checked = true;
      get('loop-settings').open = true;
      go(from);
    } else go(point(event));
    drag = null;
    draw();
  });
  canvas.addEventListener('pointercancel', () => {
    drag = null;
    draw();
  });
  new ResizeObserver(draw).observe(canvas);

  dialog.addEventListener('close', () => {
    pause();
    waveformRequest?.abort();
    for (const media of [audio, video]) {
      media.removeAttribute('src');
      media.load();
    }
    selected = null;
    previousTrack = undefined;
    ready = false;
  });

  return {
    update,
    selectQueued(id) {
      if (dialog.open && family().some(job => job.id === id)) pickVersion(id);
    },
    open(id, { exact = false, initialView } = {}) {
      const job = getJobs().find(item => item.id === id);
      if (!job || dialog.open) return;
      const root = job.song_job_id || id;
      if (root !== rootId) {
        duration = position = loopStart = 0;
        loopEnd = null;
        repeat.checked = false;
        get('loop-settings').open = false;
        startField.value = '0';
        endField.value = '';
        endField.setCustomValidity('');
      }
      rootId = root;
      history = [];
      renameForm.hidden = true;
      get('history-error').hidden = true;
      get('recovery-message').hidden = true;
      // The main job opens the newest playable result. History buttons choose an exact version.
      const selectLatest = !exact && id === root && job.status === 'completed';
      openedId = selectLatest ? latestVersion(family(), outputKind(job))?.id || id : id;
      const initial = family().find(item => item.id === openedId) || job;
      const defaultView = mediaFor(initial).length ? 'listen' : 'details';
      view = viewTabs.some(tab => tab.dataset.resultsView === initialView) ? initialView : defaultView;
      selected = null;
      previousTrack = undefined;
      stageTracksOpen = false;
      historyState = trackListState = trackActionsState = songActionsState = recoveryState = jobLogState = undefined;
      signature = undefined;
      drag = null;
      dialog.scrollTop = 0;
      dialog.showModal();
      update();
      get('title').focus();
      if (job.kind !== 'setup') void loadHistory(selectLatest);
    },
  };
}
