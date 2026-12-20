import { getLanguage, LANGUAGES, t } from './locale.js';
import { masteringControls } from './mix-controls.js';
import { bindPromptEditor } from './song-prompt.js';
import { MASTERING_ENGINE, SEPARATION_ENGINE, isVocalStemArtifact, masteringPresets, musicTask,
  arrangementProfiles, musicProfiles as profiles, preferredMusicProfile, selectableMusicEngine } from './workflows.js';
import { bindMusicTuning, clipBounds, conditioningOptions, createPreparationApproval, musicalKey, musicSolver,
  paintExpansionOption, paintMusicSolver, paintMusicSteps, promptMetadata, promptMode, promptSeed, referenceRole,
  sectionMarkers, tuningSettings } from './conditioning-ui.js';
import { importYoutubeAudio, importedYoutubeSource, youtubeAudioSelection } from './youtube-audio.js';
import { loadRemixDrafts, remixTools, saveRemixDrafts, transformDraftFromRender } from './music-drafts.js';

export const transformTools = remixTools;
export const canEditMusicTransform = job => Boolean(transformDraftFromRender(job));
const defaults = {
  cover: { strength: 45, cover_mode: 'restyle' },
  repaint: { strength: 75, crossfade: 0.06, context: 8 },
  mashup: { strength: 45, normalize_inputs: true, auto_align: true, cover_mode: 'restyle' },
  vocal2bgm: { strength: 25, extract_vocals: true, output_mode: 'backing', vocal_gain: 0, backing_gain: -6,
    accompaniment_mode: 'guide', backing_cleanup: 'auto' },
};
const instrumentNames = ['drums', 'bass', 'guitar', 'keyboard', 'percussion', 'strings', 'synth', 'fx', 'brass', 'woodwinds'];
const emptySource = () => ({ weight: '50', offset: '0' });
const byId = id => document.getElementById(id);
const sourceControl = (source, name) => source.node.querySelector('[data-source-' + name + ']');
const selectedSource = source => source?.file || source?.asset || source?.staged;
const pendingLink = source => Boolean(source.youtubeController || source.youtubeDraft);
const vacantSource = source => !selectedSource(source) && !source.pendingFile && !pendingLink(source);
const sourceFields = ['weight', 'bpm', 'offset', 'key', 'start', 'end'];
const styleReferenceLimit = 36;
const minimumRepaint = 0.25;
export const isVocalStem = isVocalStemArtifact;

export function transformProfile(tool, catalog, values = {}) {
  const arrangement = preferredMusicProfile(catalog, true);
  const mode = tool === 'vocal2bgm' ? values.accompaniment_mode || (arrangement ? 'complete' : 'guide') : '';
  let selected = Object.hasOwn(profiles, values.music_profile) ? values.music_profile : undefined;
  if (mode === 'complete' && !arrangementProfiles.includes(selected)) selected = arrangement || 'base';
  return { music_profile: selected || preferredMusicProfile(catalog) || 'compact', accompaniment_mode: mode };
}

export function repaintSelection(start, end, duration) {
  if (!Number.isFinite(start) || !Number.isFinite(end) || !Number.isFinite(duration) || start < 0 ||
      end - duration >= .01) return null;
  const boundary = Math.min(end, duration);
  return boundary - start >= minimumRepaint - 1e-9 ? { start, end: boundary } : null;
}

export function accompanimentIsolation(extract, reusable, range) {
  if (!extract) return 'already-isolated';
  return reusable && range && !range.start_time && range.end_time == null ? 'reuse' : 'separate';
}

export function styleExcerpt(bounds, duration) {
  if (!bounds) return null;
  const limit = (bounds.start_time ?? 0) + styleReferenceLimit;
  const end = bounds.end_time ?? duration;
  return end > limit ? { ...bounds, end_time: limit } : bounds;
}

export function sourceExcerptIdentity(asset, bounds, duration) {
  return JSON.stringify([...asset, bounds?.start_time ?? 0, bounds?.end_time ?? duration ?? null]);
}

export function transformSettings(tool, values) {
  const complete = tool === 'vocal2bgm' && values.accompaniment_mode === 'complete';
  const cover = tool === 'cover' || tool === 'mashup';
  const flow = cover && values.flow_edit_morph === true;
  const settings = { device: values.device || 'auto' };
  const defaultStrength = cover && values.cover_mode === 'preserve' ? 85 : defaults[tool].strength;
  if (!complete && !flow) settings.strength = Number(values.strength ?? defaultStrength) / 100;
  if (complete) settings.music_profile = arrangementProfiles.includes(values.music_profile) ? values.music_profile : 'base';
  else if (Object.hasOwn(profiles, values.music_profile)) settings.music_profile = values.music_profile;
  const solver = musicSolver(values.solver);
  if (solver) settings.solver = solver;
  Object.assign(settings, tuningSettings(values, settings.music_profile || 'compact', flow));
  for (const key of ['prompt', 'lyrics', 'keyscale']) {
    if (values[key]?.trim() && !(key === 'lyrics' && values.instrumental && ['cover', 'mashup'].includes(tool))) {
      settings[key] = values[key].trim();
    }
  }
  for (const key of ['seed', 'steps', 'bpm', 'timesignature']) {
    if (values[key] !== '' && values[key] != null) settings[key] = Number(values[key]);
  }
  if (cover) {
    if (values.cover_mode) settings.cover_mode = values.cover_mode;
    if (flow) {
      settings.flow_edit_morph = true;
      for (const key of ['flow_edit_source_caption', 'flow_edit_source_lyrics']) {
        if (values[key]?.trim()) settings[key] = values[key].trim();
      }
      for (const key of ['flow_edit_n_min', 'flow_edit_n_max', 'flow_edit_n_avg']) {
        if (values[key] !== '' && values[key] != null) settings[key] = Number(values[key]);
      }
    } else if (values.cover_noise_strength != null) {
      settings.cover_noise_strength = values.cover_noise_strength === ''
        ? (settings.cover_mode === 'preserve' ? .25 : .12) : Number(values.cover_noise_strength);
    }
    settings.instrumental = Boolean(values.instrumental);
    if (values.duration) settings.duration = Number(values.duration);
  }
  if (tool === 'mashup') {
    settings.normalize_inputs = Boolean(values.normalize_inputs);
    settings.auto_align = Boolean(values.auto_align);
  }
  if (tool === 'repaint') {
    for (const key of ['start_time', 'end_time', 'crossfade', 'context']) {
      if (values[key] !== '' && values[key] != null) settings[key] = Number(values[key]);
    }
  }
  if (tool === 'vocal2bgm') {
    if (values.accompaniment_mode) settings.accompaniment_mode = values.accompaniment_mode;
    if (complete && values.accompaniment_tracks?.length) settings.accompaniment_tracks = [...values.accompaniment_tracks];
    if (['auto', 'on', 'off'].includes(values.backing_cleanup) && !complete) settings.backing_cleanup = values.backing_cleanup;
    settings.extract_vocals = Boolean(values.extract_vocals);
    settings.output_mode = values.output_mode;
    if (Object.hasOwn(masteringPresets, values.mastering)) settings.mastering = values.mastering;
    if (values.timing_cues?.trim()) settings.timing_cues = values.timing_cues.trim();
    if (values.output_mode === 'mix') {
      for (const key of ['vocal_gain', 'backing_gain']) {
        if (values[key] !== '' && values[key] != null) settings[key] = Number(values[key]);
      }
    }
  }
  return settings;
}

function audioStamp(seconds) {
  const hundredths = Math.round(seconds * 100);
  const whole = Math.floor(hundredths / 100);
  const remainder = hundredths % 100;
  const decimals = remainder ? '.' + String(remainder).padStart(2, '0') : '';
  return Math.floor(whole / 60) + ':' + String(whole % 60).padStart(2, '0') + decimals;
}

function safeAsset(source) {
  const id = source?.jobId;
  const name = source?.name;
  if (typeof id !== 'string' || !/^[a-z0-9_-]{1,100}$/i.test(id) ||
      typeof name !== 'string' || !/^[\w.-]+\.(?:wav|mp3|flac|ogg|m4a)$/i.test(name)) return null;
  return { jobId: id, name, label: source.label || name, duration: source.duration,
    hasReusableStems: source.hasReusableStems === true };
}

export function bindMusicTransform({ request, stageUpload, invalidateUpload, localizeRequestError, onQueued,
  followRender, openSetup, refresh, openWorkspace, deviceLabel, artifactLabel = name => name, preview,
  onCreateReferencesChange = () => {} }) {
  const form = byId('transform-form');
  const cards = byId('transform-sources');
  const createCards = byId('music-reference-cards');
  const createAdd = byId('music-add-reference');
  const sourceTemplate = byId('transform-source-template');
  const picker = byId('transform-mix-picker');
  const list = byId('transform-mix-list');
  const regionHandles = [byId('transform-range-start'), byId('transform-range-end')];
  const listenRegion = byId('transform-listen-region');
  const tuning = bindMusicTuning('transform', () => {
    approval.clear();
    clearError();
    if (notice?.key === 'conditioning.previewApproved') showNotice(null);
    paint();
    saveDraft();
  });
  const inputs = [...form.querySelectorAll('input[name],select[name],textarea[name]')];
  const field = name => inputs.find(input => input.name === name);
  for (const [code, name] of Object.entries(LANGUAGES)) {
    const option = new Option(name, code);
    option.lang = code;
    field('language').add(option);
  }
  const toolButtons = [...document.querySelectorAll('[data-transform-tool]')];
  const states = new Map();
  const createSources = [];
  const render = byId('transform-render');
  const add = byId('transform-add-source');
  const arrangement = byId('transform-instrument-options');
  const instrumentGroup = byId('transform-instrument-tracks');
  const instruments = instrumentNames.map(name => {
    const label = document.createElement('label');
    const input = document.createElement('input');
    const text = document.createElement('span');
    input.type = 'checkbox';
    label.append(input, text);
    instrumentGroup.append(label);
    return { name, input, text };
  });
  const approval = createPreparationApproval();
  const start = field('start_time'), end = field('end_time');
  const lyrics = byId('transform-lyrics-fields'), advanced = byId('transform-advanced');
  const editor = bindPromptEditor({
    prompt: field('prompt'), lyrics: field('lyrics'), language: field('language'),
    rewrite: field('rewrite_mode'), undo: byId('transform-undo-song-prompt'),
    onChange(key) {
      approval.clear();
      if (field('lyrics').value && !lyrics.hidden) lyrics.open = true;
      saveDraft();
      showNotice({ key });
    },
  });
  const mastering = masteringControls(byId('transform-mastering-controls'), {
    setupMastering: () => openSetup('mastering'), onMasteringChange: () => { paint(); saveDraft(); },
  });
  let tool = 'cover';
  let catalog, connected, submitting, notice, invalid, queued;
  let selectedRegion, previewFrame, pickerSelect, previewOpener, pickerRequest, pickerCursor, pickerLoading, pickerTerm, pickerPurpose;
  let renderedDevices = '';
  let createBusy = false;
  let nextReference = 0;
  let previousDraft;
  const state = () => states.get(tool);
  const conditioning = () => catalog?.conditioning_available === true;
  const complete = () => tool === 'vocal2bgm' && field('accompaniment_mode').value === 'complete';
  const profile = () => field('music_profile').value || 'compact';
  const musicEngine = () => catalog?.engines?.[profiles[profile()]];
  const capabilities = () => musicEngine()?.capabilities;
  const styleAvailable = () => conditioning() && Boolean(capabilities()) &&
    ['cover', 'vocal2bgm'].includes(tool);
  const renderLimit = () => capabilities()?.duration_limits?.[field('device').value] || capabilities()?.max_seconds || 180;
  const promptContext = () => tool === 'repaint' ? 'repaint' : tool === 'vocal2bgm' ? 'accompaniment' :
    field('instrumental').checked ? 'instrumental' : 'song';
  const hasPromptInput = () => Boolean(field('prompt').value.trim() ||
    (['song', 'repaint'].includes(promptContext()) && field('lyrics').value.trim()));
  const isolation = () => {
    const source = state().sources[0];
    return accompanimentIsolation(field('extract_vocals').checked, source.asset?.hasReusableStems,
      conditioning() ? crop(source) : {});
  };
  const requiresBackingIsolation = () => !catalog?.accompaniment_cleanup_options || complete() ||
    field('backing_cleanup').value === 'on';

  function values() {
    const settings = Object.fromEntries(inputs.map(input => [input.name, input.type === 'checkbox' ? input.checked : input.value]));
    if (state()) settings.strengthTouched = state().strengthTouched;
    if (tool === 'vocal2bgm') settings.accompaniment_tracks = instruments.filter(({ input }) => input.checked).map(({ name }) => name);
    return settings;
  }

  function sourceSnapshot(source) {
    return { selected: selectedSource(source), pendingFile: source.pendingFile, youtubeDraft: source.youtubeDraft,
      style: source.style, ...Object.fromEntries(sourceFields.map(key => [key, sourceControl(source, key).value])) };
  }

  function saveDraft() {
    if (!state()) return;
    state().values = { ...values(), mastering: mastering.selected() };
    saveRemixDrafts({ active: tool, previous: previousDraft, drafts: Object.fromEntries([...states].map(([id, draft]) =>
      [id, { values: draft.values, sources: draft.sources.map(sourceSnapshot) }])) });
  }

  function restoreSource(reference, workspace) {
    const source = { ...emptySource(), ...reference, workspace };
    if (workspace === 'create') source.index = nextReference++;
    sourceCard(source);
    if (reference.selected) setSource(source, reference.selected, true);
    source.pendingFile = reference.pendingFile;
    source.youtubeDraft = reference.youtubeDraft;
    if (source.youtubeDraft) {
      source.youtubeOpen = true;
      for (const field of ['url', 'start', 'end']) {
        sourceControl(source, 'youtube-' + field).value = source.youtubeDraft[field];
      }
      sourceControl(source, 'youtube-range').open = Boolean(source.youtubeDraft.start || source.youtubeDraft.end);
    }
    return source;
  }

  function restoreTool(id, draft = {}) {
    const sources = (draft.sources || []).map(reference => restoreSource({
      ...reference, style: id !== 'mashup' && Boolean(reference.style),
    }));
    const minimum = id === 'mashup' ? 2 : 1;
    while (sources.length < minimum) sources.push(restoreSource({}));
    const restored = Object.fromEntries(Object.entries(draft.values || {}).filter(([, value]) => value != null));
    const options = transformProfile(id, catalog, restored);
    if (restored.dcw_enabled != null) restored.dcw_enabled = String(restored.dcw_enabled);
    return { values: { ...defaults[id], ...restored, ...options, solver: musicSolver(restored.solver) }, sources,
      strengthTouched: restored.strengthTouched ?? (restored.strength != null),
      pendingProfile: catalog ? null : restored, controls: new Map() };
  }

  function chooseProfile() {
    const draft = state();
    if (!draft.pendingProfile || !catalog) return;
    const options = transformProfile(tool, catalog, draft.pendingProfile);
    field('music_profile').value = options.music_profile;
    field('accompaniment_mode').value = options.accompaniment_mode;
    draft.pendingProfile = null;
    draft.profile = options.music_profile;
  }

  function switchProfile(next) {
    const draft = state();
    draft.pendingProfile = null;
    if (next === draft.profile) return;
    // Per-model overrides keep a quick 8-step preview from becoming an 8-step full arrangement.
    const keys = ['steps', 'guidance_scale', 'solver', 'dcw_enabled', 'use_adg', 'cfg_interval_start', 'cfg_interval_end'];
    const current = values();
    draft.controls.set(draft.profile, Object.fromEntries(keys.map(key => [key, current[key]])));
    const previous = draft.controls.get(next);
    for (const key of keys) {
      if (field(key).type === 'checkbox') field(key).checked = previous?.[key] === true;
      else field(key).value = previous?.[key] || '';
    }
    field('music_profile').value = next;
    draft.profile = next;
  }

  function showNotice(next) {
    if (arguments.length) notice = next;
    const target = byId('transform-status');
    const message = notice?.detail ? localizeRequestError(notice.detail) : notice?.key ? t(notice.key, notice.args) : '';
    if (target.textContent !== message) target.textContent = message;
    target.hidden = !message;
    target.classList.toggle('error', Boolean(notice?.error));
    target.setAttribute('role', notice?.error ? 'alert' : 'status');
  }

  function clearError() {
    invalid?.removeAttribute('aria-invalid');
    invalid = null;
    if (notice?.error) showNotice(null);
  }

  function problem(key, target, args) {
    clearError();
    showNotice({ key, error: true, args });
    if (!target) return null;
    invalid = target;
    target.setAttribute('aria-invalid', 'true');
    for (let section = target.closest('details'); section; section = section.parentElement?.closest('details')) {
      section.open = true;
    }
    target.focus();
    return null;
  }

  function repaintRange() {
    if (tool !== 'repaint') return;
    const source = state().sources[0];
    const player = source.node.querySelector('audio');
    const total = source.duration;
    const metadata = Number.isFinite(total) && total > 0;
    const ready = metadata && player.readyState >= 1 && !submitting;
    byId('transform-timeline').hidden = !metadata;
    byId('transform-set-start').disabled = byId('transform-set-end').disabled = !ready;
    listenRegion.disabled = !ready || !repaintSelection(start.valueAsNumber, end.valueAsNumber, total);
    const label = selectedRegion ? 'video.pausePreview' : 'transform.listenRegion';
    const listenText = t(label);
    listenRegion.dataset.i18n = label;
    if (listenRegion.textContent !== listenText) listenRegion.textContent = listenText;
    listenRegion.setAttribute('aria-pressed', String(Boolean(selectedRegion)));
    if (!metadata) {
      start.removeAttribute('max');
      end.removeAttribute('max');
      return;
    }
    start.max = String(total);
    end.max = String(Math.ceil(total * 100) / 100);
    const first = Number.isFinite(start.valueAsNumber) ? Math.min(start.valueAsNumber, total) : 0;
    const last = Number.isFinite(end.valueAsNumber) ? Math.min(Math.max(end.valueAsNumber, first), total) : total;
    for (const [index, point] of [first, last].entries()) {
      const handle = regionHandles[index];
      handle.max = end.max;
      handle.value = String(point);
      handle.disabled = !ready || total < minimumRepaint;
      handle.setAttribute('aria-valuetext', audioStamp(point));
    }
    const rail = byId('transform-edit-rail');
    rail.style.setProperty('--trim-start', first / total * 100 + '%');
    rail.style.setProperty('--trim-end', last / total * 100 + '%');
    byId('transform-range-display').textContent = t('transform.sourceTime', {
      position: audioStamp(player.currentTime || 0), length: audioStamp(total),
    });
  }

  function stopSectionPreview(pause = true) {
    if (!selectedRegion) return;
    const { player } = selectedRegion;
    selectedRegion = undefined;
    cancelAnimationFrame(previewFrame);
    if (pause) player.pause();
    repaintRange();
  }

  function watchSectionPreview() {
    if (!selectedRegion) return;
    const { player, start: first, end: last } = selectedRegion;
    if (player.currentTime >= last || player.currentTime < first - .05) {
      stopSectionPreview();
      if (player.currentTime >= last) player.currentTime = last;
      return;
    }
    previewFrame = requestAnimationFrame(watchSectionPreview);
  }

  function release(source) {
    const player = source.node?.querySelector('audio');
    source.youtubeController?.abort();
    source.cropEnd = undefined;
    player?.pause();
    if (source.url?.startsWith('blob:')) URL.revokeObjectURL(source.url);
    if (player?.hasAttribute('src')) {
      player.removeAttribute('src');
      player.load();
    }
  }

  function setSource(source, selected, restoring = false) {
    const priorFile = source.file || source.pendingFile;
    const sameFile = selected instanceof File && priorFile && ['name', 'size', 'lastModified'].every(key => selected[key] === priorFile[key]);
    const sameAsset = source.asset && selected?.jobId === source.asset.jobId && selected?.name === source.asset.name;
    const sameImport = source.staged && selected?.upload_id === source.staged.upload_id;
    const preserveSettings = restoring || sameFile || sameAsset || sameImport;
    release(source);
    if (!preserveSettings) {
      for (const key of ['start', 'end', 'bpm', 'key']) sourceControl(source, key).value = '';
      sourceControl(source, 'offset').value = '0';
    }
    delete source.file;
    delete source.asset;
    delete source.staged;
    delete source.pendingFile;
    delete source.duration;
    delete source.url;
    source.youtubeDraft = undefined;
    source.youtubeOpen = false;
    source.youtubeStatus = null;
    for (const name of ['url', 'start', 'end']) sourceControl(source, 'youtube-' + name).value = '';
    if (selected instanceof File) {
      source.file = selected;
      source.url = URL.createObjectURL(selected);
    } else {
      const asset = safeAsset(selected);
      if (asset) {
        source.asset = asset;
        source.duration = asset.duration;
        source.url = '/api/akustia/jobs/' + encodeURIComponent(asset.jobId) + '/assets/' + encodeURIComponent(asset.name);
      } else if (/^[a-f0-9]{32}$/.test(selected?.upload_id || '')) {
        source.staged = selected;
        source.duration = selected.duration;
        source.url = '/api/akustia/uploads/' + encodeURIComponent(selected.upload_id) + '/audio';
        if (selected.origin?.kind === 'youtube') {
          sourceControl(source, 'youtube-url').value = selected.origin?.url ?? '';
          sourceControl(source, 'youtube-start').value = selected.origin?.start ?? '';
          sourceControl(source, 'youtube-end').value = selected.origin?.end ?? '';
        }
      }
      source.node.querySelector('[data-source-file]').value = '';
    }
    if (source.url) {
      const player = source.node.querySelector('audio');
      player.src = source.url;
    }
    if (restoring) return;
    if (!preserveSettings && tool === 'repaint' && source === state()?.sources[0]) {
      start.value = '';
      end.value = '';
    }
    if (source.workspace === 'create') {
      paintCreateSources();
      onCreateReferencesChange();
    } else {
      if (!preserveSettings && tool === 'vocal2bgm' && source === state().sources[0]) {
        field('extract_vocals').checked = !isVocalStem(source.asset?.name);
      }
      clearError();
      paint();
      saveDraft();
    }
  }

  function paintYoutube(source, busy) {
    const control = name => sourceControl(source, name);
    const supported = catalog?.youtube_upload_available === true;
    const importing = Boolean(source.youtubeController);
    const open = source.youtubeOpen && (supported || source.youtubeDraft);
    control('youtube').hidden = !supported && !source.youtubeDraft;
    control('youtube').disabled = Boolean(busy || importing || !connected);
    control('youtube').setAttribute('aria-expanded', String(Boolean(open)));
    control('youtube-panel').hidden = !open;
    for (const name of ['youtube-url', 'youtube-start', 'youtube-end', 'youtube-import', 'file', 'browse', 'remove']) {
      control(name).disabled = Boolean(busy || importing);
    }
    control('youtube-import').disabled ||= !supported || !connected || Boolean(catalog?.restart_required);
    control('youtube-cancel').hidden = !importing;
    control('youtube-cancel').disabled = !importing;
    const status = control('youtube-status');
    const problem = source.youtubeStatus;
    const message = importing ? t('split.downloading') :
      problem?.detail ? localizeRequestError(problem.detail) : problem?.key ? t(problem.key) :
        source.youtubeDraft ? t('transform.youtubePending') : '';
    status.hidden = !message;
    status.classList.toggle('error', !importing && Boolean(problem));
    status.setAttribute('role', !importing && problem ? 'alert' : 'status');
    if (status.textContent !== message) status.textContent = message;
    const keep = control('youtube-keep');
    keep.hidden = !source.youtubeDraft || importing;
    keep.disabled = Boolean(busy);
    keep.textContent = t(selectedSource(source) ? 'transform.keepRecording' : 'transform.discardLink');
  }

  function paintReferenceWorkspace(source) {
    if (source.workspace === 'create') paintCreateSources();
    else if (state()?.sources.includes(source)) paint();
  }

  function referenceChanged(source) {
    paintReferenceWorkspace(source);
    if (source.workspace === 'create') onCreateReferencesChange();
    else saveDraft();
  }

  async function importYoutube(source) {
    if (source.youtubeController || catalog?.restart_required || !connected || catalog?.youtube_upload_available !== true) return;
    const control = name => sourceControl(source, 'youtube-' + name);
    const fields = ['url', 'start', 'end'];
    for (const field of fields) control(field).removeAttribute('aria-invalid');
    const selection = youtubeAudioSelection(...fields.map(field => control(field).value));
    if (selection.error) {
      source.youtubeStatus = { key: selection.error };
      if (selection.field !== 'url') control('range').open = true;
      control(selection.field).setAttribute('aria-invalid', 'true');
      control(selection.field).focus();
      paintReferenceWorkspace(source);
      return;
    }
    const controller = new AbortController();
    source.youtubeController = controller;
    source.youtubeStatus = null;
    referenceChanged(source);
    try {
      const response = await importYoutubeAudio(request, selection.body, controller.signal);
      if (controller.signal.aborted) return;
      const staged = importedYoutubeSource(response);
      if (!staged) {
        source.youtubeStatus = { key: 'split.youtubeFailed' };
        return;
      }
      source.youtubeController = undefined;
      if (source.staged?.upload_id !== staged.upload_id) {
        sourceControl(source, 'start').value = '';
        sourceControl(source, 'end').value = '';
      }
      setSource(source, staged);
      sourceControl(source, 'youtube').focus();
    } catch (error) {
      if (!controller.signal.aborted) source.youtubeStatus = { detail: error };
    } finally {
      if (source.youtubeController === controller) source.youtubeController = undefined;
      referenceChanged(source);
    }
  }

  function sourceCard(source) {
    const node = sourceTemplate.content.firstElementChild.cloneNode(true);
    source.node = node;
    const control = key => node.querySelector('[data-source-' + key + ']');
    for (const key of sourceFields) {
      control(key).value = source[key] ?? '';
      if (source.workspace === 'create') control(key).id = 'music-reference-' + source.index + '-' + key;
    }
    if (source.workspace === 'create') control('file').id = 'music-reference-' + source.index + '-file';
    control('file').addEventListener('change', event => setSource(source, event.currentTarget.files[0]));
    control('browse').addEventListener('click', event => openPicker(source, event.currentTarget));
    control('youtube').addEventListener('click', () => {
      source.youtubeOpen = Boolean(source.youtubeDraft || !source.youtubeOpen);
      source.youtubeStatus = null;
      paintReferenceWorkspace(source);
      if (source.youtubeOpen) control('youtube-url').focus();
    });
    for (const name of ['url', 'start', 'end']) control('youtube-' + name).addEventListener('input', event => {
      const draft = Object.fromEntries(['url', 'start', 'end'].map(key => [key, control('youtube-' + key).value.trim()]));
      source.youtubeDraft = Object.values(draft).some(Boolean) ? draft : undefined;
      source.youtubeStatus = null;
      event.target.removeAttribute('aria-invalid');
      referenceChanged(source);
    });
    control('youtube-keep').addEventListener('click', () => {
      source.youtubeDraft = undefined;
      source.youtubeStatus = null;
      source.youtubeOpen = false;
      const origin = source.staged?.origin;
      control('youtube-url').value = origin?.url ?? '';
      control('youtube-start').value = origin?.start ?? '';
      control('youtube-end').value = origin?.end ?? '';
      referenceChanged(source);
      (control('youtube').hidden ? control('file') : control('youtube')).focus();
    });
    control('youtube-import').addEventListener('click', () => void importYoutube(source));
    control('youtube-panel').addEventListener('keydown', event => {
      if (event.key === 'Enter' && event.target.matches('input')) {
        event.preventDefault();
        void importYoutube(source);
      }
    });
    control('youtube-cancel').addEventListener('click', () => {
      source.youtubeController?.abort();
      source.youtubeController = undefined;
      referenceChanged(source);
      control('youtube-url').focus();
    });
    control('remove').addEventListener('click', () => {
      const isCreate = source.workspace === 'create';
      const sources = isCreate ? createSources : state().sources;
      if (isCreate ? createBusy : submitting || (!source.style && sources.length <= 2)) return;
      release(source);
      const index = sources.indexOf(source);
      sources.splice(index, 1);
      if (isCreate) {
        drawCreateSources();
        onCreateReferencesChange();
      }
      else { drawSources(); saveDraft(); }
      (sources[Math.min(index, sources.length - 1)]?.node.querySelector('[data-source-file]') || (isCreate ? createAdd : add)).focus();
    });
    const player = control('audio');
    const cropActions = ['mark-start', 'mark-end', 'play-crop'].map(control);
    const updateCropActions = () => {
      for (const button of cropActions) button.disabled = player.readyState < 1;
      cropActions[2].disabled ||= !crop(source);
      control('full').disabled = !control('start').value && !control('end').value;
    };
    for (const [key, index] of [['start', 0], ['end', 1]]) {
      control(key).addEventListener('input', () => {
        updateCropActions();
        paintLabels(source);
        if (source.workspace === 'create') onCreateReferencesChange();
      });
      cropActions[index].addEventListener('click', () => {
        control(key).value = String(Math.round(player.currentTime * 100) / 100);
        control(key).dispatchEvent(new Event('input', { bubbles: true }));
      });
    }
    control('full').addEventListener('click', () => {
      control('start').value = '';
      control('end').value = '';
      control('end').dispatchEvent(new Event('input', { bubbles: true }));
    });
    if (source.workspace === 'create') control('weight').addEventListener('input', onCreateReferencesChange);
    cropActions[2].addEventListener('click', () => {
      const bounds = crop(source);
      if (!bounds) return;
      player.currentTime = bounds.start_time ?? 0;
      source.cropEnd = bounds.end_time;
      void player.play().catch(() => { source.cropEnd = undefined; });
    });
    player.addEventListener('loadedmetadata', event => {
      const seconds = event.currentTarget.duration;
      if (Number.isFinite(seconds) && seconds > 0) source.duration = seconds;
      updateCropActions();
      paintReferenceWorkspace(source);
    });
    player.addEventListener('emptied', updateCropActions);
    player.addEventListener('timeupdate', event => {
      if (source.cropEnd !== undefined && player.currentTime >= source.cropEnd) {
        player.pause();
        player.currentTime = source.cropEnd;
        source.cropEnd = undefined;
      }
      if (tool === 'repaint' && source === state()?.sources[0]) repaintRange();
    });
    for (const event of ['pause', 'ended', 'emptied']) player.addEventListener(event, () => {
      if (selectedRegion?.player === player) stopSectionPreview(false);
    });
    return node;
  }

  function paintLabels(source) {
    const label = source.node.querySelector('[data-source-selected]');
    const name = sourceLabel(source);
    const excerpt = source.staged?.origin;
    const range = excerpt?.kind === 'youtube' && Number.isFinite(excerpt.start) && Number.isFinite(excerpt.end) ?
      t('transform.youtubeExcerpt', { start: audioStamp(excerpt.start), end: audioStamp(excerpt.end) }) : '';
    const used = excerptLabel(source, crop(source));
    const text = source.pendingFile ? t('transform.reattachReference', { file: source.pendingFile.name }) :
      name && [name, Number.isFinite(source.duration) ? audioStamp(source.duration) : '', range, used].filter(Boolean).join(' · ');
    label.hidden = !text;
    if (label.textContent !== (text || '')) label.textContent = text || '';
  }

  function sourceLabel(source) {
    return source.file?.name || source.asset?.label || source.staged?.file_name;
  }

  function excerptLabel(source, bounds) {
    if (!bounds || (bounds.start_time === undefined && bounds.end_time === undefined)) return '';
    const end = bounds.end_time ?? source.duration;
    return t('transform.usedExcerpt', { start: audioStamp(bounds.start_time ?? 0),
      end: Number.isFinite(end) ? audioStamp(end) : t('transform.recordingEnd') });
  }

  function renderSourceSummary(target, sources, key) {
    const labels = sources.flatMap(source => {
      if (!sourceLabel(source)) return [];
      const bounds = tool === 'repaint' && source.workspace !== 'create'
        ? repaintSelection(start.valueAsNumber, end.valueAsNumber, source.duration)
        : null;
      const excerpt = excerptLabel(source, bounds ? { start_time: bounds.start, end_time: bounds.end } : crop(source));
      const origin = source.staged?.origin;
      const imported = origin?.kind === 'youtube' && Number.isFinite(origin.start) && Number.isFinite(origin.end) ?
        t('transform.youtubeExcerpt', { start: audioStamp(origin.start), end: audioStamp(origin.end) }) : '';
      return [[sourceLabel(source), imported, excerpt].filter(Boolean).join(' · ')];
    });
    target.hidden = !labels.length;
    target.textContent = labels.length ? t(key, { sources: new Intl.ListFormat(getLanguage()).format(labels) }) : '';
  }

  function paintSources() {
    const refs = state().sources;
    refs.forEach((source, index) => {
      const title = source.node.querySelector('[data-source-title]');
      title.textContent = t(source.style ? 'transform.styleReference' : tool === 'mashup' ? 'transform.reference' : tool === 'vocal2bgm' ?
        'transform.vocalSource' : 'transform.original', { number: index + 1 });
      source.node.querySelector('[data-source-remove]').hidden = !source.style && (tool !== 'mashup' || refs.length <= 2);
      paintSourceOptions(source, tool, tool === 'mashup', conditioning());
      source.node.querySelector('audio').hidden = !source.url;
      source.node.querySelector('[data-source-file]').setAttribute('aria-label', title.textContent + ' · ' + t('transform.file'));
      paintYoutube(source, submitting);
      paintLabels(source);
    });
    add.hidden = tool !== 'mashup' && (!styleAvailable() || refs.some(source => source.style));
    add.textContent = t(tool === 'mashup' ? 'transform.addSource' : 'transform.addStyleReference');
    add.disabled = submitting || refs.length >= 6;
  }

  function paintSourceOptions(source, workflow, alignment, advancedAvailable) {
    const control = key => source.node.querySelector('[data-source-' + key + ']');
    const trim = advancedAvailable && workflow !== 'repaint';
    const weight = alignment || workflow === 'music';
    control('refinement').hidden = !alignment && !trim;
    control('settings').textContent = t(alignment ? 'conditioning.advancedReference' : 'conditioning.referenceOptions');
    control('role').hidden = !advancedAvailable;
    if (advancedAvailable) control('role').textContent = source.style ? t('transform.styleReferenceHelp') :
      t('conditioning.role.' + referenceRole(workflow));
    control('crop').hidden = !trim;
    control('crop-actions').hidden = !trim || !source.url;
    control('full').textContent = t(source.style ? 'transform.resetExcerpt' : 'transform.useFullRecording');
    control('full').disabled = !control('start').value && !control('end').value;
    control('play-crop').textContent = t(source.style ? 'transform.listenUsedExcerpt' : 'transform.listenRegion');
    control('influence').hidden = !weight;
    for (const node of source.node.querySelectorAll('[data-source-alignment]')) node.hidden = !alignment;
  }

  function paintCreateSources() {
    createAdd.disabled = createBusy || createSources.length >= 6;
    for (const input of createCards.querySelectorAll('button:not([data-source-mark-start],[data-source-mark-end],[data-source-play-crop]),input')) {
      input.disabled = createBusy;
    }
    createSources.forEach((source, index) => {
      const name = t('transform.reference', { number: index + 1 });
      source.node.querySelector('[data-source-title]').textContent = name;
      source.node.querySelector('[data-source-remove]').hidden = false;
      source.node.querySelector('[data-source-file]').setAttribute('aria-label', name + ' · ' + t('transform.file'));
      source.node.querySelector('audio').hidden = !source.url;
      paintSourceOptions(source, 'music', false, true);
      paintYoutube(source, createBusy);
      paintLabels(source);
    });
    renderSourceSummary(byId('music-reference-summary'), createSources, 'transform.renderReferences');
  }

  function drawCreateSources() {
    createCards.replaceChildren(...createSources.map(source => source.node || sourceCard(source)));
    translate(createCards);
    paintCreateSources();
  }

  function translate(root) {
    for (const node of root.querySelectorAll('[data-i18n]')) node.textContent = t(node.dataset.i18n);
    for (const node of root.querySelectorAll('[data-i18n-aria]')) node.setAttribute('aria-label', t(node.dataset.i18nAria));
  }

  function drawSources() {
    const children = state().sources.map(source => source.node || sourceCard(source));
    cards.replaceChildren(...children);
    translate(cards);
    paintSources();
  }

  function paintDevices() {
    if (!catalog) return;
    const control = field('device');
    const entries = musicEngine()?.devices || [];
    const options = [...new Set(['auto', ...entries.map(item => typeof item === 'string' ? item : item.id || item.value).filter(Boolean)])];
    const key = JSON.stringify([options, getLanguage()]);
    if (key === renderedDevices) return;
    renderedDevices = key;
    const selected = control.value;
    control.replaceChildren(...options.map(id => new Option(id === 'auto' ? t('automatic') : deviceLabel(id), id)));
    control.value = options.includes(selected) ? selected : 'auto';
  }

  function paintInstrumentSummary() {
    const selected = instruments.filter(({ input }) => input.checked).map(({ name }) => t('transform.instrument.' + name));
    const label = selected.length ? new Intl.ListFormat(getLanguage()).format(selected) : t('automatic');
    byId('transform-instrument-summary').textContent = ' · ' + label;
  }

  function paint() {
    const isRepaint = tool === 'repaint';
    const isBacking = tool === 'vocal2bgm';
    const canInstrumental = tool === 'cover' || tool === 'mashup';
    const flow = canInstrumental && field('flow_edit_morph').checked;
    const useLyrics = !(canInstrumental && field('instrumental').checked);
    chooseProfile();
    const nativeModes = Object.values(profiles).some(key => catalog?.engines?.[key]?.capabilities);
    const sourceProfile = capabilities();
    const title = byId('transform-sources-heading');
    form.dataset.tool = tool;
    title.textContent = t(tool === 'mashup' ? 'transform.references' : 'transform.source');
    for (const button of toolButtons) {
      button.setAttribute('aria-pressed', String(button.dataset.transformTool === tool));
      button.disabled = Boolean(submitting);
    }
    byId('transform-tool-help').textContent = t('transform.help.' + tool);
    byId('transform-source-help').textContent = t('transform.sources.' + tool);
    byId('transform-prompt-help').textContent = t('transform.promptHelp.' + tool);
    byId('transform-prompt').placeholder = t('transform.example.' + tool);
    const promptHelper = byId('transform-open-song-prompt');
    promptHelper.disabled = Boolean(submitting);
    byId('transform-improve-song-prompt').hidden = !hasPromptInput();
    byId('transform-improve-song-prompt').disabled = Boolean(submitting) || !connected;
    byId('transform-undo-song-prompt').disabled = Boolean(submitting);
    paintExpansionOption(field('rewrite_mode'), useLyrics && !isBacking);
    const context = promptContext();
    promptHelper.dataset.i18n = context === 'song' ? 'songPrompt.open' : context === 'repaint' ? 'songPrompt.editOpen' : 'songPrompt.trackOpen';
    promptHelper.textContent = t(promptHelper.dataset.i18n);
    const strengthLabel = t('transform.strength.' + tool);
    byId('transform-strength-label').textContent = strengthLabel;
    byId('transform-strength-value').textContent = new Intl.NumberFormat(getLanguage(), { style: 'percent' })
      .format(Number(field('strength').value) / 100);
    byId('transform-strength-help').textContent = t('transform.strengthHelp.' + tool);
    byId('transform-strength-field').hidden = complete() || flow;
    byId('transform-source-controls').hidden = !canInstrumental;
    byId('transform-noise-field').hidden = flow;
    byId('transform-flow-fields').hidden = !flow;
    field('cover_noise_strength').placeholder = field('cover_mode').value === 'preserve' ? '0.25' : '0.12';
    byId('transform-cover-mode').hidden = !canInstrumental || !sourceProfile?.cover_preserve;
    byId('transform-cover-mode-help').textContent = t(field('cover_mode').value === 'preserve' ? 'transform.preserveHelp' : 'transform.restyleHelp');
    const availableProfiles = Object.keys(profiles).filter(id => catalog?.engines?.[profiles[id]]?.ready);
    const canInstallComplete = preferredMusicProfile(catalog, true);
    byId('transform-accompaniment-mode').hidden = !isBacking || (!nativeModes && !complete());
    field('accompaniment_mode').querySelector('[value="complete"]').disabled = Boolean(catalog && !canInstallComplete);
    byId('transform-accompaniment-mode-help').textContent = t(complete() ? 'transform.completeHelp' : 'transform.guideHelp');
    arrangement.hidden = !complete() || catalog?.conditioning_preview_receipts !== true;
    for (const { name, input, text } of instruments) {
      text.textContent = t('transform.instrument.' + name);
      input.disabled = Boolean(submitting);
    }
    paintInstrumentSummary();
    byId('transform-range').hidden = !isRepaint;
    byId('transform-boundaries').hidden = !isRepaint;
    byId('transform-extraction').hidden = !isBacking;
    const vocalStage = isBacking ? isolation() : '';
    byId('transform-extract-help').textContent = t(vocalStage === 'reuse' ? 'transform.reusingVocal' : 'transform.extractHelp');
    byId('transform-backing').hidden = !isBacking;
    byId('transform-backing-cleanup-field').hidden = !isBacking || !catalog?.accompaniment_cleanup_options || complete();
    byId('transform-gains').hidden = !isBacking || field('output_mode').value !== 'mix';
    mastering.use({ available: isBacking, enabled: !submitting, engine: catalog?.engines?.[MASTERING_ENGINE] });
    byId('transform-timing-cues').hidden = !isBacking;
    byId('transform-conditioning').hidden = !conditioning();
    byId('transform-profile-field').hidden = !nativeModes && profile() === 'compact';
    for (const option of field('music_profile').options) {
      const engine = catalog?.engines?.[profiles[option.value]];
      option.hidden = complete() && (!arrangementProfiles.includes(option.value) || engine?.capabilities?.native_accompaniment === false);
      option.disabled = option.hidden || Boolean(catalog && !selectableMusicEngine(engine));
    }
    paintMusicSolver(field('solver'), byId('transform-solver-field'), sourceProfile, tuning.paint(profile(), flow, submitting));
    byId('transform-guidance-field').hidden = sourceProfile?.guidance === false;
    byId('transform-guidance-help').hidden = sourceProfile?.guidance === false;
    paintMusicSteps(field('steps'), profile(), sourceProfile);
    byId('transform-language-field').hidden = !useLyrics;
    byId('transform-lrc-field').hidden = catalog?.lrc_available !== true || isBacking || !useLyrics;
    byId('transform-normalize').hidden = tool !== 'mashup';
    byId('transform-auto-align').hidden = tool !== 'mashup';
    byId('transform-instrumental-field').hidden = !canInstrumental;
    byId('transform-lyrics-field').hidden = !useLyrics;
    byId('transform-lyrics-label').textContent = t(isBacking ? 'transform.vocalLyrics' : 'transform.newLyrics');
    lyrics.querySelector('summary').textContent = t(isBacking ? 'transform.lyrics' : 'transform.newLyrics');
    lyrics.hidden = !useLyrics && !isBacking;
    form.querySelector('[data-transform-metadata="duration"]').hidden = !canInstrumental;
    byId('transform-metadata-help').textContent = t(isRepaint || isBacking ? 'transform.timingLock' : 'transform.metadataHelp');
    const engine = musicEngine();
    const separation = catalog?.engines?.[SEPARATION_ENGINE];
    const missingMusic = catalog && !engine?.ready;
    const missingSeparator = catalog && isBacking && (vocalStage === 'separate' || requiresBackingIsolation()) && !separation?.ready;
    const lockedProfile = missingMusic && !selectableMusicEngine(engine);
    const pending = state().sources.some(pendingLink);
    const missing = missingMusic || missingSeparator;
    const unavailable = catalog?.remix_available === false;
    const blocked = !catalog || !connected || unavailable || catalog.restart_required || catalog.ffmpeg_available === false || missing;
    const requirement = unavailable ? 'transform.unavailable' : connected === false ? 'music.offline' :
      catalog?.restart_required ? 'queue.restartRequired' : catalog?.ffmpeg_available === false ? 'missingAudioTools' :
        pending ? 'transform.youtubePending' : lockedProfile ? 'transform.profileUnavailable' :
        missingMusic && missingSeparator ? 'transform.musicAndIsolationSetup' :
          missingMusic ? (complete() ? 'transform.completeSetup' : 'transform.musicSetup') :
            missingSeparator ? (vocalStage === 'separate' ? 'transform.isolationSetup' : 'transform.backingCleanupSetup') : '';
    byId('transform-requirements').hidden = !requirement;
    byId('transform-requirement-text').textContent = requirement ? t(requirement) : '';
    byId('transform-setup').hidden = unavailable || !connected || !missing || pending || lockedProfile ||
      catalog?.restart_required === true || !(engine?.can_setup || (missingSeparator && separation?.can_setup));
    const fallback = byId('transform-use-ready-profile');
    fallback.hidden = !missingMusic || !availableProfiles.length || pending || submitting;
    fallback.textContent = t(complete() && !availableProfiles.some(id => arrangementProfiles.includes(id))
      ? 'transform.switchGuide' : 'transform.useReadyProfile');
    byId('transform-reconnect').hidden = connected !== false;
    render.disabled = Boolean(blocked || submitting || mastering.needsSetup() || pending);
    byId('transform-conditioning-preview').disabled = Boolean(!connected || submitting || pending);
    render.textContent = t(submitting ? 'preparingRender' : 'transform.render.' + tool);
    byId('transform-show-queue').hidden = !queued || Boolean(submitting);
    byId('transform-restore-draft').hidden = !previousDraft || previousDraft.tool !== tool || Boolean(submitting);
    for (const element of [...inputs, ...cards.querySelectorAll('button:not([data-source-mark-start],[data-source-mark-end],[data-source-play-crop]),input')]) {
      element.disabled = Boolean(submitting);
    }
    paintDevices();
    field('duration').max = String(renderLimit());
    paintSources();
    repaintRange();
    paintRenderSources();
    showNotice();
  }

  function paintRenderSources() {
    renderSourceSummary(byId('transform-render-source'), activeSources(), 'transform.renderSource');
  }

  function selectTool(next, capture = true) {
    if (!transformTools.includes(next) || submitting) return;
    editor.clear();
    const current = state();
    if (current && capture) {
      current.values = { ...values(), mastering: mastering.selected() };
      for (const source of current.sources) source.node?.querySelector('audio').pause();
    }
    const changed = tool !== next || !capture;
    tool = next;
    renderedDevices = '';
    if (!state()) states.set(tool, restoreTool(tool));
    for (const input of inputs) {
      const value = state().values[input.name];
      if (input.type === 'checkbox') input.checked = Boolean(value);
      else if (input.name === 'rewrite_mode') input.value = promptMode(value);
      else {
        const selected = value ?? ({ device: 'auto', music_profile: 'compact' }[input.name] || '');
        if (selected && input.name === 'device' &&
            ![...input.options].some(option => option.value === selected)) input.add(new Option(selected, selected));
        input.value = selected;
      }
    }
    for (const { name, input } of instruments) input.checked = Boolean(state().values.accompaniment_tracks?.includes(name));
    state().profile = profile();
    mastering.set(state().values.mastering);
    lyrics.open = Boolean(field('lyrics').value || field('timing_cues').value);
    stopSectionPreview();
    if (changed) {
      queued = undefined;
      clearError();
      showNotice(null);
    }
    drawSources();
    paint();
    saveDraft();
  }

  function openPicker(source, opener) {
    openAudioPicker(opener, 'audio', asset => setSource(source, asset));
  }

  function openAudioPicker(opener, purpose, onSelect) {
    if (picker.open) return;
    pickerSelect = onSelect;
    pickerPurpose = catalog?.linked_audio_results ? purpose : 'video';
    previewOpener = opener;
    byId('transform-mix-search').value = '';
    pickerTerm = '';
    byId('transform-mix-picker-title').textContent = t({
      mix: 'conditioning.pickMix', vocal: 'conditioning.pickVocal', audio: 'conditioning.pickAudio',
    }[pickerPurpose] || 'transform.browse');
    picker.showModal();
    void loadMixes();
  }

  async function loadMixes(append = false) {
    pickerRequest?.abort();
    pickerRequest = new AbortController();
    const controller = pickerRequest;
    const status = byId('transform-mix-status');
    const more = byId('transform-more-mixes');
    more.textContent = t('video.loadMixes');
    if (!append) {
      list.replaceChildren();
      pickerCursor = undefined;
    }
    pickerLoading = true;
    more.hidden = true;
    status.textContent = t('video.loadingMixes');
    try {
      const query = new URLSearchParams();
      if (pickerPurpose !== 'video') query.set('purpose', pickerPurpose);
      if (pickerTerm) query.set('q', pickerTerm);
      if (append && pickerCursor) query.set('before', pickerCursor);
      const result = await request('/video-sources' + (query.size ? '?' + query : ''),
        { signal: AbortSignal.any([controller.signal, AbortSignal.timeout(8000)]) });
      if (controller.signal.aborted || !picker.open) return;
      pickerCursor = result.nextCursor;
      for (const item of result.mixes ?? []) {
        const asset = safeAsset({ ...item,
          label: [item.label, item.artifactLabel && artifactLabel(item.name)].filter(Boolean).join(' · ') });
        if (!asset) continue;
        const entry = document.createElement('li');
        const choice = document.createElement('button');
        choice.type = 'button';
        const label = document.createElement('strong');
        label.textContent = asset.label || t('video.finishedMix');
        choice.append(label);
        const time = new Date(typeof item.createdAt === 'number' && item.createdAt < 1e12 ? item.createdAt * 1000 : item.createdAt);
        const detail = [Number.isFinite(item.duration) && audioStamp(item.duration),
          Number.isFinite(time.getTime()) && time.toLocaleString(getLanguage(), { dateStyle: 'medium', timeStyle: 'short' }),
          item.source].filter(Boolean);
        if (detail.length) {
          const small = document.createElement('small');
          small.textContent = detail.join(' · ');
          choice.append(small);
        }
        choice.addEventListener('click', () => {
          pickerSelect?.(asset);
          picker.close();
        });
        entry.append(choice);
        list.append(entry);
      }
      more.hidden = !pickerCursor;
      status.textContent = list.childElementCount ? '' :
        t(pickerPurpose === 'video' ? 'transform.noMixes' : 'conditioning.noAudioResults');
    } catch (error) {
      if (!controller.signal.aborted) {
        status.textContent = localizeRequestError(error);
        more.hidden = false;
        more.textContent = t('results.retry');
      }
    } finally {
      if (pickerRequest === controller) pickerLoading = false;
    }
  }

  const task = () => musicTask(tool === 'vocal2bgm'
    ? (isolation() === 'separate' || requiresBackingIsolation() ? 'transform-backing' : 'transform-isolated') :
      'transform-' + tool, profile());

  function crop(source) {
    const bounds = clipBounds(sourceControl(source, 'start').value, sourceControl(source, 'end').value, source.duration);
    return source.style ? styleExcerpt(bounds, source.duration) : bounds;
  }

  function referenceIdentity(source) {
    const asset = source.staged ? [source.staged.upload_id] : source.asset ? [source.asset.jobId, source.asset.name] :
      [source.file.name, source.file.size, source.file.lastModified];
    const bounds = conditioning() ? crop(source) : {};
    return sourceExcerptIdentity(asset, bounds, source.duration);
  }

  function assignExcerpt(source, region) {
    const bounds = region && clipBounds(region.start, region.end, source.duration);
    sourceControl(source, 'start').value = region?.start ?? '';
    sourceControl(source, 'end').value = bounds?.end_time ?? region?.end ?? '';
    if (region) sourceControl(source, 'refinement').open = true;
    sourceControl(source, 'end').dispatchEvent(new Event('input', { bubbles: true }));
  }

  function slotForExcerpt(sources, asset, region) {
    const bounds = region && (clipBounds(region.start, region.end, asset.duration) ||
      { start_time: region.start, end_time: region.end });
    const identity = sourceExcerptIdentity([asset.jobId, asset.name], bounds, asset.duration);
    return sources.find(source => source.asset?.jobId === asset.jobId && source.asset?.name === asset.name &&
      !pendingLink(source) && sourceExcerptIdentity([asset.jobId, asset.name], crop(source), asset.duration) === identity) ||
      sources.find(vacantSource);
  }

  function setupOptions(settings) {
    const all = values();
    return conditioningOptions({ ...settings, sections: all.sections, language: byId('transform-language-field').hidden ? '' : all.language,
      rewrite_mode: all.rewrite_mode, guidance_scale: byId('transform-guidance-field').hidden ? undefined : all.guidance_scale,
      role: referenceRole(tool) });
  }

  const activeSources = () => state().sources.filter(source => selectedSource(source) || (!source.style && tool !== 'mashup'));

  function includeLrc() {
    const value = field('lrc_granularity').value;
    return !byId('transform-lrc-field').hidden && value ? value : undefined;
  }

  function parse() {
    const all = values();
    if (byId('transform-profile-field').hidden && !complete()) delete all.music_profile;
    if (byId('transform-solver-field').hidden) delete all.solver;
    if (byId('transform-cover-mode').hidden) delete all.cover_mode;
    if (byId('transform-accompaniment-mode').hidden) delete all.accompaniment_mode;
    if (byId('transform-backing-cleanup-field').hidden) delete all.backing_cleanup;
    if (arrangement.hidden) delete all.accompaniment_tracks;
    const settings = transformSettings(tool, { ...all, mastering: mastering.read() });
    const pending = state().sources.find(pendingLink);
    if (pending) return problem('transform.youtubePending', sourceControl(pending, 'youtube-url'));
    const reattach = state().sources.find(source => source.pendingFile);
    if (reattach) return problem('transform.reattachReference', sourceControl(reattach, 'file'), { file: reattach.pendingFile.name });
    const sources = activeSources();
    if (tool === 'mashup' && sources.length < 2) {
      return problem('transform.mashupMinimum', sourceControl(state().sources.find(vacantSource), 'file'));
    }
    const missing = sources.find(source => !selectedSource(source));
    if (missing) return problem(missing.youtubeOpen ? 'transform.youtubeNotImported' : 'transform.missingSource',
      sourceControl(missing, missing.youtubeOpen ? 'youtube-url' : 'file'));
    const longOrShort = sources.find(source => Number.isFinite(source.duration) &&
      (source.duration < 0.25 || source.duration > 600));
    if (longOrShort) return problem('transform.inputLength', longOrShort.node.querySelector('[data-source-file]'));
    const sizeLimit = catalog?.upload_limit;
    const limitExceeded = sizeLimit > 0 && sources.find(source => source.file?.size > sizeLimit);
    if (limitExceeded) {
      const size = new Intl.NumberFormat(getLanguage(), { style: 'unit', unit: 'megabyte', maximumFractionDigits: 0 })
        .format(sizeLimit / 1024 ** 2);
      return problem('fileLimit', limitExceeded.node.querySelector('[data-source-file]'), { file: limitExceeded.file.name, size });
    }
    const sourceNumbers = sources.flatMap(source => [...source.node.querySelectorAll('input[type="number"]:not([data-source-youtube-start],[data-source-youtube-end])')]);
    if (!field('steps').validity.valid) return problem('music.stepsRange', field('steps'), { max: field('steps').max });
    const badField = [...inputs, ...sourceNumbers].find(input =>
      !input.closest('[hidden]') && !input.validity.valid);
    if (badField) return problem('transform.numberError', badField);
    const qualityError = tuning.problem();
    if (qualityError) return problem(qualityError.key, qualityError.input);
    if (settings.flow_edit_morph) {
      if (!(settings.flow_edit_source_caption || settings.flow_edit_source_lyrics)) {
        return problem('transform.sourceRequired', field('flow_edit_source_caption'));
      }
      if ((settings.flow_edit_n_min ?? 0) >= (settings.flow_edit_n_max ?? 1)) {
        return problem('transform.intervalError', field('flow_edit_n_max'));
      }
      const steps = settings.steps ?? capabilities()?.default_steps ?? 8;
      if (Math.floor((settings.flow_edit_n_min ?? 0) * steps) >= Math.floor((settings.flow_edit_n_max ?? 1) * steps)) {
        return problem('transform.intervalTooShort', field('flow_edit_n_max'));
      }
      if (!settings.instrumental && all.rewrite_mode === 'off' && settings.prompt === settings.flow_edit_source_caption &&
          settings.lyrics === settings.flow_edit_source_lyrics) {
        return problem('transform.noChange', field('prompt'));
      }
    }
    if (conditioning() && tool !== 'repaint') {
      const invalidCrop = sources.find(source => !crop(source));
      if (invalidCrop) return problem('conditioning.cropError', invalidCrop.node.querySelector('[data-source-end]'));
    }
    if (conditioning() && !sectionMarkers(field('sections').value)) {
      return problem('conditioning.sectionsError', field('sections'));
    }
    const keyFields = [field('keyscale'), ...sources.map(source => sourceControl(source, 'key'))];
    const invalidKey = keyFields.find(input => !input.closest('[hidden]') && input.value.trim() && !musicalKey.test(input.value.trim()));
    if (invalidKey) return problem('transform.invalidKey', invalidKey);
    if (tool === 'repaint') {
      if (settings.start_time == null || settings.end_time == null || settings.end_time <= settings.start_time) {
        return problem('transform.rangeInvalid', settings.start_time == null ? start : end);
      }
      if (settings.end_time - settings.start_time < minimumRepaint - 1e-9 || settings.end_time - settings.start_time > renderLimit()) {
        return problem('transform.rangeLengthLimit', end, { limit: renderLimit() });
      }
      const clipDuration = sources[0].duration;
      if (Number.isFinite(clipDuration) && settings.end_time > clipDuration) {
        if (settings.end_time - clipDuration >= 0.01) return problem('transform.rangeOutside', end);
        settings.end_time = clipDuration;
        if (!repaintSelection(settings.start_time, settings.end_time, clipDuration)) {
          return problem('transform.rangeLengthLimit', end, { limit: renderLimit() });
        }
      }
    }
    if (!(settings.prompt || (tool === 'repaint' && settings.lyrics))) {
      return problem(tool === 'repaint' ? 'transform.editMissing' : 'transform.promptMissing', field('prompt'));
    }
    if (tool === 'mashup' && sources.filter(source => {
      const raw = source.node.querySelector('[data-source-weight]').value;
      return raw === '' || Number(raw) > 0;
    }).length < 2) {
      return problem('transform.weightRequired', sources[0].node.querySelector('[data-source-weight]'));
    }
    if (sources.length > 1) {
      const identities = new Set();
      for (const source of sources) {
        const key = referenceIdentity(source);
        if (identities.has(key)) return problem('transform.duplicateReference', source.node.querySelector('[data-source-file]'));
        identities.add(key);
      }
    }
    const selectedRange = conditioning() && tool !== 'repaint' ? crop(sources[0]) : {};
    const sourceDuration = (selectedRange.end_time ?? sources[0].duration) - (selectedRange.start_time ?? 0);
    if (tool === 'vocal2bgm' && sourceDuration > renderLimit()) {
      return problem('transform.vocalDurationLimit', sources[0].node.querySelector('[data-source-file]'), { limit: renderLimit() });
    }
    if (tool === 'cover' && sourceDuration > renderLimit() && !settings.duration && !settings.bpm) {
      return problem('transform.coverDurationLimit', field('duration'), { limit: renderLimit() });
    }
    const coverRatio = sourceDuration / settings.duration;
    if (tool === 'cover' && (coverRatio < 0.5 || coverRatio > 2.005)) {
      return problem('transform.coverRatio', field('duration'));
    }
    const name = field('version_name').value.trim();
    const lrc = includeLrc();
    return { kind: tool, settings, ...(name && { version_name: name }),
      ...(conditioning() && { conditioning: setupOptions(settings) }), ...(lrc && { lrc_granularity: lrc }) };
  }

  async function sourcePayload(source, workflow) {
    const result = source.staged ? { upload_id: source.staged.upload_id } :
      source.file ? { upload_id: (await stageUpload(source.file)).id } :
      { job_id: source.asset.jobId, name: source.asset.name };
    const value = key => source.node.querySelector('[data-source-' + key + ']').value.trim();
    if (conditioning()) {
      result.role = source.style ? 'style_reference' : referenceRole(workflow);
      if (workflow !== 'repaint') Object.assign(result, crop(source));
    }
    if (workflow === 'mashup' || workflow === 'music') {
      const weight = value('weight') === '' ? 50 : Number(value('weight'));
      result.weight = conditioning() ? weight / 100 : weight;
    }
    if (workflow === 'mashup') {
      if (value('bpm')) result.bpm = Number(value('bpm'));
      if (value('offset')) result.offset = Number(value('offset'));
      if (value('key')) result.keyscale = value('key');
    }
    return result;
  }

  function previewPayload(body, sources) {
    return { workflow: body.kind, prompt: body.settings.prompt || '', lyrics: body.settings.lyrics || '',
      conditioning: { ...body.conditioning, references: sources }, instrumental: Boolean(body.settings.instrumental),
      settings: body.settings, ...(body.settings.duration && { fallback_duration: body.settings.duration }) };
  }

  function approvePreview(receipt, payload) {
    if (receipt.preview_id) {
      approval.remember(receipt, payload);
      showNotice({ key: 'conditioning.previewApproved' });
    } else if (tool === payload.workflow && Number.isInteger(receipt?.inference?.seed)) {
      field('seed').value = String(receipt.inference.seed);
      saveDraft();
    }
  }

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (render.disabled || submitting) return;
    const body = parse();
    if (!body) return;
    clearError();
    submitting = true;
    queued = undefined;
    const sources = activeSources();
    showNotice(sources.some(source => source.file) ? { key: 'stagingAudio' } : null);
    paint();
    try {
      body.sources = [];
      for (const source of sources) body.sources.push(await sourcePayload(source, tool));
      if (body.conditioning) {
        const payload = previewPayload(body, body.sources);
        const prepared = approval.select(payload);
        if (prepared.needsReview) {
          showNotice(null);
          void preview(render, () => payload, approvePreview);
          return;
        }
        if (prepared.changed) {
          showNotice({ key: 'conditioning.previewChanged', error: true });
          return;
        }
        if (prepared.id) body.conditioning.approved_preview = prepared.id;
      }
      queued = await request('/jobs/remix', { method: 'POST', body });
      showNotice({ key: 'music.queued' });
      await onQueued(queued);
    } catch (error) {
      if (error.key === 'conditioning.previewChanged') approval.clear();
      if (error.status === 404) for (const source of sources) if (source.file) invalidateUpload(source.file);
      showNotice({ detail: error, error: true });
    } finally {
      submitting = false;
      paint();
    }
  });

  for (const button of toolButtons) button.addEventListener('click', () => selectTool(button.dataset.transformTool));
  instrumentGroup.addEventListener('change', () => { paintInstrumentSummary(); saveDraft(); });
  add.addEventListener('click', () => {
    if (tool === 'mashup') {
      if (state().sources.length >= 6) return;
      state().sources.push(emptySource());
    } else {
      if (!styleAvailable() || state().sources.some(source => source.style)) return;
      state().sources.push({ ...emptySource(), style: true });
    }
    drawSources();
    saveDraft();
    state().sources.at(-1).node.querySelector('[data-source-file]').focus();
  });
  createAdd.addEventListener('click', () => {
    if (createBusy || createSources.length >= 6) return;
    const source = { ...emptySource(), workspace: 'create', index: nextReference++ };
    createSources.push(source);
    drawCreateSources();
    source.node.querySelector('[data-source-file]').focus();
  });
  form.addEventListener('input', event => {
    if (event.target === field('instrumental')) editor.clear();
    if (event.target === field('prompt') || event.target === field('lyrics')) {
      byId('transform-improve-song-prompt').hidden = !hasPromptInput();
    }
    if (event.target === invalid) clearError();
    if (event.target === field('strength')) state().strengthTouched = true;
    if (event.target === field('strength') || event.target === field('guidance_scale') ||
      (tool === 'vocal2bgm' && event.target.matches('[data-source-start], [data-source-end]'))) paint();
    if (event.target === start || event.target === end) {
      stopSectionPreview();
      repaintRange();
    }
    if (event.target === start || event.target === end || event.target.matches('[data-source-start], [data-source-end]')) {
      paintRenderSources();
    }
    saveDraft();
  });
  form.addEventListener('change', saveDraft);
  field('accompaniment_mode').addEventListener('change', () => {
    const draft = state();
    const previous = complete() ? 'guide' : 'complete';
    draft[previous] = draft.profile;
    const options = transformProfile(tool, catalog, { accompaniment_mode: field('accompaniment_mode').value,
      music_profile: draft[field('accompaniment_mode').value] });
    switchProfile(options.music_profile);
    paint();
    saveDraft();
  });
  field('music_profile').addEventListener('change', () => {
    switchProfile(profile());
    paint();
    saveDraft();
  });
  field('cover_mode').addEventListener('change', () => {
    if (!state().strengthTouched) field('strength').value = field('cover_mode').value === 'preserve' ? '85' : '45';
    paint();
    saveDraft();
  });
  for (const name of ['instrumental', 'extract_vocals', 'output_mode', 'solver', 'device', 'flow_edit_morph', 'infer_method', 'backing_cleanup']) {
    field(name).addEventListener('change', () => { paint(); saveDraft(); });
  }
  byId('transform-conditioning-preview').addEventListener('click', event => {
    const body = parse();
    if (!body) return;
    const workflow = tool;
    const sources = activeSources();
    void preview(event.currentTarget, async signal => {
      const references = [];
      for (const source of sources) {
        if (signal.aborted) break;
        references.push(await sourcePayload(source, workflow));
      }
      return previewPayload(body, references);
    }, approvePreview);
  });
  for (const [index, handle] of regionHandles.entries()) handle.addEventListener('input', () => {
    const total = state().sources[0].duration;
    stopSectionPreview();
    const first = Number.isFinite(start.valueAsNumber) ? Math.min(start.valueAsNumber, total - minimumRepaint) : 0;
    const last = Number.isFinite(end.valueAsNumber) ? Math.max(end.valueAsNumber, minimumRepaint) : total;
    start.value = String(index === 0 ? Math.max(0, Math.min(handle.valueAsNumber, last - minimumRepaint)) : first);
    end.value = String(index === 1 ? Math.min(total, Math.max(handle.valueAsNumber, first + minimumRepaint)) : last);
    repaintRange();
    paintRenderSources();
    saveDraft();
  });
  for (const [id, input] of [['transform-set-start', start], ['transform-set-end', end]]) {
    byId(id).addEventListener('click', () => {
      const player = state().sources[0].node.querySelector('audio');
      input.value = String(Math.round(player.currentTime * 100) / 100);
      stopSectionPreview();
      repaintRange();
      paintRenderSources();
      saveDraft();
    });
  }
  listenRegion.addEventListener('click', () => {
    if (selectedRegion) return stopSectionPreview();
    const source = state().sources[0];
    const player = source.node.querySelector('audio');
    const selection = repaintSelection(start.valueAsNumber, end.valueAsNumber, source.duration);
    if (!selection) return;
    const playback = selectedRegion = { player, ...selection };
    player.currentTime = selection.start;
    repaintRange();
    previewFrame = requestAnimationFrame(watchSectionPreview);
    void player.play().catch(() => {
      if (selectedRegion !== playback) return;
      stopSectionPreview(false);
      showNotice({ key: 'video.previewSoundFailed', error: true });
    });
  });
  byId('transform-mix-search-form').addEventListener('submit', event => {
    event.preventDefault();
    pickerTerm = byId('transform-mix-search').value.trim();
    void loadMixes();
  });
  byId('transform-more-mixes').addEventListener('click', () => {
    if (!pickerLoading) void loadMixes(Boolean(pickerCursor));
  });
  picker.addEventListener('close', () => {
    pickerRequest?.abort();
    pickerSelect = null;
    if (previewOpener?.isConnected) previewOpener.focus();
    previewOpener = null;
  });
  byId('transform-setup').addEventListener('click', () => openSetup(task()));
  byId('transform-use-ready-profile').addEventListener('click', () => {
    const installed = name => catalog?.engines?.[profiles[name]]?.ready;
    const ready = (complete() && arrangementProfiles.find(installed)) || Object.keys(profiles).find(installed);
    if (!ready) return;
    if (complete() && !arrangementProfiles.includes(ready)) field('accompaniment_mode').value = 'guide';
    switchProfile(ready);
    paint();
    saveDraft();
    render.focus();
  });
  byId('transform-restore-draft').addEventListener('click', () => {
    if (!previousDraft || previousDraft.tool !== tool || submitting) return;
    state().sources.forEach(release);
    const { tool: replaced, draft, active } = previousDraft;
    previousDraft = undefined;
    states.set(replaced, restoreTool(replaced, draft));
    selectTool(active, false);
    showNotice({ key: 'transform.draftRestored' });
    field('prompt').focus();
  });
  byId('transform-reconnect').addEventListener('click', () => void refresh());
  byId('transform-show-queue').addEventListener('click', () => void followRender(queued));
  const saved = loadRemixDrafts();
  previousDraft = saved.previous;
  for (const [id, draft] of Object.entries(saved.drafts)) states.set(id, restoreTool(id, draft));
  selectTool(saved.active, false);

  return {
    task,
    promptContext,
    update(info, online) {
      catalog = info;
      connected = online;
      paintCreateSources();
      paint();
    },
    localize() {
      translate(cards);
      translate(createCards);
      paintCreateSources();
      paint();
    },
    createReferences() {
      const active = createSources.filter(source => selectedSource(source) || source.pendingFile ||
        pendingLink(source))
        .map(source => ({ source, file: source.node.querySelector('[data-source-file]'),
        start: source.node.querySelector('[data-source-start]'), end: source.node.querySelector('[data-source-end]'),
        weight: source.node.querySelector('[data-source-weight]') }));
      for (const { source, file, start, end, weight } of active) {
        if (source.youtubeController) return { key: 'split.downloading', target: sourceControl(source, 'youtube-cancel') };
        if (source.youtubeDraft) return { key: 'transform.youtubePending', target: sourceControl(source, 'youtube-url') };
        if (source.pendingFile) return { key: 'transform.reattachReference', target: file, args: { file: source.pendingFile.name } };
        if (!selectedSource(source)) return source.youtubeOpen ?
          { key: 'transform.youtubeNotImported', target: sourceControl(source, 'youtube-url') } :
          { key: 'transform.missingSource', target: file };
        if (!start.validity.valid) return { key: 'conditioning.cropError', target: start };
        if (!end.validity.valid || !crop(source)) return { key: 'conditioning.cropError', target: end };
        if (!weight.validity.valid) return { key: 'transform.numberError', target: weight };
        if (catalog?.upload_limit > 0 && source.file?.size > catalog.upload_limit) {
          const size = new Intl.NumberFormat(getLanguage(), { style: 'unit', unit: 'megabyte', maximumFractionDigits: 0 }).format(catalog.upload_limit / 1024 ** 2);
          return { key: 'fileLimit', target: file, args: { file: source.file.name, size } };
        }
      }
      if (active.length && !active.some(({ weight }) => weight.value === '' || Number(weight.value) > 0)) {
        return { key: 'conditioning.weightError', target: active[0].weight };
      }
      const seen = new Set();
      for (const { source, file } of active) {
        const key = referenceIdentity(source);
        if (seen.has(key)) return { key: 'transform.duplicateReference', target: file };
        seen.add(key);
      }
      return { sources: active.map(({ source }) => source), hasUploads: active.some(({ source }) => source.file) };
    },
    hasCreateReferences: () => createSources.some(selectedSource),
    createPendingLink: () => createSources.some(pendingLink),
    snapshotCreateReferences() {
      return createSources.map(sourceSnapshot);
    },
    restoreCreateReferences(references = []) {
      for (const source of createSources) release(source);
      createSources.length = 0;
      for (const reference of references.slice(0, 6)) {
        const saved = reference.selected ?? (reference.job_id ? {
          jobId: reference.job_id, name: reference.name, label: reference.file_name, duration: reference.duration,
        } : reference.upload_id ? reference : undefined);
        if (!saved && !reference.pendingFile && !reference.youtubeDraft) continue;
        const weight = typeof reference.weight === 'string' ? reference.weight :
          Number.isFinite(reference.weight) ? Math.round(reference.weight * 100) : 50;
        createSources.push(restoreSource({ ...reference, selected: saved, weight,
          start: reference.start ?? reference.start_time, end: reference.end ?? reference.end_time }, 'create'));
      }
      drawCreateSources();
      if (createSources.some(source => source.pendingFile || pendingLink(source))) byId('music-references').open = true;
    },
    async stageCreateReferences(sources, signal) {
      const references = [];
      for (const source of sources) {
        if (signal?.aborted) break;
        references.push(await sourcePayload(source, 'music'));
      }
      return references;
    },
    invalidateCreateReferences(sources) {
      for (const source of sources) if (source.file) invalidateUpload(source.file);
    },
    updateCreateBusy(busy) {
      createBusy = busy;
      paintCreateSources();
    },
    leaveCreate() {
      for (const source of createSources) source.node?.querySelector('audio').pause();
    },
    openAudioPicker,
    addReference(source) {
      const asset = safeAsset(source);
      if (!asset || createBusy) return false;
      let target = slotForExcerpt(createSources, asset, source.region);
      if (!target) {
        if (createSources.length >= 6) return false;
        target = restoreSource({}, 'create');
        createSources.push(target);
        drawCreateSources();
      }
      if (!selectedSource(target)) setSource(target, asset);
      assignExcerpt(target, source.region);
      byId('music-references').open = true;
      requestAnimationFrame(() => (sourceControl(target, 'browse') || sourceControl(target, 'file'))?.focus());
      return true;
    },
    open(source, workflow) {
      const asset = safeAsset(source);
      if (!asset) return;
      if (!openWorkspace()) return;
      const next = transformTools.includes(workflow) ? workflow : isVocalStem(asset.name) ? 'vocal2bgm' : 'cover';
      selectTool(next);
      if (next === 'mashup') {
        const sources = state().sources;
        let target = slotForExcerpt(sources, asset, source.region);
        if (!target) {
          if (sources.length < 6) {
            target = emptySource();
            sources.push(target);
            drawSources();
          }
          else return showNotice({ key: 'conditioning.tooManyReferences', error: true });
        }
        if (!selectedSource(target)) setSource(target, asset);
        assignExcerpt(target, source.region);
      } else {
        const target = state().sources[0];
        setSource(target, asset);
        if (next !== 'repaint') assignExcerpt(target, source.region);
        else {
          field('start_time').value = '';
          field('end_time').value = '';
          field('end_time').dispatchEvent(new Event('input', { bubbles: true }));
        }
      }
      if (next === 'repaint' && source.region) {
        const { start, end } = source.region;
        const selection = repaintSelection(start, end, asset.duration);
        if (selection) {
          field('start_time').value = String(selection.start);
          field('end_time').value = String(selection.end);
          field('end_time').dispatchEvent(new Event('input', { bubbles: true }));
        }
      }
      if ((next === 'cover' || next === 'vocal2bgm') && !field('lyrics').value && source.lyrics) {
        field('lyrics').value = source.lyrics.slice(0, 6000);
        field('lyrics').dispatchEvent(new Event('input', { bubbles: true }));
      }
      if (source.language && !byId('transform-language-field').hidden && !field('language').value &&
          [...field('language').options].some(option => option.value === source.language)) {
        field('language').value = source.language;
        field('language').dispatchEvent(new Event('change', { bubbles: true }));
      }
      field('prompt').focus();
    },
    edit(job) {
      const draft = transformDraftFromRender(job);
      if (submitting || !draft || !openWorkspace()) return;
      saveDraft();
      const replaced = states.get(draft.tool);
      previousDraft = { tool: draft.tool, active: tool, draft: replaced && {
        values: replaced.values, sources: replaced.sources.map(sourceSnapshot),
      } };
      replaced?.sources.forEach(release);
      states.set(draft.tool, restoreTool(draft.tool, draft));
      selectTool(draft.tool, false);
      showNotice({ key: 'transform.settingsLoaded' });
      field('prompt').focus();
    },
    language() {
      return field('language').value;
    },
    promptBrief(mode) {
      const instrumental = promptContext() === 'instrumental';
      const musical = promptMetadata({
        bpm: field('bpm'), key: field('keyscale'), meter: field('timesignature'), sections: field('sections'),
        language: instrumental ? '' : field('language').value,
        duration: ['cover', 'mashup'].includes(tool) ? field('duration') : undefined,
      });
      if (mode === 'ace_expand' && tool === 'repaint') {
        const range = repaintSelection(start.valueAsNumber, end.valueAsNumber, state().sources[0].duration ?? end.valueAsNumber);
        if (range && range.end - range.start <= renderLimit()) {
          musical.duration_seconds = Math.max(minimumRepaint, range.end - range.start);
        }
      }
      return { workflow: tool, instrumental, seed: promptSeed(field('seed')),
        lyrics: instrumental ? '' : field('lyrics').value.trim(), musical };
    },
    usePrompt(text, language, prepared, words) {
      const vocal = ['song', 'repaint'].includes(promptContext());
      const allowed = vocal && [...field('language').options].some(option => option.value === language);
      editor.apply(text, allowed ? language : '', prepared, vocal ? words : undefined);
    },
    leave() {
      for (const source of state().sources) source.node?.querySelector('audio').pause();
    },
  };
}
