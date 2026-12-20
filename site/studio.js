import { artifactLabel, attachQueue, deviceLabel, engineLabel, localizeRequestError, renderRestorationChoice, request } from './jobs.js';
import { bindPitch } from './pitch.js';
import { bindSingerReplacement } from './singer-replacement.js';
import { gainControls } from './gain-controls.js';
import { masteringControls, mixControls } from './mix-controls.js';
import { preSwapPitchControls } from './pre-swap-pitch.js';
import { bindQuickVideo } from './quick-video.js';
import { bindPromptEditor, bindSongPrompt } from './song-prompt.js';
import { bindMusicTransform, canEditMusicTransform } from './music-transform.js';
import { bindConditioningPreview, bindMusicTuning, conditioningOptions, createPreparationApproval, musicalKey, musicSolver,
  needsSongLyrics, paintExpansionOption, paintMusicSolver, paintMusicSteps, promptMetadata, promptMode, promptSeed,
  sectionMarkers, tuningSettings } from './conditioning-ui.js';
import { loadMusicDrafts, musicDraftFromRender, musicFields, musicType, saveMusicDrafts } from './music-drafts.js';
import { loadVocalDraft, saveVocalDraft, vocalDraftFields, vocalDraftFromRender } from './vocal-drafts.js';
import { youtubeAudioSelection } from './youtube-audio.js';
import { applyStaticTranslations, getLanguage, getLanguagePreference, setLanguagePreference, t, LANGUAGES } from './locale.js';
import {
  DEFAULT_REFERENCE_LIMIT, DEFAULT_RESTORATION, MASTERING_ENGINE, SEPARATION_ENGINE,
  MIN_LONG_REFERENCE,
  preferredReference, restorationAvailable, restorationForTask, restorationOptions, supportsPolishAccent, tasks,
  isVocalStemArtifact, musicProfiles, musicTask, preferredMusicProfile, selectableMusicEngine, workflowModels, workflowTask,
} from './workflows.js';

const byId = id => document.getElementById(id);
const lyricText = value => value.replace(/\[[^\]\r\n]*\]/g, '');
const form = byId('render-form');
const workspace = document.querySelector('.workspace');
const renderMix = mixControls(byId('render-mix-controls'), {
  setupPitch: () => queue.openSetup(true, 'pitch'), onPitchChange: updateForm,
  setupMastering: () => queue.openSetup(true, 'mastering'), onMasteringChange: updateForm,
});
const musicMastering = masteringControls(byId('music-mastering-controls'), {
  setupMastering: () => queue.openSetup(true, 'mastering'),
  onMasteringChange() {
    captureMusicDraft();
    updateForm();
  },
});
const preSwapPitch = preSwapPitchControls(byId('pre-swap-controls'), 'pre-swap-pitch',
  () => queue.openSetup(true, 'pitch'), updateForm);
const tabs = [...document.querySelectorAll('[data-kind]')];
const workflows = {
  music: {
    title: 'musicHeading', description: 'musicDescription', action: 'generateMusic',
  },
  vocals: {
    title: 'vocalsHeading', description: 'vocalsDescription', action: 'generateVocals',
  },
  replace: {
    title: 'split.workspace', description: 'split.workspaceHelp', action: 'replaceVocals',
  },
};
const singerCount = byId('singer-count');
for (let count = 1; count <= 12; count++) singerCount.add(new Option(count, count));
const referenceSelect = byId('reference');
const profileSelect = byId('profile');
const vocalLanguage = byId('vocal-language');
const restorationSelect = byId('vocal-restoration');
const stageToggles = [...document.querySelectorAll('[data-vocal-stage]')];
const vocalStages = (cleanup = true) => Object.fromEntries(stageToggles
  .filter(toggle => toggle.dataset.vocalStage !== 'echo' || catalog?.echo_cleanup_available)
  .map(toggle => [toggle.dataset.vocalStage, cleanup && toggle.checked]));
const activeVocalStages = (current = currentWork()) => vocalStages(
  current.prepare ? byId('prepare-cleanup').checked : !skipVocalCleanup);
const vocalProcessing = gainControls(byId('vocal-processing'));
const vocalLanguageKey = 'mymio.akustia.vocal-language';
const uploaded = new WeakMap();
const renderSources = {};
const music = loadMusicDrafts();
const musicTuning = bindMusicTuning('music', () => {
  createApproval.clear();
  if (activeStatus?.key === 'conditioning.previewApproved' || invalidField) status('');
  updateForm();
  if (kind === 'music') captureMusicDraft();
  if (kind === 'vocals') captureVocalDraft();
});
const profileSettings = new Map();
let activeProfile;
const lengthPresets = [...form.querySelectorAll('[data-music-seconds]')];
const conditioningFields = [...byId('music-conditioning').querySelectorAll('input,select'), byId('music-lrc')];
const drafts = {
  replace: { 'pre-swap-pitch': '0' },
};
let vocalDraft = loadVocalDraft();
let readingVocalDraft = false;
let restoreVocalGuide = true;
let restoreVocalVoice = false;
let catalog;
let profileSignature;
let kind = 'music';
let workspaceView = 'music';
let online = false;
let catalogChecked = false;
let submitting = false;
let activeStatus;
let invalidField;
let lastQueued;
let previousDraft;
let requestedLanguage = getVocalPreference();
let vocalRestoration = DEFAULT_RESTORATION;
let skipVocalCleanup = false;
let accentPreviewFrame;
let accentPreviewEnd;
let accentYoutubeRequest;
let accentYoutubeExcerpt;
let accentYoutubeError;

function renderStatus() {
  const element = byId('form-status');
  const message = activeStatus?.detail ? localizeRequestError(activeStatus.detail) :
    activeStatus?.key ? t(activeStatus.key, activeStatus.params) : '';
  if (element.textContent !== message) element.textContent = message;
  element.hidden = !message;
  element.classList.toggle('error', Boolean(activeStatus?.error));
}

function status(key, params = {}, error = false) {
  if (invalidField) {
    invalidField.removeAttribute('aria-invalid');
    const labels = (invalidField.getAttribute('aria-describedby') || '').split(/\s+/).filter(id => id && id !== 'form-status');
    if (labels.length) invalidField.setAttribute('aria-describedby', labels.join(' '));
    else invalidField.removeAttribute('aria-describedby');
    invalidField = undefined;
    byId('render').parentElement.before(byId('form-status'));
  }
  activeStatus = { key, params, error };
  renderStatus();
}

function reportError(error) {
  if (error instanceof FormError) {
    status(error.key, error.params, true);
    if (error.field) {
      invalidField = byId(error.field);
      for (let section = invalidField.closest('details'); section; section = section.parentElement?.closest('details')) {
        section.open = true;
      }
      invalidField.setAttribute('aria-invalid', 'true');
      invalidField.setAttribute('aria-describedby', [invalidField.getAttribute('aria-describedby'), 'form-status'].filter(Boolean).join(' '));
      const fieldGroup = invalidField.closest('#prompt-field, #lyrics-controls, #duration-field, #seed-settings, #music-conditioning, #music-references, #track-source, #youtube-source, #profile-fields, #guide-block, #replacement-block, #rights-field, #singer-split, #accent-option');
      fieldGroup?.after(byId('form-status'));
      invalidField.focus();
    }
  } else {
    activeStatus = { detail: error, error: true };
    renderStatus();
  }
}

class FormError extends Error {
  constructor(key, params = {}, field) {
    super(t(key, params));
    this.key = key;
    this.params = params;
    this.field = field;
  }
}

function formatBytes(bytes) {
  const large = bytes >= 1024 ** 3;
  return new Intl.NumberFormat(getLanguage(), {
    style: 'unit', unit: large ? 'gigabyte' : 'megabyte', maximumFractionDigits: large ? 1 : 0,
  }).format(large ? bytes / 1024 ** 3 : Math.max(1, bytes / 1024 ** 2));
}

function vocalLanguages() {
  return Array.isArray(catalog?.vocal_languages) ? catalog.vocal_languages.filter(code => Object.hasOwn(LANGUAGES, code)) : [];
}

function getVocalPreference() {
  let saved;
  try { saved = localStorage.getItem(vocalLanguageKey); } catch { /* Browser storage is optional. */ }
  return saved && Object.hasOwn(LANGUAGES, saved) ? saved : 'auto';
}

function captureMusicDraft() {
  const draft = music.drafts[music.type];
  for (const id of musicFields) draft[id] = byId(id).value;
  const controls = captureConditioningFields();
  if (Object.keys(controls).length) draft.conditioning = controls;
  else delete draft.conditioning;
  const mastering = musicMastering.selected();
  if (mastering === 'off') delete draft.mastering;
  else draft.mastering = mastering;
  draft.references = musicTransform.snapshotCreateReferences();
  saveMusicDrafts(music);
}

function saveCreateReferences() {
  music.drafts[music.type].references = musicTransform.snapshotCreateReferences();
  saveMusicDrafts(music);
  updateForm();
}

function showMusicDraft() {
  createEditor.clear();
  form.elements['music-style'].value = music.type;
  const draft = music.drafts[music.type];
  for (const id of musicFields) byId(id).value = draft[id];
  showConditioningFields(draft.conditioning);
  musicMastering.set(draft.mastering);
  musicTransform.restoreCreateReferences(draft.references);
}

function captureConditioningFields() {
  const fields = {};
  for (const input of conditioningFields) {
    if (input.type === 'checkbox' ? input.checked : input.value && input.value !== 'off') {
      fields[input.id] = input.type === 'checkbox' ? 'yes' : input.value;
    }
  }
  return fields;
}

function showConditioningFields(fields = {}) {
  profileSettings.clear();
  for (const input of conditioningFields) {
    if (input.type === 'checkbox') input.checked = fields[input.id] === 'yes';
    else if (input.id === 'music-solver') input.value = musicSolver(fields[input.id]);
    else if (input.id === 'music-rewrite') input.value = promptMode(fields[input.id]);
    else input.value = fields[input.id] || ({
      'music-profile': preferredMusicProfile(catalog) || 'compact' }[input.id] || '');
  }
  activeProfile = fields['music-profile'] || preferredMusicProfile(catalog);
}

function switchMusicProfile(next) {
  if (activeProfile === next) return;
  const ids = ['music-steps', 'music-solver', 'music-guidance', 'music-use_adg', 'music-dcw_enabled',
    'music-cfg_interval_start', 'music-cfg_interval_end'];
  const current = captureConditioningFields();
  if (activeProfile) profileSettings.set(activeProfile, current);
  const prior = profileSettings.get(next);
  for (const id of ids) {
    const input = byId(id);
    if (input.type === 'checkbox') input.checked = prior?.[id] === 'yes';
    else input.value = prior?.[id] || '';
  }
  activeProfile = next;
}

function captureVocalDraft() {
  if (kind !== 'vocals' || readingVocalDraft) return;
  const current = currentWork();
  vocalDraft = {
    ...vocalDraft,
    fields: Object.fromEntries(Object.keys(vocalDraftFields).map(id => [id, byId(id).value])),
    conditioning: captureConditioningFields(),
    language: requestedLanguage,
    useProfile: current.profile,
    ...(restoreVocalVoice ? {} : { profile: profileSelect.value, take: referenceSelect.value }),
    guide: renderSources.guide || null,
    hadLocalGuide: Boolean(byId('guide-file').files.length || vocalDraft.hadLocalGuide),
    mix: renderMix.read(),
    processing: vocalProcessing.draft(),
    restoration: vocalRestoration,
    stages: vocalStages(),
  };
  saveVocalDraft(vocalDraft);
}

function showVocalDraft() {
  createEditor.clear();
  readingVocalDraft = true;
  try {
    for (const [id, fallback] of Object.entries(vocalDraftFields)) byId(id).value = vocalDraft.fields[id] ?? fallback;
    showConditioningFields(vocalDraft.conditioning);
    form.elements['vocal-style'].value = vocalDraft.useProfile ? 'profile' : 'designed';
    if (Object.hasOwn(LANGUAGES, vocalDraft.language) || vocalDraft.language === 'auto') requestedLanguage = vocalDraft.language;
    renderMix.set(vocalDraft.mix);
    vocalProcessing.set(vocalDraft.processing);
    if (vocalDraft.restoration && Object.hasOwn(restorationOptions, vocalDraft.restoration)) vocalRestoration = vocalDraft.restoration;
    for (const toggle of stageToggles) {
      toggle.checked = vocalDraft.stages?.[toggle.dataset.vocalStage] ?? toggle.defaultChecked;
    }
    restoreVocalVoice = true;
    if (catalog) refreshProfiles();
    if (restoreVocalGuide) {
      const missing = vocalDraft.hadLocalGuide;
      if (vocalDraft.guide || byId('guide-file').files.length || renderSources.guide) {
        selectRenderSource('guide', vocalDraft.guide);
      }
      vocalDraft.hadLocalGuide = missing;
      restoreVocalGuide = false;
    }
  } finally {
    readingVocalDraft = false;
  }
}

function reuseVocalSettings(job) {
  const received = vocalDraftFromRender(job);
  if (!received || submitting || !selectWorkspace('vocals')) return;
  vocalDraft = received;
  restoreVocalGuide = true;
  showVocalDraft();
  if (received.guide) byId('guide-block').open = true;
  byId('rights').checked = false;
  saveVocalDraft(vocalDraft);
  updateForm();
  status('split.vocalSettingsLoaded');
  (received.hadLocalGuide ? byId('guide-file') : received.guide
    ? byId('guide-block').querySelector('summary') : byId('prompt')).focus();
}

function musicLanguage() {
  return music.drafts.song.language || requestedLanguage;
}

function updateMusicLength() {
  const duration = byId('duration');
  const profile = selectedMusicProfile();
  const engine = catalog?.engines?.[musicProfiles[profile]];
  const maximum = engine?.capabilities?.duration_limits?.[engine.device] ?? engine?.capabilities?.max_seconds ?? catalog?.max_duration;
  if (Number.isFinite(maximum)) duration.max = maximum;
  const length = duration.valueAsNumber;
  const isMusic = kind === 'music';
  const automaticLength = catalog?.conditioning_available === true && byId('music-auto-duration').checked;
  duration.disabled = automaticLength || submitting;
  const hint = byId('music-length-hint');
  hint.hidden = !isMusic && !automaticLength;
  if (!hint.hidden) hint.textContent = automaticLength ? t('conditioning.lengthAutomatic') : t('invalidLength', { min: duration.min, max: duration.max });
  byId('music-length-presets').hidden = !isMusic;
  for (const button of lengthPresets) {
    const seconds = Number(button.dataset.musicSeconds);
    button.hidden = seconds < Number(duration.min) || seconds > Number(duration.max);
    button.disabled = submitting || automaticLength;
    button.setAttribute('aria-pressed', String(!automaticLength && seconds === length));
  }
  const words = lyricText(byId('lyrics').value).match(/\p{L}+/gu);
  byId('music-lyric-timing').hidden = !(isMusic && !automaticLength && music.type === 'song' && length <= 45 && words?.length >= 32);
}

function selectedMusicProfile() {
  const value = byId('music-profile').value;
  if (catalog && !catalog.conditioning_available) return 'compact';
  return Object.hasOwn(musicProfiles, value) ? value : 'compact';
}

function selectedMusicEngine() {
  return catalog?.engines?.[musicProfiles[selectedMusicProfile()]];
}

function requiredLyricsHint() {
  if (!selectedMusicEngine()?.capabilities?.auto_lyrics_setup) return 'music.manualLyrics';
  return kind === 'music' ? 'music.songLyricsRequired' : 'music.lyricsRequired';
}

function updateMusicQuality() {
  if (!activeProfile && catalog) {
    activeProfile = preferredMusicProfile(catalog) || 'compact';
    byId('music-profile').value = activeProfile;
  }
  const profile = selectedMusicProfile();
  const engine = selectedMusicEngine();
  byId('music-profile-field').hidden = profile === 'compact' &&
    !Object.keys(musicProfiles).some(key => key !== 'compact' && catalog?.engines?.[musicProfiles[key]]);
  for (const key of Object.keys(musicProfiles)) {
    const choice = byId('music-profile').querySelector(`[value="${key}"]`);
    const card = catalog?.engines?.[musicProfiles[key]];
    choice.disabled = Boolean(catalog && !selectableMusicEngine(card));
  }
  const capabilities = engine?.capabilities;
  const guidance = capabilities?.guidance ?? profile !== 'compact';
  byId('music-guidance-field').hidden = !guidance;
  byId('music-guidance-help').hidden = !guidance;
  paintMusicSolver(byId('music-solver'), byId('music-solver-field'), capabilities, musicTuning.paint(profile, false, submitting));
  paintMusicSteps(byId('music-steps'), profile, capabilities);
}

function reuseMusicSettings(input) {
  if (submitting || !input) return;
  if (kind === 'music') captureMusicDraft();
  previousDraft = { type: music.type, target: input.type, draft: music.drafts[input.type] };
  selectWorkspace('music');
  music.type = input.type;
  music.drafts[input.type] = { ...input.draft, references: input.references };
  lastQueued = undefined;
  showMusicDraft();
  saveCreateReferences();
  updateForm();
  requestAnimationFrame(() => byId('prompt').focus());
  status('music.settingsLoaded');
}

function currentWork() {
  if (kind === 'music') {
    const instrumental = form.elements['music-style'].value === 'instrumental';
    return { task: workflowTask(kind), generates: true, instrumental };
  }
  if (kind === 'vocals') {
    const profile = form.elements['vocal-style'].value === 'profile';
    const guide = byId('guide-file').files[0];
    const sourceResult = renderSources.guide;
    const task = workflowTask(kind, profile, Boolean(guide || sourceResult));
    if (profile && (guide || sourceResult)) return { task, profile, source: guide, sourceResult, rights: true };
    return {
      task, profile, generates: true, rights: profile,
    };
  }
  const youtube = form.elements['source-type'].value === 'youtube';
  const source = youtube ? undefined : byId('source-file').files[0];
  const sourceResult = youtube ? undefined : renderSources.source;
  const style = form.elements['replace-style'].value;
  if (style === 'split' || style === 'prepare') {
    const prepare = style === 'prepare';
    const task = (prepare ? 'prepare' : 'split') + (byId('singer-isolated').checked ? '-isolated' : '-mix');
    return { task, split: true, prepare, source, sourceResult, youtube, rights: true };
  }
  const accent = style === 'accent' && supportsPolishAccent(catalog);
  const profile = style === 'profile' || accent;
  const takes = catalog?.profiles?.find(record => record.id === profileSelect.value)?.samples;
  const reference = Array.isArray(takes) ? takes.find(take => take.id === referenceSelect.value) : null;
  const polishTake = typeof reference?.language === 'string' &&
    reference.language.toLowerCase().split(/[-_]/, 1)[0] === 'pl';
  return {
    task: workflowTask(kind, profile, false, accent),
    accent, polishTake,
    profile,
    source, sourceResult, youtube,
    replacement: profile ? undefined : byId('replacement-file').files[0],
    replacementResult: profile ? undefined : renderSources.replacement,
    rights: true,
  };
}

function accentSourceDuration(current) {
  const duration = current.sourceResult?.duration ?? byId('source-player').duration;
  return !current.youtube && Number.isFinite(duration) && duration > 0 ? duration : null;
}

function accentSelection(current) {
  const limit = catalog?.max_accent_source_duration;
  const { value: first, valueAsNumber: number } = byId('accent-start');
  const start = first === '' ? 0 : number;
  const end = byId('accent-end').valueAsNumber;
  const duration = accentSourceDuration(current);
  if (!current.accent || current.youtube || !Number.isFinite(limit) || !Number.isFinite(start) || !Number.isFinite(end) || start < 0 ||
      end - start < .3 - 1e-8 || end - start > limit + 1e-8 || (duration !== null && end > duration + 1e-8)) return null;
  return { start, end };
}

function syncAccentPreview() {
  const selection = accentSelection(currentWork());
  const output = byId('accent-selection-duration');
  output.hidden = !selection;
  if (selection) {
    const seconds = new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 2 }).format(selection.end - selection.start);
    output.textContent = t('split.accentSelectedDuration', { seconds });
  }
  const button = byId('accent-play-selection');
  button.disabled = submitting || !selection || byId('source-player').readyState < 1;
  button.textContent = t(accentPreviewEnd === undefined ? 'mask.playRange' : 'mask.pause');
  button.dataset.i18n = accentPreviewEnd === undefined ? 'mask.playRange' : 'mask.pause';
  button.setAttribute('aria-pressed', String(accentPreviewEnd !== undefined));
}

function stopAccentPreview(pause = true) {
  if (accentPreviewEnd === undefined) return;
  accentPreviewEnd = undefined;
  cancelAnimationFrame(accentPreviewFrame);
  if (pause) byId('source-player').pause();
  syncAccentPreview();
}

function accentYoutubeSelection() {
  return youtubeAudioSelection(...['url', 'start', 'end'].map(field => byId('youtube-' + field).value));
}

function checkedAccentExcerpt(selection = accentYoutubeSelection()) {
  return selection.body && accentYoutubeExcerpt?.key === JSON.stringify(selection.body) ?
    accentYoutubeExcerpt : null;
}

function syncAccentYoutubeCheck(current) {
  const panel = byId('accent-youtube-check');
  panel.hidden = !(current.accent && current.youtube && catalog?.accent_youtube_preflight);
  if (panel.hidden) return;
  const check = byId('accent-youtube-inspect');
  const output = byId('accent-youtube-status');
  const excerpt = checkedAccentExcerpt();
  const number = new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 2 });
  const message = accentYoutubeRequest ? t('split.checkingExcerpt') :
    accentYoutubeError ? localizeRequestError(accentYoutubeError) :
      excerpt ? t('split.checkedExcerpt', Object.fromEntries(['start', 'end', 'duration', 'video_duration']
        .map(field => [field, number.format(excerpt[field])]))) : t('split.checkExcerptHelp');
  check.disabled = submitting || !online || Boolean(accentYoutubeRequest || excerpt) || !byId('youtube-url').value.trim();
  output.classList.toggle('error', Boolean(accentYoutubeError));
  if (output.textContent !== message) output.textContent = message;
}

function clearAccentYoutubeCheck() {
  accentYoutubeRequest?.abort();
  accentYoutubeRequest = accentYoutubeExcerpt = accentYoutubeError = undefined;
}

async function inspectAccentYoutubeExcerpt() {
  const selection = accentYoutubeSelection();
  if (selection.error) {
    reportError(new FormError(selection.error, {}, 'youtube-' + selection.field));
    return;
  }
  const requestController = new AbortController();
  accentYoutubeRequest = requestController;
  accentYoutubeError = undefined;
  status('');
  updateForm();
  try {
    const result = await request('/uploads/youtube/accent-excerpt', {
      method: 'POST', body: selection.body, signal: requestController.signal,
    });
    if (requestController.signal.aborted) return;
    accentYoutubeExcerpt = { ...result, key: JSON.stringify(selection.body) };
  } catch (error) {
    if (!requestController.signal.aborted) accentYoutubeError = error;
  } finally {
    if (accentYoutubeRequest === requestController) {
      accentYoutubeRequest = undefined;
      updateForm();
    }
  }
}

function updateForm() {
  const current = currentWork();
  const isMusic = kind === 'music';
  const isReplace = kind === 'replace';
  for (const group of form.querySelectorAll('[data-render-source]')) {
    group.hidden = catalog?.linked_audio_results !== true;
    for (const button of group.querySelectorAll('button')) button.disabled = submitting;
    const asset = renderSources[group.dataset.renderSource];
    if (asset) group.querySelector('[data-selected-render]').textContent =
      t('conditioning.selectedAudio', { name: asset.label || artifactLabel(asset.name) });
  }
  const makesSinging = current.generates && !current.instrumental;
  const availableLanguages = vocalLanguages();
  workspace.classList.toggle('music-workspace', isMusic);
  form.classList.toggle('music-form', isMusic);
  byId('music-choice').hidden = !isMusic;
  byId('music-references').hidden = !isMusic || catalog?.conditioning_available !== true;
  byId('music-style-strength-field').hidden = !isMusic || !musicTransform.hasCreateReferences();
  byId('music-conditioning').hidden = !current.generates || catalog?.conditioning_available !== true;
  paintExpansionOption(byId('music-rewrite'), makesSinging);
  updateMusicQuality();
  const musicEngine = selectedMusicEngine();
  const lyricsRequired = makesSinging && musicEngine?.capabilities?.auto_lyrics === false;
  byId('lyrics-field').querySelector('.optional').hidden = lyricsRequired;
  byId('lyrics-help').textContent = t(lyricsRequired ? requiredLyricsHint() : 'lyricsHelp');
  byId('lyrics-setup').hidden = !lyricsRequired || !online || !musicEngine?.capabilities?.auto_lyrics_setup;
  const pendingMusicReference = isMusic && musicTransform.createPendingLink();
  byId('music-reference-pending').hidden = !pendingMusicReference;
  byId('music-reference-summary').hidden = !isMusic || !byId('music-reference-summary').textContent;
  byId('music-conditioning-preview').disabled = !online || submitting || pendingMusicReference;
  byId('music-lrc-field').hidden = !makesSinging || catalog?.lrc_available !== true;
  const isSplit = Boolean(current.split);
  byId('source-options').hidden = !isReplace;
  byId('track-source').hidden = !isReplace || current.youtube;
  byId('youtube-source').hidden = !isReplace || !current.youtube;
  byId('singer-split').hidden = !isSplit;
  byId('prepare-vocals-option').hidden = catalog?.vocal_masks !== true;
  byId('prepare-vocals-help').hidden = !current.prepare;
  byId('prepare-cleanup-choice').hidden = !current.prepare;
  byId('prepare-cleanup').disabled = submitting;
  byId('singer-detection').hidden = Boolean(current.prepare);
  byId('singer-clustering-field').hidden = singerCount.value !== '0';
  byId('voice-choice').hidden = isMusic;
  byId('voice-choice-label').textContent = t(isReplace ? 'split.workspace' : 'vocalSource');
  byId('vocals-choices').hidden = kind !== 'vocals';
  byId('replace-choices').hidden = !isReplace;
  byId('accent-mode-option').hidden = !supportsPolishAccent(catalog);
  byId('profile-fields').hidden = !current.profile;
  byId('voice-conversion-settings').hidden = !current.profile || current.accent || catalog?.conversion_settings !== true;
  if (current.profile) updateReferenceHelp();
  byId('guide-block').hidden = kind !== 'vocals' || !current.profile;
  byId('vocal-guide-missing').hidden = kind !== 'vocals' || !current.profile || !vocalDraft.hadLocalGuide || Boolean(current.source || current.sourceResult);
  if (!byId('vocal-guide-missing').hidden) byId('guide-block').open = true;
  byId('replacement-block').hidden = !isReplace || current.profile || isSplit;
  byId('prompt-field').hidden = !current.generates;
  byId('open-song-prompt').hidden = !current.generates;
  byId('open-song-prompt').dataset.i18n = current.instrumental ? 'songPrompt.trackOpen' : 'songPrompt.open';
  byId('open-song-prompt').textContent = t(byId('open-song-prompt').dataset.i18n);
  byId('open-song-prompt').disabled = submitting;
  byId('undo-song-prompt').disabled = submitting;
  updatePromptAction();
  byId('lyrics-controls').hidden = !makesSinging;
  byId('lyrics-controls').classList.toggle('music-lyrics-controls', isMusic && makesSinging);
  byId('lyrics-field').hidden = !makesSinging;
  byId('vocal-language-field').hidden = !makesSinging;
  vocalLanguage.disabled = submitting || !availableLanguages.length;
  for (const option of vocalLanguage.options) {
    option.hidden = false;
    option.disabled = option.value !== 'auto' && !availableLanguages.includes(option.value);
  }
  const selectedLanguage = isMusic ? musicLanguage() : requestedLanguage;
  vocalLanguage.value = availableLanguages.includes(selectedLanguage) ? selectedLanguage : 'auto';
  byId('vocal-language-label').textContent = t('vocalLanguage');
  byId('vocal-language-help').textContent = t(
    catalog && !availableLanguages.length ? 'upgradeVocalLanguages' : 'vocalLanguageHelp');
  byId('accent-option').hidden = !current.accent;
  byId('accent-requirement').hidden = !current.accent || current.polishTake;
  const accentLimit = catalog?.max_accent_source_duration;
  const accentLimitNote = byId('accent-limit');
  accentLimitNote.hidden = !current.accent || !(accentLimit > 0);
  const sourceDuration = current.accent ? accentSourceDuration(current) : null;
  const canExcerpt = catalog?.accent_excerpt_available && sourceDuration !== null;
  byId('accent-excerpt').hidden = !canExcerpt;
  byId('accent-use-playhead').disabled = submitting || !canExcerpt;
  if (!accentLimitNote.hidden) {
    const seconds = new Intl.NumberFormat(getLanguage()).format(accentLimit);
    const notice = t(sourceDuration > accentLimit && !byId('accent-end').value
      ? 'split.accentTooLong' : 'accentDuration', { seconds });
    if (accentLimitNote.textContent !== notice) accentLimitNote.textContent = notice;
  }
  if (current.youtube) {
    byId('youtube-range-help').textContent = current.accent && accentLimit > 0
      ? t(catalog?.accent_youtube_excerpt ? 'split.accentYoutubeAutomatic' : 'split.accentYoutubeRange',
        { seconds: new Intl.NumberFormat(getLanguage()).format(accentLimit) })
      : t('split.rangeHelp');
  }
  syncAccentYoutubeCheck(current);
  syncAccentPreview();
  const restoration = restorationForTask(current.task, vocalRestoration);
  const stages = activeVocalStages(current);
  const cleanupBypassed = Boolean(restoration && !current.prepare && skipVocalCleanup);
  byId('vocal-cleanup-bypass').hidden = !cleanupBypassed;
  byId('vocal-stages').hidden = !restoration || cleanupBypassed || current.prepare && !byId('prepare-cleanup').checked;
  for (const toggle of stageToggles) toggle.disabled = submitting;
  byId('vocal-echo-cleanup').hidden = !catalog?.echo_cleanup_available;
  byId('skip-vocal-cleanup').disabled = submitting || !stageToggles.some(toggle => toggle.checked);
  byId('vocal-restoration-field').hidden = !stages.restore;
  restorationSelect.disabled = submitting || !stages.restore;
  if (restoration && stages.restore) {
    renderRestorationChoice(restorationSelect, byId('vocal-restoration-help'), catalog, restoration);
  }
  vocalProcessing.use({ enabled: Boolean(restoration) && !isSplit, busy: submitting,
    modes: Boolean(catalog?.vocal_gain_modes) });
  const pitchReady = Boolean(catalog?.engines?.['vocal-pitch']?.ready);
  const canShiftGuide = Boolean(catalog?.pre_swap_pitch_available && current.profile && !current.split && !current.accent);
  byId('pre-swap-settings').hidden = !canShiftGuide;
  preSwapPitch.use({ enabled: canShiftGuide && !submitting, ready: pitchReady });
  byId('duration-field').hidden = !current.generates;
  byId('song-prompt-hint').hidden = !isMusic || !makesSinging;
  updateMusicLength();
  byId('seed-settings').hidden = !current.generates;
  const canMix = Boolean(catalog?.mix_remix_available) && !isMusic && !isSplit;
  byId('mix-settings').hidden = !canMix;
  const masteringEngine = catalog?.engines?.[MASTERING_ENGINE];
  renderMix.use({ enabled: canMix && !submitting, hasBacking: isReplace || current.generates,
    ready: pitchReady, masteringEngine, allowMastering: !current.accent });
  musicMastering.use({ available: isMusic, enabled: !submitting, engine: masteringEngine });
  byId('music-mastering-settings').hidden = byId('music-mastering-controls').hidden;
  byId('advanced').hidden = !current.generates;
  byId('rights-field').hidden = !current.rights;
  byId('prompt-label').textContent = t(isMusic ? 'describeTrack' : 'describePerformance');
  byId('prompt').placeholder = t(isMusic ? makesSinging ? 'music.songPlaceholder' : 'musicPlaceholder' : 'vocalsPlaceholder');
  const nextPromptHelp = makesSinging && isMusic ? 'song-prompt-hint' : '';
  if (byId('prompt') !== invalidField) {
    if (nextPromptHelp) byId('prompt').setAttribute('aria-describedby', nextPromptHelp);
    else byId('prompt').removeAttribute('aria-describedby');
  }
  byId('workflow-heading').textContent = t(current.prepare ? 'split.prepareOne' :
    current.split ? 'split.title' : current.accent ? 'accentOption' : workflows[kind].title);
  byId('workflow-description').hidden = isMusic;
  byId('workflow-description').textContent = t(current.prepare ? 'split.prepareHelp' :
    current.split ? 'guide.process.split' : current.accent ? 'split.accentModeHelp' : workflows[kind].description);

  const task = musicTask(current.task, selectedMusicProfile());
  const reusesStems = current.sourceResult?.hasReusableStems &&
    !(current.accent && (sourceDuration > accentLimit || byId('accent-end').value));
  const missing = catalog ? workflowModels(task, vocalRestoration, stages)
    .filter(id => !(id === SEPARATION_ENGINE && reusesStems) && !catalog.engines?.[id]?.ready) : [];
  const names = missing.map(engineLabel);
  const musicUnavailable = current.generates && catalog && !selectableMusicEngine(musicEngine);
  const readyProfile = preferredMusicProfile(catalog);
  byId('composer-use-ready-profile').hidden = !current.generates || !online || submitting ||
    musicEngine?.ready || !catalog?.engines?.[musicProfiles[readyProfile]]?.ready || catalog?.conditioning_available !== true;
  const audioToolsMissing = catalog?.ffmpeg_available === false;
  const restartRequired = catalog?.restart_required === true;
  const disconnected = catalogChecked && !online;
  const requirement = disconnected ? t('music.offline') : restartRequired ? t('queue.restartRequired') : audioToolsMissing
    ? t('missingAudioTools')
    : musicUnavailable ? t('transform.profileUnavailable')
    : names.length ? t('enginesNeeded', { models: new Intl.ListFormat(getLanguage()).format(names) }) : '';
  byId('requirements').hidden = !requirement;
  byId('requirement-message').textContent = requirement;
  byId('composer-setup').hidden = disconnected || restartRequired || !missing.length || musicUnavailable;
  byId('composer-skip-cleanup').hidden = byId('composer-setup').hidden || !missing.some(id => !tasks[task].models.includes(id));
  byId('composer-reconnect').hidden = !disconnected;
  byId('render').disabled = submitting || !online || !catalog || restartRequired || audioToolsMissing || pendingMusicReference ||
    (current.accent && current.youtube && catalog?.accent_youtube_preflight && !checkedAccentExcerpt()) ||
    missing.length > 0 || preSwapPitch.needsSetup() || renderMix.needsPitch() ||
    (canMix && renderMix.needsMastering()) || musicMastering.needsSetup();
  const renderAction = isMusic ? makesSinging ? 'music.generateSong' : 'music.generateInstrumental' :
    current.prepare ? 'split.prepareOne' : current.split ? 'split.title' : current.accent ? 'applyPolishAccent' : workflows[kind].action;
  byId('render').textContent = t(submitting ? 'preparingRender' : renderAction);
  byId('show-created-music').hidden = lastQueued?.workspace !== kind || submitting;
  byId('restore-music-draft').hidden = !isMusic || !previousDraft || previousDraft.target !== music.type || submitting;
}

function selectWorkspace(next, focus = false) {
  if (next !== workspaceView) stopAccentPreview();
  const showRenders = next === 'renders';
  const showTransform = next === 'transform';
  if (showTransform && catalog?.remix_available === false) return false;
  if (!showRenders && !showTransform && next !== kind) {
    if (submitting || !Object.hasOwn(workflows, next)) return false;
    if (kind === 'music') captureMusicDraft();
    else if (kind === 'vocals') captureVocalDraft();
    else if (drafts[kind]) {
      for (const id of Object.keys(drafts[kind])) drafts[kind][id] = byId(id).value;
    }
    kind = next;
    skipVocalCleanup = false;
    if (next === 'music') showMusicDraft();
    else if (next === 'vocals') showVocalDraft();
    else if (drafts[next]) {
      for (const [id, value] of Object.entries(drafts[next])) byId(id).value = value;
    }
    byId('rights').checked = false;
    status('');
  }
  if (!showTransform && workspaceView === 'transform') musicTransform.leave();
  if (next !== 'music' && workspaceView === 'music') musicTransform.leaveCreate();
  workspaceView = next;
  for (const button of tabs) {
    const selected = button.dataset.kind === next;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
    if (selected && focus) button.focus();
  }
  byId('workflow').hidden = showRenders || showTransform;
  byId('transform-panel').hidden = !showTransform;
  byId('renders-panel').hidden = !showRenders;
  workspace.classList.toggle('render-workspace', showRenders);
  const notices = byId('render-notices');
  const noticeAnchor = byId(showRenders ? 'render-toolbar' : showTransform ? 'transform-heading' : 'render-notice-announcement');
  if (notices.parentElement !== noticeAnchor.parentElement) noticeAnchor.before(notices);
  if (!showRenders && !showTransform) byId('workflow').setAttribute('aria-labelledby', 'tab-' + next);
  const address = new URL(location.href);
  if (showRenders) address.searchParams.set('view', 'renders');
  else {
    if (showTransform) address.searchParams.set('view', 'transform');
    else address.searchParams.delete('view');
    address.searchParams.delete('job');
  }
  if (address.href !== location.href) history.replaceState(history.state, '', address);
  updateForm();
  return true;
}

function referenceLanguage(code) {
  if (!code) return '';
  try { return new Intl.DisplayNames([getLanguage()], { type: 'language' }).of(code) || code; } catch { return code; }
}

function currentReferences() {
  const samples = catalog?.profiles?.find(record => record.id === profileSelect.value)?.samples;
  return Array.isArray(samples) ? samples : [];
}

function referenceLimit() {
  const limit = catalog?.max_voice_reference_duration;
  return Number.isFinite(limit) && limit >= MIN_LONG_REFERENCE ? limit : DEFAULT_REFERENCE_LIMIT;
}

function updateReferenceHelp() {
  const options = currentReferences();
  const take = options.find(option => option.id === referenceSelect.value);
  const limit = referenceLimit();
  const duration = take?.duration;
  let message = profileSelect.value && !options.length ? 'noUsableTake' : 'profileHelp';
  if (Number.isFinite(duration) && duration > limit) message = 'referenceLimit';
  if (Number.isFinite(duration) && duration > 0 && duration < MIN_LONG_REFERENCE) message = 'shortReference';
  const number = new Intl.NumberFormat(getLanguage());
  const help = byId('profile-help');
  const description = t(message, { min: number.format(MIN_LONG_REFERENCE), max: number.format(limit) });
  if (help.textContent !== description) help.textContent = description;
}

function refreshReferences(reset = false, preserveEmpty = false) {
  const options = currentReferences();
  const language = currentWork().accent ? 'pl' : requestedLanguage;
  const suggested = preferredReference(options, language, referenceLimit());
  const previous = reset ? '' : referenceSelect.value;
  referenceSelect.replaceChildren(new Option(t(options.length ? 'chooseReference' : 'noReferences'), ''));
  const seconds = new Intl.NumberFormat(getLanguage(), {
    style: 'unit', unit: 'second', minimumFractionDigits: 1, maximumFractionDigits: 1,
  });
  for (const option of options) {
    const details = [
      option.label === 'Primary recording' ? t('primaryRecording') : option.label || t('recordedTake'),
      option.duration > 0 ? seconds.format(option.duration) : '',
      referenceLanguage(option.language),
      suggested?.id === option.id && option.duration >= MIN_LONG_REFERENCE ? t('suggestedReference') : '',
    ].filter(Boolean);
    referenceSelect.add(new Option(details.join(' · '), option.id));
  }
  referenceSelect.value = (preserveEmpty && !previous) || options.some(option => option.id === previous)
    ? previous : suggested?.id ?? '';
  referenceSelect.disabled = !options.length;
  updateReferenceHelp();
}

function renderUploadLimits() {
  if (!(catalog?.max_upload_duration > 0 && catalog.upload_limit > 0)) return;
  const minutes = catalog.max_upload_duration % 60 === 0;
  const duration = new Intl.NumberFormat(getLanguage(), {
    style: 'unit', unit: minutes ? 'minute' : 'second', unitDisplay: 'long',
  }).format(minutes ? catalog.max_upload_duration / 60 : catalog.max_upload_duration);
  for (const hint of form.querySelectorAll('.upload-limit')) {
    hint.textContent = t('uploadLimits', { duration, size: formatBytes(catalog.upload_limit) });
  }
}

function refreshProfiles(preserveEmpty = false) {
  const profiles = Array.isArray(catalog?.profiles) ? catalog.profiles : [];
  const restoring = kind === 'vocals' && restoreVocalVoice;
  const previousProfile = restoring ? vocalDraft.profile : profileSelect.value;
  const previousReference = restoring ? vocalDraft.take : referenceSelect.value;
  profileSelect.replaceChildren(new Option(t(profiles.length ? 'chooseProfile' : 'noProfiles'), ''));
  for (const profile of profiles) profileSelect.add(new Option(profile.name, profile.id));
  profileSelect.value = profiles.some(profile => profile.id === previousProfile) ? previousProfile : '';
  refreshReferences(false, preserveEmpty);
  if (restoring) {
    restoreVocalVoice = false;
    if (profileSelect.value === previousProfile && currentReferences().some(item => item.id === previousReference)) {
      referenceSelect.value = previousReference;
      updateReferenceHelp();
    }
  }
  if (currentWork().profile && previousReference &&
      (profileSelect.value !== previousProfile || referenceSelect.value !== previousReference)) {
    byId('rights').checked = false;
    status('referenceChanged');
  }
}

function updateCatalog(info, connected) {
  online = connected;
  catalogChecked = true;
  if (info) {
    catalog = info;
    if (Number.isFinite(catalog.min_duration)) byId('duration').min = catalog.min_duration;
    if (Number.isFinite(catalog.max_duration)) byId('duration').max = catalog.max_duration;
    renderUploadLimits();
    const signature = JSON.stringify(catalog.profiles);
    if (signature !== profileSignature) {
      profileSignature = signature;
      refreshProfiles();
    }
  }
  const videoAvailable = Boolean(online && catalog?.quick_video);
  const videoNeedsRepair = videoAvailable && catalog.ffmpeg_available === false;
  for (const id of ['open-quick-video', 'open-quick-video-shortcut']) {
    byId(id).hidden = !videoAvailable;
    byId(id).title = videoNeedsRepair ? t('queueUx.quickVideoRepair') : '';
  }
  byId('new-render-dialog').querySelector('[data-render-create="video"]').hidden = !videoAvailable;
  byId('new-video-prerequisite').hidden = !videoNeedsRepair;
  byId('new-render-dialog').querySelector('[data-render-create="transform"]').hidden = catalog?.remix_available === false;
  byId('tab-transform').hidden = catalog?.remix_available === false;
  byId('open-music-transform').hidden = catalog?.remix_available === false;
  if (catalog?.remix_available === false && workspaceView === 'transform') selectWorkspace(kind);
  musicTransform.update(catalog, connected);
  openPitch.update();
  updateForm();
  songPrompt.refreshModel();
}

function filePreview(inputName, audioName) {
  const input = byId(inputName);
  const audio = byId(audioName);
  let url;
  input.addEventListener('change', () => {
    const slot = inputName.replace('-file', '');
    if (renderSources[slot]) {
      delete renderSources[slot];
      byId(audioName).pause();
      form.querySelector(`[data-selected-render="${slot}"]`).hidden = true;
      form.querySelector(`[data-clear-render="${slot}"]`).hidden = true;
    }
    if (inputName === 'source-file') resetSourceChoices();
    if (inputName === 'guide-file') {
      skipVocalCleanup = false;
      if (!readingVocalDraft) vocalDraft.hadLocalGuide = Boolean(input.files.length);
    }
    if (url) URL.revokeObjectURL(url);
    const file = input.files[0];
    url = file ? URL.createObjectURL(file) : undefined;
    audio.hidden = !url;
    if (url) audio.src = url;
    else audio.removeAttribute('src');
    byId('rights').checked = false;
    updateForm();
    if (inputName === 'guide-file') captureVocalDraft();
  });
}

function selectRenderSource(slot, asset) {
  const file = byId(slot + '-file');
  file.value = '';
  file.dispatchEvent(new Event('change'));
  if (!asset) return;
  renderSources[slot] = asset;
  if (slot === 'source') resetSourceChoices();
  const text = form.querySelector(`[data-selected-render="${slot}"]`);
  text.textContent = t('conditioning.selectedAudio', { name: asset.label || artifactLabel(asset.name) });
  text.hidden = false;
  form.querySelector(`[data-clear-render="${slot}"]`).hidden = false;
  const player = byId(slot + '-player');
  player.src = '/api/akustia/jobs/' + encodeURIComponent(asset.jobId) + '/assets/' + encodeURIComponent(asset.name);
  player.hidden = false;
  byId('rights').checked = false;
  updateForm();
  if (slot === 'guide') captureVocalDraft();
}

function resetSourceChoices() {
  stopAccentPreview();
  clearAccentYoutubeCheck();
  skipVocalCleanup = false;
  const savedTrack = form.elements['source-type'].value === 'file' ? renderSources.source : null;
  byId('singer-isolated').checked = Boolean(savedTrack && isVocalStemArtifact(savedTrack.name));
  byId('accent-start').value = byId('accent-end').value = '';
  byId('rights').checked = false;
}

async function stageUpload(file) {
  if (uploaded.has(file)) return uploaded.get(file);
  const pending = (async () => {
    if (catalog?.stream_audio_upload) {
      return request('/uploads?' + new URLSearchParams({ filename: file.name.slice(0, 160) }),
        { method: 'POST', body: file });
    }
    const body = new FormData();
    body.set('audio', file, file.name);
    return request('/uploads', { method: 'POST', body });
  })();
  uploaded.set(file, pending);
  try { return await pending; }
  catch (error) {
    if (uploaded.get(file) === pending) uploaded.delete(file);
    throw error;
  }
}

async function upload(file) {
  return (await stageUpload(file)).id;
}

function readJob(current) {
  const prompt = byId('prompt').value.trim();
  const lyrics = byId('lyrics').value.trim();
  const allow = byId('rights').checked;
  if (kind === 'vocals' && current.profile && vocalDraft.hadLocalGuide && !current.source && !current.sourceResult) {
    throw new FormError('split.vocalGuideReattach', {}, 'guide-file');
  }
  if (current.profile && (!profileSelect.value || !referenceSelect.value)) {
    throw new FormError('chooseVoice', {}, profileSelect.value ? 'reference' : 'profile');
  }
  if (current.accent && !current.polishTake) throw new FormError('accentReference', {}, 'reference');
  if (kind === 'replace' && !current.source && !current.sourceResult && !current.youtube) {
    throw new FormError('chooseOriginal', {}, 'source-file');
  }
  if (kind === 'replace' && !current.split && !current.profile && !current.replacement && !current.replacementResult) {
    throw new FormError('chooseReplacement', {}, 'replacement-file');
  }
  for (const [file, field] of [[current.source, kind === 'vocals' ? 'guide-file' : 'source-file'],
    [current.replacement, 'replacement-file']]) {
    if (file && catalog.upload_limit > 0 && file.size > catalog.upload_limit) {
      throw new FormError('fileLimit', { file: file.name, size: formatBytes(catalog.upload_limit) }, field);
    }
  }
  const body = { kind: current.split ? 'split' : kind };
  if (current.sourceResult) body.source_result = { job_id: current.sourceResult.jobId, name: current.sourceResult.name };
  if (current.replacementResult) {
    body.replacement_result = { job_id: current.replacementResult.jobId, name: current.replacementResult.name };
  }
  if (current.youtube) {
    const start = byId('youtube-start');
    const end = byId('youtube-end');
    const selection = accentYoutubeSelection();
    if (selection.error) throw new FormError(selection.error, {}, 'youtube-' + selection.field);
    const limit = catalog.max_accent_source_duration;
    if (current.accent && limit > 0 &&
        ((!catalog.accent_youtube_excerpt && (selection.body.start == null || selection.body.end == null)) ||
         selection.body.end - selection.body.start > limit + 1e-8)) {
      throw new FormError(catalog.accent_youtube_excerpt ? 'accentDuration' : 'split.accentYoutubeRange', { seconds: limit },
        selection.body.start == null ? 'youtube-start' : 'youtube-end');
    }
    if (current.accent && catalog?.accent_youtube_preflight) {
      const excerpt = checkedAccentExcerpt(selection);
      if (!excerpt) throw new FormError('split.checkExcerptHelp', {}, 'accent-youtube-inspect');
      body.youtube = { ...selection.body, start: excerpt.start, end: excerpt.end };
    } else body.youtube = selection.body;
  }
  if (current.rights && !allow) throw new FormError('confirmRights', {}, 'rights');
  if (current.rights) body.rights_confirmed = allow;
  if (current.prepare) {
    body.prepare_only = true;
    body.singer_split = { isolated: byId('singer-isolated').checked, singers: 1 };
  } else if (current.split) {
    const minimum = byId('singer-min-turn');
    if (!minimum.validity.valid) throw new FormError('split.invalidTurn', {}, 'singer-min-turn');
    body.singer_split = {
      singers: Number(singerCount.value),
      isolated: byId('singer-isolated').checked,
      clustering: byId('singer-clustering').value,
      step: Number(byId('singer-step').value),
      smooth: byId('singer-smooth').checked,
      min_turn: minimum.value === '' ? 0.15 : minimum.valueAsNumber,
    };
  }
  if (kind === 'vocals' || kind === 'replace') body.voice = current.profile ? 'profile' : 'designed';
  if (current.profile) {
    body.profile_id = profileSelect.value;
    body.reference_id = referenceSelect.value;
  }
  if (!byId('voice-conversion-settings').hidden) {
    for (const control of ['steps', 'guidance']) {
      const input = byId('voice-conversion-' + control);
      if (!input.validity.valid) throw new FormError('transform.numberError', {}, input.id);
      if (input.value) body['conversion_' + control] = input.valueAsNumber;
    }
  }
  const restoration = restorationForTask(current.task, vocalRestoration);
  if (restoration) {
    body.vocal_restoration = restoration;
    body.vocal_stages = activeVocalStages(current);
    if (!current.split) body.vocal_processing = vocalProcessing.read();
  }
  if (current.accent) {
    body.language = 'pl';
    body.accent_conversion = true;
    const duration = accentSourceDuration(current);
    const limit = catalog.max_accent_source_duration;
    const start = byId('accent-start');
    const end = byId('accent-end');
    if (!current.youtube && catalog.accent_excerpt_available && (start.value || end.value)) {
      const range = accentSelection(current);
      if (!range) throw new FormError('split.accentInvalidExcerpt', { seconds: limit }, 'accent-end');
      body.accent_excerpt = range;
    } else if (duration !== null && duration > limit) {
      throw new FormError('accentDuration', { seconds: limit }, catalog.accent_excerpt_available ? 'accent-end' : 'source-file');
    }
  }
  if (current.generates) {
    const duration = byId('duration');
    const autoDuration = catalog?.conditioning_available === true && byId('music-auto-duration').checked;
    const validDuration = Number.isInteger(duration.valueAsNumber) && duration.valueAsNumber >= Number(duration.min) &&
      duration.valueAsNumber <= Number(duration.max);
    if (!validDuration && !autoDuration) {
      throw new FormError('invalidLength', { min: duration.min, max: duration.max }, 'duration');
    }
    if (!prompt && (!lyrics || current.instrumental)) throw new FormError('describeSound', {}, 'prompt');
    if (!current.instrumental && lyrics && !/[\p{L}\p{N}]/u.test(lyricText(lyrics))) {
      throw new FormError(selectedMusicEngine()?.capabilities?.auto_lyrics === false ?
        requiredLyricsHint() : 'music.noLyrics', {}, 'lyrics');
    }
    if (prompt) body.prompt = prompt;
    const defaultDuration = kind === 'music' ? current.instrumental ? 30 : 120 : 20;
    body.duration = validDuration ? duration.valueAsNumber : Math.max(Number(duration.min), Math.min(Number(duration.max), defaultDuration));
    body.instrumental = current.instrumental === true;
    if (!current.instrumental) {
      if (lyrics) body.lyrics = lyrics;
      if (vocalLanguages().includes(vocalLanguage.value)) body.language = vocalLanguage.value;
    }
    if (byId('seed').value) {
      if (!byId('seed').validity.valid) throw new FormError('seedRange', { min: 0, max: 2147483647 }, 'seed');
      body.seed = byId('seed').valueAsNumber;
    }
    if (catalog?.conditioning_available === true) body.conditioning = readCreateConditioning(body);
    const lrc = byId('music-lrc');
    if (!byId('music-lrc-field').hidden && lrc.value) body.lrc_granularity = lrc.value;
  }
  if (!byId('mix-settings').hidden) Object.assign(body, renderMix.read());
  const mastering = musicMastering.read();
  if (mastering !== undefined) body.mastering = mastering;
  const shift = preSwapPitch.read();
  if (shift !== undefined) body.pre_swap_pitch = shift;
  return body;
}

function readCreateConditioning(body) {
  const tuningError = musicTuning.problem();
  if (tuningError) throw new FormError(tuningError.key, {}, tuningError.input.id);
  const steps = byId('music-steps');
  if (!steps.validity.valid) throw new FormError('music.stepsRange', { max: steps.max }, steps.id);
  for (const id of ['music-bpm', 'music-guidance', 'music-style-strength']) {
    if (!byId(id).closest('[hidden]') && !byId(id).validity.valid) throw new FormError('transform.numberError', {}, id);
  }
  const keyscale = byId('music-key').value.trim();
  if (keyscale && !musicalKey.test(keyscale)) throw new FormError('transform.invalidKey', {}, 'music-key');
  const sections = byId('music-sections').value;
  if (!sectionMarkers(sections)) throw new FormError('conditioning.sectionsError', {}, 'music-sections');
  const number = id => byId(id).value ? byId(id).valueAsNumber : undefined;
  const meter = byId('music-meter').value;
  const strength = kind === 'music' && !byId('music-style-strength-field').hidden ? number('music-style-strength') : undefined;
  const result = conditioningOptions({ keyscale, sections, bpm: number('music-bpm'), timesignature: meter ? Number(meter) : undefined,
    duration: byId('music-auto-duration').checked ? undefined : body.duration, language: body.language,
    seed: body.seed, steps: number('music-steps'),
    guidance_scale: byId('music-guidance-field').hidden ? undefined : number('music-guidance'),
    music_profile: byId('music-profile-field').hidden ? undefined : selectedMusicProfile(),
    solver: byId('music-solver-field').hidden ? undefined : byId('music-solver').value,
    rewrite_mode: byId('music-rewrite').value,
    strength: strength === undefined ? undefined : strength / 100, role: 'style_reference' });
  Object.assign(result.inference, tuningSettings({ ...musicTuning.values(),
    guidance_scale: result.inference.guidance_scale }, selectedMusicProfile()));
  return result;
}

function readCreateReferences() {
  if (kind !== 'music' || catalog?.conditioning_available !== true) return { sources: [] };
  const references = musicTransform.createReferences();
  if (references.key) throw new FormError(references.key, references.args || {}, references.target.id);
  return references;
}

const createApproval = createPreparationApproval();
function createPreviewPayload(body) {
  return { workflow: body.kind, prompt: body.prompt || '', lyrics: body.lyrics || '', conditioning: body.conditioning,
    instrumental: Boolean(body.instrumental), fallback_duration: body.duration, ...(body.device && { device: body.device }) };
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (submitting || !catalog || byId('render').disabled) return;
  if (!preSwapPitch.reportValidity() || !renderMix.reportValidity()) return;
  const current = currentWork();
  let body, references;
  try {
    body = readJob(current);
    if (current.generates && needsSongLyrics(selectedMusicEngine()?.capabilities, body) &&
        body.conditioning?.rewrite_mode !== 'ace_expand') {
      throw new FormError(requiredLyricsHint(), {}, 'lyrics');
    }
    references = readCreateReferences();
  } catch (error) {
    reportError(error);
    return;
  }
  submitting = true;
  musicTransform.updateCreateBusy(true);
  lastQueued = undefined;
  status('');
  updateForm();
  let submittingJob = false;
  try {
    if (current.source || current.replacement || references.hasUploads) status('stagingAudio');
    if (current.source) body.source_id = await upload(current.source);
    if (current.replacement) body.replacement_id = await upload(current.replacement);
    if (references.sources.length) body.conditioning.references = await musicTransform.stageCreateReferences(references.sources);
    if (body.conditioning) {
      const payload = createPreviewPayload(body);
      if (needsSongLyrics(selectedMusicEngine()?.capabilities, body) && !createApproval.includesLyrics(payload)) {
        throw new FormError(requiredLyricsHint(), {}, 'lyrics');
      }
      const prepared = createApproval.select(payload);
      if (prepared.needsReview) {
        status('');
        void previewConditioning(byId('render'), () => payload, approveCreatePreview);
        return;
      }
      if (prepared.changed) {
        status('conditioning.previewChanged', {}, true);
        return;
      }
      if (prepared.id) body.conditioning.approved_preview = prepared.id;
    }
    submittingJob = true;
    const job = await request('/jobs', { method: 'POST', body });
    if (job.id) lastQueued = { workspace: kind, job };
    status(lastQueued ? 'music.queued' : '');
    await queue.refresh();
  } catch (error) {
    if (error.key === 'conditioning.previewChanged') createApproval.clear();
    if (submittingJob && error.status === 404 && (current.source || current.replacement || references.hasUploads)) {
      if (current.source) uploaded.delete(current.source);
      if (current.replacement) uploaded.delete(current.replacement);
      musicTransform.invalidateCreateReferences(references.sources);
      status('missingStagedAudio', {}, true);
    } else {
      reportError(error);
    }
  } finally {
    submitting = false;
    musicTransform.updateCreateBusy(false);
    updateForm();
  }
});

for (const button of tabs) {
  button.addEventListener('click', () => selectWorkspace(button.dataset.kind));
  button.addEventListener('keydown', event => {
    const visible = tabs.filter(tab => !tab.hidden);
    const index = visible.indexOf(button);
    const keys = { ArrowLeft: (index + visible.length - 1) % visible.length, ArrowRight: (index + 1) % visible.length, Home: 0, End: visible.length - 1 };
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    selectWorkspace(visible[keys[event.key]].dataset.kind, true);
  });
}
const newRenderDialog = byId('new-render-dialog');
for (const id of ['queue-new-render', 'empty-jobs-create']) {
  byId(id).addEventListener('click', () => newRenderDialog.showModal());
}
newRenderDialog.addEventListener('click', event => {
  const choice = event.target.closest('[data-render-create]');
  if (!choice) return;
  newRenderDialog.close();
  if (choice.dataset.renderCreate === 'video') openVideoOrSetup();
  else selectWorkspace(choice.dataset.renderCreate, true);
});
byId('open-music-transform').addEventListener('click', () => selectWorkspace('transform', true));
byId('composer-use-ready-profile').addEventListener('click', () => {
  const next = preferredMusicProfile(catalog);
  if (!catalog?.engines?.[musicProfiles[next]]?.ready) return;
  byId('music-profile').value = next;
  byId('music-profile').dispatchEvent(new Event('input', { bubbles: true }));
  byId('render').focus();
});
for (const input of form.querySelectorAll('input[type="radio"]')) {
  input.addEventListener('change', () => {
    if (kind === 'music' && input.name === 'music-style') {
      captureMusicDraft();
      music.type = musicType(input.value);
      lastQueued = undefined;
      showMusicDraft();
      saveMusicDrafts(music);
    }
    if (input.name === 'source-type') resetSourceChoices();
    if (input.name === 'replace-style') {
      stopAccentPreview();
      refreshReferences(false, true);
    }
    if (currentWork().accent && currentWork().youtube) byId('youtube-range').open = true;
    byId('rights').checked = false;
    status('');
    updateForm();
  });
}
form.addEventListener('input', event => {
  if (event.target === invalidField) status('');
  if (event.target.id === 'music-profile') switchMusicProfile(event.target.value);
  if (kind === 'music' && (musicFields.includes(event.target.id) || conditioningFields.includes(event.target))) captureMusicDraft();
  if (kind === 'vocals') captureVocalDraft();
  if (['lyrics', 'duration', 'music-auto-duration'].includes(event.target.id)) updateMusicLength();
  if (['music-profile', 'music-infer_method', 'music-rewrite', 'music-guidance'].includes(event.target.id)) updateForm();
});
form.addEventListener('change', captureVocalDraft);
window.addEventListener('pagehide', captureVocalDraft);
byId('clear-missing-vocal-guide').addEventListener('click', () => {
  vocalDraft.hadLocalGuide = false;
  captureVocalDraft();
  updateForm();
  byId('prompt').focus();
});
for (const button of lengthPresets) {
  button.addEventListener('click', () => {
    const duration = byId('duration');
    duration.value = button.dataset.musicSeconds;
    duration.dispatchEvent(new Event('input', { bubbles: true }));
  });
}
byId('restore-music-draft').addEventListener('click', () => {
  if (!previousDraft) return;
  music.drafts[previousDraft.target] = previousDraft.draft;
  music.type = previousDraft.type;
  previousDraft = undefined;
  showMusicDraft();
  saveMusicDrafts(music);
  status('music.draftRestored');
  updateForm();
  byId('prompt').focus();
});
byId('show-created-music').addEventListener('click', () => {
  if (lastQueued) void queue.followRender(lastQueued.job);
});
byId('composer-reconnect').addEventListener('click', async () => {
  const reconnect = byId('composer-reconnect');
  reconnect.disabled = true;
  try { await queue.refresh(); } finally {
    reconnect.disabled = false;
    if (online) byId('prompt').focus();
  }
});
profileSelect.addEventListener('change', () => {
  byId('rights').checked = false;
  refreshReferences(true);
  updateForm();
});
referenceSelect.addEventListener('change', () => {
  byId('rights').checked = false;
  updateForm();
});
vocalLanguage.addEventListener('change', () => {
  if (kind === 'music' && music.type === 'song') {
    music.drafts.song.language = vocalLanguage.value;
    saveMusicDrafts(music);
    return;
  }
  requestedLanguage = vocalLanguage.value;
  refreshReferences(false, true);
  try { localStorage.setItem(vocalLanguageKey, requestedLanguage); } catch { /* Apply the selection for this session. */ }
});
function selectVocalRestoration(selection) {
  if (!submitting && Object.hasOwn(restorationOptions, selection) && restorationAvailable(catalog, selection)) {
    vocalRestoration = selection;
  }
  updateForm();
}
restorationSelect.addEventListener('change', () => selectVocalRestoration(restorationSelect.value));
for (const toggle of stageToggles) toggle.addEventListener('change', updateForm);
byId('prepare-cleanup').addEventListener('change', () => {
  if (byId('prepare-cleanup').checked) byId('vocal-stages').open = true;
  updateForm();
});
for (const id of ['skip-vocal-cleanup', 'composer-skip-cleanup']) byId(id).addEventListener('click', () => {
  if (currentWork().prepare) byId('prepare-cleanup').checked = false;
  else {
    skipVocalCleanup = true;
    requestAnimationFrame(() => byId('resume-vocal-cleanup').focus());
  }
  updateForm();
});
byId('resume-vocal-cleanup').addEventListener('click', () => {
  skipVocalCleanup = false;
  updateForm();
  byId('vocal-stages').querySelector('summary').focus();
});
for (const id of ['youtube-url', 'youtube-start', 'youtube-end']) byId(id).addEventListener('input', () => {
  if (id === 'youtube-url') resetSourceChoices();
  else {
    clearAccentYoutubeCheck();
    byId('rights').checked = false;
  }
  updateForm();
});
byId('accent-youtube-inspect').addEventListener('click', () => void inspectAccentYoutubeExcerpt());
for (const id of ['accent-start', 'accent-end']) byId(id).addEventListener('input', () => {
  stopAccentPreview();
  updateForm();
});
byId('source-player').addEventListener('loadedmetadata', updateForm);
byId('source-player').addEventListener('pause', () => stopAccentPreview(false));
byId('accent-play-selection').addEventListener('click', () => {
  if (accentPreviewEnd !== undefined) {
    stopAccentPreview();
    return;
  }
  const range = accentSelection(currentWork());
  if (!range) return;
  const player = byId('source-player');
  player.currentTime = range.start;
  accentPreviewEnd = range.end;
  syncAccentPreview();
  const tick = () => {
    if (accentPreviewEnd === undefined) return;
    if (player.currentTime >= accentPreviewEnd || player.ended) stopAccentPreview();
    else accentPreviewFrame = requestAnimationFrame(tick);
  };
  void player.play().then(tick).catch(() => {
    stopAccentPreview();
    status('results.playError', {}, true);
  });
});
byId('accent-use-playhead').addEventListener('click', () => {
  const duration = accentSourceDuration(currentWork());
  if (duration === null) return;
  const playhead = byId('source-player').currentTime;
  const start = Math.floor(Math.max(0, Math.min(playhead, duration - .3)) * 1000) / 1000;
  const end = Math.floor(Math.min(duration, start + catalog.max_accent_source_duration) * 1000) / 1000;
  byId('accent-start').value = String(start);
  byId('accent-end').value = String(end);
  updateForm();
});
filePreview('guide-file', 'guide-player');
filePreview('source-file', 'source-player');
filePreview('replacement-file', 'replacement-player');
document.addEventListener('play', event => {
  if (!(event.target instanceof HTMLAudioElement)) return;
  for (const player of document.querySelectorAll('audio')) if (player !== event.target) player.pause();
}, true);

function updatePromptAction() {
  const improve = byId('improve-song-prompt');
  const draft = !currentWork().instrumental && byId('lyrics').value.trim();
  improve.hidden = byId('open-song-prompt').hidden || (!byId('prompt').value.trim() && !draft);
  improve.disabled = submitting || !online;
}

const createEditor = bindPromptEditor({
  prompt: byId('prompt'), lyrics: byId('lyrics'), language: vocalLanguage,
  rewrite: byId('music-rewrite'), undo: byId('undo-song-prompt'),
  onChange(message) {
    createApproval.clear();
    if (kind === 'music') captureMusicDraft();
    if (kind === 'vocals') captureVocalDraft();
    status(message);
  },
});
const songPrompt = bindSongPrompt({
  request,
  refinement: () => online && catalog ? catalog.song_prompt_refinement ?? null : undefined,
  availableLanguages: () => Array.isArray(catalog?.vocal_languages) ? vocalLanguages() : undefined,
  currentLanguage: () => workspaceView === 'transform' ? musicTransform.language() :
    kind === 'music' ? musicLanguage() : vocalLanguage.value,
  hasDescription: () => Boolean(byId(workspaceView === 'transform' ? 'transform-prompt' : 'prompt').value.trim()),
  getContext: () => workspaceView === 'transform' ? musicTransform.promptContext() :
    kind === 'music' && music.type === 'instrumental' ? 'instrumental' : 'song',
  openSetup: () => queue.openSetup(true),
  getBrief(mode) {
    if (workspaceView === 'transform') return musicTransform.promptBrief(mode);
    const instrumental = Boolean(currentWork().instrumental);
    return {
      workflow: kind, instrumental, seed: promptSeed(byId('seed')), lyrics: instrumental ? '' : byId('lyrics').value.trim(),
      musical: promptMetadata({
        bpm: byId('music-bpm'), key: byId('music-key'), meter: byId('music-meter'), sections: byId('music-sections'),
        language: instrumental ? '' : vocalLanguage.value,
        duration: byId('music-auto-duration').checked ? undefined : byId('duration'),
      }),
    };
  },
  apply(text, language, prepared, words) {
    if (workspaceView === 'transform') {
      musicTransform.usePrompt(text, language, prepared, words);
      return;
    }
    const vocal = !byId('vocal-language-field').hidden;
    createEditor.apply(text, vocal && vocalLanguages().includes(language) ? language : '', prepared,
      vocal ? words : undefined);
  },
});
byId('open-song-prompt').addEventListener('click', songPrompt.open);
byId('transform-open-song-prompt').addEventListener('click', songPrompt.open);
byId('prompt').addEventListener('input', updatePromptAction);
byId('lyrics').addEventListener('input', updatePromptAction);
byId('improve-song-prompt').addEventListener('click', () => songPrompt.improve(byId('prompt').value));
byId('transform-improve-song-prompt').addEventListener('click', () => songPrompt.improve(byId('transform-prompt').value));

const openQuickVideo = bindQuickVideo(upload, job => queue.followRender(job), {
  loadMixes({ q, before } = {}) {
    const params = new URLSearchParams();
    if (q) params.set('q', q);
    if (before) params.set('before', before);
    return request('/video-sources' + (params.size ? '?' + params : ''));
  },
  motionAvailable: () => Boolean(catalog?.quick_video_motion),
  cropAvailable: () => Boolean(catalog?.quick_video_crop),
  trimAvailable: () => Boolean(catalog?.quick_video_trim),
  timelineAvailable: () => Boolean(catalog?.quick_video_timeline),
  reactiveAvailable: () => Boolean(catalog?.quick_video_reactive),
  availablePalettes: () => catalog?.quick_video_palette_options,
  lyricsAvailable: () => Boolean(catalog?.lyric_video_available),
  lrcAvailable: () => Boolean(catalog?.lrc_available),
  lyricIsolation: () => Boolean(catalog?.lyric_isolation),
  lyricDrafts: () => Boolean(catalog?.lyric_drafts),
  youtubeAvailable: () => Boolean(catalog?.youtube_upload_available),
});
function openVideoOrSetup() {
  if (catalog?.ffmpeg_available === false) queue.openSetup(true, 'quick-video');
  else openQuickVideo();
}
for (const id of ['open-quick-video-shortcut', 'open-quick-video']) {
  byId(id).addEventListener('click', openVideoOrSetup);
}
async function showQueuedVersion(job) {
  await queue.refresh();
  if (job?.id) await queue.followRender(job);
}
const openPitch = bindPitch(() => catalog, upload, showQueuedVersion, () => queue.openSetup(true, 'pitch'));
const openSingerReplacement = bindSingerReplacement(() => catalog,
  showQueuedVersion, () => queue.openSetup(true, 'split-replace'), () => queue.openSetup(true, 'pitch'),
  () => queue.openSetup(true, 'mastering'));
const previewConditioning = bindConditioningPreview({ request, localizeRequestError });
const musicTransform = bindMusicTransform({
  request, stageUpload, invalidateUpload: file => uploaded.delete(file), localizeRequestError, deviceLabel, artifactLabel,
  onQueued: () => queue.refresh(), refresh: () => queue.refresh(), followRender: job => queue.followRender(job),
  openSetup: task => queue.openSetup(true, task), openWorkspace: () => selectWorkspace('transform', true), preview: previewConditioning,
  onCreateReferencesChange: saveCreateReferences,
});
for (const button of form.querySelectorAll('[data-browse-render]')) {
  const slot = button.dataset.browseRender;
  button.addEventListener('click', () => musicTransform.openAudioPicker(button,
    slot === 'source' ? currentWork().split ? 'audio' : 'mix' : 'vocal',
    asset => {
      selectRenderSource(slot, asset);
    }));
}
for (const button of form.querySelectorAll('[data-clear-render]')) {
  button.addEventListener('click', () => {
    selectRenderSource(button.dataset.clearRender);
    form.querySelector(`[data-browse-render="${button.dataset.clearRender}"]`).focus();
  });
}

function openAudioWorkflow(action, source) {
  if (submitting) return;
  if (action === 'style-reference') {
    selectWorkspace('music');
    if (!musicTransform.addReference(source)) status('conditioning.tooManyReferences', {}, true);
    return;
  }
  if (['cover', 'repaint', 'mashup', 'vocal2bgm'].includes(action)) {
    musicTransform.open(source, action);
    return;
  }
  if (action === 'guide') {
    selectWorkspace('vocals');
    form.querySelector('[name="vocal-style"][value="profile"]').checked = true;
    selectRenderSource('guide', source);
    byId('guide-block').open = true;
    (profileSelect.disabled ? byId('workflow-heading') : profileSelect).focus();
    return;
  }
  if (['replace', 'split', 'prepare', 'replacement'].includes(action)) {
    selectWorkspace('replace');
    const fromReplacement = action === 'replacement';
    const mode = fromReplacement ? 'file' : ['split', 'prepare'].includes(action) ? action : 'profile';
    form.querySelector(`[name="replace-style"][value="${mode}"]`).checked = true;
    if (!fromReplacement) form.querySelector('[name="source-type"][value="file"]').checked = true;
    selectRenderSource(fromReplacement ? 'replacement' : 'source', source);
    updateForm();
    (fromReplacement && !currentWork().source && !currentWork().sourceResult && !currentWork().youtube
      ? form.querySelector('[data-browse-render="source"]') : mode === 'split' ? singerCount :
        mode === 'prepare' ? byId('singer-isolated') :
        fromReplacement ? byId('rights') : profileSelect).focus();
  }
}
function approveCreatePreview(receipt, payload) {
  if (receipt.preview_id) {
    createApproval.remember(receipt, payload);
    status('conditioning.previewApproved');
    return;
  }
  const seed = byId('seed');
  seed.value = String(receipt.inference.seed);
  seed.dispatchEvent(new Event('input', { bubbles: true }));
}
byId('music-conditioning-preview').addEventListener('click', event => {
  let body, references;
  try {
    body = readJob(currentWork());
    references = readCreateReferences();
  } catch (error) {
    reportError(error);
    return;
  }
  void previewConditioning(event.currentTarget, async signal => {
    const conditioning = body.conditioning;
    if (references.sources.length) conditioning.references = await musicTransform.stageCreateReferences(references.sources, signal);
    return createPreviewPayload(body);
  }, approveCreatePreview);
});
function activeTask() {
  if (workspaceView === 'transform') return musicTransform.task();
  return musicTask(currentWork().task, selectedMusicProfile());
}
const queue = attachQueue(updateCatalog, activeTask, () => vocalRestoration,
  selectVocalRestoration, openQuickVideo, () => activeVocalStages(), openSingerReplacement, openPitch,
  () => selectWorkspace('renders'), job => canEditMusicTransform(job) ? musicTransform.edit(job) :
    reuseMusicSettings(musicDraftFromRender(job)), musicTransform.open, openAudioWorkflow, reuseVocalSettings);
const guide = byId('workflow-guide');
for (const input of [singerCount, byId('singer-isolated')]) input.addEventListener('change', updateForm);

function renderGuide() {
  const taskId = activeTask();
  const task = tasks[taskId];
  byId('guide-task-name').textContent = t(task.label);
  byId('guide-input').textContent = t('guide.input.' + task.input);
  byId('guide-process').textContent = t('guide.process.' + task.process);
  const restoration = restorationForTask(taskId, vocalRestoration);
  const restorationNote = byId('guide-restoration');
  restorationNote.hidden = !restoration || !activeVocalStages().restore;
  restorationNote.textContent = restoration
    ? t('restoration.job', { model: engineLabel(restoration) }) : '';
  byId('guide-output').textContent = t('guide.output.' + task.output);
  byId('guide-setup').hidden = !workflowModels(taskId, vocalRestoration, activeVocalStages()).length;
}

byId('open-workflow-guide').addEventListener('click', () => {
  renderGuide();
  if (!guide.open) guide.showModal();
});
byId('guide-setup').addEventListener('click', () => {
  guide.close();
  queue.openSetup(true);
});

function localizeWorkspace() {
  applyStaticTranslations();
  songPrompt.localize();
  musicTransform.localize();
  refreshProfiles(true);
  renderUploadLimits();
  updateForm();
  renderStatus();
  queue.localize();
  if (guide.open) renderGuide();
}

const interfaceLanguage = byId('interface-language');
interfaceLanguage.addEventListener('change', () => {
  setLanguagePreference(interfaceLanguage.value);
  localizeWorkspace();
});
window.addEventListener('languagechange', () => {
  if (getLanguagePreference() === 'auto') localizeWorkspace();
});
showMusicDraft();
localizeWorkspace();
const requestedView = new URL(location.href).searchParams.get('view');
if (['renders', 'transform'].includes(requestedView)) selectWorkspace(requestedView);
void queue.refresh();
