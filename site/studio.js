import { attachQueue, engineLabel, localizeRequestError, renderRestorationChoice, request } from './jobs.js';
import { bindPitch } from './pitch.js';
import { bindSingerReplacement } from './singer-replacement.js';
import { gainControls } from './gain-controls.js';
import { mixControls } from './mix-controls.js';
import { preSwapPitchControls } from './pre-swap-pitch.js';
import { bindQuickVideo } from './quick-video.js';
import { bindSongPrompt } from './song-prompt.js';
import { applyStaticTranslations, getLanguage, getLanguagePreference, setLanguagePreference, t, LANGUAGES } from './locale.js';
import {
  DEFAULT_REFERENCE_LIMIT, DEFAULT_RESTORATION,
  MIN_LONG_REFERENCE,
  preferredReference, restorationAvailable, restorationForTask, restorationOptions, supportsPolishAccent, tasks,
  workflowModels, workflowTask,
} from './workflows.js';

const byId = id => document.getElementById(id);
const form = byId('render-form');
const workspace = document.querySelector('.workspace');
const renderMix = mixControls(byId('render-mix-controls'), {
  setupPitch: () => queue.openSetup(true, 'pitch'), onPitchChange: updateForm,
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
const accentConversion = byId('accent-conversion');
const restorationSelect = byId('vocal-restoration');
const stageToggles = [...document.querySelectorAll('[data-vocal-stage]')];
const vocalStages = () => Object.fromEntries(stageToggles.map(toggle => [toggle.dataset.vocalStage, toggle.checked]));
const vocalProcessing = gainControls(byId('vocal-processing'));
const vocalLanguageKey = 'mymio.akustia.vocal-language';
const uploaded = new WeakMap();
const drafts = {
  music: { prompt: '', lyrics: '', duration: '30', seed: '' },
  vocals: { prompt: '', lyrics: '', duration: '20', seed: '', 'pre-swap-pitch': '0' },
  replace: { 'pre-swap-pitch': '0' },
};
let catalog;
let profileSignature;
let kind = 'music';
let online = false;
let submitting = false;
let activeStatus;
let requestedLanguage = getVocalPreference();
let replacementLanguage = 'auto';
let vocalRestoration = DEFAULT_RESTORATION;

function renderStatus() {
  const element = byId('form-status');
  const message = activeStatus?.detail ? localizeRequestError(activeStatus.detail) :
    activeStatus?.key ? t(activeStatus.key, activeStatus.params) : '';
  if (element.textContent !== message) element.textContent = message;
  element.hidden = !message;
  element.classList.toggle('error', Boolean(activeStatus?.error));
}

function status(key, params = {}, error = false) {
  activeStatus = { key, params, error };
  renderStatus();
}

function reportError(error) {
  if (error instanceof FormError) {
    status(error.key, error.params, true);
  } else {
    activeStatus = { detail: error, error: true };
    renderStatus();
  }
}

class FormError extends Error {
  constructor(key, params = {}) {
    super(t(key, params));
    this.key = key;
    this.params = params;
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

function currentWork() {
  if (kind === 'music') {
    const instrumental = form.elements['music-style'].value === 'instrumental';
    return { task: workflowTask(kind), generates: true, instrumental };
  }
  if (kind === 'vocals') {
    const profile = form.elements['vocal-style'].value === 'profile';
    const guide = byId('guide-file').files[0];
    const task = workflowTask(kind, profile, Boolean(guide));
    if (profile && guide) return { task, profile, source: guide, rights: true };
    return {
      task, profile, generates: true, rights: profile,
    };
  }
  const youtube = form.elements['source-type'].value === 'youtube';
  const source = youtube ? undefined : byId('source-file').files[0];
  if (form.elements['replace-style'].value === 'split') {
    const task = byId('singer-isolated').checked ? 'split-isolated' : 'split-mix';
    return { task, split: true, source, youtube, rights: true };
  }
  const profile = form.elements['replace-style'].value === 'profile';
  const canSelectGuideLanguage = profile && supportsPolishAccent(catalog);
  const showAccent = canSelectGuideLanguage && replacementLanguage === 'pl';
  const takes = catalog?.profiles?.find(record => record.id === profileSelect.value)?.samples;
  const reference = Array.isArray(takes) ? takes.find(take => take.id === referenceSelect.value) : null;
  const polishTake = typeof reference?.language === 'string' &&
    reference.language.toLowerCase().split(/[-_]/, 1)[0] === 'pl';
  const canEnableAccent = showAccent && polishTake;
  const accent = canEnableAccent && accentConversion.checked;
  return {
    task: workflowTask(kind, profile, false, accent),
    canSelectGuideLanguage, showAccent, canEnableAccent, accent,
    profile,
    source, youtube,
    replacement: profile ? undefined : byId('replacement-file').files[0],
    rights: true,
  };
}

function updateForm() {
  const current = currentWork();
  const isMusic = kind === 'music';
  const isReplace = kind === 'replace';
  const makesSinging = current.generates && !current.instrumental;
  const availableLanguages = vocalLanguages();
  byId('music-choice').hidden = !isMusic;
  const isSplit = Boolean(current.split);
  byId('source-options').hidden = !isReplace;
  byId('track-source').hidden = !isReplace || current.youtube;
  byId('youtube-source').hidden = !isReplace || !current.youtube;
  byId('singer-split').hidden = !isSplit;
  byId('singer-clustering-field').hidden = singerCount.value !== '0';
  byId('voice-choice').hidden = isMusic;
  byId('voice-choice-label').textContent = t(isReplace ? 'split.workspace' : 'vocalSource');
  byId('vocals-choices').hidden = kind !== 'vocals';
  byId('replace-choices').hidden = !isReplace;
  byId('profile-fields').hidden = !current.profile;
  if (current.profile) updateReferenceHelp();
  byId('guide-block').hidden = kind !== 'vocals' || !current.profile;
  byId('replacement-block').hidden = !isReplace || current.profile || isSplit;
  byId('prompt-field').hidden = !current.generates;
  byId('open-song-prompt').hidden = !isMusic || !makesSinging;
  byId('open-song-prompt').disabled = submitting;
  byId('lyrics-field').hidden = !makesSinging;
  byId('vocal-language-field').hidden = !makesSinging && !current.canSelectGuideLanguage;
  vocalLanguage.disabled = submitting || !availableLanguages.length;
  for (const option of vocalLanguage.options) {
    option.hidden = Boolean(current.canSelectGuideLanguage && !['auto', 'pl'].includes(option.value));
    option.disabled = option.hidden || (option.value !== 'auto' && !availableLanguages.includes(option.value));
  }
  const selectedLanguage = current.canSelectGuideLanguage ? replacementLanguage : requestedLanguage;
  vocalLanguage.value = availableLanguages.includes(selectedLanguage) ? selectedLanguage : 'auto';
  byId('vocal-language-label').textContent = t(current.canSelectGuideLanguage ? 'accentGuideLanguage' : 'vocalLanguage');
  byId('vocal-language-help').textContent = t(current.canSelectGuideLanguage ? 'accentGuideLanguageHelp' :
    catalog && !availableLanguages.length ? 'upgradeVocalLanguages' : 'vocalLanguageHelp');
  byId('accent-option').hidden = !current.showAccent;
  byId('accent-requirement').hidden = !current.showAccent || current.canEnableAccent;
  accentConversion.disabled = submitting || !current.canEnableAccent;
  if (!current.canEnableAccent) accentConversion.checked = false;
  const accentLimit = catalog?.max_accent_source_duration;
  const accentLimitNote = byId('accent-limit');
  accentLimitNote.hidden = !current.showAccent || !(accentLimit > 0);
  if (!accentLimitNote.hidden) {
    const seconds = new Intl.NumberFormat(getLanguage()).format(accentLimit);
    const notice = t('accentDuration', { seconds });
    if (accentLimitNote.textContent !== notice) accentLimitNote.textContent = notice;
  }
  const restoration = restorationForTask(current.task, vocalRestoration);
  byId('vocal-stages').hidden = !restoration;
  for (const toggle of stageToggles) toggle.disabled = submitting;
  byId('vocal-restoration-field').hidden = !vocalStages().restore;
  restorationSelect.disabled = submitting || !vocalStages().restore;
  if (restoration && vocalStages().restore) {
    renderRestorationChoice(restorationSelect, byId('vocal-restoration-help'), catalog, restoration);
  }
  vocalProcessing.use({ enabled: Boolean(restoration) && !isSplit, busy: submitting,
    modes: Boolean(catalog?.vocal_gain_modes) });
  const pitchReady = Boolean(catalog?.engines?.['vocal-pitch']?.ready);
  const canShiftGuide = Boolean(catalog?.pre_swap_pitch_available && current.profile && !current.split && !current.accent);
  byId('pre-swap-settings').hidden = !canShiftGuide;
  preSwapPitch.use({ enabled: canShiftGuide && !submitting, ready: pitchReady });
  byId('duration-field').hidden = !current.generates;
  byId('seed-settings').hidden = !current.generates;
  const canMix = Boolean(catalog?.mix_remix_available) && !isMusic && !isSplit;
  byId('mix-settings').hidden = !canMix;
  renderMix.use({ enabled: canMix && !submitting, hasBacking: isReplace || current.generates,
    ready: pitchReady });
  byId('advanced').hidden = !current.generates;
  byId('rights-field').hidden = !current.rights;
  byId('prompt-label').textContent = t(isMusic ? 'describeTrack' : 'describePerformance');
  byId('prompt').placeholder = t(isMusic ? 'musicPlaceholder' : 'vocalsPlaceholder');
  byId('workflow-heading').textContent = t(workflows[kind].title);
  byId('workflow-description').textContent = t(workflows[kind].description);

  const missing = catalog ? workflowModels(current.task, vocalRestoration, vocalStages())
    .filter(id => !catalog.engines?.[id]?.ready) : [];
  const names = missing.map(engineLabel);
  const audioToolsMissing = catalog?.ffmpeg_available === false;
  const restartRequired = catalog?.restart_required === true;
  const requirement = restartRequired ? t('queue.restartRequired') : audioToolsMissing
    ? t('missingAudioTools')
    : names.length ? t('enginesNeeded', { models: new Intl.ListFormat(getLanguage()).format(names) }) : '';
  byId('requirements').hidden = !requirement;
  byId('requirement-message').textContent = requirement;
  byId('requirements').querySelector('button').hidden = restartRequired || !missing.length;
  byId('render').disabled = submitting || !online || !catalog || restartRequired || audioToolsMissing ||
    missing.length > 0 || preSwapPitch.needsSetup() || renderMix.needsPitch();
  const renderAction = current.split ? 'split.title' : current.accent ? 'applyPolishAccent' : workflows[kind].action;
  byId('render').textContent = t(submitting ? 'preparingRender' : renderAction);
}

function selectWorkspace(next, focus = false) {
  const showRenders = next === 'renders';
  if (!showRenders && next !== kind) {
    if (submitting || !Object.hasOwn(workflows, next)) return;
    accentConversion.checked = false;
    if (drafts[kind]) {
      for (const id of Object.keys(drafts[kind])) drafts[kind][id] = byId(id).value;
    }
    kind = next;
    if (drafts[next]) {
      for (const [id, value] of Object.entries(drafts[next])) byId(id).value = value;
    }
    byId('rights').checked = false;
    status('');
  }
  for (const button of tabs) {
    const selected = button.dataset.kind === next;
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
    if (selected && focus) button.focus();
  }
  byId('workflow').hidden = showRenders;
  byId('renders-panel').hidden = !showRenders;
  workspace.classList.toggle('render-workspace', showRenders);
  const notices = byId('render-notices');
  const noticeAnchor = byId(showRenders ? 'render-toolbar' : 'render-notice-announcement');
  if (notices.parentElement !== noticeAnchor.parentElement) noticeAnchor.before(notices);
  if (!showRenders) byId('workflow').setAttribute('aria-labelledby', 'tab-' + next);
  const address = new URL(location.href);
  if (showRenders) address.searchParams.set('view', 'renders');
  else {
    address.searchParams.delete('view');
    address.searchParams.delete('job');
  }
  if (address.href !== location.href) history.replaceState(history.state, '', address);
  updateForm();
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
  const language = kind === 'replace' ? replacementLanguage : requestedLanguage;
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
  const previousProfile = profileSelect.value;
  const previousReference = referenceSelect.value;
  profileSelect.replaceChildren(new Option(t(profiles.length ? 'chooseProfile' : 'noProfiles'), ''));
  for (const profile of profiles) profileSelect.add(new Option(profile.name, profile.id));
  profileSelect.value = profiles.some(profile => profile.id === previousProfile) ? previousProfile : '';
  refreshReferences(false, preserveEmpty);
  if (currentWork().profile && previousReference &&
      (profileSelect.value !== previousProfile || referenceSelect.value !== previousReference)) {
    accentConversion.checked = false;
    byId('rights').checked = false;
    status('referenceChanged');
  }
}

function updateCatalog(info, connected) {
  online = connected;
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
  byId('open-quick-video').hidden = !(online && catalog?.quick_video && catalog?.ffmpeg_available);
  updateForm();
  songPrompt.refreshModel();
}

function filePreview(inputName, audioName) {
  const input = byId(inputName);
  const audio = byId(audioName);
  let url;
  input.addEventListener('change', () => {
    if (inputName === 'source-file' && url) accentConversion.checked = false;
    if (url) URL.revokeObjectURL(url);
    const file = input.files[0];
    url = file ? URL.createObjectURL(file) : undefined;
    audio.hidden = !url;
    if (url) audio.src = url;
    else audio.removeAttribute('src');
    byId('rights').checked = false;
    updateForm();
  });
}

async function upload(file) {
  if (uploaded.has(file)) return uploaded.get(file);
  const body = new FormData();
  body.set('audio', file, file.name);
  const result = await request('/uploads', { method: 'POST', body });
  uploaded.set(file, result.id);
  return result.id;
}

function readJob(current) {
  const prompt = byId('prompt').value.trim();
  const lyrics = byId('lyrics').value.trim();
  const allow = byId('rights').checked;
  if (current.profile && (!profileSelect.value || !referenceSelect.value)) {
    throw new FormError('chooseVoice');
  }
  if (kind === 'replace' && !current.source && !current.youtube) throw new FormError('chooseOriginal');
  if (kind === 'replace' && !current.split && !current.profile && !current.replacement) throw new FormError('chooseReplacement');
  if (current.rights && !allow) throw new FormError('confirmRights');
  for (const file of [current.source, current.replacement].filter(Boolean)) {
    if (catalog.upload_limit > 0 && file.size > catalog.upload_limit) {
      throw new FormError('fileLimit', { file: file.name, size: formatBytes(catalog.upload_limit) });
    }
  }
  const body = { kind: current.split ? 'split' : kind };
  if (current.youtube) {
    const url = byId('youtube-url').value.trim();
    const start = byId('youtube-start');
    const end = byId('youtube-end');
    if (!url) throw new FormError('split.needUrl');
    if (!start.validity.valid || !end.validity.valid ||
        (start.value && end.value && !(end.valueAsNumber - start.valueAsNumber >= 0.3 &&
                                       end.valueAsNumber - start.valueAsNumber <= 360))) {
      throw new FormError('split.invalidRange');
    }
    body.youtube = { url };
    if (start.value) body.youtube.start = start.valueAsNumber;
    if (end.value) body.youtube.end = end.valueAsNumber;
  }
  if (current.rights) body.rights_confirmed = allow;
  if (current.split) {
    const minimum = byId('singer-min-turn');
    if (!minimum.validity.valid) throw new FormError('split.invalidTurn');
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
  const restoration = restorationForTask(current.task, vocalRestoration);
  if (restoration) {
    body.vocal_restoration = restoration;
    body.vocal_stages = vocalStages();
    if (!current.split) body.vocal_processing = vocalProcessing.read();
  }
  if (current.accent) {
    body.language = 'pl';
    body.accent_conversion = true;
  }
  if (current.generates) {
    const duration = byId('duration');
    if (!Number.isInteger(duration.valueAsNumber) || !duration.validity.valid) {
      throw new FormError('invalidLength', { min: duration.min, max: duration.max });
    }
    if (!prompt && (!lyrics || current.instrumental)) throw new FormError('describeSound');
    if (prompt) body.prompt = prompt;
    body.duration = duration.valueAsNumber;
    body.instrumental = current.instrumental === true;
    if (!current.instrumental) {
      if (lyrics) body.lyrics = lyrics;
      if (vocalLanguages().includes(vocalLanguage.value)) body.language = vocalLanguage.value;
    }
    if (byId('seed').value) {
      if (!byId('seed').validity.valid) throw new FormError('seedRange', { min: 0, max: 2147483647 });
      body.seed = byId('seed').valueAsNumber;
    }
  }
  if (!byId('mix-settings').hidden) Object.assign(body, renderMix.read());
  const shift = preSwapPitch.read();
  if (shift !== undefined) body.pre_swap_pitch = shift;
  return body;
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (submitting || !catalog || byId('render').disabled) return;
  if (!preSwapPitch.reportValidity() || !renderMix.reportValidity()) return;
  const current = currentWork();
  let body;
  try {
    body = readJob(current);
  } catch (error) {
    reportError(error);
    return;
  }
  submitting = true;
  updateForm();
  let submittingJob = false;
  try {
    if (current.source || current.replacement) status('stagingAudio');
    if (current.source) body.source_id = await upload(current.source);
    if (current.replacement) body.replacement_id = await upload(current.replacement);
    submittingJob = true;
    await request('/jobs', { method: 'POST', body });
    status('');
    await queue.refresh();
  } catch (error) {
    if (submittingJob && error.status === 404 && (current.source || current.replacement)) {
      if (current.source) uploaded.delete(current.source);
      if (current.replacement) uploaded.delete(current.replacement);
      status('missingStagedAudio', {}, true);
    } else {
      reportError(error);
    }
  } finally {
    submitting = false;
    updateForm();
  }
});

for (const button of tabs) {
  button.addEventListener('click', () => selectWorkspace(button.dataset.kind));
  button.addEventListener('keydown', event => {
    const index = tabs.indexOf(button);
    const keys = { ArrowLeft: (index + tabs.length - 1) % tabs.length, ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1 };
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    selectWorkspace(tabs[keys[event.key]].dataset.kind, true);
  });
}
byId('empty-jobs-create').addEventListener('click', () => selectWorkspace(kind, true));
for (const input of form.querySelectorAll('input[type="radio"]')) {
  input.addEventListener('change', () => {
    accentConversion.checked = false;
    byId('rights').checked = false;
    status('');
    updateForm();
  });
}
profileSelect.addEventListener('change', () => {
  accentConversion.checked = false;
  byId('rights').checked = false;
  refreshReferences(true);
  updateForm();
});
referenceSelect.addEventListener('change', () => {
  accentConversion.checked = false;
  byId('rights').checked = false;
  updateForm();
});
vocalLanguage.addEventListener('change', () => {
  if (currentWork().canSelectGuideLanguage) {
    replacementLanguage = vocalLanguage.value;
    accentConversion.checked = false;
    refreshReferences(false, true);
    updateForm();
    return;
  }
  requestedLanguage = vocalLanguage.value;
  refreshReferences(false, true);
  try { localStorage.setItem(vocalLanguageKey, requestedLanguage); } catch { /* Apply the selection for this session. */ }
});
accentConversion.addEventListener('change', updateForm);
function selectVocalRestoration(selection) {
  if (!submitting && Object.hasOwn(restorationOptions, selection) && restorationAvailable(catalog, selection)) {
    vocalRestoration = selection;
  }
  updateForm();
}
restorationSelect.addEventListener('change', () => selectVocalRestoration(restorationSelect.value));
for (const toggle of stageToggles) toggle.addEventListener('change', updateForm);
filePreview('guide-file', 'guide-player');
filePreview('source-file', 'source-player');
filePreview('replacement-file', 'replacement-player');
document.addEventListener('play', event => {
  if (!(event.target instanceof HTMLAudioElement)) return;
  for (const player of document.querySelectorAll('audio')) if (player !== event.target) player.pause();
}, true);

const songPrompt = bindSongPrompt({
  request,
  refinement: () => online ? catalog?.song_prompt_refinement : undefined,
  currentLanguage: () => requestedLanguage,
  hasDescription: () => Boolean(byId('prompt').value.trim()),
  apply(text, language) {
    const prompt = byId('prompt');
    prompt.value = text;
    if (vocalLanguages().includes(language)) {
      vocalLanguage.value = language;
      vocalLanguage.dispatchEvent(new Event('change', { bubbles: true }));
    }
    status('songPrompt.applied');
    prompt.focus();
  },
});
byId('open-song-prompt').addEventListener('click', songPrompt.open);

const openQuickVideo = bindQuickVideo(upload, job => queue.followVideo(job), {
  loadMixes({ q, before } = {}) {
    const params = new URLSearchParams();
    if (q) params.set('q', q);
    if (before) params.set('before', before);
    return request('/video-sources' + (params.size ? '?' + params : ''));
  },
  motionAvailable: () => Boolean(catalog?.quick_video_motion),
  reactiveAvailable: () => Boolean(catalog?.quick_video_reactive),
  availablePalettes: () => catalog?.quick_video_palette_options,
  lyricsAvailable: () => Boolean(catalog?.lyric_video_available),
});
const openPitch = bindPitch(() => catalog, upload, () => queue.refresh(), () => queue.openSetup(true, 'pitch'));
const openSingerReplacement = bindSingerReplacement(() => catalog,
  () => queue.refresh(), () => queue.openSetup(true, 'split-replace'), () => queue.openSetup(true, 'pitch'));
const queue = attachQueue(updateCatalog, () => currentWork().task, () => vocalRestoration,
  selectVocalRestoration, openQuickVideo, vocalStages, openSingerReplacement, openPitch,
  () => selectWorkspace('renders'));
const guide = byId('workflow-guide');
for (const input of [singerCount, byId('singer-isolated')]) input.addEventListener('change', updateForm);

function renderGuide() {
  const { task: taskId } = currentWork();
  const task = tasks[taskId];
  byId('guide-task-name').textContent = t(task.label);
  byId('guide-input').textContent = t('guide.input.' + task.input);
  byId('guide-process').textContent = t('guide.process.' + task.process);
  const restoration = restorationForTask(taskId, vocalRestoration);
  const restorationNote = byId('guide-restoration');
  restorationNote.hidden = !restoration || !vocalStages().restore;
  restorationNote.textContent = restoration
    ? t('restoration.job', { model: engineLabel(restoration) }) : '';
  byId('guide-output').textContent = t('guide.output.' + task.output);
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
localizeWorkspace();
if (new URL(location.href).searchParams.get('view') === 'renders') selectWorkspace('renders');
void queue.refresh();
