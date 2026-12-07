import { attachQueue, localizeRequestError, renderRestorationChoice, request } from './jobs.js';
import { bindQuickVideo } from './quick-video.js';
import { applyStaticTranslations, getLanguage, getLanguagePreference, setLanguagePreference, t, LANGUAGES } from './locale.js';
import {
  ACCENT_ENGINE, CLEANUP_ENGINE, DEFAULT_REFERENCE_LIMIT, DEFAULT_RESTORATION, MIN_LONG_REFERENCE, SEPARATION_ENGINE,
  preferredReference, restorationAvailable, restorationForTask, restorationOptions, supportsPolishAccent, tasks,
  workflowModels, workflowTask,
} from './workflows.js';

const byId = id => document.getElementById(id);
const form = byId('render-form');
const tabs = [...document.querySelectorAll('[data-kind]')];
const workflows = {
  music: {
    title: 'musicHeading', description: 'musicDescription', action: 'generateMusic',
  },
  vocals: {
    title: 'vocalsHeading', description: 'vocalsDescription', action: 'generateVocals',
  },
  replace: {
    title: 'replaceHeading', description: 'replaceDescription', action: 'replaceVocals',
  },
};
const engineNames = { 'ace-step': 'ACE-Step', [SEPARATION_ENGINE]: 'BS-RoFormer', [CLEANUP_ENGINE]: 'FRCRN',
  'seed-vc': 'Seed-VC', [ACCENT_ENGINE]: 'Seed-VC V2',
  ...Object.fromEntries(Object.entries(restorationOptions).map(([id, { name }]) => [id, name])) };
const referenceSelect = byId('reference');
const profileSelect = byId('profile');
const vocalLanguage = byId('vocal-language');
const accentConversion = byId('accent-conversion');
const restorationSelect = byId('vocal-restoration');
const vocalProcessing = byId('vocal-processing');
const autoGain = byId('vocal-auto-gain');
const gainRider = byId('vocal-gain-rider');
const vocalDynamics = byId('vocal-dynamics');
const vocalLanguageKey = 'mymio.akustia.vocal-language';
const uploaded = new WeakMap();
const drafts = {
  music: { prompt: '', lyrics: '', duration: '30', seed: '' },
  vocals: { prompt: '', lyrics: '', duration: '20', seed: '' },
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
    source: byId('source-file').files[0],
    replacement: profile ? undefined : byId('replacement-file').files[0],
    rights: true,
  };
}

function updateVocalProcessing(enabled) {
  vocalProcessing.hidden = !enabled;
  for (const input of [autoGain, gainRider, vocalDynamics]) input.disabled = !enabled || submitting;
  for (const [group, active] of [
    [byId('vocal-auto-gain-settings'), enabled && autoGain.checked],
    [byId('vocal-gain-rider-settings'), enabled && gainRider.checked],
  ]) {
    group.hidden = !active;
    for (const input of group.querySelectorAll('input')) input.disabled = !active || submitting;
  }
}

function updateForm() {
  const current = currentWork();
  const isMusic = kind === 'music';
  const isReplace = kind === 'replace';
  const makesSinging = current.generates && !current.instrumental;
  const availableLanguages = vocalLanguages();
  byId('music-choice').hidden = !isMusic;
  byId('track-source').hidden = !isReplace;
  byId('voice-choice').hidden = isMusic;
  byId('vocals-choices').hidden = kind !== 'vocals';
  byId('replace-choices').hidden = !isReplace;
  byId('profile-fields').hidden = !current.profile;
  if (current.profile) updateReferenceHelp();
  byId('guide-block').hidden = kind !== 'vocals' || !current.profile;
  byId('replacement-block').hidden = !isReplace || current.profile;
  byId('prompt-field').hidden = !current.generates;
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
  byId('vocal-restoration-field').hidden = !restoration;
  restorationSelect.disabled = submitting;
  if (restoration) {
    renderRestorationChoice(restorationSelect, byId('vocal-restoration-help'), catalog, restoration);
  }
  updateVocalProcessing(Boolean(restoration));
  byId('duration-field').hidden = !current.generates;
  byId('seed-settings').hidden = !current.generates;
  byId('mix-settings').hidden = !isReplace;
  byId('advanced').hidden = !isReplace && !current.generates;
  byId('rights-field').hidden = !current.rights;
  byId('prompt-label').textContent = t(isMusic ? 'describeTrack' : 'describePerformance');
  byId('prompt').placeholder = t(isMusic ? 'musicPlaceholder' : 'vocalsPlaceholder');
  byId('workflow-heading').textContent = t(workflows[kind].title);
  byId('workflow-description').textContent = t(workflows[kind].description);

  const missing = catalog ? workflowModels(current.task, vocalRestoration).filter(id => !catalog.engines?.[id]?.ready) : [];
  const names = missing.map(id => engineNames[id]);
  const audioToolsMissing = catalog?.ffmpeg_available === false;
  const requirement = audioToolsMissing
    ? t('missingAudioTools')
    : names.length ? t('enginesNeeded', { models: new Intl.ListFormat(getLanguage()).format(names) }) : '';
  byId('requirements').hidden = !requirement;
  byId('requirement-message').textContent = requirement;
  byId('requirements').querySelector('button').hidden = !missing.length;
  byId('render').disabled = submitting || !online || !catalog || audioToolsMissing || missing.length > 0;
  const renderAction = current.accent ? 'applyPolishAccent' : workflows[kind].action;
  byId('render').textContent = t(submitting ? 'preparingRender' : renderAction);
}

function selectWorkflow(next, focus = false) {
  if (submitting || !Object.hasOwn(workflows, next)) return;
  if (next !== kind) {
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
  byId('workflow').setAttribute('aria-labelledby', 'tab-' + next);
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

function processingLevel(id, label, fallback) {
  const input = byId(id);
  if (!input.validity.valid) {
    vocalProcessing.open = true;
    input.focus();
    const format = new Intl.NumberFormat(getLanguage());
    throw new FormError('vocalProcessing.invalidLevel', {
      setting: t(label), min: format.format(Number(input.min)), max: format.format(Number(input.max)),
    });
  }
  return input.value === '' ? fallback : input.valueAsNumber;
}

function readJob(current) {
  const prompt = byId('prompt').value.trim();
  const lyrics = byId('lyrics').value.trim();
  const allow = byId('rights').checked;
  if (current.profile && (!profileSelect.value || !referenceSelect.value)) {
    throw new FormError('chooseVoice');
  }
  if (kind === 'replace' && !current.source) throw new FormError('chooseOriginal');
  if (kind === 'replace' && !current.profile && !current.replacement) throw new FormError('chooseReplacement');
  if (current.rights && !allow) throw new FormError('confirmRights');
  for (const file of [current.source, current.replacement].filter(Boolean)) {
    if (catalog.upload_limit > 0 && file.size > catalog.upload_limit) {
      throw new FormError('fileLimit', { file: file.name, size: formatBytes(catalog.upload_limit) });
    }
  }
  const body = { kind };
  if (current.rights) body.rights_confirmed = allow;
  if (kind === 'vocals' || kind === 'replace') body.voice = current.profile ? 'profile' : 'designed';
  if (current.profile) {
    body.profile_id = profileSelect.value;
    body.reference_id = referenceSelect.value;
  }
  const restoration = restorationForTask(current.task, vocalRestoration);
  if (restoration) {
    body.vocal_restoration = restoration;
    body.vocal_processing = {
      auto_gain: autoGain.checked,
      auto_gain_lufs: autoGain.checked ? processingLevel('vocal-auto-gain-lufs', 'vocalProcessing.loudness', -18) : -18,
      gain_rider: gainRider.checked,
      rider_target_dbfs: gainRider.checked ? processingLevel('vocal-rider-target-dbfs', 'vocalProcessing.riderTarget', null) : null,
      rider_range_db: gainRider.checked ? processingLevel('vocal-rider-range-db', 'vocalProcessing.riderRange', 4) : 4,
      dynamics: vocalDynamics.checked,
    };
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
  if (kind === 'replace') {
    for (const [input, field] of [['vocal-gain', 'vocal_gain_db'], ['backing-gain', 'backing_gain_db']]) {
      const value = byId(input);
      if (!value.validity.valid) throw new FormError('mixRange');
      body[field] = value.value === '' ? 0 : value.valueAsNumber;
    }
  }
  return body;
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  if (submitting || !catalog || byId('render').disabled) return;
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
    status('queuedRender');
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
  button.addEventListener('click', () => selectWorkflow(button.dataset.kind));
  button.addEventListener('keydown', event => {
    const index = tabs.indexOf(button);
    const keys = { ArrowLeft: (index + tabs.length - 1) % tabs.length, ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1 };
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    selectWorkflow(tabs[keys[event.key]].dataset.kind, true);
  });
}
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
for (const toggle of [autoGain, gainRider]) toggle.addEventListener('change', updateForm);
filePreview('guide-file', 'guide-player');
filePreview('source-file', 'source-player');
filePreview('replacement-file', 'replacement-player');
document.addEventListener('play', event => {
  if (!(event.target instanceof HTMLAudioElement)) return;
  for (const player of document.querySelectorAll('audio')) if (player !== event.target) player.pause();
}, true);

const openQuickVideo = bindQuickVideo(upload, () => queue.refresh());
const queue = attachQueue(updateCatalog, () => currentWork().task, () => vocalRestoration, selectVocalRestoration, openQuickVideo);
const guide = byId('workflow-guide');

function renderGuide() {
  const { task: taskId } = currentWork();
  const task = tasks[taskId];
  byId('guide-task-name').textContent = t(task.label);
  byId('guide-input').textContent = t('guide.input.' + task.input);
  byId('guide-process').textContent = t('guide.process.' + task.process);
  const restoration = restorationForTask(taskId, vocalRestoration);
  const restorationNote = byId('guide-restoration');
  restorationNote.hidden = !restoration;
  restorationNote.textContent = restoration
    ? t('restoration.beforeConversion', { model: restorationOptions[restoration].name }) : '';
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
void queue.refresh();
