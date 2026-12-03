import { attachQueue, localizeRequestError, request } from './jobs.js';
import { applyStaticTranslations, getLanguage, getLanguagePreference, setLanguagePreference, t, LANGUAGES } from './locale.js';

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
const engineNames = { 'ace-step': 'ACE-Step', demucs: 'Demucs', 'seed-vc': 'Seed-VC' };
const referenceSelect = byId('reference');
const profileSelect = byId('profile');
const vocalLanguage = byId('vocal-language');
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
    return { needed: ['ace-step'], generates: true, instrumental };
  }
  if (kind === 'vocals') {
    const profile = form.elements['vocal-style'].value === 'profile';
    const guide = byId('guide-file').files[0];
    if (profile && guide) return { needed: ['seed-vc'], profile, source: guide, rights: true };
    return {
      needed: ['ace-step', 'demucs', ...(profile ? ['seed-vc'] : [])],
      profile, generates: true, rights: profile,
    };
  }
  const profile = form.elements['replace-style'].value === 'profile';
  return {
    needed: ['demucs', ...(profile ? ['seed-vc'] : [])],
    profile,
    source: byId('source-file').files[0],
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
  byId('track-source').hidden = !isReplace;
  byId('voice-choice').hidden = isMusic;
  byId('vocals-choices').hidden = kind !== 'vocals';
  byId('replace-choices').hidden = !isReplace;
  byId('profile-fields').hidden = !current.profile;
  byId('guide-block').hidden = kind !== 'vocals' || !current.profile;
  byId('replacement-block').hidden = !isReplace || current.profile;
  byId('prompt-field').hidden = !current.generates;
  byId('lyrics-field').hidden = !makesSinging;
  byId('vocal-language-field').hidden = !makesSinging;
  vocalLanguage.disabled = submitting || !availableLanguages.length;
  for (const option of vocalLanguage.options) {
    option.disabled = option.value !== 'auto' && !availableLanguages.includes(option.value);
  }
  vocalLanguage.value = availableLanguages.includes(requestedLanguage) ? requestedLanguage : 'auto';
  byId('vocal-language-help').textContent = t(catalog && !availableLanguages.length ? 'upgradeVocalLanguages' : 'vocalLanguageHelp');
  byId('duration-field').hidden = !current.generates;
  byId('seed-settings').hidden = !current.generates;
  byId('mix-settings').hidden = !isReplace;
  byId('advanced').hidden = !isReplace && !current.generates;
  byId('rights-field').hidden = !current.rights;
  byId('prompt-label').textContent = t(isMusic ? 'describeTrack' : 'describePerformance');
  byId('prompt').placeholder = t(isMusic ? 'musicPlaceholder' : 'vocalsPlaceholder');
  byId('workflow-heading').textContent = t(workflows[kind].title);
  byId('workflow-description').textContent = t(workflows[kind].description);

  const missing = catalog ? current.needed.filter(id => !catalog.engines?.[id]?.ready) : [];
  const names = missing.map(id => engineNames[id]);
  const audioToolsMissing = catalog?.ffmpeg_available === false;
  const requirement = audioToolsMissing
    ? t('missingAudioTools')
    : names.length ? t('enginesNeeded', { models: new Intl.ListFormat(getLanguage()).format(names) }) : '';
  byId('requirements').hidden = !requirement;
  byId('requirement-message').textContent = requirement;
  byId('requirements').querySelector('button').hidden = !missing.length;
  byId('render').disabled = submitting || !online || !catalog || audioToolsMissing || missing.length > 0;
  byId('render').textContent = t(submitting ? 'preparingRender' : workflows[kind].action);
}

function selectWorkflow(next, focus = false) {
  if (submitting || !Object.hasOwn(workflows, next)) return;
  if (next !== kind) {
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

function refreshReferences(reset = false, preserveEmpty = false) {
  const profile = catalog?.profiles?.find(record => record.id === profileSelect.value);
  const options = Array.isArray(profile?.samples) ? profile.samples : [];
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
    ].filter(Boolean);
    referenceSelect.add(new Option(details.join(' · '), option.id));
  }
  referenceSelect.value = (preserveEmpty && !previous) || options.some(option => option.id === previous)
    ? previous : options[0]?.id ?? '';
  referenceSelect.disabled = !options.length;
  byId('profile-help').textContent = profile && !options.length
    ? t('noUsableTake') : t('profileHelp');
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
  updateForm();
}

function filePreview(inputName, audioName) {
  const input = byId(inputName);
  const audio = byId(audioName);
  let url;
  input.addEventListener('change', () => {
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
    byId('rights').checked = false;
    status('');
    updateForm();
  });
}
profileSelect.addEventListener('change', () => {
  byId('rights').checked = false;
  refreshReferences(true);
});
referenceSelect.addEventListener('change', () => { byId('rights').checked = false; });
vocalLanguage.addEventListener('change', () => {
  requestedLanguage = vocalLanguage.value;
  try { localStorage.setItem(vocalLanguageKey, requestedLanguage); } catch { /* Apply the selection for this session. */ }
});
filePreview('guide-file', 'guide-player');
filePreview('source-file', 'source-player');
filePreview('replacement-file', 'replacement-player');
document.addEventListener('play', event => {
  if (!(event.target instanceof HTMLAudioElement)) return;
  for (const player of document.querySelectorAll('audio')) if (player !== event.target) player.pause();
}, true);

const queue = attachQueue(updateCatalog);

function localizeWorkspace() {
  applyStaticTranslations();
  refreshProfiles(true);
  renderUploadLimits();
  updateForm();
  renderStatus();
  queue.localize();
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
