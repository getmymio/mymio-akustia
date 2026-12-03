import { attachQueue, request } from './jobs.js';

const byId = id => document.getElementById(id);
const form = byId('render-form');
const tabs = [...document.querySelectorAll('[data-kind]')];
const workflows = {
  music: {
    title: 'Create a track',
    description: 'Describe the sound you want and choose an instrumental or a song.',
    action: 'Generate music',
  },
  vocals: {
    title: 'Create a vocal track',
    description: 'Design a singer or use a saved voice. You can also convert an existing vocal guide.',
    action: 'Generate vocals',
  },
  replace: {
    title: 'Replace vocals in a track',
    description: 'Keep the backing track and replace the original singer with a saved voice or a new vocal file.',
    action: 'Replace vocals',
  },
};
const engineNames = { 'ace-step': 'ACE-Step', demucs: 'Demucs', 'seed-vc': 'Seed-VC' };
const referenceSelect = byId('reference');
const profileSelect = byId('profile');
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

function status(message, error = false) {
  const element = byId('form-status');
  element.textContent = message;
  element.hidden = !message;
  element.classList.toggle('error', error);
}

function formatBytes(bytes) {
  if (bytes >= 1024 ** 3) return (bytes / 1024 ** 3).toFixed(1) + ' GB';
  return Math.max(1, Math.round(bytes / 1024 ** 2)) + ' MB';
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
  byId('music-choice').hidden = !isMusic;
  byId('track-source').hidden = !isReplace;
  byId('voice-choice').hidden = isMusic;
  byId('vocals-choices').hidden = kind !== 'vocals';
  byId('replace-choices').hidden = !isReplace;
  byId('profile-fields').hidden = !current.profile;
  byId('guide-block').hidden = kind !== 'vocals' || !current.profile;
  byId('replacement-block').hidden = !isReplace || current.profile;
  byId('prompt-field').hidden = !current.generates;
  byId('lyrics-field').hidden = !current.generates || current.instrumental === true;
  byId('duration-field').hidden = !current.generates;
  byId('seed-settings').hidden = !current.generates;
  byId('mix-settings').hidden = !isReplace;
  byId('advanced').hidden = !isReplace && !current.generates;
  byId('rights-field').hidden = !current.rights;
  byId('prompt-label').textContent = isMusic ? 'Describe your track' : 'Describe the vocal performance';
  byId('prompt').placeholder = isMusic
    ? 'Slow, warm synths with a steady beat and a soft bass line'
    : 'A soft alto with an intimate delivery and an unhurried melody';
  byId('workflow-heading').textContent = workflows[kind].title;
  byId('workflow-description').textContent = workflows[kind].description;

  const missing = catalog ? current.needed.filter(id => !catalog.engines?.[id]?.ready) : [];
  const names = missing.map(id => catalog.engines?.[id]?.label || engineNames[id]);
  const audioToolsMissing = catalog?.ffmpeg_available === false;
  const requirement = audioToolsMissing
    ? 'Mymio’s audio tools are missing. Repair the Mymio installation to continue.'
    : names.length ? 'Set up ' + names.join(', ') + ' to use this workflow.' : '';
  byId('requirements').hidden = !requirement;
  byId('requirement-message').textContent = requirement;
  byId('requirements').querySelector('button').hidden = !missing.length;
  byId('render').disabled = submitting || !online || !catalog || audioToolsMissing || missing.length > 0;
  byId('render').textContent = submitting ? 'Preparing render…' : workflows[kind].action;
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

function refreshReferences(reset = false) {
  const profile = catalog?.profiles?.find(record => record.id === profileSelect.value);
  const options = Array.isArray(profile?.samples) ? profile.samples : [];
  const previous = reset ? '' : referenceSelect.value;
  referenceSelect.replaceChildren(new Option(options.length ? 'Choose a reference' : 'No reference takes available', ''));
  for (const option of options) {
    const details = [
      option.label || 'Recorded take',
      option.duration > 0 ? Number(option.duration).toFixed(1) + ' s' : '',
      option.language || '',
    ].filter(Boolean);
    referenceSelect.add(new Option(details.join(' · '), option.id));
  }
  referenceSelect.value = options.some(option => option.id === previous) ? previous : options[0]?.id ?? '';
  referenceSelect.disabled = !options.length;
  byId('profile-help').textContent = profile && !options.length
    ? 'This voice has no usable take. Add a recording in My Voices or choose another profile.'
    : 'Choose a saved recording for the singer’s sound. Akustia uses the recording locally.';
}

function updateCatalog(info, connected) {
  online = connected;
  if (info) {
    catalog = info;
    if (Number.isFinite(catalog.min_duration)) byId('duration').min = catalog.min_duration;
    if (Number.isFinite(catalog.max_duration)) byId('duration').max = catalog.max_duration;
    if (catalog.max_upload_duration > 0 && catalog.upload_limit > 0) {
      const time = catalog.max_upload_duration % 60 === 0
        ? (catalog.max_upload_duration / 60) + ' minutes'
        : catalog.max_upload_duration + ' seconds';
      for (const hint of form.querySelectorAll('.upload-limit')) {
        hint.textContent = 'Up to ' + time + ' and ' + formatBytes(catalog.upload_limit) + '.';
      }
    }
    const profiles = Array.isArray(catalog.profiles) ? catalog.profiles : [];
    const signature = JSON.stringify(profiles);
    if (signature !== profileSignature) {
      profileSignature = signature;
      const previousProfile = profileSelect.value;
      const previousReference = referenceSelect.value;
      profileSelect.replaceChildren(new Option(profiles.length ? 'Choose a profile' : 'No saved voices', ''));
      for (const profile of profiles) profileSelect.add(new Option(profile.name, profile.id));
      profileSelect.value = profiles.some(profile => profile.id === previousProfile) ? previousProfile : '';
      refreshReferences();
      if (currentWork().profile && previousReference && (profileSelect.value !== previousProfile || referenceSelect.value !== previousReference)) {
        byId('rights').checked = false;
        status('Your selected reference changed. Review the recording and confirm permission again.');
      }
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
    throw new Error('Choose a voice profile and a reference take. You can add a recording in My Voices.');
  }
  if (kind === 'replace' && !current.source) throw new Error('Choose the original track.');
  if (kind === 'replace' && !current.profile && !current.replacement) throw new Error('Choose the new vocal file.');
  if (current.rights && !allow) throw new Error('Confirm that you have permission to use the recording or voice.');
  for (const file of [current.source, current.replacement].filter(Boolean)) {
    if (catalog.upload_limit > 0 && file.size > catalog.upload_limit) {
      throw new Error(file.name + ' is larger than the ' + formatBytes(catalog.upload_limit) + ' upload limit.');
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
      throw new Error('Choose a length from ' + duration.min + ' to ' + duration.max + ' seconds.');
    }
    if (!prompt && (!lyrics || current.instrumental)) throw new Error('Describe the sound you want.');
    if (prompt) body.prompt = prompt;
    body.duration = duration.valueAsNumber;
    body.instrumental = current.instrumental === true;
    if (!current.instrumental && lyrics) body.lyrics = lyrics;
    if (byId('seed').value) {
      if (!byId('seed').validity.valid) throw new Error('Enter a whole seed number from 0 to 2147483647.');
      body.seed = byId('seed').valueAsNumber;
    }
  }
  if (kind === 'replace') {
    for (const [input, field] of [['vocal-gain', 'vocal_gain_db'], ['backing-gain', 'backing_gain_db']]) {
      const value = byId(input);
      if (!value.validity.valid) throw new Error('Set the mix levels between −30 and +12 dB.');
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
    status(error.message, true);
    return;
  }
  submitting = true;
  updateForm();
  let submittingJob = false;
  try {
    if (current.source || current.replacement) status('Staging the audio on this computer…');
    if (current.source) body.source_id = await upload(current.source);
    if (current.replacement) body.replacement_id = await upload(current.replacement);
    submittingJob = true;
    await request('/jobs', { method: 'POST', body });
    status('Added to the render queue.');
    await queue.refresh();
  } catch (error) {
    if (submittingJob && error.status === 404 && (current.source || current.replacement)) {
      if (current.source) uploaded.delete(current.source);
      if (current.replacement) uploaded.delete(current.replacement);
      status('The staged audio is no longer available. Submit again to upload the selected files.', true);
    } else {
      status(error.message, true);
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
filePreview('guide-file', 'guide-player');
filePreview('source-file', 'source-player');
filePreview('replacement-file', 'replacement-player');
document.addEventListener('play', event => {
  if (!(event.target instanceof HTMLAudioElement)) return;
  for (const player of document.querySelectorAll('audio')) if (player !== event.target) player.pause();
}, true);

const queue = attachQueue(updateCatalog);
void queue.refresh();
