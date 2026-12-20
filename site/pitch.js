import { artifactLabel, localizeRequestError, request } from './jobs.js';
import { t } from './locale.js';
import { isVocalStemArtifact, preferredReference } from './workflows.js';

const byId = id => document.getElementById(id);
const audioUrl = (jobId, name) =>
  '/api/akustia/jobs/' + encodeURIComponent(jobId) + '/assets/' + encodeURIComponent(name);

function finishedPitchReferences(entries, source) {
  return entries.filter(entry => typeof entry.jobId === 'string' && isVocalStemArtifact(entry.name) &&
    (entry.jobId !== source.job_id || entry.name !== source.stem));
}

function placeField(parent, key, control) {
  const label = document.createElement('label');
  const caption = document.createElement('span');
  caption.textContent = t(key);
  label.append(caption, control);
  parent.append(label);
  return caption;
}

export function bindPitch(getCatalog, upload, refresh, setup) {
  const dialog = byId('pitch-dialog');
  const form = byId('pitch-form');
  const mode = byId('pitch-mode');
  const number = byId('pitch-semitones');
  const kind = byId('pitch-reference-kind');
  const file = byId('pitch-reference-file');
  const profile = byId('pitch-profile');
  const take = byId('pitch-take');
  const rights = byId('pitch-rights');
  const render = byId('pitch-render');
  const setupButton = byId('pitch-setup');
  const status = byId('pitch-status');
  const player = byId('pitch-source-player');
  const picker = document.createElement('div');
  picker.className = 'field-grid';
  picker.hidden = true;
  const search = document.createElement('input');
  search.type = 'search';
  search.maxLength = 160;
  const resultSelect = document.createElement('select');
  const searchLabel = placeField(picker, 'pitch.searchVocals', search);
  const resultLabel = placeField(picker, 'pitch.finishedVocal', resultSelect);
  const resultStatus = document.createElement('p');
  resultStatus.className = 'input-note';
  resultStatus.setAttribute('role', 'status');
  const more = document.createElement('button');
  more.type = 'button';
  more.className = 'text-button';
  const referencePlayer = document.createElement('audio');
  referencePlayer.controls = true;
  referencePlayer.preload = 'none';
  picker.append(resultStatus, more, referencePlayer);
  byId('pitch-reference').append(picker);
  let source;
  let sourceLanguage;
  let previewPosition = 0;
  player.addEventListener('loadedmetadata', () => {
    player.currentTime = Math.min(previewPosition, player.duration);
  });
  let profiles = [];
  let busy = false;
  let pending;
  let searchDelay;
  let cursor = null;
  let entries = [];
  let loaded = false;

  function referenceTrack() {
    return resultSelect.value === '' ? undefined : entries[Number(resultSelect.value)];
  }

  function clearPlayer(target) {
    target.pause();
    target.removeAttribute('src');
    target.load();
  }

  function previewReference() {
    const entry = referenceTrack();
    referencePlayer.hidden = !entry || picker.hidden;
    if (entry && !picker.hidden) {
      const url = audioUrl(entry.jobId, entry.name);
      if (referencePlayer.getAttribute('src') !== url) referencePlayer.src = url;
    } else if (referencePlayer.hasAttribute('src')) {
      clearPlayer(referencePlayer);
    }
  }

  async function loadFinished(reset = false) {
    pending?.abort();
    if (reset) {
      cursor = null;
      entries = [];
      resultSelect.replaceChildren(new Option(t('pitch.chooseVocal'), ''));
      previewReference();
    }
    const controller = new AbortController();
    pending = controller;
    const query = new URLSearchParams({ purpose: 'vocal', q: search.value.trim() });
    if (cursor) query.set('before', cursor);
    resultStatus.textContent = t('pitch.loadingVocals');
    more.hidden = true;
    update();
    try {
      const response = await request('/video-sources?' + query.toString(), { signal: controller.signal });
      if (controller.signal.aborted || pending !== controller) return;
      loaded = true;
      const tracks = finishedPitchReferences(response.mixes || [], source);
      for (const track of tracks) {
        if (entries.some(entry => entry.jobId === track.jobId && entry.name === track.name)) continue;
        const title = track.label || track.source;
        const name = artifactLabel(track.name);
        const label = title && title !== name ? t('pitch.vocalFromSong', { title, name }) : name;
        resultSelect.add(new Option(label, String(entries.length)));
        entries.push(track);
      }
      cursor = response.nextCursor || null;
      resultStatus.textContent = entries.length ? '' : t('pitch.noFinishedVocals');
      more.textContent = t('pitch.moreVocals');
      more.hidden = !cursor;
    } catch (error) {
      if (controller.signal.aborted) return;
      resultStatus.textContent = localizeRequestError(error);
      more.textContent = t('pitch.retryVocals');
      more.hidden = false;
    } finally {
      if (pending === controller) {
        pending = undefined;
        update();
      }
    }
  }

  function update() {
    const manual = mode.value === 'manual';
    const byFile = kind.value === 'file';
    const byResult = kind.value === 'result';
    const catalog = getCatalog();
    const ready = Boolean(catalog?.engines?.['vocal-pitch']?.ready);
    byId('pitch-semitones-field').hidden = !manual;
    number.disabled = !manual || busy;
    byId('pitch-reference').hidden = manual;
    byId('pitch-reference-file-field').hidden = !byFile;
    byId('pitch-reference-profile-fields').hidden = kind.value !== 'profile';
    picker.hidden = manual || !byResult;
    kind.disabled = busy;
    file.disabled = manual || !byFile || busy;
    profile.disabled = manual || kind.value !== 'profile' || busy;
    take.disabled = profile.disabled || !profile.value;
    search.disabled = picker.hidden || busy;
    resultSelect.disabled = picker.hidden || busy || !entries.length;
    more.disabled = busy || Boolean(pending);
    setupButton.hidden = ready || busy;
    render.disabled = busy || !ready || catalog?.restart_required || !rights.checked ||
      (manual ? !number.validity.valid : byFile ? !file.files.length : byResult ? !referenceTrack() : !take.value);
    previewReference();
  }

  profile.addEventListener('change', () => {
    const takes = profiles.find(item => item.id === profile.value)?.samples || [];
    take.replaceChildren(...takes.map(item => new Option(item.label || t('recordedTake'), item.id)));
    take.value = preferredReference(takes, sourceLanguage, getCatalog()?.max_voice_reference_duration)?.id || '';
  });
  function showReferences() {
    if (mode.value !== 'manual' && kind.value === 'result' && !loaded && !pending) void loadFinished(true);
  }
  mode.addEventListener('change', showReferences);
  kind.addEventListener('change', showReferences);
  search.addEventListener('input', () => {
    clearTimeout(searchDelay);
    pending?.abort();
    entries = [];
    resultSelect.replaceChildren(new Option(t('pitch.chooseVocal'), ''));
    update();
    searchDelay = setTimeout(() => void loadFinished(true), 250);
  });
  more.addEventListener('click', () => void loadFinished(!cursor));
  form.addEventListener('change', update);
  form.addEventListener('input', update);
  setupButton.addEventListener('click', setup);
  byId('setup').addEventListener('close', () => {
    if (dialog.open) update();
  });
  dialog.addEventListener('close', () => {
    clearTimeout(searchDelay);
    pending?.abort();
    pending = undefined;
    clearPlayer(player);
    clearPlayer(referencePlayer);
  });
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (render.disabled) return;
    const body = {
      ...source, pitch: { mode: mode.value, semitones: mode.value === 'manual' ? number.valueAsNumber : 0 },
      rights_confirmed: true, version_name: byId('pitch-version-name').value.trim(),
    };
    const reference = mode.value !== 'manual' && kind.value === 'file' ? file.files[0] : null;
    if (mode.value !== 'manual' && kind.value === 'profile') {
      body.profile_id = profile.value;
      body.reference_id = take.value;
    }
    if (mode.value !== 'manual' && kind.value === 'result') {
      const entry = referenceTrack();
      body.reference_result = { job_id: entry.jobId, name: entry.name };
    }
    busy = true;
    status.hidden = true;
    update();
    try {
      if (reference) body.reference_upload_id = await upload(reference);
      const queued = await request('/pitch-shifts', { method: 'POST', body });
      dialog.close();
      await refresh(queued);
    } catch (error) {
      status.textContent = localizeRequestError(error);
      status.hidden = false;
    } finally {
      busy = false;
      update();
    }
  });

  function open(job, artifact, label, position = 0) {
    if (dialog.open || busy) return;
    source = { job_id: job.id, stem: artifact.name };
    sourceLanguage = job.assignment?.language || job.assignment?.voice_reference?.language;
    const catalog = getCatalog();
    profiles = (catalog?.profiles || []).filter(item => item.samples?.length);
    kind.querySelector('option[value="result"]')?.remove();
    if (catalog?.linked_audio_results) kind.add(new Option(t('pitch.finishedVocals'), 'result'));
    form.reset();
    search.value = '';
    searchLabel.textContent = t('pitch.searchVocals');
    resultLabel.textContent = t('pitch.finishedVocal');
    resultStatus.textContent = '';
    referencePlayer.setAttribute('aria-label', t('pitch.reference'));
    resultSelect.replaceChildren();
    more.hidden = true;
    entries = [];
    cursor = null;
    loaded = false;
    profile.replaceChildren(new Option(t('chooseProfile'), ''),
      ...profiles.map(item => new Option(item.name, item.id)));
    take.replaceChildren();
    status.hidden = true;
    previewPosition = position;
    player.src = audioUrl(job.id, artifact.name);
    player.setAttribute('aria-label', t('queue.listenArtifact', { label }));
    update();
    dialog.showModal();
  }
  open.update = () => {
    if (dialog.open) update();
  };
  return open;
}
