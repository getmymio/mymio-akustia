import { localizeRequestError, request } from './jobs.js';
import { t } from './locale.js';
import { preferredReference } from './workflows.js';

const byId = id => document.getElementById(id);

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
  let source;
  let previewPosition = 0;
  player.addEventListener('loadedmetadata', () => {
    player.currentTime = Math.min(previewPosition, player.duration);
  });
  let profiles = [];
  let busy = false;

  function update() {
    const manual = mode.value === 'manual';
    const byFile = kind.value === 'file';
    const ready = Boolean(getCatalog()?.engines?.['vocal-pitch']?.ready);
    byId('pitch-semitones-field').hidden = !manual;
    number.disabled = !manual || busy;
    byId('pitch-reference').hidden = manual;
    byId('pitch-reference-file-field').hidden = !byFile;
    byId('pitch-reference-profile-fields').hidden = byFile;
    kind.disabled = busy;
    file.disabled = manual || !byFile || busy;
    profile.disabled = manual || byFile || busy;
    take.disabled = manual || byFile || busy || !profile.value;
    setupButton.hidden = ready || busy;
    render.disabled = busy || !ready || !rights.checked ||
      (manual ? !number.validity.valid : byFile ? !file.files.length : !take.value);
  }

  profile.addEventListener('change', () => {
    const takes = profiles.find(item => item.id === profile.value)?.samples || [];
    take.replaceChildren(...takes.map(item => new Option(item.label || t('recordedTake'), item.id)));
    take.value = preferredReference(takes)?.id || '';
  });
  form.addEventListener('change', update);
  form.addEventListener('input', update);
  setupButton.addEventListener('click', () => {
    dialog.close();
    setup();
  });
  dialog.addEventListener('close', () => {
    player.pause();
    player.removeAttribute('src');
    player.load();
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
    busy = true;
    status.hidden = true;
    update();
    try {
      if (reference) body.reference_upload_id = await upload(reference);
      await request('/pitch-shifts', { method: 'POST', body });
      dialog.close();
      await refresh();
    } catch (error) {
      status.textContent = localizeRequestError(error);
      status.hidden = false;
    } finally {
      busy = false;
      update();
    }
  });

  return (job, artifact, label, position = 0) => {
    if (dialog.open || busy) return;
    source = { job_id: job.id, stem: artifact.name };
    profiles = (getCatalog()?.profiles || []).filter(item => item.samples?.length);
    form.reset();
    profile.replaceChildren(new Option(t('chooseProfile'), ''),
      ...profiles.map(item => new Option(item.name, item.id)));
    take.replaceChildren();
    status.hidden = true;
    previewPosition = position;
    player.src = '/api/akustia/jobs/' + encodeURIComponent(job.id) + '/assets/' + encodeURIComponent(artifact.name);
    player.setAttribute('aria-label', t('queue.listenArtifact', { label }));
    update();
    dialog.showModal();
  };
}
