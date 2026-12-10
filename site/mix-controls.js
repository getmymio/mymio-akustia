import { t } from './locale.js';

const byId = id => document.getElementById(id);
const defaults = {
  vocal_gain_db: 0, backing_gain_db: 0, vocal_eq_compression: 'subtle', vocal_reverb: 'subtle', mix_pitch: 0,
};
const preparedStems = [
  'vocal-stage-restoration.wav',
  'vocal-stage-low-pass.wav', 'vocal-stage-denoise.wav', 'vocal-stage-dereverb.wav',
  'vocal-stage-high-pass.wav', 'original-vocals.wav', 'vocal-stage-input.wav',
];

export function mixControls(target, { setupPitch, onPitchChange } = {}) {
  target.append(byId('mix-controls-template').content.cloneNode(true));
  const fields = [...target.querySelectorAll('[data-mix-field]')];
  const backing = target.querySelector('[data-mix-backing]');
  const pitch = target.querySelector('[data-mix-field=mix_pitch]');
  const pitchSetup = target.querySelector('[data-mix-pitch-setup]');
  target.addEventListener('invalid', () => {
    for (let settings = target.closest('details'); settings; settings = settings.parentElement.closest('details')) {
      settings.open = true;
    }
  }, true);
  pitch.addEventListener('invalid', () => { pitch.closest('details').open = true; });
  let pitchReady = false;
  let reusablePitch;
  const needsPitch = () => !pitch.disabled && pitch.validity.valid && pitch.valueAsNumber !== 0 &&
    pitch.valueAsNumber !== reusablePitch && !pitchReady;
  const updatePitchSetup = () => { pitchSetup.hidden = !needsPitch(); };
  pitch.addEventListener('input', () => {
    updatePitchSetup();
    onPitchChange?.();
  });
  pitchSetup.addEventListener('click', () => setupPitch?.());

  function use({ enabled = true, hasBacking = true, ready = false, savedPitch } = {}) {
    pitchReady = ready;
    reusablePitch = savedPitch;
    backing.hidden = !hasBacking;
    for (const field of fields) {
      field.disabled = !enabled || (!hasBacking && field.dataset.mixField === 'backing_gain_db');
    }
    updatePitchSetup();
  }
  return {
    use,
    needsPitch,
    reportValidity: () => fields.every(field => field.reportValidity()),
    read() {
      return Object.fromEntries(fields.filter(field => !field.disabled).map(field =>
        [field.dataset.mixField, field.type === 'number' ? field.valueAsNumber : field.value]));
    },
    set(value) {
      for (const field of fields) {
        const key = field.dataset.mixField;
        field.value = value?.[key] ?? defaults[key];
        if (!field.value || !field.validity.valid) field.value = defaults[key];
      }
      updatePitchSetup();
    },
  };
}

export function remixSources(job, jobs) {
  if (!job || job.status !== 'completed') return null;
  const available = new Set((job.artifacts || []).map(artifact => artifact.name));
  const originalSplit = job.kind === 'split-replace' &&
    jobs.find(item => item.id === job.assignment?.source_job);
  const hasBacking = available.has('backing.wav') ||
    Boolean(originalSplit?.artifacts?.some(artifact => artifact.name === 'backing.wav'));
  const dryVocal = ['dry-vocals.wav', 'vocal-stage-converted.flac', 'vocals.wav'].find(name => available.has(name));
  const tracks = preparedStems.filter(name => available.has(name));
  if (dryVocal) {
    if (job.kind === 'split' && dryVocal === 'vocals.wav') tracks.push(dryVocal);
    else tracks.unshift(dryVocal);
  }
  return tracks.length ? { tracks, hasBacking } : null;
}

export function bindRemix({ request, refresh, localizeRequestError, artifactLabel, getCatalog, setupPitch }) {
  const dialog = byId('remix-dialog');
  const form = byId('remix-form');
  const stem = byId('remix-stem');
  const sourceSettings = byId('remix-source-settings');
  const reset = byId('remix-reset');
  const name = byId('remix-name');
  const status = byId('remix-status');
  const submit = form.querySelector('[type=submit]');
  let job;
  let originalStem;
  let hasBacking = false;
  let busy = false;
  const updateSubmit = () => {
    submit.disabled = busy || getCatalog()?.restart_required || controls.needsPitch();
    reset.disabled = busy;
  };
  const controls = mixControls(byId('remix-controls'), { setupPitch, onPitchChange: updateSubmit });

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (!job || submit.disabled || !stem.value) return;
    const body = { ...controls.read(), stem: stem.value, version_name: name.value.trim() };
    busy = true;
    updateSubmit();
    status.hidden = true;
    try {
      const queued = await request('/jobs/' + encodeURIComponent(job.id) + '/remix', { method: 'POST', body });
      dialog.close();
      await refresh(queued);
    } catch (error) {
      status.textContent = localizeRequestError(error);
      status.hidden = false;
    } finally {
      busy = false;
      updateSubmit();
    }
  });

  function update() {
    const savedPitch = stem.value === 'dry-vocals.wav' &&
      job?.artifacts?.some(item => item.name === 'mix-pitched-vocals.wav') ? job.mix_settings?.mix_pitch : undefined;
    controls.use({ hasBacking, savedPitch, ready: Boolean(getCatalog()?.engines?.['vocal-pitch']?.ready) });
    updateSubmit();
  }
  stem.addEventListener('change', update);
  function resetMix() {
    stem.value = originalStem;
    const settings = job.mix_settings ?? job.assignment?.mix_settings ?? job.assignment;
    controls.set({
      ...settings,
      mix_pitch: stem.value === 'vocals.wav' ? 0 : settings?.mix_pitch,
    });
    status.hidden = true;
    update();
  }
  reset.addEventListener('click', resetMix);

  function open(version, source, preferred) {
    if (busy || dialog.open) return;
    job = version;
    const { tracks } = source;
    hasBacking = source.hasBacking;
    stem.replaceChildren(...tracks.map(track => new Option(
      track === 'dry-vocals.wav' ? t('mix.dryVocals') : artifactLabel(track), track,
    )));
    if (tracks.includes(preferred) && (preferred !== 'vocals.wav' || tracks[0] === preferred)) stem.value = preferred;
    originalStem = stem.value;
    sourceSettings.hidden = tracks.length <= 1;
    sourceSettings.open = tracks.length > 1 && Boolean(preferred);
    form.querySelector('.mix-pitch-settings').open = false;
    name.value = '';
    resetMix();
    dialog.showModal();
  }
  return { open, update };
}
