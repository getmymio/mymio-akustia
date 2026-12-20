import { t } from './locale.js';
import { isWholeVocalArtifact, MASTERING_ENGINE, masteringPresets } from './workflows.js';

const byId = id => document.getElementById(id);
const defaults = {
  vocal_gain_db: 0, backing_gain_db: 0, vocal_eq_compression: 'subtle', vocal_reverb: 'subtle', mix_pitch: 0,
};
const preparedStems = [
  'vocal-stage-restoration.wav',
  'vocal-stage-low-pass.wav', 'vocal-stage-denoise.wav', 'vocal-stage-dereverb.wav',
  'vocal-stage-high-pass.wav', 'vocal-stage-echo.wav', 'original-vocals.wav', 'vocal-stage-input.wav',
];

export function masteringControls(target, { setupMastering, onMasteringChange } = {}) {
  target.append(byId('mastering-controls-template').content.cloneNode(true));
  const preset = target.querySelector('[data-mastering-preset]');
  const help = target.querySelector('[data-mastering-help]');
  const status = target.querySelector('[data-mastering-status]');
  const setup = target.querySelector('[data-mastering-setup]');
  help.id = target.id + '-help';
  status.id = target.id + '-status';
  const selected = () => preset.value;
  let available = false;
  let enabled = false;
  let engine;
  let waitingForModel = false;

  function paint() {
    const waiting = available && selected() !== 'off' && !engine?.ready;
    const canSetUp = Boolean(engine && engine.can_setup !== false && setupMastering);
    target.hidden = !available || (!engine && selected() === 'off');
    preset.disabled = !available || !enabled;
    const text = waiting ? t(canSetUp ? 'mix.masteringNeedsSetup' : 'mix.masteringUnavailable') : '';
    if (status.textContent !== text) status.textContent = text;
    status.hidden = !waiting;
    preset.setAttribute('aria-describedby', waiting ? help.id + ' ' + status.id : help.id);
    setup.hidden = !waiting || !canSetUp;
    setup.disabled = !enabled;
    if (waiting && !waitingForModel) {
      const details = target.closest('details');
      if (details) details.open = true;
    }
    waitingForModel = waiting;
  }
  preset.addEventListener('change', () => {
    paint();
    onMasteringChange?.();
  });
  setup.addEventListener('click', () => setupMastering?.());

  return {
    selected,
    needsSetup: () => available && selected() !== 'off' && !engine?.ready,
    use(options) {
      ({ available = true, enabled = true, engine } = options);
      paint();
    },
    read: () => available && enabled && engine ? selected() : undefined,
    set(value) {
      preset.value = Object.hasOwn(masteringPresets, value) ? value : 'off';
      paint();
    },
  };
}

export function mixControls(target, { setupPitch, onPitchChange, setupMastering, onMasteringChange } = {}) {
  target.append(byId('mix-controls-template').content.cloneNode(true));
  const fields = [...target.querySelectorAll('[data-mix-field]')];
  const backing = target.querySelector('[data-mix-backing]');
  const pitch = target.querySelector('[data-mix-field=mix_pitch]');
  const pitchSetup = target.querySelector('[data-mix-pitch-setup]');
  const masteringTarget = target.querySelector('[data-mix-mastering]');
  masteringTarget.id = target.id + '-mastering';
  const mastering = masteringControls(masteringTarget, { setupMastering, onMasteringChange });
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

  function use({ enabled = true, hasBacking = true, ready = false, savedPitch, masteringEngine, allowMastering = true } = {}) {
    pitchReady = ready;
    reusablePitch = savedPitch;
    backing.hidden = !hasBacking;
    for (const field of fields) {
      field.disabled = !enabled || (!hasBacking && field.dataset.mixField === 'backing_gain_db');
    }
    mastering.use({ available: hasBacking && allowMastering, enabled, engine: masteringEngine });
    updatePitchSetup();
  }
  return {
    use,
    needsPitch,
    needsMastering: mastering.needsSetup,
    reportValidity: () => fields.every(field => field.reportValidity()),
    read() {
      const options = Object.fromEntries(fields.filter(field => !field.disabled).map(field =>
        [field.dataset.mixField, field.type === 'number' ? field.valueAsNumber : field.value]));
      const preset = mastering.read();
      if (preset !== undefined) options.mastering = preset;
      return options;
    },
    set(value) {
      for (const field of fields) {
        const key = field.dataset.mixField;
        field.value = value?.[key] ?? defaults[key];
        if (!field.value || !field.validity.valid) field.value = defaults[key];
      }
      mastering.set(value?.mastering);
      updatePitchSetup();
    },
  };
}

export function remixSources(job, jobs) {
  if (!job || job.status !== 'completed') return null;
  const available = new Set((job.artifacts || []).map(artifact => artifact.name));
  if (job.kind === 'pitch' && available.has('pitch-adjusted.wav')) {
    const seen = new Set();
    let version = job;
    while (version?.kind === 'pitch') {
      if (seen.has(version.id) || version.pitch_origin || !isWholeVocalArtifact(version.assignment?.stem)) return null;
      seen.add(version.id);
      version = jobs.find(item => item.id === version.assignment.source_job);
    }
    if (version?.status !== 'completed' || !hasMixBacking(version, jobs)) return null;
    return {
      tracks: ['pitch-adjusted.wav'], hasBacking: true,
      settings: { ...version.mix_settings, mix_pitch: 0 },
    };
  }
  const hasBacking = hasMixBacking(job, jobs);
  const dryVocal = ['dry-vocals.wav', 'vocal-stage-converted.flac', 'vocals.wav'].find(name => available.has(name));
  const tracks = preparedStems.filter(name => available.has(name));
  if (dryVocal) {
    if (job.kind === 'split' && dryVocal === 'vocals.wav') tracks.push(dryVocal);
    else tracks.unshift(dryVocal);
  }
  return tracks.length ? { tracks, hasBacking } : null;
}

function hasMixBacking(job, jobs) {
  return Boolean(backingResult(job, jobs));
}

function backingResult(job, jobs) {
  const seen = new Set();
  while (job && !seen.has(job.id)) {
    seen.add(job.id);
    if (job.artifacts?.some(artifact => artifact.name === 'backing.wav')) return job.id;
    if (!['pitch', 'split-replace'].includes(job.kind)) break;
    job = jobs.find(item => item.id === job.assignment?.source_job);
  }
}

export function bindRemix({ request, refresh, localizeRequestError, artifactLabel, getCatalog, getJobs, setupPitch, setupMastering }) {
  const dialog = byId('remix-dialog');
  const form = byId('remix-form');
  const stem = byId('remix-stem');
  const sourceSettings = byId('remix-source-settings');
  const reset = byId('remix-reset');
  const name = byId('remix-name');
  const status = byId('remix-status');
  const submit = form.querySelector('[type=submit]');
  const unchanged = byId('remix-no-changes');
  const preview = byId('remix-preview-player');
  const compare = byId('remix-preview-original');
  const backingAudio = new Audio();
  backingAudio.preload = 'metadata';
  const protectedVocal = new Audio();
  protectedVocal.preload = 'metadata';
  const companions = [backingAudio, protectedVocal];
  const assetUrl = (id, file) => '/api/akustia/jobs/' + encodeURIComponent(id) + '/assets/' + encodeURIComponent(file);
  let job;
  let originalStem;
  let originalSettings;
  let baseline;
  let previewIdentity;
  let previewPosition = 0;
  let context, vocalGain, backingGain;
  let hasBacking = false;
  let busy = false;
  const updateSubmit = () => {
    const same = stem.value === originalStem && JSON.stringify(controls.read()) === baseline;
    unchanged.hidden = busy || !same;
    submit.disabled = busy || same || getCatalog()?.restart_required || controls.needsPitch() || controls.needsMastering();
    reset.disabled = busy;
  };
  const controls = mixControls(byId('remix-controls'), {
    setupPitch, onPitchChange: updateSubmit, setupMastering, onMasteringChange: updateSubmit,
  });

  function gains() {
    if (!context) return;
    const levels = compare.checked ? originalSettings : controls.read();
    const gain = key => 10 ** ((Number(levels?.[key]) || 0) / 20);
    vocalGain.gain.setTargetAtTime(gain('vocal_gain_db'), context.currentTime, .015);
    backingGain.gain.setTargetAtTime(gain('backing_gain_db'), context.currentTime, .015);
  }

  function synchronize() {
    for (const audio of companions) {
      if (!audio.getAttribute('src') || audio.readyState < 1) continue;
      if (Math.abs(audio.currentTime - preview.currentTime) > .045) audio.currentTime = preview.currentTime;
      if (preview.paused || preview.ended || preview.seeking) audio.pause();
      else if (audio.paused) void audio.play().catch(() => {});
    }
  }

  preview.addEventListener('play', () => {
    if (!context) {
      context = new AudioContext();
      const limiter = context.createDynamicsCompressor();
      limiter.threshold.value = -1;
      limiter.knee.value = 0;
      limiter.ratio.value = 20;
      limiter.connect(context.destination);
      vocalGain = context.createGain();
      backingGain = context.createGain();
      context.createMediaElementSource(preview).connect(vocalGain).connect(limiter);
      context.createMediaElementSource(protectedVocal).connect(vocalGain);
      context.createMediaElementSource(backingAudio).connect(backingGain).connect(limiter);
    }
    gains();
    void context.resume();
    synchronize();
  });
  for (const event of ['pause', 'seeking', 'seeked', 'playing', 'timeupdate', 'ended']) preview.addEventListener(event, synchronize);
  preview.addEventListener('waiting', () => companions.forEach(audio => audio.pause()));
  preview.addEventListener('loadedmetadata', () => {
    preview.currentTime = Math.min(previewPosition, preview.duration);
  });
  for (const audio of companions) audio.addEventListener('loadedmetadata', synchronize);
  compare.addEventListener('change', gains);
  dialog.addEventListener('close', () => {
    previewIdentity = undefined;
    for (const audio of [preview, ...companions]) {
      audio.pause();
      audio.removeAttribute('src');
      audio.load();
    }
    void context?.suspend();
  });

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
    const engines = getCatalog()?.engines;
    controls.use({ hasBacking, savedPitch, ready: Boolean(engines?.['vocal-pitch']?.ready),
      masteringEngine: engines?.[MASTERING_ENGINE] });
    gains();
    updateSubmit();
  }
  function loadPreview() {
    if (!job || typeof AudioContext !== 'function') return;
    const effects = controls.read();
    const sameEffects = ['vocal_eq_compression', 'vocal_reverb', 'mix_pitch'].every(key =>
      effects[key] === (originalSettings?.[key] ?? defaults[key]));
    const currentArtifacts = new Set(job.artifacts?.map(item => item.name));
    const source = stem.value === 'dry-vocals.wav' && sameEffects && hasBacking && currentArtifacts.has('vocals.wav')
      ? 'vocals.wav' : stem.value;
    const backing = backingResult(job, getJobs());
    const kept = source !== 'vocals.wav' && currentArtifacts.has('singers-original.wav');
    const identity = JSON.stringify([job.id, source, backing, kept]);
    if (previewIdentity === identity) return;
    previewIdentity = identity;
    const wasPlaying = !preview.paused;
    previewPosition = preview.getAttribute('src') ? preview.currentTime : previewPosition;
    preview.pause();
    preview.src = assetUrl(job.id, source);
    const layers = [backing ? assetUrl(backing, 'backing.wav') : '', kept ? assetUrl(job.id, 'singers-original.wav') : ''];
    for (const [index, audio] of companions.entries()) {
      audio.pause();
      if (layers[index]) audio.src = layers[index];
      else {
        audio.removeAttribute('src');
        audio.load();
      }
    }
    byId('remix-preview').hidden = false;
    if (wasPlaying) void preview.play().catch(() => {});
  }
  stem.addEventListener('change', () => {
    loadPreview();
    update();
  });
  form.addEventListener('input', () => {
    gains();
    updateSubmit();
    loadPreview();
  });
  function resetMix() {
    stem.value = originalStem;
    const settings = originalSettings;
    controls.set({
      ...settings,
      mix_pitch: stem.value === 'vocals.wav' ? 0 : settings?.mix_pitch,
    });
    compare.checked = false;
    status.hidden = true;
    update();
    loadPreview();
    baseline = JSON.stringify(controls.read());
    updateSubmit();
  }
  reset.addEventListener('click', resetMix);

  function open(version, source, preferred, position = 0) {
    if (busy || dialog.open) return;
    job = version;
    const { tracks } = source;
    originalSettings = source.settings ?? job.mix_settings ?? job.assignment?.mix_settings ?? job.assignment;
    hasBacking = source.hasBacking;
    stem.replaceChildren(...tracks.map(track => new Option(
      track === 'dry-vocals.wav' ? t('mix.dryVocals') : artifactLabel(track), track,
    )));
    if (tracks.includes(preferred) && (preferred !== 'vocals.wav' || tracks[0] === preferred)) stem.value = preferred;
    originalStem = stem.value;
    previewPosition = position;
    sourceSettings.hidden = tracks.length <= 1;
    sourceSettings.open = tracks.length > 1 && Boolean(preferred);
    form.querySelector('.mix-pitch-settings').open = false;
    name.value = '';
    resetMix();
    dialog.showModal();
  }
  return { open, update };
}
