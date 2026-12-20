import { mixControls } from './mix-controls.js';
import { t } from './locale.js';
import { MASTERING_ENGINE } from './workflows.js';

const byId = id => document.getElementById(id);

export function savedGuidePitch(version, jobs) {
  const seen = new Set();
  while (version?.status === 'completed' && !seen.has(version.id)) {
    seen.add(version.id);
    if (version.pre_swap_pitch_editable === true) return version.pre_swap_pitch ?? 0;
    if (version.pre_swap_pitch_editable === false) return undefined;
    const assignment = version.assignment;
    if ((version.kind === 'replace' || version.kind === 'vocals') && version.retry_available &&
        (assignment?.voice === 'profile' || assignment?.voice_reference) && !assignment?.accent_conversion) {
      const tracks = new Set(version.artifacts?.map(asset => asset.name));
      if (tracks.has('backing.wav') ? tracks.has('original-vocals.wav') :
        version.kind === 'vocals' && tracks.has('vocal-stage-input.wav')) {
        return assignment.pre_swap_pitch ?? 0;
      }
    }
    if (version.kind !== 'remix' || !['dry-vocals.wav', 'vocal-stage-converted.flac', 'vocals.wav'].includes(assignment?.stem)) break;
    version = jobs.find(job => job.id === assignment.source_job);
  }
  return undefined;
}

export function preSwapPitchControls(target, inputId, setupPitch, onChange) {
  target.append(byId('pre-swap-pitch-template').content.cloneNode(true));
  const input = target.querySelector('input');
  input.id = inputId;
  const setup = target.querySelector('[data-pitch-setup]');
  let ready = false;
  let savedPitch;
  const needsSetup = () => !input.disabled && input.validity.valid && input.valueAsNumber !== 0 &&
    input.valueAsNumber !== savedPitch && !ready;
  const refresh = () => { setup.hidden = !needsSetup(); };
  input.addEventListener('input', () => {
    refresh();
    onChange();
  });
  input.addEventListener('invalid', () => {
    const details = target.closest('details');
    if (details) details.open = true;
  });
  setup.addEventListener('click', setupPitch);
  return {
    use(options) {
      ready = options.ready;
      savedPitch = options.savedPitch;
      input.disabled = !options.enabled;
      refresh();
    },
    set(value) {
      input.value = Number.isFinite(value) ? value : 0;
      refresh();
    },
    read: () => input.disabled ? undefined : input.valueAsNumber,
    reportValidity: () => input.reportValidity(),
    needsSetup,
  };
}

export function bindPreSwapRetake({ request, refresh, localizeRequestError, getCatalog, setupPitch, setupMastering }) {
  const dialog = byId('pre-swap-pitch-dialog');
  const form = byId('pre-swap-pitch-form');
  const status = byId('pre-swap-status');
  const effect = byId('pre-swap-effect');
  const submit = form.querySelector('[type=submit]');
  const pitch = preSwapPitchControls(byId('retake-pre-swap-controls'), 'retake-pre-swap-pitch', setupPitch, update);
  const mix = mixControls(byId('retake-mix-controls'), {
    setupPitch, onPitchChange: update, setupMastering, onMasteringChange: update,
  });
  let job;
  let originalPitch = 0;
  let hasBacking = false;
  let busy = false;

  function update() {
    const catalog = getCatalog();
    const ready = Boolean(catalog?.engines?.['vocal-pitch']?.ready);
    pitch.use({ enabled: Boolean(job), ready, savedPitch: originalPitch });
    const shift = pitch.read();
    const reusableMixPitch = shift === originalPitch &&
      job?.artifacts?.some(item => item.name === 'mix-pitched-vocals.wav') ? job.mix_settings?.mix_pitch : undefined;
    mix.use({ enabled: Boolean(job), hasBacking, ready, savedPitch: reusableMixPitch,
      masteringEngine: catalog?.engines?.[MASTERING_ENGINE] });
    effect.hidden = !Number.isFinite(shift);
    const next = t(shift === originalPitch ? 'mix.reuseConverted' : 'mix.reconvertGuide');
    if (effect.textContent !== next) effect.textContent = next;
    submit.disabled = !job || busy || catalog?.restart_required || pitch.needsSetup() || mix.needsPitch() || mix.needsMastering();
  }

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const body = { ...mix.read(), pre_swap_pitch: pitch.read(), version_name: byId('pre-swap-version-name').value.trim() };
    busy = true;
    status.hidden = true;
    update();
    try {
      const queued = await request('/jobs/' + encodeURIComponent(job.id) + '/pre-swap-pitch', { method: 'POST', body });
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

  function open(version, source, savedPitch) {
    if (busy || dialog.open) return;
    job = version;
    hasBacking = source?.hasBacking || false;
    originalPitch = savedPitch;
    pitch.set(savedPitch);
    mix.set(version.mix_settings ?? version.assignment?.mix_settings ?? version.assignment);
    byId('retake-mix-settings').open = false;
    form.querySelector('.mix-pitch-settings').open = false;
    byId('pre-swap-version-name').value = '';
    status.hidden = true;
    update();
    dialog.showModal();
  }

  return { open, update };
}
