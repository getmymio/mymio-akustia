import { localizeRequestError, request } from './jobs.js';
import { t } from './locale.js';
import { preferredReference } from './workflows.js';
import { mixControls } from './mix-controls.js';
import { gainControls } from './gain-controls.js';

const byId = id => document.getElementById(id);

function labelled(text, control) {
  const label = document.createElement('label');
  const caption = document.createElement('span');
  caption.textContent = text;
  label.append(caption, control);
  return label;
}

function priorSingerAssignment(version, stem, history) {
  const seen = new Set();
  while (version && !seen.has(version.id)) {
    seen.add(version.id);
    const assignment = version.assignment;
    const singer = assignment?.assignments?.find(item => item.stem === stem);
    if (singer) return singer;
    if (!assignment?.reused_stems?.includes(stem)) break;
    version = history.get(assignment.base_version_id);
  }
}

export function bindSingerReplacement(getCatalog, refresh, setup, setupPitch) {
  const dialog = byId('singer-replacements');
  const form = byId('singer-replacement-form');
  const fields = byId('singer-assignments');
  const gain = gainControls(byId('singer-vocal-processing'));
  const mix = mixControls(byId('singer-mix-controls'), {
    setupPitch, onPitchChange: update,
  });
  const notice = byId('singer-replacement-status');
  const rights = byId('singer-rights');
  const render = byId('singer-render');
  const setupButton = byId('singer-setup');
  let split;
  let baseVersion;
  let rows = [];
  let busy = false;
  let ready = false;
  let pitchReady = false;
  let gainAvailable = false;
  let mixAvailable = false;
  let hasBacking = false;

  const changesPitch = row => ['match', 'octave'].includes(row.pitch.value) ||
    (row.pitch.value === 'manual' && row.semitones.valueAsNumber !== 0);
  function update() {
    const engines = getCatalog()?.engines;
    ready = Boolean(engines?.['seed-vc']?.ready);
    pitchReady = Boolean(engines?.['vocal-pitch']?.ready);
    const selections = rows.filter(row => row.profile.value);
    const needsPitch = selections.some(changesPitch);
    gain.use({ enabled: gainAvailable, busy });
    mix.use({ enabled: mixAvailable, hasBacking, ready: pitchReady });
    render.disabled = busy || !ready || (needsPitch && !pitchReady) || mix.needsPitch() || !rights.checked || !selections.length ||
      selections.some(row => !row.take.value || (row.pitch.value === 'manual' && !row.semitones.validity.valid));
    setupButton.hidden = ready && (!needsPitch || pitchReady);
    for (const row of rows) {
      row.pitchField.hidden = !row.profile.value;
      row.semitoneField.hidden = row.pitch.value !== 'manual';
      row.semitones.disabled = !row.profile.value || row.semitoneField.hidden;
      row.editPitch.hidden = Boolean(row.profile.value) || !row.savedVoice;
      row.editPitch.disabled = busy;
    }
  }

  setupButton.addEventListener('click', () => {
    if (ready) setupPitch();
    else setup();
  });
  byId('setup').addEventListener('close', () => {
    if (dialog.open) update();
  });
  form.addEventListener('change', update);
  form.addEventListener('input', update);
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (render.disabled) return;
    const assignments = rows.filter(row => row.profile.value).map(row => ({
      singer: row.singer, profile_id: row.profile.value, reference_id: row.take.value,
      ...(changesPitch(row) ? { pitch: { mode: row.pitch.value,
        semitones: row.pitch.value === 'manual' ? row.semitones.valueAsNumber : 0 } } : {}),
      ...(row.pitch.value.startsWith('saved:') ? { pitch_job_id: row.pitch.value.slice(6) } : {}),
    }));
    try {
      const vocalProcessing = gainAvailable ? { vocal_processing: gain.read() } : {};
      busy = true;
      update();
      await request('/singer-replacements', {
        method: 'POST', body: { split_id: split, assignments, rights_confirmed: rights.checked,
          ...(baseVersion ? { base_version_id: baseVersion.id } : {}),
          ...mix.read(),
          ...vocalProcessing,
          version_name: byId('singer-version-name').value.trim() },
      });
      dialog.close();
      await refresh();
    } catch (error) {
      notice.hidden = false;
      notice.textContent = localizeRequestError(error);
    } finally {
      busy = false;
      update();
    }
  });

  dialog.addEventListener('close', () => {
    for (const player of fields.querySelectorAll('audio')) {
      player.pause();
      player.removeAttribute('src');
      player.load();
    }
  });

  return (job, assets, position = 0, adjustments = [], focusStem, base = null, mixSettings, versions = []) => {
    if (dialog.open || busy) return;
    const catalog = getCatalog();
    const profiles = (catalog?.profiles ?? []).filter(profile => profile.samples?.length);
    ready = Boolean(catalog?.engines?.['seed-vc']?.ready);
    pitchReady = Boolean(catalog?.engines?.['vocal-pitch']?.ready);
    gainAvailable = Boolean(catalog?.vocal_gain_modes);
    gain.set(base?.assignment?.vocal_processing);
    split = job.id;
    baseVersion = base;
    mixAvailable = Boolean(catalog?.mix_remix_available);
    hasBacking = Boolean(job.artifacts?.some(artifact => artifact.name === 'backing.wav'));
    byId('singer-mix-settings').hidden = !mixAvailable;
    byId('singer-mix-settings').open = false;
    mix.set(mixSettings ?? base?.mix_settings);
    byId('singer-replacements-title').textContent = t(base ? 'split.changeSelected' : 'split.assign');
    byId('singer-replacements-help').textContent = t(base ? 'split.changeSelectedHelp' : 'split.assignHelp');
    render.textContent = t(base ? 'split.renderSelected' : 'split.render');
    const completed = new Set((base?.artifacts || []).map(artifact => artifact.name));
    const history = new Map(versions.map(version => [version.id, version]));
    rights.checked = false;
    byId('singer-version-name').value = '';
    fields.replaceChildren();
    rows = [];
    notice.textContent = !profiles.length ? t('split.noProfiles') : !ready ? t('split.swapSetup') : '';
    notice.hidden = !notice.textContent;
    for (const asset of assets) {
      const shared = asset.name === 'singers-shared.wav';
      const renderedName = 'replacement-' + asset.name;
      const carry = completed.has(renderedName);
      const previous = carry && priorSingerAssignment(base, asset.name, history);
      const matchingProfile = profiles.find(item => item.id === previous?.voice_reference?.profile_id);
      const previousTake = matchingProfile?.samples.find(item => item.id === previous?.voice_reference?.recording_id);
      const saved = adjustments.filter(item => item.pitch_origin.stem === asset.name);
      const sourceUrl = (id, name) => '/api/akustia/jobs/' + encodeURIComponent(id) + '/assets/' + encodeURIComponent(name);
      const section = document.createElement('fieldset');
      const title = document.createElement('legend');
      const number = Number(asset.name.slice(7, 9));
      title.textContent = shared ? t('split.shared') : t('split.singer', { number });
      const player = document.createElement('audio');
      player.controls = true;
      player.preload = 'none';
      player.addEventListener('loadedmetadata', () => {
        player.currentTime = Math.min(position, player.duration);
      });
      player.addEventListener('play', () => {
        for (const sibling of fields.querySelectorAll('audio')) {
          if (sibling !== player) sibling.pause();
        }
      });
      player.setAttribute('aria-label', t('queue.listenArtifact', { label: title.textContent }));
      const group = document.createElement('div');
      group.className = 'field-grid';
      const profile = document.createElement('select');
      profile.add(new Option(t(carry ? 'split.keepRendered' : 'split.keep'), ''));
      for (const item of profiles) profile.add(new Option(item.name, item.id));
      const take = document.createElement('select');
      const takeField = labelled(t('referenceTake'), take);
      takeField.hidden = true;
      function loadTakes(previousTakeId) {
        const samples = profiles.find(item => item.id === profile.value)?.samples ?? [];
        take.replaceChildren(...samples.map(item => new Option(item.label || t('recordedTake'), item.id)));
        takeField.hidden = !samples.length;
        take.value = samples.find(item => item.id === previousTakeId)?.id ||
          preferredReference(samples, undefined, catalog?.max_voice_reference_duration)?.id || '';
        updatePlayer();
        update();
      }
      profile.addEventListener('change', () => loadTakes());
      group.append(labelled(t('voiceProfile'), profile), takeField);
      const pitch = document.createElement('select');
      pitch.add(new Option(t('split.originalInput'), 'keep'));
      for (const item of saved) {
        const shift = item.pitch_result?.semitones;
        const value = Number.isFinite(shift) ? new Intl.NumberFormat(undefined, { signDisplay: 'exceptZero', maximumFractionDigits: 1 }).format(shift) : '';
        const stamp = new Date(item.created_at);
        const detail = [value && t('pitch.applied', { semitones: value }), Number.isFinite(stamp.getTime()) && stamp.toLocaleString()].filter(Boolean).join(' · ');
        pitch.add(new Option(detail ? t('split.savedPitchDetails', { detail }) : t('pitch.output'), 'saved:' + item.id));
      }
      if (catalog?.engines?.['vocal-pitch']) {
        for (const key of ['match', 'octave', 'manual']) pitch.add(new Option(t('pitch.' + key), key));
      }
      if (saved.length) pitch.value = 'saved:' + saved[0].id;
      function updatePlayer() {
        const source = saved.find(item => pitch.value === 'saved:' + item.id);
        const url = !profile.value && carry ? sourceUrl(base.id, renderedName) :
          source ? sourceUrl(source.id, 'pitch-adjusted.wav') : sourceUrl(job.id, asset.name);
        if (player.getAttribute('src') !== url) player.src = url;
      }
      updatePlayer();
      pitch.addEventListener('change', updatePlayer);
      const semitones = document.createElement('input');
      Object.assign(semitones, { type: 'number', min: '-12', max: '12', step: 'any', value: '0', required: true });
      const semitoneField = labelled(t('pitch.semitones'), semitones);
      const pitchField = document.createElement('details');
      pitchField.className = 'advanced';
      const summary = document.createElement('summary');
      summary.textContent = t('split.pitchBeforeSwap');
      pitchField.open = Boolean(saved.length);
      const help = document.createElement('p');
      help.className = 'input-note';
      help.textContent = t('pitch.keyHelp');
      pitchField.append(summary, labelled(t('pitch.mode'), pitch), semitoneField, help);
      const editPitch = document.createElement('button');
      editPitch.type = 'button';
      editPitch.className = 'text-button';
      editPitch.textContent = t('split.editPitch');
      const savedVoice = Boolean(previousTake && (saved.length || catalog?.engines?.['vocal-pitch']));
      editPitch.addEventListener('click', () => {
        profile.value = matchingProfile.id;
        const previousPitch = previous.pitch_job_id ? 'saved:' + previous.pitch_job_id : previous.pitch?.mode;
        if ([...pitch.options].some(option => option.value === previousPitch)) {
          pitch.value = previousPitch;
          semitones.value = previous.pitch?.semitones ?? 0;
        } else {
          pitch.value = catalog?.engines?.['vocal-pitch'] ? 'manual' : 'keep';
          semitones.value = 0;
        }
        pitchField.open = true;
        loadTakes(previousTake.id);
        (pitch.value === 'manual' ? semitones : pitch).focus();
      });
      section.append(title);
      if (shared) {
        const description = document.createElement('p');
        description.className = 'input-note';
        description.textContent = t('split.sharedHelp');
        section.append(description);
      }
      section.append(group);
      if (savedVoice) section.append(editPitch);
      if (saved.length || catalog?.engines?.['vocal-pitch']) section.append(pitchField);
      section.append(player);
      fields.append(section);
      rows.push({ singer: asset.name, profile, take, pitch, semitones, pitchField, semitoneField, editPitch, savedVoice });
    }
    update();
    dialog.showModal();
    const focused = rows.find(row => row.singer === focusStem);
    if (focused) (focused.savedVoice ? focused.editPitch : focused.profile).focus();
  };
}
