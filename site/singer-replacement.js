import { localizeRequestError, request } from './jobs.js';
import { getLanguage, LANGUAGES, t } from './locale.js';
import { MASTERING_ENGINE, preferredReference } from './workflows.js';
import { mixControls } from './mix-controls.js';
import { gainControls } from './gain-controls.js';

const byId = id => document.getElementById(id);
const PITCH_ONLY = ':pitch-only';
const languageOf = value => typeof value === 'string' ? value.toLowerCase().split(/[-_]/, 1)[0] : '';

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

function preferredSingerPitch(stem, adjustments, prior, selectedId) {
  const belongsToSinger = candidate => candidate.pitch_origin?.stem === stem;
  if (selectedId && adjustments.some(item => item.id === selectedId && belongsToSinger(item))) {
    return { mode: 'saved:' + selectedId, semitones: 0 };
  }
  if (prior?.pitch_job_id && adjustments.some(item => item.id === prior.pitch_job_id && belongsToSinger(item))) {
    return { mode: 'saved:' + prior.pitch_job_id, semitones: 0 };
  }
  if (['match', 'octave', 'manual'].includes(prior?.pitch?.mode)) {
    return { mode: prior.pitch.mode, semitones: prior.pitch.semitones ?? 0 };
  }
  return { mode: 'keep', semitones: 0 };
}

function appendRoutingNotes(section, metrics, stem) {
  if (!metrics) return;
  const seconds = new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 1 });
  const count = new Intl.NumberFormat(getLanguage());
  const note = (key, values) => {
    const paragraph = document.createElement('p');
    paragraph.className = 'input-note';
    paragraph.textContent = t(key, values);
    section.append(paragraph);
  };
  if (stem === 'singers-shared.wav') {
    for (const [status, key] of [
      ['overlap', 'split.detectedOverlap'], ['unassigned', 'split.unassignedAudio'],
    ]) {
      const part = metrics[status];
      if (part?.sections > 0) note(key, { sections: count.format(part.sections), time: seconds.format(part.seconds) });
    }
    return;
  }
  const duration = metrics.tracks?.[stem]?.seconds;
  if (Number.isFinite(duration)) {
    if (duration >= 1) note('split.assignedAudio', { time: seconds.format(duration) });
    else note('split.limitedAssignedAudio');
  }
}

export function bindSingerReplacement(getCatalog, refresh, setup, setupPitch, setupMastering) {
  const dialog = byId('singer-replacements');
  const form = byId('singer-replacement-form');
  const fields = byId('singer-assignments');
  const gain = gainControls(byId('singer-vocal-processing'));
  const mix = mixControls(byId('singer-mix-controls'), {
    setupPitch, onPitchChange: update,
    setupMastering, onMasteringChange: update,
  });
  const notice = byId('singer-replacement-status');
  const mixOnlyNote = document.createElement('p');
  mixOnlyNote.className = 'input-note';
  mixOnlyNote.hidden = true;
  byId('singer-mix-settings').before(mixOnlyNote);
  const rights = byId('singer-rights');
  const render = byId('singer-render');
  const setupButton = byId('singer-setup');
  const conversion = byId('singer-conversion-settings');
  const steps = byId('singer-conversion-steps');
  const guidance = byId('singer-conversion-guidance');
  let split;
  let baseVersion;
  let mixBaseline;
  let refreshRun = 0;
  let rows = [];
  let busy = false;
  let ready = false;
  let pitchReady = false;
  let pitchOnlyAvailable = false;
  let gainAvailable = false;
  let mixAvailable = false;
  let hasBacking = false;
  let activePlayhead = 0;

  const canReuseVocalMix = () => mixAvailable && baseVersion?.artifacts?.some(item => item.name === 'dry-vocals.wav');

  const usesVoice = row => Boolean(row.profile.value && row.profile.value !== PITCH_ONLY);
  const usesSavedPitch = row => row.pitch.value.startsWith('saved:');
  const changesPitch = row => ['match', 'octave'].includes(row.pitch.value) ||
    (row.pitch.value === 'manual' && Number.isFinite(row.semitones.valueAsNumber) && row.semitones.valueAsNumber !== 0);
  function update() {
    const catalog = getCatalog();
    const engines = catalog?.engines;
    ready = Boolean(engines?.['seed-vc']?.ready);
    pitchReady = Boolean(engines?.['vocal-pitch']?.ready);
    const selections = rows.filter(row => row.profile.value);
    const needsVoice = selections.some(usesVoice);
    const needsPitch = selections.some(changesPitch);
    const mixOnly = !selections.length && canReuseVocalMix();
    conversion.hidden = !catalog?.singer_conversion_settings || !needsVoice;
    steps.disabled = guidance.disabled = conversion.hidden || busy;
    const savedPitch = mixOnly && baseVersion.artifacts.some(item => item.name === 'mix-pitched-vocals.wav')
      ? baseVersion.mix_settings?.mix_pitch : undefined;
    gain.use({ enabled: gainAvailable && needsVoice, busy });
    mix.use({ enabled: mixAvailable, hasBacking, ready: pitchReady, savedPitch, masteringEngine: engines?.[MASTERING_ENGINE] });
    const noMixChanges = mixOnly && JSON.stringify(mix.read()) === mixBaseline;
    render.disabled = busy || catalog?.restart_required || (!mixOnly && !selections.length) || (needsVoice && !ready) ||
      (needsPitch && !pitchReady) || mix.needsPitch() || (mixAvailable && mix.needsMastering()) || !rights.checked ||
      noMixChanges || selections.some(row => (usesVoice(row) ? !row.take.value : !usesSavedPitch(row) && !changesPitch(row)) ||
        (row.pitch.value === 'manual' && !row.semitones.validity.valid)) ||
      (!conversion.hidden && (!steps.validity.valid || !guidance.validity.valid));
    render.textContent = t(mixOnly ? 'split.remixCurrent' : baseVersion ? 'split.renderSelected' :
      selections.length && !needsVoice ? 'split.renderPitchMix' : 'split.render');
    mixOnlyNote.textContent = t(noMixChanges ? 'mix.noChanges' : 'split.remixCurrentHelp');
    mixOnlyNote.hidden = !mixOnly;
    const needsVoiceSetup = !ready && (needsVoice || (!pitchOnlyAvailable && !selections.length));
    const needsPitchSetup = needsPitch && !pitchReady;
    setupButton.hidden = busy || mixOnly || (!needsVoiceSetup && !needsPitchSetup);
    setupButton.textContent = t(needsVoiceSetup ? 'modelSetup' : 'split.pitchSetup');
    for (const row of rows) {
      row.pitchField.hidden = !row.profile.value;
      row.semitoneField.hidden = row.pitch.value !== 'manual';
      row.semitones.disabled = !row.profile.value || row.semitoneField.hidden;
      row.editPitch.hidden = Boolean(row.profile.value) || !row.canEditRenderedPitch;
      row.editPitch.disabled = busy;
    }
  }

  setupButton.addEventListener('click', () => {
    if (!ready && (!pitchOnlyAvailable || rows.some(usesVoice))) setup();
    else setupPitch();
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
      singer: row.singer,
      ...(usesVoice(row) ? { profile_id: row.profile.value, reference_id: row.take.value } : {}),
      ...(changesPitch(row) ? { pitch: { mode: row.pitch.value,
        semitones: row.pitch.value === 'manual' ? row.semitones.valueAsNumber : 0 } } : {}),
      ...(usesSavedPitch(row) ? { pitch_job_id: row.pitch.value.slice(6) } : {}),
    }));
    try {
      const vocalProcessing = gainAvailable && assignments.some(item => item.profile_id)
        ? { vocal_processing: gain.read() } : {};
      const versionName = byId('singer-version-name').value.trim();
      busy = true;
      notice.hidden = true;
      update();
      const queued = !assignments.length && canReuseVocalMix() ?
        await request('/jobs/' + encodeURIComponent(baseVersion.id) + '/remix', {
          method: 'POST', body: { stem: 'dry-vocals.wav', ...mix.read(), version_name: versionName },
        }) :
        await request('/singer-replacements', {
        method: 'POST', body: { split_id: split, assignments, rights_confirmed: rights.checked,
          ...(baseVersion ? { base_version_id: baseVersion.id } : {}),
          ...mix.read(),
          ...vocalProcessing,
          ...(!conversion.hidden && steps.value ? { conversion_steps: steps.valueAsNumber } : {}),
          ...(!conversion.hidden && guidance.value ? { conversion_guidance: guidance.valueAsNumber } : {}),
          version_name: versionName },
      });
      dialog.close();
      await refresh(queued);
    } catch (error) {
      notice.hidden = false;
      notice.textContent = localizeRequestError(error);
    } finally {
      busy = false;
      update();
    }
  });

  dialog.addEventListener('close', () => {
    refreshRun += 1;
    for (const player of fields.querySelectorAll('audio')) {
      player.pause();
      player.removeAttribute('src');
      player.load();
    }
  });

  const takesRefresh = byId('singer-refresh-takes');
  const takesStatus = byId('singer-refresh-status');
  takesRefresh.addEventListener('click', async () => {
    const run = ++refreshRun;
    takesRefresh.disabled = true;
    takesStatus.hidden = false;
    takesStatus.textContent = t('split.refreshingTakes');
    try {
      const catalog = await request('/catalog');
      if (!dialog.open || run !== refreshRun) return;
      const profiles = (catalog.profiles ?? []).filter(profile => profile.samples?.length);
      for (const row of rows) row.refreshProfiles(profiles);
      if (notice.textContent === t('split.noProfiles')) notice.hidden = !!profiles.length;
      takesStatus.textContent = t(profiles.length ? 'split.takesUpdated' : 'split.noProfiles');
      update();
    } catch (error) {
      if (dialog.open && run === refreshRun) takesStatus.textContent = localizeRequestError(error);
    } finally {
      if (run === refreshRun) takesRefresh.disabled = false;
    }
  });

  return (job, assets, position = 0, adjustments = [], focusStem, base = null, mixSettings, versions = [],
    preferredAdjustment) => {
    if (dialog.open || busy) return;
    const catalog = getCatalog();
    let profiles = (catalog?.profiles ?? []).filter(profile => profile.samples?.length);
    const sourceLanguage = job.assignment?.language || job.render_details?.source?.language;
    const seconds = new Intl.NumberFormat(getLanguage(), { style: 'unit', unit: 'second', maximumFractionDigits: 1 });
    takesStatus.hidden = true;
    takesRefresh.disabled = false;
    ready = Boolean(catalog?.engines?.['seed-vc']?.ready);
    pitchReady = Boolean(catalog?.engines?.['vocal-pitch']?.ready);
    pitchOnlyAvailable = Boolean(catalog?.vocal_masks);
    gainAvailable = Boolean(catalog?.vocal_gain_modes);
    gain.set(base?.assignment?.vocal_processing);
    steps.value = base?.assignment?.conversion_steps ?? '';
    guidance.value = base?.assignment?.conversion_guidance ?? '';
    conversion.open = false;
    split = job.id;
    baseVersion = base;
    activePlayhead = position;
    mixAvailable = Boolean(catalog?.mix_remix_available);
    hasBacking = Boolean(job.artifacts?.some(artifact => artifact.name === 'backing.wav'));
    byId('singer-mix-settings').hidden = !mixAvailable;
    byId('singer-mix-settings').open = false;
    mix.set(mixSettings ?? base?.mix_settings);
    byId('singer-replacements-title').textContent = t(base ? 'split.changeSelected' :
      pitchOnlyAvailable ? 'split.assignVoiceOrPitch' : 'split.assign');
    byId('singer-replacements-help').textContent = t(pitchOnlyAvailable ? 'split.assignVoiceOrPitchHelp' :
      base ? 'split.changeSelectedHelp' : 'split.assignHelp');
    render.textContent = t(base ? 'split.renderSelected' : 'split.render');
    const completed = new Set((base?.artifacts || []).map(artifact => artifact.name));
    const history = new Map(versions.map(version => [version.id, version]));
    rights.checked = false;
    byId('singer-version-name').value = '';
    fields.replaceChildren();
    rows = [];
    notice.textContent = canReuseVocalMix() ? '' : !profiles.length ? t('split.noProfiles') :
      !pitchOnlyAvailable && !ready ? t('split.swapSetup') : '';
    notice.hidden = !notice.textContent;
    for (const asset of assets) {
      const shared = asset.name === 'singers-shared.wav';
      const renderedName = 'replacement-' + asset.name;
      const carry = completed.has(renderedName);
      const previous = carry && priorSingerAssignment(base, asset.name, history);
      const findPreviousProfile = () => profiles.find(item => item.id === previous?.voice_reference?.profile_id);
      const findPreviousTake = () => findPreviousProfile()?.samples.find(item => item.id === previous?.voice_reference?.recording_id);
      const saved = adjustments.filter(item => item.pitch_origin?.stem === asset.name);
      const pitchEngineAvailable = Boolean(catalog?.engines?.['vocal-pitch']);
      const canPitchOnly = pitchOnlyAvailable && (saved.length > 0 || pitchEngineAvailable);
      const sourceUrl = (id, name) => '/api/akustia/jobs/' + encodeURIComponent(id) + '/assets/' + encodeURIComponent(name);
      const originalUrl = sourceUrl(job.id, asset.name);
      const section = document.createElement('fieldset');
      const title = document.createElement('legend');
      const number = Number(asset.name.slice(7, 9));
      title.textContent = job.assignment?.mask_tracks?.[asset.name] || (shared ? t('split.shared') : t('split.singer', { number }));
      const player = document.createElement('audio');
      player.controls = true;
      player.preload = 'none';
      player.addEventListener('loadedmetadata', () => {
        player.currentTime = Math.min(activePlayhead, player.duration);
      });
      player.addEventListener('seeked', () => {
        if (player.readyState) activePlayhead = player.currentTime;
      });
      player.addEventListener('timeupdate', () => {
        if (!player.paused) activePlayhead = player.currentTime;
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
      function loadProfileChoices(selected = '') {
        profile.replaceChildren(new Option(t(carry ? 'split.keepRendered' : 'split.keep'), ''));
        if (canPitchOnly) profile.add(new Option(t('mask.pitchOnly'), PITCH_ONLY));
        for (const item of profiles) profile.add(new Option(item.name, item.id));
        if ([...profile.options].some(option => option.value === selected)) profile.value = selected;
      }
      loadProfileChoices();
      const take = document.createElement('select');
      const takeField = labelled(t('referenceTake'), take);
      takeField.hidden = true;
      const takePreview = document.createElement('audio');
      takePreview.preload = 'none';
      takePreview.hidden = true;
      const previewTake = document.createElement('button');
      previewTake.type = 'button';
      previewTake.className = 'text-button';
      previewTake.hidden = true;
      const previewError = document.createElement('p');
      previewError.className = 'form-status error';
      previewError.setAttribute('role', 'status');
      previewError.hidden = true;
      const paintTakePreview = () => {
        const playing = !takePreview.paused;
        previewTake.textContent = t(playing ? 'mask.pause' : 'split.listenReference');
        previewTake.setAttribute('aria-pressed', String(playing));
      };
      const changeTake = () => {
        takePreview.pause();
        takePreview.removeAttribute('src');
        takePreview.load();
        previewError.hidden = true;
        previewTake.hidden = !catalog?.voice_audition_available || !usesVoice({ profile }) || !take.value;
        paintTakePreview();
      };
      for (const event of ['play', 'pause', 'ended']) takePreview.addEventListener(event, paintTakePreview);
      take.addEventListener('change', changeTake);
      previewTake.addEventListener('click', () => {
        if (!takePreview.paused) {
          takePreview.pause();
          return;
        }
        previewError.hidden = true;
        const path = '/api/akustia/profiles/' + encodeURIComponent(profile.value) + '/samples/' + encodeURIComponent(take.value);
        if (takePreview.getAttribute('src') !== path) takePreview.src = path;
        void takePreview.play().catch(error => {
          if (error.name === 'AbortError' || !dialog.open || takePreview.getAttribute('src') !== path) return;
          previewError.textContent = t('results.playError');
          previewError.hidden = false;
        });
      });
      function loadTakes(previousTakeId) {
        const samples = profiles.find(item => item.id === profile.value)?.samples ?? [];
        const suggested = preferredReference(samples, sourceLanguage, catalog?.max_voice_reference_duration)?.id;
        take.replaceChildren(...samples.map(item => {
          const code = languageOf(item.language);
          const details = [item.label || t('recordedTake'), item.duration > 0 ? seconds.format(item.duration) : '',
            LANGUAGES[code] || code, item.id === suggested ? t('suggestedReference') : ''].filter(Boolean);
          return new Option(details.join(' · '), item.id);
        }));
        takeField.hidden = !samples.length;
        take.value = samples.find(item => item.id === previousTakeId)?.id || suggested || '';
        changeTake();
        updatePlayer();
        update();
      }
      profile.addEventListener('change', () => {
        previewOriginal = false;
        updatePitchOptions();
        loadTakes(profile.value === findPreviousProfile()?.id ? findPreviousTake()?.id : undefined);
      });
      group.append(labelled(t(canPitchOnly ? 'split.trackAction' : 'voiceProfile'), profile), takeField);
      const pitch = document.createElement('select');
      pitch.add(new Option(t('split.originalInput'), 'keep'));
      for (const item of saved) {
        const shift = item.pitch_result?.semitones;
        const value = Number.isFinite(shift) ? new Intl.NumberFormat(undefined, { signDisplay: 'exceptZero', maximumFractionDigits: 1 }).format(shift) : '';
        const stamp = new Date(item.created_at);
        const detail = [value && t('pitch.applied', { semitones: value }), Number.isFinite(stamp.getTime()) && stamp.toLocaleString()].filter(Boolean).join(' · ');
        pitch.add(new Option(detail ? t('split.savedPitchDetails', { detail }) : t('pitch.output'), 'saved:' + item.id));
      }
      if (pitchEngineAvailable) {
        for (const key of ['match', 'octave', 'manual']) pitch.add(new Option(t('pitch.' + key), key));
      }
      const initial = preferredSingerPitch(asset.name, saved, previous, preferredAdjustment);
      if ([...pitch.options].some(option => option.value === initial.mode)) pitch.value = initial.mode;
      const listen = document.createElement('button');
      listen.type = 'button';
      listen.className = 'text-button';
      let previewOriginal = false;
      function updatePlayer() {
        const source = saved.find(item => pitch.value === 'saved:' + item.id);
        const comparison = !profile.value && carry ? sourceUrl(base.id, renderedName) :
          source ? sourceUrl(source.id, 'pitch-adjusted.wav') : originalUrl;
        const url = previewOriginal ? originalUrl : comparison;
        if (player.getAttribute('src') !== url) {
          player.pause();
          player.src = url;
        }
        listen.hidden = comparison === originalUrl;
        listen.textContent = t(previewOriginal ?
          (!profile.value && carry ? 'split.listenRendered' : 'split.listenAdjusted') : 'split.listenOriginal');
      }
      updatePlayer();
      listen.addEventListener('click', () => {
        const playing = !player.paused;
        previewOriginal = !previewOriginal;
        updatePlayer();
        if (playing) void player.play().catch(() => {});
      });
      pitch.addEventListener('change', () => {
        previewOriginal = false;
        updatePlayer();
      });
      const semitones = document.createElement('input');
      Object.assign(semitones, { type: 'number', min: '-12', max: '12', step: 'any',
        value: String(initial.semitones), required: true });
      const semitoneField = labelled(t('pitch.semitones'), semitones);
      const pitchField = document.createElement('details');
      pitchField.className = 'advanced';
      const summary = document.createElement('summary');
      summary.textContent = t('split.pitchBeforeSwap');
      pitchField.open = initial.mode.startsWith('saved:');
      const help = document.createElement('p');
      help.className = 'input-note';
      help.textContent = t('pitch.keyHelp');
      pitchField.append(summary, labelled(t('pitch.mode'), pitch), semitoneField, help);
      function updatePitchOptions() {
        const pitchOnly = profile.value === PITCH_ONLY;
        for (const option of pitch.options) {
          if (!['keep', 'match', 'octave'].includes(option.value)) continue;
          option.hidden = option.disabled = pitchOnly;
        }
        if (pitchOnly && !pitch.value.startsWith('saved:') && pitch.value !== 'manual') {
          pitch.value = initial.mode.startsWith('saved:') ? initial.mode :
            pitchEngineAvailable ? 'manual' : 'saved:' + saved[0].id;
        } else if (!pitchOnly && !pitch.value) {
          pitch.value = 'keep';
        }
        if (pitchOnly) pitchField.open = true;
        summary.textContent = t(pitchOnly ? 'pitch.engine' : 'split.pitchBeforeSwap');
        help.textContent = t(pitchOnly ? 'split.pitchOnlyHelp' : 'pitch.keyHelp');
      }
      const editPitch = document.createElement('button');
      editPitch.type = 'button';
      editPitch.className = 'text-button';
      editPitch.textContent = t('split.editPitch');
      const canEditRenderedPitch = () => Boolean((saved.length || pitchEngineAvailable) &&
        (findPreviousTake() || canPitchOnly && previous && !previous.voice_reference));
      editPitch.addEventListener('click', () => {
        const previousTake = findPreviousTake();
        profile.value = previousTake ? findPreviousProfile().id : PITCH_ONLY;
        if (initial.mode !== 'keep' && [...pitch.options].some(option => option.value === initial.mode)) {
          pitch.value = initial.mode;
          semitones.value = initial.semitones;
        } else {
          pitch.value = pitchEngineAvailable ? 'manual' : 'keep';
          semitones.value = 0;
        }
        pitchField.open = true;
        previewOriginal = false;
        updatePitchOptions();
        loadTakes(previousTake?.id);
        (pitch.value === 'manual' ? semitones : pitch).focus();
      });
      section.append(title);
      if (shared) {
        const description = document.createElement('p');
        description.className = 'input-note';
        description.textContent = t('split.sharedHelp');
        section.append(description);
      }
      appendRoutingNotes(section, job.singer_analysis, asset.name);
      section.append(group);
      section.append(previewTake, previewError, takePreview);
      section.append(editPitch);
      if (saved.length || pitchEngineAvailable) section.append(pitchField);
      section.append(player, listen);
      fields.append(section);
      rows.push({ singer: asset.name, profile, take, pitch, semitones, pitchField, semitoneField, editPitch,
        get canEditRenderedPitch() { return canEditRenderedPitch(); },
        refreshProfiles(next) {
          const selection = profile.value;
          const recording = take.value;
          profiles = next;
          loadProfileChoices(selection);
          updatePitchOptions();
          loadTakes(recording);
        } });
      if (canPitchOnly && !findPreviousTake() && preferredAdjustment && pitch.value === 'saved:' + preferredAdjustment) {
        profile.value = PITCH_ONLY;
        updatePitchOptions();
        updatePlayer();
      }
    }
    update();
    mixBaseline = JSON.stringify(mix.read());
    update();
    dialog.showModal();
    const focused = rows.find(row => row.singer === focusStem);
    if (focused) (focused.canEditRenderedPitch && !focused.profile.value ? focused.editPitch : focused.profile).focus();
  };
}
