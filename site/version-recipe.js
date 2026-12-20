import { getLanguage, t } from './locale.js';
import { masteringPresets, restorationOptions } from './workflows.js';

const youtubeHosts = new Set(['youtube.com', 'www.youtube.com', 'm.youtube.com', 'youtu.be']);
const savedVocals = new Set(['dry-vocals.wav', 'vocal-stage-converted.flac', 'vocals.wav']);
const videoPositions = { 'bottom-left': 'bottomLeft', 'bottom-right': 'bottomRight', 'top-left': 'topLeft', 'top-right': 'topRight' };
const videoMotion = { none: 'still', 'ken-burns': 'zoom', pan: 'pan', float: 'float', bounce: 'bounce',
  'audio-reactive': 'audioPulse' };
const videoVisualizers = { waveform: 'visualizerWaveform', bars: 'visualizerBars', circle: 'visualizerCircle' };
const videoPalettes = {
  ice: 'paletteIce', sunset: 'paletteSunset', mint: 'paletteMint', white: 'paletteWhite',
  spectrum: 'paletteSpectrum', aurora: 'paletteAurora', ember: 'paletteEmber',
};
const vocalSteps = [
  ['echo', 'vocalStages.echo'], ['high_pass', 'vocalStages.highPass'], ['dereverb', 'vocalStages.dereverb'],
  ['denoise', 'vocalStages.denoise'], ['low_pass', 'vocalStages.lowPass'], ['restore', 'vocalStages.restore'],
];
const transformKinds = ['cover', 'repaint', 'mashup', 'vocal2bgm'];

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text) item.textContent = text;
  if (className) item.className = className;
  return item;
}

const basename = value => typeof value === 'string' ? value.split(/[\\/]/).at(-1) : '';
const number = (value, options) => Number.isFinite(value) ?
  new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 2, ...options }).format(value) : '';
const quantity = (value, unit, signed = false) => Number.isFinite(value) ?
  number(value, { signDisplay: signed ? 'exceptZero' : 'auto' }) + ' ' + unit : '';
const toggle = value => typeof value === 'boolean' ? t(value ? 'results.enabled' : 'results.disabled') : '';
const preference = value => value === 'automatic' ? t('automatic') : t('vocalProcessing.manual');
const joined = (...values) => values.filter(Boolean).join(' · ');
const preset = (value, values, prefix) => values.includes(value) ? t(prefix + value) : '';

function language(value) {
  if (value === 'auto') return t('automatic');
  if (typeof value !== 'string' || !value.trim()) return '';
  try { return new Intl.DisplayNames([getLanguage()], { type: 'language' }).of(value.replaceAll('_', '-')); }
  catch { return ''; }
}

function time(value) {
  const milliseconds = Math.round(value * 1000);
  const whole = Math.floor(milliseconds / 1000);
  const hours = Math.floor(whole / 3600);
  const mins = Math.floor(whole / 60) % 60;
  const secs = whole % 60;
  const fraction = milliseconds % 1000;
  return (hours ? hours + ':' + String(mins).padStart(2, '0') : mins) + ':' + String(secs).padStart(2, '0') +
    (fraction ? '.' + String(fraction).padStart(3, '0').replace(/0+$/, '') : '');
}

function excerpt(selection) {
  const { start, end } = selection || {};
  if (Number.isFinite(start)) return Number.isFinite(end) ? `${time(start)} – ${time(end)}` : t('recipe.excerptFrom', { start: time(start) });
  return Number.isFinite(end) ? t('recipe.excerptTo', { end: time(end) }) : '';
}

function youtubeLink(value, text) {
  try {
    const url = new URL(value);
    if (url.protocol === 'https:' && youtubeHosts.has(url.hostname) && !url.username && !url.password && !url.port) {
      const link = node('a', text);
      link.href = url;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      return link;
    }
  } catch { /* Older jobs may only have an incomplete source address. */ }
  return text;
}

function pitchLabel(pitch) {
  const { mode, semitones } = pitch || {};
  if (mode === 'manual' && semitones === 0) return t('pitch.keep');
  if (mode === 'manual') return quantity(semitones, t('mix.semitones'), true);
  return preset(mode, ['match', 'octave'], 'pitch.');
}

export function versionRecipe(job, jobs, seen = new Set()) {
  if (!job || seen.has(job.id)) return {};
  const written = job.transform_details?.generated_lyrics;
  if (job.render_details) {
    const { source } = job.render_details;
    return written && source?.type === 'generated' && !source.instrumental && !source.lyrics
      ? { ...job.render_details, source: { ...source, lyrics: written } } : job.render_details;
  }
  seen.add(job.id);
  const assignment = job.assignment || {};
  const input = assignment.source_job ? { job_id: assignment.source_job, stem: assignment.stem } : null;
  const parent = input && versionRecipe(jobs.find(item => item.id === input.job_id), jobs, seen);
  const file = job.kind !== 'pitch' && assignment.source;
  const youtube = file?.youtube;
  const ownSource = youtube ? { type: 'youtube', youtube: typeof youtube === 'string' ? { url: youtube } : youtube } :
    file ? { type: 'file', ...file } :
      (assignment.prompt || assignment.lyrics) ? { type: 'generated',
        ...Object.fromEntries(['prompt', 'lyrics', 'language', 'duration', 'seed', 'instrumental']
          .filter(key => key in assignment).map(key => [key, assignment[key]])) } : null;
  if (written && ownSource?.type === 'generated' && !ownSource.instrumental && !ownSource.lyrics) ownSource.lyrics = written;
  let voices = [];
  if (assignment.voice_reference) voices.push({
    mode: job.kind === 'pitch' ? 'reference' : 'replaced', reference: assignment.voice_reference,
  });
  if (Array.isArray(assignment.assignments)) {
    voices.push(...assignment.assignments.map(row => ({
      stem: row.stem, mode: row.pitch_only ? 'pitch' : 'replaced', reference: row.voice_reference,
      pitch: row.pitch, pitch_job_id: row.pitch_job_id,
      label: assignment.mask_tracks?.[row.stem],
    })));
  }
  if (job.kind === 'split-replace' && Array.isArray(assignment.reused_stems)) {
    const old = versionRecipe(jobs.find(item => item.id === assignment.base_version_id), jobs, seen);
    for (const stem of assignment.reused_stems) {
      if (!voices.some(voice => voice.stem === stem)) voices.push({
        ...old.voices?.find(voice => voice.stem === stem), stem, mode: 'reused',
        label: assignment.mask_tracks?.[stem],
      });
    }
  }
  if (Array.isArray(assignment.kept_stems)) {
    for (const stem of assignment.kept_stems) {
      if (!voices.some(voice => voice.stem === stem)) {
        voices.push({ stem, mode: 'original', label: assignment.mask_tracks?.[stem] });
      }
    }
  }
  const reusedMix = job.kind === 'remix' && savedVocals.has(input?.stem);
  if (reusedMix) voices = (parent?.voices || []).map(voice => ['replaced', 'reused'].includes(voice.mode)
    ? { ...voice, mode: 'reused' } : voice);
  if (!voices.length && assignment.voice === 'designed' && !assignment.instrumental && !assignment.replacement) {
    voices.push({ mode: 'designed' });
  }
  const processing = { ...(reusedMix ? parent?.processing : {}) };
  for (const key of ['vocal_stages', 'vocal_restoration', 'vocal_processing', 'singer_split', 'pre_swap_pitch',
    'mix_settings', 'mastering', 'accent_conversion', 'video_options', 'device', 'rerun_from']) {
    const value = job[key] ?? assignment[key];
    if (value != null) processing[key] = value;
  }
  if (job.kind === 'pitch') {
    processing.pitch = assignment.settings;
    processing.pitch_reference = assignment.source;
  }
  if (job.rerun_from === 'restoration' || job.rerun_from === 'analysis') processing.singer_split ??= assignment.options;
  return { source: ownSource || parent?.source, input, replacement: assignment.replacement, voices, processing };
}

function rows(target, fields) {
  const values = fields.filter(([, value]) => value !== '' && value != null);
  if (!values.length) return false;
  const list = node('dl', '', 'recipe-rows');
  for (const [label, value] of values) {
    const definition = node('dd');
    definition.append(value);
    list.append(node('dt', t(label)), definition);
  }
  target.append(list);
  return true;
}

function group(target, title, fields) {
  const section = node('section', '', 'recipe-group');
  if (rows(section, fields)) {
    section.prepend(node('h4', t(title)));
    target.append(section);
  }
}

function displaySource(target, recipe, inputLabel, openInput, artifactLabel) {
  const source = recipe.source || {};
  const yt = source.youtube || {};
  const generated = source.type === 'generated';
  const type = source.type === 'file' ? t('recipe.file') : generated ? t('recipe.generated') : '';
  const title = source.type === 'youtube' ? youtubeLink(yt.url, yt.title || 'YouTube') :
    joined(basename(source.file_name), type && !source.file_name ? type : '');
  if (title) {
    const line = node('p', '', 'recipe-lead');
    line.append(title);
    target.append(line);
  }
  rows(target, [
    ['recipe.excerpt', excerpt(yt)],
    ['length', quantity(yt.duration ?? source.duration, t('secondsShort'))],
    ['assignment.language', language(source.language)],
    ['recipe.input', joined(inputLabel, recipe.input?.stem && artifactLabel(recipe.input.stem))],
  ]);
  if (Array.isArray(source.tracks) && source.tracks.length) {
    const references = node('ul', '', 'recipe-voices');
    for (const [index, track] of source.tracks.entries()) {
      const item = node('li', '', 'recipe-voice');
      const origin = track.origin?.kind === 'youtube' ? track.origin : null;
      const heading = node('strong', '');
      const label = origin?.title || basename(track.file_name || track.name) || t('transform.reference', { number: index + 1 });
      heading.append(origin ? youtubeLink(origin.url, label) : label);
      item.append(heading);
      rows(item, [
        ['recipe.excerpt', excerpt(origin)],
        ['length', quantity(track.duration, t('secondsShort'))],
        ['transform.weight', number(Number.isFinite(track.weight) && track.weight <= 1 ? track.weight * 100 : track.weight)],
        ['transform.sourceBpm', number(track.bpm)],
        ['transform.key', track.keyscale],
        ['transform.offset', quantity(track.offset, t('secondsShort'), true)],
      ]);
      references.append(item);
    }
    target.append(references);
  } else if (!title && !inputLabel && !recipe.input?.stem) {
    target.append(node('p', t('recipe.sourceUnavailable'), 'input-note'));
  }
  if (openInput) {
    const control = node('button', t('recipe.openInput'), 'text-button recipe-open-input');
    control.type = 'button';
    control.addEventListener('click', openInput);
    target.append(control);
  }
  if ((generated || source.type === 'audio_transform') && (source.prompt || source.lyrics || Number.isFinite(source.seed))) {
    const generation = node('details', '', 'recipe-generation');
    generation.append(node('summary', t('recipe.audioGeneration')));
    rows(generation, [['assignment.prompt', source.prompt], ['lyrics', source.lyrics], ['assignment.seed', number(source.seed, { useGrouping: false })]]);
    target.append(generation);
  }
}

function levels(vocal) {
  return [
    ['vocalProcessing.autoGain', joined(toggle(vocal.auto_gain), vocal.auto_gain && vocal.auto_gain_mode && preference(vocal.auto_gain_mode))],
    ['vocalProcessing.loudness', vocal.auto_gain && vocal.auto_gain_mode !== 'automatic' ? quantity(vocal.auto_gain_lufs, 'LUFS') : ''],
    ['vocalProcessing.rider', joined(toggle(vocal.gain_rider), vocal.gain_rider && vocal.gain_rider_mode && preference(vocal.gain_rider_mode))],
    ['vocalProcessing.riderTarget', vocal.gain_rider && vocal.gain_rider_mode !== 'automatic' ? quantity(vocal.rider_target_dbfs, 'dBFS') : ''],
    ['vocalProcessing.riderRange', vocal.gain_rider && Number.isFinite(vocal.rider_range_db) ? '±' + quantity(vocal.rider_range_db, 'dB') : ''],
    ['vocalProcessing.dynamics', toggle(vocal.dynamics)],
  ];
}

function deviceLabel(value) {
  return ['metal', 'mps'].includes(value) ? t('queue.device.apple') :
    preset(value, ['auto', 'cpu', 'cuda', 'vulkan'], 'queue.device.');
}

function voiceRows(voice, artifactLabel) {
  const { reference, stem, mode, pitch, pitch_job_id: pitchJob } = voice;
  const labels = { replaced: 'recipe.replaced', reused: 'recipe.reused', original: 'recipe.original',
    designed: 'designedVoice', reference: 'pitch.reference', pitch: 'mask.pitchOnly' };
  const modeLabel = t(labels[mode] || 'voiceProfile');
  const row = node('li', '', 'recipe-voice');
  const heading = node('div', '', 'recipe-voice-title');
  heading.append(node('strong', joined(voice.label || (stem && artifactLabel(stem)), reference?.profile_name) || modeLabel));
  if (stem || reference?.profile_name) heading.append(node('span', modeLabel, 'recipe-voice-mode'));
  row.append(heading);
  const origin = reference?.origin;
  const originValue = origin?.kind === 'youtube' ? youtubeLink(origin.url, 'YouTube') :
    preset(origin?.kind, ['media', 'package'], 'recipe.');
  rows(row, [
    ['referenceTake', reference?.recording_label],
    ['assignment.language', language(reference?.language)],
    ['length', quantity(reference?.duration, t('secondsShort'))],
    ['recipe.origin', originValue],
    ['recipe.excerpt', excerpt(origin)],
    ['recipe.emotion', preset(reference?.emotion,
      ['neutral', 'happy', 'sad', 'angry', 'excited', 'calm', 'tender'], 'recipe.emotion.')],
    ['recipe.speechType', preset(reference?.speech_type,
      ['normal', 'whisper', 'shout', 'narration', 'conversation', 'chant'], 'recipe.speech.')],
    ['split.pitchBeforeSwap', pitchLabel(pitch) || (pitchJob ? t('recipe.savedPitch') : '')],
  ]);
  if (!reference?.profile_name && !reference?.recording_label && ['replaced', 'reused', 'reference'].includes(mode)) {
    row.append(node('p', t('recipe.takeUnavailable'), 'input-note'));
  }
  if (mode === 'reused' && voice.processing) {
    const settings = node('details', '', 'recipe-generation');
    settings.append(node('summary', t('recipe.settings')));
    if (rows(settings, [...levels(voice.processing.vocal_processing || {}), ['queue.device', deviceLabel(voice.processing.device)]])) {
      row.append(settings);
    }
  }
  return row;
}

function processingGroup(target, recipe, job) {
  const settings = recipe.processing || {};
  const details = job.transform_details || {};
  const observed = { ...details.engine, ...details };
  const tuning = observed.controls || {};
  const stages = settings.vocal_stages || {};
  const vocal = settings.vocal_processing || {};
  const singers = settings.singer_split || {};
  const mix = settings.mix_settings || {};
  const mastering = mix.mastering ?? settings.mastering ?? job.assignment?.mastering;
  const video = settings.video_options || {};
  const visualizer = Object.hasOwn(videoVisualizers, video.visualizer) && videoVisualizers[video.visualizer];
  const visualizerPalette = Object.hasOwn(videoPalettes, video.visualizer_palette) && videoPalettes[video.visualizer_palette];
  const lyricEffect = video.lyric_effect === 'none' ? 'static' : video.lyric_effect;
  const restoration = restorationOptions[settings.vocal_restoration]?.label;
  const startStep = settings.rerun_from === 'pre_swap_pitch' ? t('recipe.fromPitch') :
    settings.rerun_from === 'restoration' ? t('split.restoreAndAnalyze') :
    settings.rerun_from === 'analysis' ? t('split.analysisOnly') :
    job.kind === 'remix' ? t('recipe.mixOnly') : '';
  const checkpointKey = 'results.checkpoint.' + settings.resume_stage;
  const checkpoint = settings.resume_stage ? t(checkpointKey) : '';
  group(target, 'recipe.settings', [
    ['split.rerunStep', startStep],
    ['queue.device', deviceLabel(settings.device)],
    ['recipe.checkpoint', checkpoint !== checkpointKey ? checkpoint : ''],
  ]);
  if (observed.profile) {
    group(target, 'transform.musicProfile', [
      ['transform.musicProfile', preset(observed.profile, ['compact', 'base', 'xl-base', 'xl-sft', 'legacy-base'], 'transform.profile.')],
      ['transform.device', observed.actual_device || deviceLabel(observed.device)],
      ['transform.steps', number(observed.effective_steps ?? observed.steps)],
      ['conditioning.guidance', number(observed.effective_guidance ?? observed.guidance_scale)],
      ['transform.solver', ({ euler: 'Euler', heun: 'Heun', dpm3m: 'DPM++ 3M' })[observed.solver]],
      ['transform.method', ({ ode: 'ODE', sde: 'SDE' })[tuning.infer_method]],
      ['transform.shift', number(tuning.shift)],
      ['transform.detail', toggle(tuning.dcw_enabled)],
      ['transform.adaptive', observed.guidance_scale > 1 && toggle(tuning.use_adg)],
      ['transform.guideStart', tuning.cfg_interval_start > 0 && number(tuning.cfg_interval_start)],
      ['transform.guideEnd', tuning.cfg_interval_end < 1 && number(tuning.cfg_interval_end)],
      ['transform.variation', number(tuning.retake_variance)],
    ]);
  }
  if (transformKinds.includes(job.kind)) {
    const mode = settings.output_mode === 'backing' ? 'backing' : settings.output_mode === 'mix' ? 'mix' : '';
    const nativeArrangement = observed.method === 'complete' || settings.accompaniment_mode === 'complete';
    const instruments = observed.accompaniment_tracks || settings.accompaniment_tracks;
    const instrumentList = Array.isArray(instruments) && instruments.map(name => t('transform.instrument.' + name)).join(' · ');
    group(target, 'transform.' + job.kind, [
      ['transform.accompanimentMode', job.kind === 'vocal2bgm' && t(nativeArrangement ? 'transform.completeMode' : 'transform.guideMode')],
      ['transform.backingCleanup', typeof settings.backing_cleanup_applied === 'boolean' &&
        toggle(settings.backing_cleanup_applied)],
      ['transform.coverMode', settings.cover_mode && t(settings.cover_mode === 'preserve' ? 'transform.preserve' : 'transform.restyle')],
      ['transform.flow', toggle(tuning.flow_edit_morph)],
      ['transform.morphStart', number(tuning.flow_edit_n_min)],
      ['transform.morphEnd', number(tuning.flow_edit_n_max)],
      ['transform.passes', number(tuning.flow_edit_n_avg)],
      ['transform.initialMatch', !tuning.flow_edit_morph && number(tuning.cover_noise_strength)],
      ['transform.strength.' + job.kind, !nativeArrangement && !tuning.flow_edit_morph ?
        number(observed.effective_source_strength ?? settings.strength, { style: 'percent' }) : ''],
      ['transform.instruments', instrumentList && settings.accompaniment_tracks_source === 'automatic'
        ? t('automatic') + ' · ' + instrumentList : instrumentList],
      ['transform.bpm', number(settings.bpm)],
      ['transform.key', settings.keyscale],
      ['transform.meter', settings.timesignature ? (Number(settings.timesignature) === 6 ? '6/8' : settings.timesignature + '/4') : ''],
      ['transform.steps', !observed.profile && number(settings.steps)],
      ['transform.range', Number.isFinite(settings.start_time) ? excerpt({ start: settings.start_time, end: settings.end_time }) : ''],
      ['transform.crossfade', quantity(settings.crossfade, t('secondsShort'))],
      ['transform.context', quantity(settings.context, t('secondsShort'))],
      ['transform.instrumental', toggle(settings.instrumental)],
      ['transform.normalize', toggle(settings.normalize_inputs)],
      ['transform.autoAlign', toggle(settings.auto_align)],
      ['transform.extract', toggle(settings.extract_vocals)],
      ['transform.timing', settings.timing_cues],
      ['transform.output', mode && t('transform.' + mode)],
      ['transform.vocalGain', mode === 'mix' ? quantity(settings.vocal_gain, 'dB', true) : ''],
      ['transform.backingGain', mode === 'mix' ? quantity(settings.backing_gain, 'dB', true) : ''],
    ]);
  }
  if (observed.clocks) {
    const clock = observed.clocks;
    group(target, 'transform.timeline', [
      ['transform.sourceLength', quantity(clock.source_seconds, t('secondsShort'))],
      ['transform.windowLength', quantity(clock.inference_seconds, t('secondsShort'))],
      ['transform.duration', quantity(clock.output_seconds, t('secondsShort'))],
      ['transform.paddingLength', clock.padded_seconds > 0 && quantity(clock.padded_seconds, t('secondsShort'))],
      ['transform.croppedLength', clock.cropped_seconds > 0 && quantity(clock.cropped_seconds, t('secondsShort'))],
      ['transform.lastSignal', Number.isFinite(clock.last_signal_seconds) ? time(clock.last_signal_seconds) : ''],
      ['transform.deliveryCheck', clock.trim_in_active_audio === true && t('transform.activeTrim')],
    ]);
  }
  if (Array.isArray(observed.reference_alignment)) {
    group(target, 'transform.referenceAlignment', observed.reference_alignment.map(item => ['transform.source',
      joined(String(item.reference), quantity(item.source_bpm, 'BPM'), item.source_key,
        quantity(item.tempo_ratio, '×'), quantity(item.pitch_semitones, t('mix.semitones'), true),
        quantity(item.offset_seconds, t('secondsShort'), true), quantity(item.applied_gain_db, 'dB', true))]));
  }
  const quality = observed.accompaniment_quality;
  if (quality) {
    group(target, 'transform.backingChecks', [
      ['transform.duration', quality.duration_matches === true && t('transform.timelineMatch')],
      ['transform.guideTempo', quantity(quality.reference_bpm, 'BPM')],
      ['transform.estimatedTempo', quantity(quality.backing_bpm_estimate, 'BPM') || t('transform.inconclusive')],
      ['transform.estimatedKey', quality.backing_key_estimate || t('transform.inconclusive')],
      ['transform.removedVocals', quantity(quality.removed_vocal_energy_db, 'dB', true)],
      ['transform.guideRetention', quantity(quality.retained_guide_db, 'dB', true)],
      ['transform.listeningCheck', t('transform.backingCheckHelp')],
      ...(Array.isArray(quality.sections) ? quality.sections.map(section => ['transform.sectionCheck', joined(
        excerpt(section), quantity(section.backing_bpm, 'BPM'), section.backing_key,
        Number.isFinite(section.beat_offset_ms) && t('transform.beatOffset', { offset: quantity(section.beat_offset_ms, 'ms', true) }),
      )]) : []),
    ]);
  }
  group(target, 'vocalStages.title', [
    ...vocalSteps.map(([field, label]) => [label, toggle(stages[field])]),
    ['restoration.label', restoration && stages.restore !== false ? t(restoration) : ''],
    ['vocalStages.guideStart', quantity(observed.guide_window?.start_seconds, t('secondsShort'))],
    ['vocalStages.voicedDuration', quantity(observed.guide_window?.voiced_seconds, t('secondsShort'))],
    ['vocalStages.wordsCheck', observed.accent_check && (observed.accent_check.status === 'matched'
      ? new Intl.NumberFormat(getLanguage(), { style: 'percent' }).format(observed.accent_check.word_retention)
      : t('vocalStages.wordsReview'))],
  ]);
  group(target, 'vocalProcessing.label', [
    ...levels(vocal),
    ['mix.preSwapPitch', Number.isFinite(settings.pre_swap_pitch) ? pitchLabel({ mode: 'manual', semitones: settings.pre_swap_pitch }) : ''],
    ['accentOption', settings.accent_conversion ? t('results.enabled') : ''],
  ]);
  group(target, 'conditioning.conversion', [
    ['transform.steps', number(job.assignment?.conversion_steps)],
    ['conditioning.voiceInfluence', number(job.assignment?.conversion_guidance)],
  ]);
  group(target, 'queue.job.split', [
    ['split.count', singers.singers === 0 ? t('split.auto') : number(singers.singers)],
    ['split.isolated', toggle(singers.isolated)],
    ['split.grouping', preset(singers.clustering, ['adaptive', 'hierarchical'], 'split.')],
    ['split.scan', preset(({ 0.1: 'detailed', 0.25: 'balanced', 0.5: 'fast' })[singers.step], ['detailed', 'balanced', 'fast'], 'split.')],
    ['split.smooth', toggle(singers.smooth)],
    ['split.minTurn', number(singers.min_turn)],
  ]);
  const pitchCheck = job.pitch_result?.pitch_check;
  if (settings.pitch || pitchCheck) group(target, 'pitch.title', [
    ['pitch.mode', pitchLabel(settings.pitch)],
    ['pitch.reference', basename(settings.pitch_reference?.file_name)],
    ['length', quantity(settings.pitch_reference?.duration, t('secondsShort'))],
    ['pitch.measured', pitchCheck?.status === 'inconclusive' ? t('pitch.reviewNeeded') :
      [Number.isFinite(pitchCheck?.semitones) && t('pitch.applied', { semitones: number(pitchCheck.semitones) }),
        pitchCheck?.status === 'review' && t('pitch.reviewNeeded')].filter(Boolean).join(' ')],
  ]);
  group(target, 'mix.title', [
    ['vocalLevel', quantity(mix.vocal_gain_db, 'dB', true)],
    ['backingLevel', quantity(mix.backing_gain_db, 'dB', true)],
    ['mix.dynamics', preset(mix.vocal_eq_compression, ['subtle', 'light', 'aggressive'], 'mix.')],
    ['mix.reverb', preset(mix.vocal_reverb, ['subtle', 'light', 'spacy'], 'mix.')],
    ['mix.pitch', Number.isFinite(mix.mix_pitch) ? pitchLabel({ mode: 'manual', semitones: mix.mix_pitch }) : ''],
    ['mix.mastering', Object.hasOwn(masteringPresets, mastering) ? t(masteringPresets[mastering]) : ''],
  ]);
  group(target, 'video.title', [
    ['video.layout', preset(video.mode, ['cards', 'artwork'], 'video.')],
    ['video.position', video.mode === 'artwork' && videoPositions[video.position] ? t('video.' + videoPositions[video.position]) : ''],
    ['video.aspect', preset(video.aspect, ['landscape', 'portrait', 'square'], 'video.')],
    ['video.cropFrame', video.crop && [video.crop.width, video.crop.height].every(Number.isFinite) ?
      [video.crop.width, video.crop.height].map(value => quantity(value * 100, '%')).join(' × ') : ''],
    ['video.trimTime', video.trim && [video.trim.start, video.trim.end].every(Number.isFinite) ?
      excerpt(video.trim) : ''],
    ['video.motion', Object.hasOwn(videoMotion, video.motion) ? t('video.' + videoMotion[video.motion]) : ''],
    ['video.speed', ['ken-burns', 'pan', 'float', 'bounce'].includes(video.motion) ?
      preset(video.motion_speed, ['slow', 'normal', 'fast'], 'video.') : ''],
    ['video.pulseStrength', video.motion === 'audio-reactive' ? quantity(video.audio_motion_strength, '%') : ''],
    ['video.imageSize', video.motion === 'bounce' ? quantity(video.bounce_size, '%') : ''],
    ['video.background', /^#[0-9a-f]{6}$/i.test(video.background || '') ? video.background : ''],
    ['video.transition', preset(video.transition === 'dip-black' ? 'dipBlack' : video.transition,
      ['cut', 'dissolve', 'wipe', 'slide', 'iris', 'dipBlack', 'push', 'pixelate'], 'video.')],
    ['video.visualizerStyle', visualizer ? t('video.' + visualizer) : ''],
    ['video.visualizerPalette', visualizer && visualizerPalette ? t('video.' + visualizerPalette) : ''],
    ['video.visualizerPosition', visualizer ? preset(video.visualizer_position, ['lower', 'middle', 'upper'], 'lyricVideo.') : ''],
    ['video.visualizerSolid', video.background_only ? t('results.enabled') : ''],
    ['lyricVideo.lines', number(video.lyric_lines)],
    ['lyricVideo.effect', preset(lyricEffect, ['karaoke', 'highlight', 'fade', 'typewriter', 'static'], 'lyricVideo.')],
    ['lyricVideo.marker', video.custom_lyric_marker ? t('results.enabled') : ''],
    ['recipe.imageOrder', Array.isArray(video.image_names) ? video.image_names.map(basename).filter(Boolean).join('\n') : ''],
  ]);
}

function conditioningGroup(target, job) {
  const assignment = job.assignment ?? {};
  const receipt = assignment.conditioning_receipt;
  if (!receipt) return;
  const musical = receipt.musical || receipt.metadata || {};
  const inference = receipt.inference || {};
  const original = receipt.original || {};
  const revised = receipt.rewritten || receipt;
  const time = String(musical.time_signature || '');
  const meter = time && (time.includes('/') ? time : Number(time) === 6 ? '6/8' : time + '/4');
  const provenance = receipt.provenance?.musical || receipt.provenance || {};
  const from = (key, value) => value && joined(value, ['manual', 'reference', 'rewrite', 'default', 'lyrics'].includes(provenance[key]) &&
    t('conditioning.source.' + provenance[key]));
  group(target, 'conditioning.rewrite', [
    ['conditioning.before', original.prompt], ['conditioning.after', revised.caption === original.prompt ? '' : revised.caption],
    ['transform.bpm', from('bpm', number(musical.bpm))], ['transform.key', from('key_scale', musical.key_scale)],
    ['transform.meter', from('time_signature', meter)], ['length', from('duration_seconds', quantity(musical.duration_seconds, t('secondsShort')))],
    ['vocalLanguage', from('language', language(musical.language))], ['conditioning.sections', from('sections', musical.sections?.join(' · '))],
    ['seed', number(inference.seed)],
    ['transform.steps', number(inference.steps)], ['conditioning.guidance', number(inference.guidance_scale)],
    ['conditioning.styleStrength', number(inference.strengths?.style_reference, { style: 'percent' })],
    ['conditioning.syncLyrics', assignment.lrc_granularity ? t(assignment.lrc_granularity === 'word_level' ? 'conditioning.wordLrc' : 'conditioning.lineLrc') : ''],
  ]);
  const sources = assignment.style_references || assignment.sources || [];
  if (sources.length) group(target, 'transform.source', sources.map((source, index) => [
    t('transform.reference', { number: index + 1 }), joined(basename(source.file_name),
      source.role && t('conditioning.role.' + source.role),
      excerpt({ start: source.start_time, end: source.end_time }),
      Number.isFinite(source.weight) ? number(source.weight > 1 ? source.weight / 100 : source.weight, { style: 'percent' }) : ''),
  ]));
}

export function renderVersionRecipe(target, ending, recipe, artifactLabel, inputLabel, openInput, job) {
  const source = node('section', '', 'recipe-group');
  const voiceCard = node('section', '', 'recipe-group');
  source.append(node('h4', t('recipe.source')));
  displaySource(source, recipe, inputLabel, openInput, artifactLabel);
  voiceCard.append(node('h4', t('recipe.voices')));
  const voiceList = node('ul', '', 'recipe-voices');
  for (const voice of recipe.voices || []) voiceList.append(voiceRows(voice, artifactLabel));
  if (voiceList.childElementCount) voiceCard.append(voiceList);
  else if (recipe.replacement) {
    voiceCard.append(node('p', t('newVocalFile'), 'recipe-lead'));
    rows(voiceCard, [[
      'assignment.file_name', basename(recipe.replacement.file_name),
    ], ['length', quantity(recipe.replacement.duration, t('secondsShort'))]]);
  } else {
    const label = recipe.source?.instrumental === true || recipe.processing?.instrumental === true ||
      recipe.processing?.output_mode === 'backing' || recipe.input?.stem === 'backing.wav' ? 'instrumental' :
      job.kind === 'split' || job.kind === 'video' || job.kind === 'repaint' ? 'recipe.originalAudio' : 'recipe.takeUnavailable';
    voiceCard.append(node('p', t(label), 'input-note'));
  }
  target.replaceChildren(source, voiceCard);
  ending.replaceChildren();
  processingGroup(ending, recipe, job);
  conditioningGroup(ending, job);
  const quality = job.audio_quality || {};
  group(ending, 'resultsWorkspace.soundStats', [
    ['resultsWorkspace.loudness', quantity(quality.lufs, 'LUFS')],
    ['resultsWorkspace.truePeak', quantity(quality.true_peak_dbtp, 'dBTP')],
    ['resultsWorkspace.stereoRatio', quantity(quality.stereo_ratio_db, 'dB')],
    ['resultsWorkspace.peakTrim', quantity(quality.peak_trim_db, 'dB')],
    ...['mix.wav', 'vocals.wav', 'backing.wav'].flatMap(name => {
      const info = job.artifacts?.find(asset => asset.name === name)?.audio_format;
      if (typeof info?.encoding !== 'string') return [];
      return [[artifactLabel(name), joined(info.encoding.replace('_', ' '),
        quantity(info.sample_rate / 1000, 'kHz'))]];
    }),
  ]);
}
