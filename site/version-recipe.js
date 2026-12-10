import { getLanguage, t } from './locale.js';
import { restorationOptions } from './workflows.js';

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
  ['high_pass', 'vocalStages.highPass'], ['dereverb', 'vocalStages.dereverb'],
  ['denoise', 'vocalStages.denoise'], ['low_pass', 'vocalStages.lowPass'], ['restore', 'vocalStages.restore'],
];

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
  if (job.render_details) return job.render_details;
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
  let voices = [];
  if (assignment.voice_reference) voices.push({
    mode: job.kind === 'pitch' ? 'reference' : 'replaced', reference: assignment.voice_reference,
  });
  if (Array.isArray(assignment.assignments)) {
    voices.push(...assignment.assignments.map(row => ({
      stem: row.stem, mode: 'replaced', reference: row.voice_reference, pitch: row.pitch, pitch_job_id: row.pitch_job_id,
    })));
  }
  if (job.kind === 'split-replace' && Array.isArray(assignment.reused_stems)) {
    const old = versionRecipe(jobs.find(item => item.id === assignment.base_version_id), jobs, seen);
    for (const stem of assignment.reused_stems) {
      if (!voices.some(voice => voice.stem === stem)) voices.push({
        ...old.voices?.find(voice => voice.stem === stem), stem, mode: 'reused',
      });
    }
  }
  if (Array.isArray(assignment.kept_stems)) {
    for (const stem of assignment.kept_stems) {
      if (!voices.some(voice => voice.stem === stem)) voices.push({ stem, mode: 'original' });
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
    'mix_settings', 'accent_conversion', 'video_options', 'device', 'rerun_from']) {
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
  if (!title && !inputLabel && !recipe.input?.stem) target.append(node('p', t('recipe.sourceUnavailable'), 'input-note'));
  if (openInput) {
    const control = node('button', t('recipe.openInput'), 'text-button recipe-open-input');
    control.type = 'button';
    control.addEventListener('click', openInput);
    target.append(control);
  }
  if (generated && (source.prompt || source.lyrics || Number.isFinite(source.seed))) {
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
    designed: 'designedVoice', reference: 'pitch.reference' };
  const modeLabel = t(labels[mode] || 'voiceProfile');
  const row = node('li', '', 'recipe-voice');
  const heading = node('div', '', 'recipe-voice-title');
  heading.append(node('strong', joined(stem && artifactLabel(stem), reference?.profile_name) || modeLabel));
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
  const stages = settings.vocal_stages || {};
  const vocal = settings.vocal_processing || {};
  const singers = settings.singer_split || {};
  const mix = settings.mix_settings || {};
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
  group(target, 'vocalStages.title', [
    ...vocalSteps.map(([field, label]) => [label, toggle(stages[field])]),
    ['restoration.label', restoration && stages.restore !== false ? t(restoration) : ''],
  ]);
  group(target, 'vocalProcessing.label', [
    ...levels(vocal),
    ['mix.preSwapPitch', Number.isFinite(settings.pre_swap_pitch) ? pitchLabel({ mode: 'manual', semitones: settings.pre_swap_pitch }) : ''],
    ['accentOption', settings.accent_conversion ? t('results.enabled') : ''],
  ]);
  group(target, 'queue.job.split', [
    ['split.count', singers.singers === 0 ? t('split.auto') : number(singers.singers)],
    ['split.isolated', toggle(singers.isolated)],
    ['split.grouping', preset(singers.clustering, ['adaptive', 'hierarchical'], 'split.')],
    ['split.scan', preset(({ 0.1: 'detailed', 0.25: 'balanced', 0.5: 'fast' })[singers.step], ['detailed', 'balanced', 'fast'], 'split.')],
    ['split.smooth', toggle(singers.smooth)],
    ['split.minTurn', number(singers.min_turn)],
  ]);
  if (settings.pitch) group(target, 'pitch.title', [
    ['pitch.mode', pitchLabel(settings.pitch)],
    ['pitch.reference', basename(settings.pitch_reference?.file_name)],
    ['length', quantity(settings.pitch_reference?.duration, t('secondsShort'))],
  ]);
  group(target, 'mix.title', [
    ['vocalLevel', quantity(mix.vocal_gain_db, 'dB', true)],
    ['backingLevel', quantity(mix.backing_gain_db, 'dB', true)],
    ['mix.dynamics', preset(mix.vocal_eq_compression, ['subtle', 'light', 'aggressive'], 'mix.')],
    ['mix.reverb', preset(mix.vocal_reverb, ['subtle', 'light', 'spacy'], 'mix.')],
    ['mix.pitch', Number.isFinite(mix.mix_pitch) ? pitchLabel({ mode: 'manual', semitones: mix.mix_pitch }) : ''],
  ]);
  group(target, 'video.title', [
    ['video.layout', preset(video.mode, ['cards', 'artwork'], 'video.')],
    ['video.position', video.mode === 'artwork' && videoPositions[video.position] ? t('video.' + videoPositions[video.position]) : ''],
    ['video.aspect', preset(video.aspect, ['landscape', 'portrait', 'square'], 'video.')],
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
    const label = recipe.source?.instrumental === true || recipe.input?.stem === 'backing.wav' ? 'instrumental' :
      job.kind === 'split' || job.kind === 'video' ? 'recipe.originalAudio' : 'recipe.takeUnavailable';
    voiceCard.append(node('p', t(label), 'input-note'));
  }
  target.replaceChildren(source, voiceCard);
  ending.replaceChildren();
  processingGroup(ending, recipe, job);
}
