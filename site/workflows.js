export const SINGER_ENGINE = 'singer-split';
export const SEPARATION_ENGINE = 'bs-roformer';
export const DEREVERB_ENGINE = 'mel-band-dereverb';
export const ENHANCEMENT_ENGINE = 'mossformer-se';
export const MASTERING_ENGINE = 'sonicmaster';
export const masteringPresets = Object.freeze({
  off: 'mix.masteringOff', balanced: 'mix.masteringBalanced',
  clarity: 'mix.masteringClarity', warmth: 'mix.masteringWarmth',
});
export const DEFAULT_VOCAL_STAGES = Object.freeze({
  high_pass: true, dereverb: true, denoise: true, low_pass: true, restore: true,
});
export const ACCENT_ENGINE = 'seed-vc-accent';
export const DEFAULT_RESTORATION = 'mossformer-sr';
export const restorationOptions = Object.freeze({
  apollo: { label: 'restoration.apollo', help: 'restoration.apolloHelp' },
  'mossformer-sr': { label: 'restoration.mossformer', help: 'restoration.mossformerHelp' },
  storm: { label: 'restoration.storm', help: 'restoration.stormHelp' },
});
export const MIN_LONG_REFERENCE = 15;
export const DEFAULT_REFERENCE_LIMIT = 25;

const vocalStemNames = new Set([
  'vocals.wav', 'dry-vocals.wav', 'original-vocals.wav', 'pitch-adjusted.wav', 'mix-pitched-vocals.wav',
  'vocal-stage-input.wav', 'vocal-stage-echo.wav', 'vocal-stage-high-pass.wav', 'vocal-stage-dereverb.wav', 'vocal-stage-denoise.wav',
  'vocal-stage-low-pass.wav', 'vocal-stage-restoration.wav', 'vocal-stage-auto-gain.flac',
  'vocal-stage-gain-rider.flac', 'vocal-stage-dynamics.flac', 'vocal-stage-pre-swap-pitch.flac',
  'vocal-stage-converted.flac',
]);
const singerStem = '(?:singer-(?:0[1-9]|1[0-2])|singers-shared)';
const singerWav = new RegExp('^(?:replacement-)?' + singerStem + '\\.wav$');
const singerFlac = new RegExp('^(?:prepared|pitched|converted)-' + singerStem + '\\.flac$');

export function isVocalStemArtifact(name) {
  return typeof name === 'string' && (vocalStemNames.has(name) || singerWav.test(name) || singerFlac.test(name));
}

export function isWholeVocalArtifact(name) {
  return vocalStemNames.has(name);
}

const baseLanguage = code => typeof code === 'string' ? code.toLowerCase().split(/[-_]/, 1)[0] : '';

export function preferredReference(takes, language, limit = DEFAULT_REFERENCE_LIMIT) {
  const requested = baseLanguage(language);
  const matches = requested && requested !== 'auto'
    ? takes.filter(take => baseLanguage(take.language) === requested) : [];
  const eligible = matches.length ? matches : takes;
  const measured = eligible.filter(take => Number.isFinite(take.duration) && take.duration > 0);
  const longTakes = measured.filter(take => take.duration >= MIN_LONG_REFERENCE);
  const withinLimit = longTakes.filter(take => take.duration <= limit);
  const longest = (best, take) => !best || take.duration > best.duration ? take : best;
  return withinLimit.reduce(longest, null) ?? longTakes[0] ?? measured.reduce(longest, null) ?? eligible[0] ?? null;
}

export const tasks = {
  pitch: { label: 'pitch.title', models: ['vocal-pitch'], input: 'split', process: 'pitch', output: 'pitch' },
  mastering: { label: 'mix.mastering', models: [MASTERING_ENGINE], note: 'mix.masteringSetupHelp' },
  'split-mix': { label: 'split.title', models: [SEPARATION_ENGINE, SINGER_ENGINE], restoresVocal: true, input: 'split', process: 'split', output: 'split' },
  'split-isolated': { label: 'split.isolatedTask', models: [SINGER_ENGINE], restoresVocal: true, input: 'split', process: 'split', output: 'split' },
  'prepare-mix': { label: 'split.prepareOne', models: [SEPARATION_ENGINE], restoresVocal: true,
    input: 'prepareMix', process: 'prepareMix', output: 'prepare', selectionOnly: true },
  'prepare-isolated': { label: 'split.prepareOne', models: [], restoresVocal: true,
    input: 'prepareIsolated', process: 'prepareIsolated', output: 'prepare', selectionOnly: true },
  'split-replace': { label: 'split.render', models: ['seed-vc'], input: 'split', process: 'split', output: 'split' },
  music: { label: 'createMusic', models: ['ace-step'], input: 'music', process: 'music', output: 'music' },
  'quick-video': { label: 'video.title', models: [], note: 'queueUx.quickVideoTools' },
  'transform-cover': { label: 'transform.cover', models: ['ace-step'], input: 'cover', process: 'cover', output: 'music', requiresRemix: true },
  'transform-repaint': { label: 'transform.repaint', models: ['ace-step'], input: 'repaint', process: 'repaint', output: 'music', requiresRemix: true },
  'transform-mashup': { label: 'transform.mashup', models: ['ace-step'], input: 'mashup', process: 'mashup', output: 'music', requiresRemix: true },
  'transform-backing': { label: 'transform.vocal2bgm', models: ['ace-step', SEPARATION_ENGINE], input: 'accompaniment', process: 'accompaniment', output: 'accompaniment', requiresRemix: true },
  'transform-isolated': { label: 'transform.vocal2bgm', models: ['ace-step'], input: 'accompaniment', process: 'accompaniment', output: 'accompaniment', requiresRemix: true, selectionOnly: true },
  'designed-vocal': { label: 'guide.task.designed', models: ['ace-step', SEPARATION_ENGINE], input: 'designed', process: 'designed', output: 'stems' },
  'generated-guide': { label: 'guide.task.generated', models: ['ace-step', SEPARATION_ENGINE, 'seed-vc'], restoresVocal: true, input: 'generated', process: 'generated', output: 'stems' },
  'recorded-guide': { label: 'guide.task.recorded', models: ['seed-vc'], restoresVocal: true, input: 'recorded', process: 'recorded', output: 'vocal' },
  'replace-voice': { label: 'guide.task.replaceVoice', models: [SEPARATION_ENGINE, 'seed-vc'], restoresVocal: true, input: 'replaceVoice', process: 'replaceVoice', output: 'replacement' },
  'replace-accent': { label: 'guide.task.replaceAccent', models: [SEPARATION_ENGINE, ACCENT_ENGINE], restoresVocal: true, input: 'replaceAccent', process: 'replaceAccent', output: 'replacement' },
  'replace-file': { label: 'guide.task.replaceFile', models: [SEPARATION_ENGINE], input: 'replaceFile', process: 'replaceFile', output: 'replacement' },
};

export const musicProfiles = Object.freeze({
  compact: 'ace-step', base: 'ace-step-base', 'xl-base': 'ace-step-xl-base', 'xl-sft': 'ace-step-xl-sft',
});
export const arrangementProfiles = ['base', 'xl-base'];
export const selectableMusicEngine = card => Boolean(card && (card.ready || card.can_setup !== false));

export function preferredMusicProfile(catalog, arrangement = false) {
  const candidates = arrangement ? arrangementProfiles : Object.keys(musicProfiles);
  const engine = id => catalog?.engines?.[musicProfiles[id]];
  const supported = candidates.filter(id => selectableMusicEngine(engine(id)) &&
    (!arrangement || engine(id).capabilities?.native_accompaniment !== false));
  return ['xl-base', 'base', 'xl-sft', 'compact'].find(id => supported.includes(id) && engine(id).ready) || supported[0];
}

const qualityProfiles = Object.keys(musicProfiles).filter(key => key !== 'compact');
export function musicTask(task, profile) {
  const key = task + '-' + profile;
  return Object.hasOwn(tasks, key) ? key : task;
}

for (const task of ['music', 'transform-cover', 'transform-repaint', 'transform-mashup', 'transform-backing',
  'transform-isolated', 'designed-vocal', 'generated-guide']) {
  for (const profile of qualityProfiles) {
    const base = tasks[task];
    tasks[task + '-' + profile] = {
      ...base, models: base.models.map(id => id === 'ace-step' ? 'ace-step-' + profile : id),
      selectionOnly: true,
    };
  }
}

export function restorationForTask(task, selected = DEFAULT_RESTORATION) {
  if (!tasks[task].restoresVocal) return undefined;
  return Object.hasOwn(restorationOptions, selected) ? selected : DEFAULT_RESTORATION;
}

export function workflowModels(task, selected, choices = DEFAULT_VOCAL_STAGES) {
  const restoration = restorationForTask(task, selected);
  const { models } = tasks[task];
  if (!restoration) return models;
  return [
    ...models.slice(0, -1),
    ...(choices.dereverb ? [DEREVERB_ENGINE] : []),
    ...(choices.denoise ? [ENHANCEMENT_ENGINE] : []),
    ...(choices.restore ? [restoration] : []),
    ...models.slice(-1),
  ];
}

export function restorationAvailable(catalog, id) {
  if (!catalog) return true;
  const engine = catalog.engines?.[id];
  return Boolean(engine && (engine.ready || engine.can_setup !== false));
}

export function supportsPolishAccent(catalog) {
  return Boolean(catalog?.engines?.[ACCENT_ENGINE]) &&
    Array.isArray(catalog.vocal_languages) && catalog.vocal_languages.includes('pl');
}

export function workflowTask(kind, profile, hasGuide, accent = false) {
  switch (kind) {
    case 'vocals': return !profile ? 'designed-vocal' : hasGuide ? 'recorded-guide' : 'generated-guide';
    case 'replace': return !profile ? 'replace-file' : accent ? 'replace-accent' : 'replace-voice';
    default: return 'music';
  }
}
