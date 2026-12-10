export const SINGER_ENGINE = 'singer-split';
export const SEPARATION_ENGINE = 'bs-roformer';
export const DEREVERB_ENGINE = 'mel-band-dereverb';
export const ENHANCEMENT_ENGINE = 'mossformer-se';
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
  'split-mix': { label: 'split.title', models: [SEPARATION_ENGINE, SINGER_ENGINE], restoresVocal: true, input: 'split', process: 'split', output: 'split' },
  'split-isolated': { label: 'split.isolatedTask', models: [SINGER_ENGINE], restoresVocal: true, input: 'split', process: 'split', output: 'split' },
  'split-replace': { label: 'split.render', models: ['seed-vc'], input: 'split', process: 'split', output: 'split' },
  music: { label: 'createMusic', models: ['ace-step'], input: 'music', process: 'music', output: 'music' },
  'designed-vocal': { label: 'guide.task.designed', models: ['ace-step', SEPARATION_ENGINE], input: 'designed', process: 'designed', output: 'stems' },
  'generated-guide': { label: 'guide.task.generated', models: ['ace-step', SEPARATION_ENGINE, 'seed-vc'], restoresVocal: true, input: 'generated', process: 'generated', output: 'stems' },
  'recorded-guide': { label: 'guide.task.recorded', models: ['seed-vc'], restoresVocal: true, input: 'recorded', process: 'recorded', output: 'vocal' },
  'replace-voice': { label: 'guide.task.replaceVoice', models: [SEPARATION_ENGINE, 'seed-vc'], restoresVocal: true, input: 'replaceVoice', process: 'replaceVoice', output: 'replacement' },
  'replace-accent': { label: 'guide.task.replaceAccent', models: [SEPARATION_ENGINE, ACCENT_ENGINE], restoresVocal: true, input: 'replaceAccent', process: 'replaceAccent', output: 'replacement' },
  'replace-file': { label: 'guide.task.replaceFile', models: [SEPARATION_ENGINE], input: 'replaceFile', process: 'replaceFile', output: 'replacement' },
};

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
    models.at(-1),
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
