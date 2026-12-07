export const SEPARATION_ENGINE = 'bs-roformer';
export const CLEANUP_ENGINE = 'frcrn';
export const ACCENT_ENGINE = 'seed-vc-accent';
export const DEFAULT_RESTORATION = 'apollo';
export const restorationOptions = Object.freeze({
  apollo: { name: 'Apollo', label: 'restoration.apollo', help: 'restoration.apolloHelp' },
  storm: { name: 'StoRM', label: 'restoration.storm', help: 'restoration.stormHelp' },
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
  music: { label: 'createMusic', models: ['ace-step'], input: 'music', process: 'music', output: 'music' },
  'designed-vocal': { label: 'guide.task.designed', models: ['ace-step', SEPARATION_ENGINE], input: 'designed', process: 'designed', output: 'stems' },
  'generated-guide': { label: 'guide.task.generated', models: ['ace-step', SEPARATION_ENGINE, CLEANUP_ENGINE, 'seed-vc'], restoresVocal: true, input: 'generated', process: 'generated', output: 'stems' },
  'recorded-guide': { label: 'guide.task.recorded', models: [CLEANUP_ENGINE, 'seed-vc'], restoresVocal: true, input: 'recorded', process: 'recorded', output: 'vocal' },
  'replace-voice': { label: 'guide.task.replaceVoice', models: [SEPARATION_ENGINE, CLEANUP_ENGINE, 'seed-vc'], restoresVocal: true, input: 'replaceVoice', process: 'replaceVoice', output: 'replacement' },
  'replace-accent': { label: 'guide.task.replaceAccent', models: [SEPARATION_ENGINE, CLEANUP_ENGINE, ACCENT_ENGINE], restoresVocal: true, input: 'replaceAccent', process: 'replaceAccent', output: 'replacement' },
  'replace-file': { label: 'guide.task.replaceFile', models: [SEPARATION_ENGINE], input: 'replaceFile', process: 'replaceFile', output: 'replacement' },
};

export function restorationForTask(task, selected = DEFAULT_RESTORATION) {
  if (!tasks[task].restoresVocal) return undefined;
  return Object.hasOwn(restorationOptions, selected) ? selected : DEFAULT_RESTORATION;
}

export function workflowModels(task, selected) {
  const restoration = restorationForTask(task, selected);
  const { models } = tasks[task];
  return restoration ? models.flatMap(id => id === CLEANUP_ENGINE ? [id, restoration] : [id]) : models;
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
