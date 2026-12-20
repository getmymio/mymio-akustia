import { LANGUAGES } from './locale.js';
import { masteringPresets } from './workflows.js';

const storageKey = 'mymio.akustia.music-drafts';
const remixStorageKey = 'mymio.akustia.remix-drafts';
export const remixTools = ['cover', 'repaint', 'mashup', 'vocal2bgm'];
export const musicFields = ['prompt', 'lyrics', 'duration', 'seed'];
const conditioningLimits = {
  'music-bpm': 10, 'music-key': 12, 'music-meter': 2, 'music-auto-duration': 3, 'music-sections': 150,
  'music-steps': 10, 'music-guidance': 12, 'music-style-strength': 3, 'music-rewrite': 20, 'music-lrc': 12,
  'music-profile': 12, 'music-solver': 12,
  'music-retake_variance': 12, 'music-shift': 12, 'music-infer_method': 3, 'music-dcw_enabled': 5,
  'music-use_adg': 3, 'music-cfg_interval_start': 12, 'music-cfg_interval_end': 12,
};
export const musicType = value => value === 'song' ? 'song' : 'instrumental';
export const defaultMusicDraft = type => ({
  prompt: '', lyrics: '', duration: type === 'song' ? '120' : '30', seed: '', language: '',
});

function referenceDrafts(references, keepEmpty = false) {
  return (Array.isArray(references) ? references.slice(0, 6) : []).flatMap(reference => {
    const selected = reference?.selected;
    const settings = Object.fromEntries(['weight', 'start', 'end', 'bpm', 'offset', 'key'].flatMap(key => {
      const value = reference?.[key];
      return typeof value === 'string' && value.length <= 16 ? [[key, value]] : [];
    }));
    if (reference?.style === true) settings.style = true;
    if (reference?.youtubeDraft) {
      settings.youtubeDraft = Object.fromEntries(Object.entries({ url: 2048, start: 24, end: 24 }).map(([key, limit]) =>
        [key, typeof reference.youtubeDraft[key] === 'string' ? reference.youtubeDraft[key].slice(0, limit) : '']));
    }
    if (selected && /^[a-z0-9_-]{1,100}$/i.test(selected.jobId || '') &&
        /^[\w.-]+\.(?:wav|mp3|flac|ogg|m4a)$/i.test(selected.name || '')) {
      return [{ ...settings, selected: { jobId: selected.jobId, name: selected.name,
        label: typeof selected.label === 'string' ? selected.label.slice(0, 280) : selected.name,
        duration: Number.isFinite(selected.duration) ? selected.duration : undefined,
        ...(selected.hasReusableStems === true && { hasReusableStems: true }) } }];
    }
    if (selected && /^[a-f0-9]{32}$/.test(selected.upload_id || '')) {
      return [{ ...settings, selected: { upload_id: selected.upload_id,
        file_name: typeof selected.file_name === 'string' ? selected.file_name.slice(0, 280) : undefined,
        duration: Number.isFinite(selected.duration) ? selected.duration : undefined,
        origin: selected.origin?.kind === 'youtube' ? { kind: 'youtube', url: selected.origin.url,
          start: selected.origin.start, end: selected.origin.end } : undefined } }];
    }
    const file = typeof File !== 'undefined' && selected instanceof File ? selected : reference?.pendingFile;
    if (typeof file?.name === 'string' && file.name && Number.isFinite(file.size) && Number.isFinite(file.lastModified)) {
      return [{ ...settings, pendingFile: { name: file.name.slice(0, 280), size: file.size, lastModified: file.lastModified } }];
    }
    return keepEmpty || settings.youtubeDraft ? [settings] : [];
  });
}

function remixDraft({ values, sources }) {
  const settings = Object.fromEntries(Object.entries(values || {}).flatMap(([key, field]) => {
    if (typeof field === 'string') return [[key, field.slice(0, 6000)]];
    if (typeof field === 'boolean' || Number.isFinite(field)) return [[key, field]];
    if (key === 'accompaniment_tracks' && Array.isArray(field)) {
      return [[key, field.filter(name => typeof name === 'string' && name.length <= 16).slice(0, 10)]];
    }
    return [];
  }));
  return { values: settings, sources: referenceDrafts(sources, true) };
}

function savedRemixDrafts(value) {
  const drafts = Object.fromEntries(remixTools.filter(tool => value?.drafts?.[tool])
    .map(tool => [tool, remixDraft(value.drafts[tool])]));
  const previous = value?.previous;
  return { active: remixTools.includes(value?.active) ? value.active : 'cover', drafts,
    previous: remixTools.includes(previous?.tool) && remixTools.includes(previous.active) ?
      { active: previous.active, tool: previous.tool, draft: previous.draft && remixDraft(previous.draft) } : undefined };
}

export function loadRemixDrafts() {
  try {
    return savedRemixDrafts(JSON.parse(globalThis.sessionStorage?.getItem(remixStorageKey) || 'null'));
  } catch {
    return savedRemixDrafts();
  }
}

export function saveRemixDrafts(value) {
  try {
    globalThis.sessionStorage?.setItem(remixStorageKey, JSON.stringify(savedRemixDrafts(value)));
  } catch { /* The draft still lives in this tab. */ }
}

export function transformDraftFromRender(job) {
  if (!remixTools.includes(job?.kind)) return null;
  const source = job.render_details?.source || {};
  const assignment = { ...source, ...job.render_details?.processing, ...job.assignment };
  const tracks = assignment.sources ?? source.tracks;
  if (!Array.isArray(tracks) || !tracks.length || tracks.some(track => !track || typeof track !== 'object')) return null;
  const sources = tracks.slice(0, 6).map(track => ({
    selected: track.job_id ? { jobId: track.job_id, name: track.name, label: track.file_name, duration: track.duration } :
      track.upload_id ? { upload_id: track.upload_id, file_name: track.file_name, duration: track.duration, origin: track.origin } : undefined,
    // Mashup tracks all carry this role. Only an extra style clip uses the shorter excerpt limit.
    style: job.kind !== 'mashup' && track.role === 'style_reference',
    start: track.start_time, end: track.end_time,
    weight: Number.isFinite(track.weight) ? Math.round(track.weight <= 1 ? track.weight * 100 : track.weight) : undefined,
    bpm: track.bpm, key: track.keyscale, offset: track.offset,
  }));
  if (sources.some(source => !source.selected)) return null;
  const configured = assignment.conditioning;
  const musical = configured?.musical ?? {};
  const inference = configured?.inference ?? {};
  const receipt = assignment.conditioning_receipt;
  const original = receipt?.original ?? assignment;
  const sections = Array.isArray(musical.sections) ? musical.sections.filter(section => typeof section === 'string') : null;
  const values = {
    ...assignment, ...inference, prompt: original.prompt ?? '', lyrics: original.lyrics ?? '',
    seed: receipt?.inference?.seed ?? inference.seed ?? assignment.seed,
    bpm: configured ? musical.bpm ?? '' : assignment.bpm,
    keyscale: configured ? musical.key_scale ?? '' : assignment.keyscale,
    timesignature: String((configured ? musical.time_signature : assignment.timesignature) ?? '').split('/')[0],
    duration: configured ? musical.duration_seconds ?? '' : assignment.duration,
    language: configured ? musical.language ?? '' : assignment.language,
    sections: sections?.map(section => '[' + section.replace(/^\[|\]$/g, '') + ']').join(' '),
    steps: configured ? inference.steps : assignment.steps,
    guidance_scale: configured ? inference.guidance_scale : assignment.guidance_scale,
    rewrite_mode: configured?.rewrite_mode,
    strength: Number.isFinite(assignment.strength) ? Math.round(assignment.strength * 100) : undefined,
    accompaniment_tracks: assignment.accompaniment_tracks_source === 'automatic' ? [] : assignment.accompaniment_tracks,
  };
  return { tool: job.kind, values, sources };
}

export function loadMusicDrafts() {
  let saved;
  try { saved = JSON.parse(globalThis.sessionStorage?.getItem(storageKey) || 'null'); } catch { /* Tab storage is optional. */ }
  const drafts = {};
  for (const type of ['instrumental', 'song']) {
    const draft = defaultMusicDraft(type);
    const data = saved?.drafts?.[type];
    for (const [field, limit] of Object.entries({ prompt: 1200, lyrics: 6000, duration: 12, seed: 16 })) {
      if (typeof data?.[field] === 'string') draft[field] = data[field].slice(0, limit);
    }
    if (data?.language === 'auto' || Object.hasOwn(LANGUAGES, data?.language)) draft.language = data.language;
    if (data?.mastering !== 'off' && Object.hasOwn(masteringPresets, data?.mastering)) draft.mastering = data.mastering;
    const controls = {};
    for (const [field, limit] of Object.entries(conditioningLimits)) {
      if (typeof data?.conditioning?.[field] === 'string') controls[field] = data.conditioning[field].slice(0, limit);
    }
    if (Object.keys(controls).length) draft.conditioning = controls;
    const references = referenceDrafts(data?.references);
    if (references.length) draft.references = references;
    drafts[type] = draft;
  }
  return { type: musicType(saved?.type), drafts };
}

export function saveMusicDrafts(state) {
  const saved = { ...state, drafts: Object.fromEntries(Object.entries(state.drafts).map(([type, draft]) =>
    [type, { ...draft, references: referenceDrafts(draft.references) }])) };
  try { globalThis.sessionStorage?.setItem(storageKey, JSON.stringify(saved)); } catch { /* The draft still lives in this tab. */ }
}

export function musicDraftFromRender(job, { allowVocals = false } = {}) {
  if (job?.kind !== 'music' && !(allowVocals && job?.kind === 'vocals')) return null;
  const source = job.render_details?.source?.type === 'generated' ? job.render_details.source : job.assignment;
  if (!source || (!source.prompt && !source.lyrics)) return null;
  const type = source.instrumental === true ? 'instrumental' : 'song';
  const draft = defaultMusicDraft(type);
  const original = job.assignment?.conditioning_receipt?.original ?? source;
  if (typeof original.prompt === 'string') draft.prompt = original.prompt;
  const automaticLyrics = job.transform_details?.generated_lyrics;
  if (type === 'song') {
    if (typeof original.lyrics === 'string') draft.lyrics = original.lyrics;
    if (!draft.lyrics.trim() && typeof automaticLyrics === 'string') draft.lyrics = automaticLyrics;
  }
  if (Number.isInteger(source.duration)) draft.duration = String(source.duration);
  if (Number.isInteger(source.seed)) draft.seed = String(source.seed);
  if (type === 'song') draft.language = Object.hasOwn(LANGUAGES, source.language) ? source.language : 'auto';
  const mastering = job.mix_settings?.mastering ?? job.assignment?.mix_settings?.mastering ?? job.assignment?.mastering;
  if (mastering !== 'off' && Object.hasOwn(masteringPresets, mastering)) draft.mastering = mastering;
  const conditioning = job.assignment?.conditioning;
  const receipt = job.assignment?.conditioning_receipt;
  const lrc = job.assignment?.lrc_granularity;
  const profile = job.assignment?.music_profile ?? job.transform_details?.engine?.profile;
  if (conditioning || lrc || profile) {
    const user = conditioning?.musical ?? {};
    const inference = conditioning?.inference ?? {};
    const sections = user.sections;
    draft.conditioning = Object.fromEntries(Object.entries({
      'music-bpm': user.bpm, 'music-key': user.key_scale, 'music-meter': user.time_signature?.toString().split('/')[0],
      'music-auto-duration': conditioning && !user.duration_seconds ? 'yes' : undefined,
      'music-sections': sections?.map(section => '[' + section.replace(/^\[|\]$/g, '') + ']').join(' '),
      'music-steps': inference.steps, 'music-guidance': inference.guidance_scale,
      'music-profile': inference.music_profile ?? profile, 'music-solver': inference.solver,
      'music-retake_variance': inference.retake_variance, 'music-shift': inference.shift,
      'music-infer_method': inference.infer_method === 'sde' ? 'sde' : undefined,
      'music-dcw_enabled': inference.dcw_enabled, 'music-use_adg': inference.use_adg ? 'yes' : undefined,
      'music-cfg_interval_start': inference.cfg_interval_start, 'music-cfg_interval_end': inference.cfg_interval_end,
      'music-style-strength': Number.isFinite(inference.strengths?.style_reference) ? Math.round(inference.strengths.style_reference * 100) : undefined,
      'music-rewrite': conditioning?.rewrite_mode, 'music-lrc': lrc,
    }).filter(([, value]) => value != null).map(([key, value]) => [key, String(value)]));
    if (type === 'song' && conditioning) draft.language = Object.hasOwn(LANGUAGES, user.language) ? user.language : 'auto';
    if (Number.isInteger(receipt?.inference?.seed)) draft.seed = String(receipt.inference.seed);
  }
  const references = job.assignment?.style_references ?? source.tracks ?? conditioning?.references;
  return { type, draft, ...(Array.isArray(references) && references.length && { references }) };
}
