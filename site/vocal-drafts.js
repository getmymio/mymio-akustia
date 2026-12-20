import { musicDraftFromRender } from './music-drafts.js';
import { LANGUAGES } from './locale.js';

const storageKey = 'mymio.akustia.vocal-draft.v1';
export const vocalDraftFields = Object.freeze({
  prompt: '', lyrics: '', duration: '20', seed: '', 'pre-swap-pitch': '0',
  'voice-conversion-steps': '', 'voice-conversion-guidance': '',
});

export function loadVocalDraft() {
  let saved;
  try { saved = JSON.parse(globalThis.sessionStorage?.getItem(storageKey) || '{}'); } catch { /* Storage is optional. */ }
  if (!saved || typeof saved !== 'object') saved = {};
  return { ...saved, fields: { ...vocalDraftFields, ...saved.fields } };
}

export function saveVocalDraft(draft) {
  try { globalThis.sessionStorage?.setItem(storageKey, JSON.stringify(draft)); } catch { /* Keep the in-tab draft. */ }
}

export function vocalDraftFromRender(job) {
  if (job?.kind !== 'vocals' || !['completed', 'failed', 'cancelled'].includes(job.status)) return null;
  const assignment = job.assignment || {};
  const generated = musicDraftFromRender(job, { allowVocals: true })?.draft;
  const original = job.artifacts?.find(track => track.name === 'vocal-stage-input.wav');
  const renderInput = job.render_details?.input;
  const previousGuide = assignment.source_job && assignment.stem
    ? { job_id: assignment.source_job, stem: assignment.stem } : renderInput;
  const source = job.render_details?.source || assignment.source;
  if (!generated && !original && !previousGuide && !source?.file_name) return null;
  const voice = assignment.voice_reference;
  const guide = generated ? null : original ? {
    jobId: job.id, name: original.name, label: source?.file_name || original.label,
    duration: original.audio_format?.frames / original.audio_format?.sample_rate || undefined,
  } : previousGuide && {
    jobId: previousGuide.job_id, name: previousGuide.stem,
    label: source?.file_name || previousGuide.stem, duration: source?.duration,
  };
  return {
    fields: {
      ...vocalDraftFields,
      ...(generated && { prompt: generated.prompt, lyrics: generated.lyrics, duration: generated.duration, seed: generated.seed }),
      ...(Number.isFinite(job.pre_swap_pitch ?? assignment.pre_swap_pitch) && {
        'pre-swap-pitch': String(job.pre_swap_pitch ?? assignment.pre_swap_pitch),
      }),
      ...Object.fromEntries(['steps', 'guidance'].filter(name => Number.isFinite(assignment['conversion_' + name]))
        .map(name => ['voice-conversion-' + name, String(assignment['conversion_' + name])])),
    },
    conditioning: generated?.conditioning || {},
    language: generated?.language ?? (Object.hasOwn(LANGUAGES, assignment.language) ? assignment.language : 'auto'),
    useProfile: Boolean(voice || assignment.voice === 'profile' || !generated),
    profile: voice?.profile_id || '',
    take: voice?.recording_id || '',
    guide: guide || null,
    hadLocalGuide: Boolean(!generated && !guide && source?.file_name),
    mix: job.mix_settings ?? assignment.mix_settings,
    processing: job.vocal_processing ?? assignment.vocal_processing,
    restoration: job.vocal_restoration ?? assignment.vocal_restoration,
    stages: job.vocal_stages ?? assignment.vocal_stages,
  };
}
