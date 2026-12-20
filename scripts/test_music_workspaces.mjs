import { test } from 'node:test';
import assert from 'node:assert/strict';
import { accompanimentIsolation, canEditMusicTransform, repaintSelection, sourceExcerptIdentity,
  styleExcerpt, transformProfile, transformSettings } from '../site/music-transform.js';
import { conditioningOptions, createPreparationApproval, musicSolver, needsSongLyrics, paintMusicSteps,
  tuningSettings } from '../site/conditioning-ui.js';
import { loadMusicDrafts, loadRemixDrafts, musicDraftFromRender, saveMusicDrafts, saveRemixDrafts,
  transformDraftFromRender } from '../site/music-drafts.js';
import { versionRecipe } from '../site/version-recipe.js';
import { request } from '../site/jobs.js';
import { buildSongPrompt } from '../site/song-prompt.js';
import { musicTask, workflowModels } from '../site/workflows.js';

test('step limits and guided controls follow the actual renderer', () => {
  const steps = {};
  paintMusicSteps(steps, 'compact');
  assert.deepEqual(steps, { max: '8', placeholder: '8' });
  paintMusicSteps(steps, 'base', { max_steps: 100, default_steps: 32 });
  assert.deepEqual(steps, { max: '100', placeholder: '32' });
  paintMusicSteps(steps, 'compact', { max_steps: 6, default_steps: 4 });
  assert.deepEqual(steps, { max: '6', placeholder: '4' });
  const directed = { guidance_scale: '8', use_adg: true, cfg_interval_start: '0', cfg_interval_end: '1',
    dcw_enabled: 'true', shift: '3', music_profile: 'base', steps: '64' };
  const expected = { use_adg: true, cfg_interval_start: 0, cfg_interval_end: 1, dcw_enabled: true, shift: 3 };
  assert.deepEqual(tuningSettings(directed, 'base'), expected);
  const cover = transformSettings('cover', directed);
  for (const [key, value] of Object.entries(expected)) assert.equal(cover[key], value);
  assert.equal(cover.steps, 64);
  for (const settings of [tuningSettings(directed, 'compact'), tuningSettings({ ...directed, guidance_scale: '1' }, 'base')]) {
    assert.deepEqual(settings, { dcw_enabled: true, shift: 3 });
  }
});

test('prompt-only generation respects missing and legacy lyric capabilities and approved lyrics', () => {
  const payload = { workflow: 'music', prompt: 'A snowy village', lyrics: '', conditioning: { rewrite_mode: 'ace_expand' } };
  const absent = { auto_lyrics: false };
  assert.equal(needsSongLyrics(absent, payload), true);
  assert.equal(needsSongLyrics(absent, { ...payload, instrumental: true }), false);
  assert.equal(needsSongLyrics(absent, { ...payload, lyrics: 'See the snow' }), false);
  for (const card of [undefined, {}, { auto_lyrics: true }]) assert.equal(needsSongLyrics(card, payload), false);
  const approved = createPreparationApproval();
  approved.remember({ preview_id: 'fallback', rewritten: { lyrics: '' } }, payload);
  assert.equal(approved.includesLyrics(payload), false);
  approved.remember({ preview_id: 'ready', rewritten: { lyrics: 'See the snow' } }, payload);
  assert.equal(approved.includesLyrics(payload), true);
  assert.equal(approved.includesLyrics({ ...payload, prompt: 'A quiet night' }), false);
  approved.clear();
  assert.equal(approved.includesLyrics(payload), false);
});

test('a rejected preview can be cleared without treating every validation error as an expired approval', async t => {
  let code = 'conditioning_preview_changed';
  t.mock.method(globalThis, 'fetch', async () => ({
    ok: false, status: 422, headers: { get: name => name === 'X-Akustia-Error' ? code : null },
    json: async () => ({ detail: 'A validation problem.' }),
  }));
  const submit = () => request('/jobs', { method: 'POST', body: {} });
  await assert.rejects(submit(), { key: 'conditioning.previewChanged' });
  code = 'reference_invalid';
  await assert.rejects(submit(), { key: 'queue.error.request' });
});

test('an automatic song keeps the finished words, profile and meter for a new take', () => {
  const job = { kind: 'music', id: 'song', render_details: { source: { type: 'generated', prompt: 'Folk', lyrics: '' } },
    assignment: { conditioning: { musical: { time_signature: '6/8', language: 'pl' } },
      conditioning_receipt: { original: { prompt: 'Folk', lyrics: '' } } },
    transform_details: { generated_lyrics: 'Pada śnieg', engine: { profile: 'xl-base' } } };
  const { draft } = musicDraftFromRender(job);
  assert.equal(draft.lyrics, 'Pada śnieg');
  assert.equal(draft.language, 'pl');
  assert.equal(draft.conditioning['music-meter'], '6');
  assert.equal(draft.conditioning['music-profile'], 'xl-base');
  assert.equal(versionRecipe(job, []).source.lyrics, draft.lyrics);
  assert.equal(job.render_details.source.lyrics, '');
  job.assignment.conditioning_receipt.original.lyrics = 'Moje słowa';
  assert.equal(musicDraftFromRender(job).draft.lyrics, 'Moje słowa');
});

test('accompaniment selects instruments and loads isolation only for the scheduled stages', () => {
  const arrangement = transformSettings('vocal2bgm', {
    accompaniment_mode: 'complete', accompaniment_tracks: ['guitar', 'drums'],
    extract_vocals: false, output_mode: 'backing',
  });
  assert.deepEqual(arrangement.accompaniment_tracks, ['guitar', 'drums']);
  assert.equal(arrangement.music_profile, 'base');
  assert.equal(transformSettings('vocal2bgm', {
    accompaniment_mode: 'complete', music_profile: 'xl-base',
  }).music_profile, 'xl-base');
  const guide = transformSettings('vocal2bgm', {
    accompaniment_mode: 'guide', backing_cleanup: 'off', strength: 25, extract_vocals: false,
  });
  assert.equal(guide.backing_cleanup, 'off');
  assert.equal(accompanimentIsolation(false, false, {}), 'already-isolated');
  assert.equal(accompanimentIsolation(true, true, {}), 'reuse');
  assert.equal(accompanimentIsolation(true, true, { start_time: .25 }), 'separate');
  assert.equal(workflowModels(musicTask('transform-isolated', 'xl-base')).length, 1);
  for (const tool of ['cover', 'repaint', 'mashup']) {
    assert.deepEqual(workflowModels(musicTask('transform-' + tool, 'xl-sft')), ['ace-step-xl-sft']);
  }
});

test('fresh accompaniment uses a dedicated arrangement profile, including first setup and existing XL installs', () => {
  const engines = { 'ace-step': { ready: true }, 'ace-step-base': { ready: false, can_setup: true },
    'ace-step-xl-base': { ready: false, can_setup: true } };
  const pick = values => transformProfile('vocal2bgm', { engines }, values);
  assert.deepEqual(pick(), { music_profile: 'base', accompaniment_mode: 'complete' });
  engines['ace-step-xl-base'].ready = true;
  assert.equal(pick().music_profile, 'xl-base');
  engines['ace-step-base'].ready = true;
  assert.equal(pick().music_profile, 'xl-base');
  assert.equal(pick({ music_profile: 'base', accompaniment_mode: 'complete' }).music_profile, 'base');
  assert.deepEqual(pick({ music_profile: 'compact', accompaniment_mode: 'guide' }),
    { music_profile: 'compact', accompaniment_mode: 'guide' });
  assert.equal(pick({ music_profile: 'xl-base', accompaniment_mode: 'complete' }).music_profile, 'xl-base');
  assert.equal(pick({ music_profile: 'compact', accompaniment_mode: 'complete' }).music_profile, 'xl-base');
  for (const name of ['base', 'xl-base']) engines['ace-step-' + name] = { ready: false, can_setup: false };
  assert.deepEqual(pick(), { music_profile: 'compact', accompaniment_mode: 'guide' });
  assert.deepEqual(workflowModels(musicTask('transform-backing', 'base')), ['ace-step-base', 'bs-roformer']);
  for (const tool of ['music', 'transform-cover', 'transform-mashup', 'transform-repaint']) {
    assert.deepEqual(workflowModels(musicTask(tool, 'base')), ['ace-step-base']);
  }
});

test('renderer settings and conditioning agree on current solvers and ignore irrelevant controls', () => {
  for (const [solver, expected] of [['euler', 'euler'], ['heun', 'heun'], ['dpm3m', 'euler']]) {
    const values = { solver, music_profile: 'base', accompaniment_mode: 'complete', strength: 25,
      accompaniment_tracks: ['drums'], backing_cleanup: 'on', output_mode: 'backing', steps: 32 };
    const complete = transformSettings('vocal2bgm', values);
    assert.equal(complete.solver, expected);
    assert.equal(conditioningOptions(values).inference.solver, expected);
    assert.equal(complete.strength, undefined);
    assert.equal(complete.backing_cleanup, undefined);
    assert.deepEqual(complete.accompaniment_tracks, ['drums']);
    const guide = transformSettings('vocal2bgm', { ...values, accompaniment_mode: 'guide' });
    assert.equal(guide.accompaniment_tracks, undefined);
    assert.equal(guide.strength, .25);
    const cover = transformSettings('cover', values);
    assert.equal(cover.solver, expected);
    assert.equal(cover.accompaniment_mode, undefined);
    assert.equal(cover.accompaniment_tracks, undefined);
  }
  assert.equal(musicSolver('unsupported'), '');
});

test('editing a rendered mashup keeps all sources as full length weighted tracks', () => {
  const tracks = [0, 1].map(index => ({ upload_id: String(index).repeat(32), role: 'style_reference',
    weight: [.2, .8][index], start_time: 5, end_time: 98, offset: index }));
  const { sources, values } = transformDraftFromRender({ kind: 'mashup', assignment: {
    sources: tracks, conditioning: { inference: { music_profile: 'base' } }, steps: 8, guidance_scale: 1,
  } });
  assert(sources.every(item => !item.style && item.end === 98));
  assert.deepEqual(sources.map(item => item.weight), [20, 80]);
  assert.equal(values.steps, undefined);
  assert.equal(values.guidance_scale, undefined);
});

test('Create Music keeps owned references and a named reattachment in their respective drafts', () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  const store = new Map();
  Object.defineProperty(globalThis, 'sessionStorage', {
    configurable: true, value: { getItem: key => store.get(key), setItem: (key, value) => store.set(key, value) },
  });
  try {
    const work = loadMusicDrafts();
    const file = new File(['local-audio'], 'Jazz keys.wav', { lastModified: 125 });
    const input = { jobId: 'render-b', name: 'mix.wav', label: 'Live drums', duration: 12.5 };
    work.drafts.instrumental.references = [{ selected: file, start: '.5', end: '2.5', weight: '40' }];
    work.drafts.song.references = [{ selected: input, weight: '70' }, {}];
    saveMusicDrafts(work);
    assert(![...store.values()][0].includes('local-audio'));
    const restored = loadMusicDrafts();
    assert.deepEqual(restored.drafts.instrumental.references, [{
      pendingFile: { name: file.name, size: file.size, lastModified: file.lastModified }, start: '.5', end: '2.5', weight: '40',
    }]);
    assert.deepEqual(restored.drafts.song.references, [{ selected: input, weight: '70' }]);
    assert.equal(work.drafts.instrumental.references[0].selected, file);
  } finally {
    if (previous) Object.defineProperty(globalThis, 'sessionStorage', previous);
    else delete globalThis.sessionStorage;
  }
});

test('prompt helper uses track and edit wording without requiring a singing language', () => {
  const work = { topic: 'Mandolin and soft drums', genres: ['Folk'] };
  const instrumental = buildSongPrompt({ ...work, context: 'instrumental' });
  assert.match(instrumental, /instrumental only/);
  assert.doesNotMatch(instrumental, /vocals|lyrics/);
  const backing = buildSongPrompt({ ...work, context: 'accompaniment' });
  assert.match(backing, /instrumental backing for the existing performance/);
  assert.equal(buildSongPrompt({ topic: 'Drop the drums for one beat', context: 'repaint' }), 'Drop the drums for one beat');
});

test('Repaint accepts subsecond handoffs and clamps harmless end rounding', () => {
  assert.deepEqual(repaintSelection(0.167, 0.417, 3), { start: 0.167, end: 0.417 });
  assert.deepEqual(repaintSelection(0.25, 1.001, 1), { start: 0.25, end: 1 });
  assert.equal(repaintSelection(0.167, 0.4, 3), null);
  assert.equal(repaintSelection(0.1, 1.03, 1), null);
});

test('Remix drafts retain the active tool, saved reference bounds, and a pending source replacement', () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  let saved;
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true,
    value: { getItem: () => saved, setItem: (_, value) => { saved = value; } } });
  try {
    const audio = new File(['local-audio'], 'Vocal take.wav', { lastModified: 541 });
    const pending = { url: 'https://youtu.be/9L0HzzrE-ck', start: '10', end: '19' };
    saveRemixDrafts({ active: 'mashup', drafts: {
      cover: { values: { prompt: 'Soft guitar' }, sources: [{ selected: audio, start: '1.25' }] },
      mashup: { values: { prompt: 'Brass and drums', bpm: '103', seed: '0' }, sources: [{
        selected: { jobId: 'saved-render', name: 'mix.wav', label: 'Session take', duration: 95 },
        start: '15', end: '27.25', weight: '45', offset: '-2.5', key: 'C minor', youtubeDraft: pending,
      }, {}] },
    }, previous: { active: 'mashup', tool: 'cover', draft: { values: { prompt: 'Earlier idea' }, sources: [] } } });
    const state = loadRemixDrafts();
    assert.equal(state.active, 'mashup');
    assert.equal(state.drafts.mashup.values.seed, '0');
    assert.deepEqual(state.drafts.mashup.sources[0].youtubeDraft, pending);
    assert.equal(state.drafts.mashup.sources[0].end, '27.25');
    assert.equal(state.drafts.mashup.sources[0].offset, '-2.5');
    assert.deepEqual(state.drafts.mashup.sources[1], {});
    assert.deepEqual(state.drafts.cover.sources[0].pendingFile, {
      name: audio.name, size: audio.size, lastModified: audio.lastModified,
    });
    assert.equal(state.previous.draft.values.prompt, 'Earlier idea');
    assert(!saved.includes('local-audio'));
  } finally {
    if (previous) Object.defineProperty(globalThis, 'sessionStorage', previous);
    else delete globalThis.sessionStorage;
  }
});

test('finished Remix recipes restore original prompts, explicit settings and source roles', () => {
  const job = { kind: 'vocal2bgm', assignment: {
    sources: [{ job_id: 'take-a', name: 'vocals.wav', start_time: 2.125, end_time: 5.5 }, {
      upload_id: '1'.repeat(32), file_name: 'Live session', role: 'style_reference', start_time: 11, end_time: 44,
    }],
    prompt: 'A rewritten brief', seed: 39, strength: 0.25, extract_vocals: false,
    accompaniment_mode: 'complete', accompaniment_tracks: ['guitar', 'drums'],
    accompaniment_tracks_source: 'selected', bpm: 94,
    conditioning: { musical: { language: 'pl', time_signature: 4 }, rewrite_mode: 'normalize_only' },
    conditioning_receipt: { original: { prompt: 'Acoustic backing', lyrics: 'Hej' }, inference: { seed: 0 } },
  } };
  assert.equal(canEditMusicTransform(job), true);
  const { tool, values, sources } = transformDraftFromRender(job);
  assert.equal(tool, 'vocal2bgm');
  assert.equal(values.prompt, 'Acoustic backing');
  assert.equal(values.lyrics, 'Hej');
  assert.equal(values.seed, 0);
  assert.equal(values.bpm, '');
  assert.equal(values.language, 'pl');
  assert.equal(values.timesignature, '4');
  assert.deepEqual(values.accompaniment_tracks, ['guitar', 'drums']);
  assert.equal(sources[0].selected.jobId, 'take-a');
  assert.equal(sources[0].start, 2.125);
  assert.equal(sources[1].style, true);
  assert.equal(sources[1].end, 44);
  assert.equal(canEditMusicTransform({ kind: 'cover', assignment: { prompt: 'No source record' } }), false);
});

test('reference identity distinguishes excerpts and style playback uses the render duration limit', () => {
  const asset = ['song-id', 'mix.wav'];
  assert.equal(sourceExcerptIdentity(asset, {}, 80), sourceExcerptIdentity(asset, { start_time: 0, end_time: 80 }, 80));
  assert.notEqual(sourceExcerptIdentity(asset, { start_time: .25, end_time: 11 }, 80),
    sourceExcerptIdentity(asset, { start_time: 31, end_time: 44 }, 80));
  assert.deepEqual(styleExcerpt({ start_time: 14, end_time: 66 }, 80), { start_time: 14, end_time: 50 });
  assert.deepEqual(styleExcerpt({ start_time: 14 }, 34), { start_time: 14 });
  assert.deepEqual(styleExcerpt({}, 80), { end_time: 36 });
  assert.equal(styleExcerpt(null, 80), null);
});
