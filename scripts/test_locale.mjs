import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runtimeMessages } from '../site/locale-messages.js';
import { queueMessages } from '../site/locale-queue-messages.js';
import { staticMessages } from '../site/locale-static.js';
import { guideMessages } from '../site/locale-guide.js';
import { splitMessages } from '../site/locale-split.js';
import { videoMessages } from '../site/locale-video.js';
import { mixMessages } from '../site/locale-mix.js';
import { renderQueueMessages } from '../site/locale-render-queue.js';
import { resultsMessages } from '../site/locale-results.js';
import { recipeMessages } from '../site/locale-recipe.js';
import { lyricVideoMessages } from '../site/locale-lyric-video.js';
import { songPromptMessages } from '../site/locale-song-prompt.js';
import { buildSongPrompt } from '../site/song-prompt.js';
import {
  ACCENT_ENGINE, DEFAULT_RESTORATION, DEREVERB_ENGINE, ENHANCEMENT_ENGINE, SEPARATION_ENGINE, preferredReference,
  restorationAvailable, restorationForTask, supportsPolishAccent, tasks, workflowModels, workflowTask,
} from '../site/workflows.js';

const locales = ['en', 'pl', 'de', 'fr', 'it', 'sv', 'es'];
const dictionaries = [staticMessages, runtimeMessages, queueMessages, guideMessages, videoMessages,
  splitMessages, mixMessages, renderQueueMessages, resultsMessages, recipeMessages, lyricVideoMessages, songPromptMessages];
const tokens = value => [...new Set(value.match(/\{\w+\}/g))].sort();
const browser = { languages: ['nl-NL', 'pl-PL', 'de-DE'] };
const saved = new Map();
Object.defineProperties(globalThis, {
  navigator: { configurable: true, value: browser },
  localStorage: { configurable: true, value: {
    getItem: key => saved.get(key),
    setItem: (key, value) => saved.set(key, value),
  } },
});
const { LANGUAGES, getLanguage, getLanguagePreference, setLanguagePreference, t } = await import('../site/locale.js');
const { remixSources } = await import('../site/mix-controls.js');
const { savedGuidePitch } = await import('../site/pre-swap-pitch.js');
const { renderGroupId } = await import('../site/jobs.js');
const { latestVersion } = await import('../site/results.js');

test('song prompt tags keep a dominant genre, custom influences, language and theme', () => {
  const idea = { topic: '  Święta w górach ', language: 'pl',
    genres: ['Polish highland folk', 'UK drill', 'Slow chamber waltz'] };
  const prompt = buildSongPrompt(idea);
  assert.match(prompt, /^Polish highland folk, UK drill influence, Slow chamber waltz influence, /);
  assert.match(prompt, /white-voice harmonies, sliding 808s/);
  assert.match(prompt, /Polish vocals, Polish lyrics, lyrical theme: Święta w górach$/);
  assert.equal(buildSongPrompt({ ...idea, genres: ['Folk'] }).startsWith('Folk, '), true);
  assert.match(buildSongPrompt(idea, ['bowed bass', 'Bowed bass', 'folk harmonies']), /bowed bass, folk harmonies/);
  assert.doesNotMatch(buildSongPrompt(idea, ['bowed bass']), /sliding 808s/);
});

test('song prompts require one to five distinct genres and keep their whole brief within the caption limit', () => {
  const idea = { topic: 'A winter evening', language: 'sv', genres: ['Folk'] };
  for (const [input, error] of [
    [{ ...idea, topic: ' ' }, /topicRequired/],
    [{ ...idea, language: 'auto' }, /languageRequired/],
    [{ ...idea, genres: [] }, /genreRequired/],
    [{ ...idea, genres: ['Folk', ' folk '] }, /duplicateGenre/],
    [{ ...idea, genres: ['Folk', 'Pop', 'Rock', 'Metal', 'Jazz', 'Soul'] }, /genreLimit/],
  ]) assert.throws(() => buildSongPrompt(input), error);
  const longIdea = { ...idea, topic: 'å'.repeat(360), genres: ['a', 'b', 'c', 'd', 'e'].map(value => value.repeat(120)) };
  const output = buildSongPrompt(longIdea, ['x'.repeat(180), 'bowed fiddle']);
  assert(output.length <= 1200);
  assert(longIdea.genres.every(genre => output.includes(genre)));
  assert.match(output, /Swedish lyrics, lyrical theme: å{360}$/);
});

test('video exports remain separate queue entries without taking the latest audio result', () => {
  const root = { id: 'song', kind: 'music', status: 'completed', created_at: 1, artifacts: [{ name: 'mix.wav' }] };
  const mix = { ...root, id: 'remix', kind: 'remix', song_job_id: root.id, parent_job_id: root.id, created_at: 2 };
  const first = { ...mix, id: 'video-1', kind: 'video', parent_job_id: mix.id, created_at: 3,
    artifacts: [{ name: 'quick-video.mp4' }] };
  const second = { ...first, id: 'video-2', created_at: 4 };
  const jobs = [root, mix, first, second];
  const ids = new Set(jobs.map(job => job.id));
  assert.deepEqual(jobs.map(job => renderGroupId(job, ids)), ['song', 'song', 'video-1', 'video-2']);
  assert.equal(first.parent_job_id, mix.id);
  assert.equal(latestVersion(jobs, 'audio'), mix);
  assert.equal(latestVersion(jobs, 'video'), second);
  assert.equal(latestVersion(jobs), second);
});

test('finished vocals and completed splits offer the right starting point for a remix', () => {
  const render = (id, kind, names, assignment) => ({
    id, kind, status: 'completed', artifacts: names.map(name => ({ name })), assignment,
  });
  const split = render('split', 'split', ['vocals.wav', 'backing.wav', 'vocal-stage-restoration.wav']);
  const legacy = render('swap', 'split-replace', ['vocals.wav', 'original-vocals.wav'], { source_job: 'split' });
  const solo = render('solo', 'vocals', ['vocals.wav', 'dry-vocals.wav']);
  assert.deepEqual(remixSources(split, [split]), {
    tracks: ['vocal-stage-restoration.wav', 'vocals.wav'], hasBacking: true,
  });
  assert.deepEqual(remixSources(legacy, [split, legacy]), {
    tracks: ['vocals.wav', 'original-vocals.wav'], hasBacking: true,
  });
  assert.deepEqual(remixSources(solo, [solo]), { tracks: ['dry-vocals.wav'], hasBacking: false });
  assert.equal(remixSources(render('music', 'music', ['mix.wav']), []), null);
});

test('pitch retakes follow the converted vocal through finished remix versions', () => {
  const replacement = {
    id: 'original', kind: 'replace', status: 'completed', retry_available: true,
    artifacts: [{ name: 'original-vocals.wav' }, { name: 'backing.wav' }],
    assignment: { voice: 'profile' },
  };
  const remix = {
    id: 'mix', kind: 'remix', status: 'completed',
    assignment: { source_job: replacement.id, stem: 'dry-vocals.wav' },
  };
  assert.equal(savedGuidePitch(remix, [replacement, remix]), 0);
  assert.equal(savedGuidePitch({ ...remix, pre_swap_pitch_editable: true, pre_swap_pitch: -3 }, []), -3);
  assert.equal(savedGuidePitch({ ...remix, assignment: { ...remix.assignment, stem: 'original-vocals.wav' } },
    [replacement]), undefined);
  assert.equal(savedGuidePitch({ ...replacement, assignment: { voice: 'profile', accent_conversion: true } }, []), undefined);
});

test('every interface message has a translation and matching placeholders', () => {
  assert.deepEqual(Object.keys(LANGUAGES), locales);
  const messageKeys = new Set();
  for (const dictionary of dictionaries) {
    assert.deepEqual(Object.keys(dictionary).sort(), locales.toSorted());
    const keys = Object.keys(dictionary.en).sort();
    for (const key of keys) {
      assert(!messageKeys.has(key), `Duplicate message ${key}`);
      messageKeys.add(key);
    }
    for (const locale of locales) {
      const messages = dictionary[locale];
      assert.deepEqual(Object.keys(messages).sort(), keys, locale);
      for (const key of keys) {
        assert(messages[key].trim(), `${locale}.${key} is empty`);
        assert.deepEqual(tokens(messages[key]), tokens(dictionary.en[key]), `${locale}.${key}`);
      }
    }
  }
  const html = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8');
  for (const [, key] of html.matchAll(/\bdata-i18n(?:-aria|-placeholder)?="([^"]+)"/g)) {
    assert(messageKeys.has(key), `Missing message for HTML key ${key}`);
  }
});

test('each workflow picks its own model requirements and a translated guide', () => {
  const cases = [
    ['music', false, false, ['ace-step']],
    ['vocals', false, false, ['ace-step', SEPARATION_ENGINE]],
    ['vocals', true, false, ['ace-step', SEPARATION_ENGINE, DEREVERB_ENGINE, ENHANCEMENT_ENGINE, DEFAULT_RESTORATION, 'seed-vc']],
    ['vocals', true, true, [DEREVERB_ENGINE, ENHANCEMENT_ENGINE, DEFAULT_RESTORATION, 'seed-vc']],
    ['replace', true, false, [SEPARATION_ENGINE, DEREVERB_ENGINE, ENHANCEMENT_ENGINE, DEFAULT_RESTORATION, 'seed-vc']],
    ['replace', false, false, [SEPARATION_ENGINE]],
    ['replace', true, false, [SEPARATION_ENGINE, DEREVERB_ENGINE, ENHANCEMENT_ENGINE, DEFAULT_RESTORATION, ACCENT_ENGINE], true],
  ];
  for (const [kind, profile, hasGuide, models, accent = false] of cases) {
    const id = workflowTask(kind, profile, hasGuide, accent);
    const task = tasks[id];
    assert.deepEqual(workflowModels(id), models);
    const keys = [task.label, 'guide.input.' + task.input, 'guide.process.' + task.process, 'guide.output.' + task.output];
    for (const locale of locales) {
      setLanguagePreference(locale);
      for (const key of keys) assert.notEqual(t(key), key);
    }
  }
  setLanguagePreference('auto');
});

test('the selected restorer is required only between cleanup and a saved-voice conversion', () => {
  for (const id of ['generated-guide', 'recorded-guide', 'replace-voice', 'replace-accent']) {
    assert.equal(restorationForTask(id), 'mossformer-sr');
    assert.equal(restorationForTask(id, 'invalid'), 'mossformer-sr');
    assert.equal(restorationForTask(id, 'storm'), 'storm');
    const models = workflowModels(id, 'storm');
    assert.equal(models[models.indexOf(ENHANCEMENT_ENGINE) + 1], 'storm');
    assert(!models.includes('apollo'));
  }
  for (const id of ['music', 'designed-vocal', 'replace-file']) {
    assert.equal(restorationForTask(id, 'storm'), undefined);
    assert(!workflowModels(id, 'storm').includes('storm'));
    assert(!workflowModels(id).includes('apollo'));
  }
});

test('bypassed stages do not block conversion on unused models', () => {
  assert.deepEqual(workflowModels('recorded-guide', 'storm', { dereverb: false, denoise: false, restore: false }),
    ['seed-vc']);
  assert.deepEqual(workflowModels('replace-accent', 'apollo', { dereverb: false, denoise: true, restore: false }),
    [SEPARATION_ENGINE, ENHANCEMENT_ENGINE, ACCENT_ENGINE]);
});

test('pre-swap stages start collapsed and expose independent controls in processing order', () => {
  const html = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8');
  for (const id of ['vocal-processing', 'singer-vocal-processing']) {
    const settings = html.match(new RegExp(`<details id="${id}"[^>]* hidden>`))?.[0];
    assert(settings, 'vocal processing starts hidden and collapsed');
    assert.doesNotMatch(settings, /\bopen\b/);
  }
  const template = html.match(/<template id="vocal-processing-template">([\s\S]*?)<\/template>/)?.[1];
  assert(template);
  const toggles = [...template.matchAll(/data-vocal-gain="([^"]+)">\s*<label[^>]*><input type="checkbox"([^>]*)>/g)];
  assert.deepEqual(toggles.map(([, id, attributes]) => [id, /\bchecked\b/.test(attributes)]), [
    ['auto_gain', false], ['gain_rider', false], ['dynamics', true],
  ]);
  const modes = [...template.matchAll(/<select><option value="automatic"[^>]*>[^<]*<\/option><option value="manual"/g)];
  assert.equal(modes.length, 2);
  assert.match(template, /data-vocal-field="auto_gain_lufs"[^>]*value="-18"/);
  assert.match(template, /data-vocal-field="rider_target_dbfs"[^>]*value="-18"/);
  assert.match(template, /data-vocal-field="rider_range_db"[^>]*min="3" max="6"[^>]*value="4"/);
});

test('restorer availability follows model setup and readiness in the host catalog', () => {
  const catalog = { engines: {
    apollo: { ready: false, can_setup: true }, storm: { ready: false, can_setup: false },
  } };
  assert.equal(restorationAvailable(catalog, 'apollo'), true);
  assert.equal(restorationAvailable(catalog, 'storm'), false);
  assert.equal(restorationAvailable({ engines: {} }, 'apollo'), false);
  assert.equal(restorationAvailable({ engines: { storm: { ready: true, can_setup: false } } }, 'storm'), true);
});

test('Polish accent is opt-in and uses a separate model only for a saved-voice replacement', () => {
  assert.equal(supportsPolishAccent(undefined), false);
  assert.equal(supportsPolishAccent({ vocal_languages: ['pl'], engines: { 'seed-vc': { ready: true } } }), false);
  assert.equal(supportsPolishAccent({ vocal_languages: ['en'], engines: { [ACCENT_ENGINE]: { ready: true } } }), false);
  assert.equal(supportsPolishAccent({ vocal_languages: ['pl'], engines: { [ACCENT_ENGINE]: { ready: false } } }), true);
  assert.equal(workflowTask('replace', true, false), 'replace-voice');
  assert.equal(workflowTask('replace', true, false, true), 'replace-accent');
  assert.equal(workflowTask('replace', false, false, true), 'replace-file');
  assert.equal(workflowTask('vocals', true, false, true), 'generated-guide');
});

test('saved singing voices prefer a longer take that fits the model and the selected language', () => {
  const short = { id: 'speech', duration: 7.46, language: 'pl' };
  const full = { id: 'singing', duration: 24, language: 'pl-PL' };
  const capped = { id: 'over-limit', duration: 30, language: 'pl' };
  const otherLanguage = { id: 'english', duration: 25, language: 'en' };
  const legacy = { id: 'legacy' };
  assert.equal(preferredReference([short, capped, full, otherLanguage], 'pl'), full);
  assert.equal(preferredReference([short, capped, full, otherLanguage], 'auto'), otherLanguage);
  assert.equal(preferredReference([short, full, otherLanguage], 'en-US'), otherLanguage);
  assert.equal(preferredReference([short, otherLanguage], 'pl'), short);
  assert.equal(preferredReference([short, capped], 'pl'), capped);
  assert.equal(preferredReference([short, legacy], 'pl'), short);
  assert.equal(preferredReference([legacy], 'auto'), legacy);
  assert.equal(preferredReference([], 'auto'), null);
});

test('automatic locale follows browser preferences and a manual selection survives reload', async () => {
  assert.equal(setLanguagePreference('auto'), 'pl');
  assert.equal(t('interfaceLanguage'), staticMessages.pl.interfaceLanguage);
  assert.equal(setLanguagePreference('sv'), 'sv');
  assert.equal(getLanguagePreference(), 'sv');
  assert.equal(saved.get('mymio.akustia.language'), 'sv');
  browser.languages = ['ja-JP', 'pt-BR'];
  assert.equal(getLanguage(), 'sv');
  const reloadedLocale = await import('../site/locale.js?reload');
  assert.equal(reloadedLocale.getLanguage(), 'sv');
  assert.equal(setLanguagePreference('unsupported'), 'en');
  assert.equal(getLanguagePreference(), 'auto');
});

test('the shared vocal workspace prepares the singer tracks before splitting', () => {
  const html = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8');
  assert.match(html, /name="replace-style" value="split"/);
  assert.doesNotMatch(html, /id="tab-split"/);
  const voiceStages = [...html.matchAll(/data-vocal-stage="([^"]+)"/g)].map(match => match[1]);
  assert.deepEqual(voiceStages, ['high_pass', 'dereverb', 'denoise', 'low_pass', 'restore']);
  assert.deepEqual(workflowModels('split-mix', 'storm'), [
    SEPARATION_ENGINE, DEREVERB_ENGINE, ENHANCEMENT_ENGINE, 'storm', 'singer-split',
  ]);
  assert.deepEqual(workflowModels('split-replace'), ['seed-vc']);
});

test('model names are absent from visible translations and initial HTML labels', () => {
  const modelName = /\b(?:ACE[- ]Step|BS[- ]RoFormer|Mel[- ]Band|FRCRN|ViperX|MossFormer2|Seed[- ]VC|Apollo|StoRM|DiariZen|WavLM)\b/i;
  for (const dictionary of dictionaries) {
    for (const messages of Object.values(dictionary)) {
      for (const [key, message] of Object.entries(messages)) assert.doesNotMatch(message, modelName, key);
    }
  }
  const html = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8');
  assert.doesNotMatch(html.replace(/<[^>]+>/g, ''), modelName);
});
