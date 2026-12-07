import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runtimeMessages } from '../site/locale-messages.js';
import { queueMessages } from '../site/locale-queue-messages.js';
import { staticMessages } from '../site/locale-static.js';
import { guideMessages } from '../site/locale-guide.js';
import { videoMessages } from '../site/locale-video.js';
import {
  ACCENT_ENGINE, CLEANUP_ENGINE, DEFAULT_RESTORATION, SEPARATION_ENGINE, preferredReference,
  restorationAvailable, restorationForTask, supportsPolishAccent, tasks, workflowModels, workflowTask,
} from '../site/workflows.js';

const locales = ['en', 'pl', 'de', 'fr', 'it', 'sv', 'es'];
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

test('every interface message has a translation and matching placeholders', () => {
  assert.deepEqual(Object.keys(LANGUAGES), locales);
  const messageKeys = new Set();
  for (const dictionary of [staticMessages, runtimeMessages, queueMessages, guideMessages, videoMessages]) {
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
    ['vocals', true, false, ['ace-step', SEPARATION_ENGINE, CLEANUP_ENGINE, DEFAULT_RESTORATION, 'seed-vc']],
    ['vocals', true, true, [CLEANUP_ENGINE, DEFAULT_RESTORATION, 'seed-vc']],
    ['replace', true, false, [SEPARATION_ENGINE, CLEANUP_ENGINE, DEFAULT_RESTORATION, 'seed-vc']],
    ['replace', false, false, [SEPARATION_ENGINE]],
    ['replace', true, false, [SEPARATION_ENGINE, CLEANUP_ENGINE, DEFAULT_RESTORATION, ACCENT_ENGINE], true],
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
    assert.equal(restorationForTask(id), 'apollo');
    assert.equal(restorationForTask(id, 'invalid'), 'apollo');
    assert.equal(restorationForTask(id, 'storm'), 'storm');
    const models = workflowModels(id, 'storm');
    assert.equal(models[models.indexOf(CLEANUP_ENGINE) + 1], 'storm');
    assert(!models.includes('apollo'));
  }
  for (const id of ['music', 'designed-vocal', 'replace-file']) {
    assert.equal(restorationForTask(id, 'storm'), undefined);
    assert(!workflowModels(id, 'storm').includes('storm'));
    assert(!workflowModels(id).includes('apollo'));
  }
});

test('pre-swap stages start collapsed and expose independent controls in processing order', () => {
  const html = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8');
  const settings = html.match(/<details id="vocal-processing"[^>]* hidden>[\s\S]*?<\/details>/)?.[0];
  assert(settings, 'vocal processing starts hidden for non-conversion workflows');
  assert.doesNotMatch(settings, /<details[^>]+\bopen\b/);
  const toggles = [...settings.matchAll(/<input id="([^"]+)" type="checkbox"([^>]*)>/g)];
  assert.deepEqual(toggles.map(([, id, attributes]) => [id, /\bchecked\b/.test(attributes)]), [
    ['vocal-auto-gain', false], ['vocal-gain-rider', false], ['vocal-dynamics', true],
  ]);
  assert.match(settings, /id="vocal-auto-gain-lufs"[^>]*value="-18"/);
  assert.doesNotMatch(settings, /id="vocal-rider-target-dbfs"[^>]*\bvalue=/);
  assert.match(settings, /id="vocal-rider-range-db"[^>]*min="3" max="6"[^>]*value="4"/);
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
