import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runtimeMessages } from '../site/locale-messages.js';
import { queueMessages } from '../site/locale-queue-messages.js';
import { staticMessages } from '../site/locale-static.js';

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
  for (const dictionary of [staticMessages, runtimeMessages, queueMessages]) {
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
