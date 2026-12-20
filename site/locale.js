import { runtimeMessages } from './locale-messages.js';
import { queueMessages } from './locale-queue-messages.js';
import { staticMessages } from './locale-static.js';
import { guideMessages } from './locale-guide.js';
import { splitMessages } from './locale-split.js';
import { videoMessages } from './locale-video.js';
import { mixMessages } from './locale-mix.js';
import { renderQueueMessages } from './locale-render-queue.js';
import { resultsMessages } from './locale-results.js';
import { recipeMessages } from './locale-recipe.js';
import { lyricVideoMessages } from './locale-lyric-video.js';
import { songPromptMessages } from './locale-song-prompt.js';
import { musicMessages } from './locale-music.js';
import { transformMessages } from './locale-transform.js';
import { conditioningMessages } from './locale-conditioning.js';
import { maskMessages } from './locale-masks.js';
import { videoTrimMessages } from './locale-video-trim.js';
import { queueReviewMessages } from './locale-queue-review.js';

export const LANGUAGES = Object.freeze({
  en: 'English', pl: 'Polski', de: 'Deutsch', fr: 'Français', it: 'Italiano', sv: 'Svenska', es: 'Español',
});

const preferenceKey = 'mymio.akustia.language';

function supportedLanguage(tag) {
  const code = tag?.toLowerCase().split('-')[0];
  return Object.hasOwn(LANGUAGES, code) ? code : undefined;
}

function loadLanguagePreference() {
  try {
    const saved = globalThis.localStorage?.getItem(preferenceKey);
    if (Object.hasOwn(LANGUAGES, saved)) return saved;
  } catch { /* This tab can still use an in-memory preference. */ }
  return 'auto';
}

let preference = loadLanguagePreference();

export function getLanguagePreference() {
  return preference;
}

export function getLanguage() {
  if (preference !== 'auto') return preference;
  const browser = globalThis.navigator;
  const languages = browser?.languages?.length ? browser.languages : [browser?.language];
  return languages.map(supportedLanguage).find(Boolean) ?? 'en';
}

export function setLanguagePreference(choice) {
  preference = Object.hasOwn(LANGUAGES, choice) ? choice : 'auto';
  try { globalThis.localStorage?.setItem(preferenceKey, preference); } catch { /* Leave the tab preference active. */ }
  return getLanguage();
}

function message(key, language) {
  return runtimeMessages[language]?.[key] ?? queueMessages[language]?.[key] ??
    guideMessages[language]?.[key] ?? staticMessages[language]?.[key] ?? videoMessages[language]?.[key] ??
    splitMessages[language]?.[key] ?? mixMessages[language]?.[key] ??
    renderQueueMessages[language]?.[key] ?? resultsMessages[language]?.[key] ?? recipeMessages[language]?.[key] ??
    lyricVideoMessages[language]?.[key] ?? songPromptMessages[language]?.[key] ?? musicMessages[language]?.[key] ??
    transformMessages[language]?.[key] ?? conditioningMessages[language]?.[key] ?? maskMessages[language]?.[key] ??
    videoTrimMessages[language]?.[key] ?? queueReviewMessages[language]?.[key];
}

export function t(key, values = {}) {
  const text = message(key, getLanguage()) ?? message(key, 'en') ?? key;
  return text.replace(/\{(\w+)\}/g, (token, name) => Object.hasOwn(values, name) ? String(values[name]) : token);
}

export function applyStaticTranslations() {
  document.documentElement.lang = getLanguage();
  for (const select of document.querySelectorAll('[data-language-options]')) {
    if (select.options.length === 1) {
      for (const [code, name] of Object.entries(LANGUAGES)) {
        const option = new Option(name, code);
        option.lang = code;
        select.add(option);
      }
    }
  }
  document.getElementById('interface-language').value = getLanguagePreference();
  for (const node of document.querySelectorAll('[data-i18n]')) {
    node.textContent = t(node.dataset.i18n);
  }
  for (const node of document.querySelectorAll('[data-i18n-aria]')) {
    node.setAttribute('aria-label', t(node.dataset.i18nAria));
  }
  for (const node of document.querySelectorAll('[data-i18n-placeholder]')) {
    node.placeholder = t(node.dataset.i18nPlaceholder);
  }
}
