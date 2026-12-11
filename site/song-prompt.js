import { t } from './locale.js';

const languages = {
  en: 'English', pl: 'Polish', de: 'German', fr: 'French', it: 'Italian', sv: 'Swedish', es: 'Spanish',
};
const maxGenres = 5;
const maxPrompt = 1200;
const presets = {
  pop: ['Pop', 'melodic hook', 'clear verse and chorus'],
  rock: ['Rock', 'electric guitars', 'driving live drums'],
  indie: ['Indie', 'intimate arrangement', 'textured production'],
  folk: ['Folk', 'acoustic strings', 'storytelling vocals'],
  'polish-highland-folk': ['Polish highland folk', 'acoustic fiddle', 'open-throated white-voice harmonies'],
  'slavic-folk': ['Slavic folk', 'modal melody', 'acoustic strings'],
  country: ['Country', 'acoustic guitar', 'storytelling vocals'],
  'hip-hop': ['Hip-hop', 'syncopated kick and snare', 'rhythmic vocal delivery'],
  'uk-drill': ['UK drill', 'sliding 808s', 'offbeat percussion'],
  trap: ['Trap', 'deep 808 bass', 'rolling hi-hats'],
  rnb: ['R&B', 'warm keys', 'syncopated bass'],
  soul: ['Soul', 'expressive vocal phrasing', 'warm rhythm section'],
  jazz: ['Jazz', 'upright bass', 'swing phrasing'],
  blues: ['Blues', 'expressive guitar fills', 'blues phrasing'],
  classical: ['Classical', 'acoustic chamber instrumentation', 'dynamic phrasing'],
  electronic: ['Electronic', 'synth textures', 'programmed percussion'],
  house: ['House', 'four-on-the-floor kick', 'syncopated bass'],
  techno: ['Techno', 'repeating synth figures', 'driving electronic percussion'],
  'drum-and-bass': ['Drum and bass', 'fast breakbeats', 'deep bass'],
  hardstyle: ['Hardstyle', 'distorted pitched kicks', 'melodic builds'],
  metal: ['Metal', 'distorted guitar riffs', 'heavy drums'],
  metalcore: ['Metalcore', 'down-tuned guitars', 'rhythmic breakdowns'],
  reggae: ['Reggae', 'offbeat guitar', 'deep bass'],
  funk: ['Funk', 'syncopated bass', 'tight rhythm guitar'],
  latin: ['Latin', 'syncopated percussion', 'rhythmic guitar'],
  ambient: ['Ambient', 'slow evolving textures', 'spacious production'],
  cinematic: ['Cinematic', 'dynamic ensemble layers', 'atmospheric arrangement'],
};
const presetDetails = new Map(Object.values(presets).map(([label, ...tags]) => [label.toLowerCase(), tags]));
const clean = value => typeof value === 'string' ? value.normalize('NFC').trim().replace(/\s+/gu, ' ') : '';
const genreKey = value => clean(value).normalize('NFKC').toLowerCase();

export function buildSongPrompt({ topic, language, genres }, suggestedTags) {
  const theme = clean(topic);
  if (!theme || theme.length > 360) throw new Error('songPrompt.topicRequired');
  if (!Object.hasOwn(languages, language)) throw new Error('songPrompt.languageRequired');
  const styles = genres.map(clean).filter(Boolean);
  if (!styles.length) throw new Error('songPrompt.genreRequired');
  if (styles.length > maxGenres) throw new Error('songPrompt.genreLimit');
  if (styles.some(style => style.length > 120)) throw new Error('songPrompt.customRequired');
  if (new Set(styles.map(genreKey)).size !== styles.length) throw new Error('songPrompt.duplicateGenre');

  const opening = [styles[0], ...styles.slice(1).map(style => style + ' influence')];
  const ending = [languages[language] + ' vocals', languages[language] + ' lyrics', 'lyrical theme: ' + theme];
  // Give the primary genre its own vocabulary and choose just one cue per influence.
  const candidates = suggestedTags ?? styles.flatMap((style, index) =>
    (presetDetails.get(genreKey(style)) ?? []).slice(0, index === 0 ? 2 : 1));
  const seen = new Set([...opening, ...ending, ...styles].map(genreKey));
  for (const candidate of candidates) {
    const tag = clean(candidate);
    const key = genreKey(tag);
    if (tag && !seen.has(key) && [...opening, tag, ...ending].join(', ').length <= maxPrompt) {
      opening.push(tag);
      seen.add(key);
    }
  }
  return [...opening, ...ending].join(', ');
}

export function bindSongPrompt({ request, refinement, currentLanguage, hasDescription, apply }) {
  const byId = id => document.getElementById('song-prompt-' + id);
  const dialog = byId('dialog');
  const form = byId('form');
  const panels = [...form.querySelectorAll('[data-song-prompt-step]')];
  const tabs = [...dialog.querySelectorAll('[data-song-prompt-tab]')];
  const topic = byId('topic');
  const language = byId('language');
  const preset = byId('preset');
  const custom = byId('custom');
  const addPreset = byId('add-preset');
  const addCustom = byId('add-custom');
  const list = byId('genres');
  const preview = byId('preview');
  const next = byId('next');
  const back = byId('back');
  const refine = byId('refine');
  let step = 0;
  let status;
  let fingerprint;
  let inference;
  const genres = [];

  for (const id of Object.keys(presets)) {
    const option = new Option(t('songPrompt.genre.' + id), id);
    option.dataset.i18n = 'songPrompt.genre.' + id;
    preset.add(option);
  }

  function setStatus(key, error = false) {
    status = { key, error };
    const notice = byId('status');
    notice.classList.toggle('error', error);
    notice.hidden = !key;
    notice.textContent = key ? t(key) : '';
  }

  function updateChoices() {
    const full = genres.length === maxGenres;
    byId('genre-count').textContent = t(full ? 'songPrompt.genreLimit' : 'songPrompt.genreCount',
      { count: genres.length });
    for (const option of preset.options) {
      option.disabled = Boolean(option.value && genres.some(({ text }) => genreKey(text) === genreKey(presets[option.value][0])));
    }
    preset.disabled = custom.disabled = full;
    addPreset.disabled = full || !preset.value;
    addCustom.disabled = full || !clean(custom.value);
  }

  function updateGenres() {
    list.hidden = !genres.length;
    list.replaceChildren(...genres.map(({ id, text }, index) => {
      const item = document.createElement('li');
      const remove = document.createElement('button');
      const label = id ? t('songPrompt.genre.' + id) : text;
      const cross = document.createElement('span');
      cross.textContent = '×';
      cross.setAttribute('aria-hidden', 'true');
      remove.type = 'button';
      remove.append(label, cross);
      remove.setAttribute('aria-label', t('songPrompt.removeGenre', { genre: label }));
      remove.addEventListener('click', () => {
        genres.splice(index, 1);
        setStatus();
        updateGenres();
        (list.children[Math.min(index, genres.length - 1)]?.firstElementChild ?? preset).focus();
      });
      item.append(remove);
      return item;
    }));
    updateChoices();
  }

  function addGenre(id, text) {
    if (genres.length === maxGenres) {
      setStatus('songPrompt.genreLimit', true);
      return false;
    }
    if (genres.some(genre => genreKey(genre.text) === genreKey(text))) {
      setStatus('songPrompt.duplicateGenre', true);
      return false;
    }
    genres.push({ id, text });
    setStatus();
    updateGenres();
    return true;
  }

  function addSelectedPreset() {
    const id = preset.value;
    if (!id || !addGenre(id, presets[id][0])) return false;
    preset.value = '';
    updateChoices();
    return true;
  }

  function addTypedGenre() {
    const text = clean(custom.value);
    if (!text) {
      setStatus('songPrompt.customRequired', true);
      return false;
    }
    if (!addGenre(null, text)) return false;
    custom.value = '';
    updateChoices();
    return true;
  }

  function updateActions() {
    back.hidden = step === 0;
    next.textContent = t(step === 0 ? 'songPrompt.next' : step === 1 ? 'songPrompt.build' :
      hasDescription() ? 'songPrompt.replace' : 'songPrompt.use');
    next.disabled = step === 2 && (!preview.value.trim() || Boolean(inference));
  }

  function refreshModel() {
    const model = refinement();
    byId('ai').hidden = !model?.ready;
    byId('setup').hidden = !model || model.ready;
    if (model?.setup_url?.startsWith('/live/')) byId('setup-link').href = model.setup_url;
    preview.readOnly = Boolean(inference);
    refine.disabled = Boolean(inference) || !preview.value.trim();
    updateActions();
  }

  function showStep(index, focus = true) {
    step = index;
    for (const [position, panel] of panels.entries()) {
      panel.hidden = position !== step;
      if (position === step) tabs[position].setAttribute('aria-current', 'step');
      else tabs[position].removeAttribute('aria-current');
    }
    setStatus();
    refreshModel();
    if (focus) [topic, preset.disabled ? next : preset, preview][step].focus();
  }

  function values() {
    return { topic: clean(topic.value), language: language.value, genres: genres.map(({ text }) => text) };
  }

  function stopRefinement() {
    inference?.abort();
    inference = undefined;
  }

  addPreset.addEventListener('click', addSelectedPreset);
  addCustom.addEventListener('click', addTypedGenre);
  preset.addEventListener('change', updateChoices);
  custom.addEventListener('input', updateChoices);
  custom.addEventListener('keydown', event => {
    if (event.key === 'Enter' && clean(custom.value)) {
      event.preventDefault();
      addTypedGenre();
    }
  });
  preview.addEventListener('input', refreshModel);
  back.addEventListener('click', () => {
    stopRefinement();
    showStep(step - 1);
  });
  dialog.addEventListener('close', stopRefinement);
  form.addEventListener('submit', event => {
    event.preventDefault();
    if (step === 0) {
      if (!clean(topic.value)) {
        setStatus('songPrompt.topicRequired', true);
        topic.focus();
      } else if (!language.value) {
        setStatus('songPrompt.languageRequired', true);
        language.focus();
      } else showStep(1);
      return;
    }
    if (step === 1) {
      if (preset.value && !addSelectedPreset()) return;
      if (clean(custom.value) && !addTypedGenre()) return;
      const input = values();
      try {
        const built = buildSongPrompt(input);
        const key = JSON.stringify(input);
        if (key !== fingerprint) preview.value = built;
        fingerprint = key;
        showStep(2);
      } catch (error) {
        setStatus(error.message, true);
        preset.focus();
      }
      return;
    }
    if (!preview.value.trim() || inference) return;
    dialog.close();
    apply(preview.value.trim(), language.value);
  });

  refine.addEventListener('click', async () => {
    if (inference || !refinement()?.ready || !preview.value.trim()) return;
    const controller = new AbortController();
    inference = controller;
    const input = values();
    setStatus('songPrompt.refining');
    refreshModel();
    try {
      const result = await request('/song-prompt/refine', {
        method: 'POST', body: { ...input, prompt: preview.value.trim() }, signal: controller.signal,
      });
      if (inference !== controller || controller.signal.aborted) return;
      if (!Array.isArray(result.tags) || !result.tags.some(tag => clean(tag))) {
        setStatus('songPrompt.refineFailed', true);
        return;
      }
      preview.value = buildSongPrompt(input, result.tags);
      setStatus('songPrompt.refined');
    } catch {
      if (!controller.signal.aborted) setStatus('songPrompt.refineFailed', true);
    } finally {
      if (inference === controller) {
        inference = undefined;
        refreshModel();
      }
    }
  });

  return {
    open() {
      if (dialog.open) return;
      const selected = currentLanguage();
      if (Object.hasOwn(languages, selected)) language.value = selected;
      updateGenres();
      showStep(0, false);
      dialog.showModal();
      topic.focus();
    },
    localize() {
      updateGenres();
      refreshModel();
      if (status) setStatus(status.key, status.error);
    },
    refreshModel,
  };
}
