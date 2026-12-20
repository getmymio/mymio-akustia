import { t } from './locale.js';
import { expansionTimeout, paintMusicalMetadata, paintPromptTags, paintPromptTips } from './conditioning-ui.js';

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

export function addSongPromptSuggestions(prompt, suggestions) {
  let result = prompt.trimEnd();
  const known = new Set(result.split(/[,\n]/).map(genreKey));
  for (const text of suggestions) {
    const tag = clean(text);
    const key = genreKey(tag);
    if (!tag || known.has(key) || result.length + tag.length + 2 > maxPrompt) continue;
    result += ', ' + tag;
    known.add(key);
  }
  return result;
}

export function buildSongPrompt({ topic, language, genres, context = 'song' }, suggestedTags) {
  const theme = clean(topic);
  if (!theme || theme.length > 360) throw new Error(context === 'song' ? 'songPrompt.topicRequired' : 'songPrompt.describeRequired');
  if (context === 'repaint') return theme;
  const usesVocals = context === 'song';
  if (usesVocals && !Object.hasOwn(languages, language)) throw new Error('songPrompt.languageRequired');
  const styles = genres.map(clean).filter(Boolean);
  if (!styles.length) throw new Error('songPrompt.genreRequired');
  if (styles.length > maxGenres) throw new Error('songPrompt.genreLimit');
  if (styles.some(style => style.length > 120)) throw new Error('songPrompt.customRequired');
  if (new Set(styles.map(genreKey)).size !== styles.length) throw new Error('songPrompt.duplicateGenre');

  const opening = [styles[0], ...styles.slice(1).map(style => style + ' influence')];
  const ending = usesVocals
    ? [languages[language] + ' vocals', languages[language] + ' lyrics', 'lyrical theme: ' + theme]
    : [context === 'accompaniment' ? 'instrumental backing for the existing performance' : 'instrumental only', theme];
  // Give the primary genre its own vocabulary and choose just one cue per influence.
  const candidates = suggestedTags ?? styles.flatMap((style, index) =>
    (presetDetails.get(genreKey(style)) ?? []).slice(0, index === 0 ? 2 : 1));
  const seen = new Set([...opening, ...ending, ...styles].map(genreKey));
  for (const candidate of candidates) {
    const tag = clean(candidate);
    if (!usesVocals && /\b(?:vocals?|choir|singing|lyrics|white-voice)\b/i.test(tag)) continue;
    const key = genreKey(tag);
    if (tag && !seen.has(key) && [...opening, tag, ...ending].join(', ').length <= maxPrompt) {
      opening.push(tag);
      seen.add(key);
    }
  }
  return [...opening, ...ending].join(', ');
}

// One undo per editor. Editing a field or loading another draft invalidates it.
export function bindPromptEditor({ prompt, lyrics, language, rewrite, undo, onChange }) {
  const fields = [prompt, lyrics, language, rewrite];
  let previous;
  function clear() {
    previous = undefined;
    undo.hidden = true;
  }
  for (const field of fields) {
    field.addEventListener('input', clear);
    field.addEventListener('change', clear);
  }
  function write(values, message) {
    clear();
    const changed = fields.filter((field, index) => values[index] !== undefined && values[index] !== field.value);
    fields.forEach((field, index) => {
      if (values[index] !== undefined) field.value = values[index];
    });
    for (const field of changed) field.dispatchEvent(new Event(field === language ? 'change' : 'input', { bubbles: true }));
    onChange(message);
    prompt.focus();
    return changed.length > 0;
  }
  undo.addEventListener('click', () => {
    if (previous) write(previous, 'songPrompt.restored');
  });
  return {
    clear,
    apply(text, selectedLanguage, prepared, words) {
      const original = fields.map(field => field.value);
      if (write([text, words, selectedLanguage || undefined, prepared ? 'off' : undefined],
        words ? 'songPrompt.appliedBoth' : 'songPrompt.applied')) {
        previous = original;
        undo.hidden = false;
      }
    },
  };
}

export function bindSongPrompt({ request, refinement, currentLanguage, availableLanguages, hasDescription, apply,
  getBrief, openSetup, getContext = () => 'song' }) {
  const byId = id => document.getElementById('song-prompt-' + id);
  const dialog = byId('dialog');
  const form = byId('form');
  const panels = [...form.querySelectorAll('[data-song-prompt-step]')];
  const tabs = [...dialog.querySelectorAll('[data-song-prompt-tab]')];
  const topic = byId('topic');
  const language = byId('language');
  const preset = byId('preset');
  const custom = byId('custom');
  const primary = byId('primary');
  const addPreset = byId('add-preset');
  const addCustom = byId('add-custom');
  const list = byId('genres');
  const preview = byId('preview');
  const next = byId('next');
  const back = byId('back');
  const refine = byId('refine');
  const expand = byId('expand');
  const words = byId('lyrics');
  const useLyrics = byId('use-lyrics');
  const restore = byId('restore');
  let step = 0;
  let status;
  let fingerprint;
  let inference;
  let languageEdited = false;
  let editedPreview = false;
  let prepared = false;
  let direct = false;
  let draftKey;
  let previousPreview;
  let suggestions;
  let context = 'song';
  const genres = [];
  const contextDrafts = new Map();

  const canWriteLyrics = () => context === 'song' || context === 'repaint';
  const hasBrief = () => Boolean(preview.value.trim() || (direct && canWriteLyrics() && getBrief().lyrics));
  const applyLyrics = () => canWriteLyrics() && !byId('lyrics-review').hidden && useLyrics.checked;

  function paintSuggestions() {
    const withWords = canWriteLyrics() && typeof suggestions?.words === 'string';
    const original = withWords ? getBrief().lyrics : '';
    const before = byId('original-lyrics');
    before.hidden = !original || original === suggestions?.words;
    before.open = false;
    before.querySelector('pre').textContent = original || '';
    byId('lyrics-review').hidden = !withWords;
    words.value = withWords ? suggestions.words : '';
    useLyrics.checked = withWords && Boolean(suggestions.include);
    paintPromptTags(byId('tags'), suggestions?.tags);
    paintPromptTips(byId('tips'), suggestions?.tips);
    const details = byId('suggestions');
    const metadata = details.querySelector('dl');
    paintMusicalMetadata(metadata, suggestions?.metadata ?? {});
    details.hidden = !metadata.children.length;
    details.open = false;
  }

  function chooseContext(typed = false) {
    const selected = getContext();
    const key = getBrief().workflow + '/' + selected;
    if (!direct && !typed && key === draftKey) return;
    if (!direct && draftKey) contextDrafts.set(draftKey, { topic: topic.value, language: language.value,
      preset: preset.value, custom: custom.value, preview: preview.value, fingerprint, languageEdited,
      editedPreview, previousPreview, prepared, suggestions, genres: genres.slice() });
    context = selected;
    direct = typed;
    draftKey = key;
    const draft = !direct && contextDrafts.get(key);
    topic.value = draft?.topic || '';
    language.value = draft?.language || '';
    preset.value = draft?.preset || '';
    custom.value = draft?.custom || '';
    preview.value = draft?.preview || '';
    fingerprint = draft?.fingerprint;
    languageEdited = Boolean(draft?.languageEdited);
    editedPreview = Boolean(draft?.editedPreview);
    prepared = Boolean(draft?.prepared);
    previousPreview = draft?.previousPreview;
    suggestions = draft?.suggestions;
    genres.splice(0, genres.length, ...(draft?.genres || []));
  }

  function paintContext() {
    const song = context === 'song';
    const repaint = context === 'repaint';
    dialog.querySelector('.song-prompt-steps').hidden = direct;
    byId('title').dataset.i18n = direct ? 'songPrompt.stepReview' : song ? 'songPrompt.heading' : repaint ? 'songPrompt.editHeading' : 'songPrompt.trackHeading';
    byId('topic-label').dataset.i18n = song ? 'songPrompt.topic' : repaint ? 'songPrompt.editTopic' : 'songPrompt.trackTopic';
    tabs[0].dataset.i18n = song ? 'songPrompt.stepIdea' : repaint ? 'songPrompt.editStep' : 'songPrompt.trackStep';
    for (const node of [byId('title'), byId('topic-label'), tabs[0]]) node.textContent = t(node.dataset.i18n);
    topic.dataset.i18nPlaceholder = song ? 'songPrompt.topicPlaceholder' :
      repaint ? 'transform.example.repaint' : 'songPrompt.trackPlaceholder';
    topic.placeholder = t(topic.dataset.i18nPlaceholder);
    language.closest('label').hidden = !song;
    language.required = song;
    tabs[1].hidden = repaint;
  }

  for (const id of Object.keys(presets)) {
    const option = new Option(t('songPrompt.genre.' + id), id);
    option.dataset.i18n = 'songPrompt.genre.' + id;
    preset.add(option);
  }

  function setStatus(key, error = false, field) {
    const notice = byId('status');
    if (status?.field && status.field !== field) {
      status.field.removeAttribute('aria-invalid');
      status.field.removeAttribute('aria-errormessage');
    }
    status = { key, error, field };
    if (field) {
      field.setAttribute('aria-invalid', 'true');
      field.setAttribute('aria-errormessage', notice.id);
    }
    notice.classList.toggle('error', error);
    notice.hidden = !key;
    const message = key ? t(key) : '';
    if (notice.textContent !== message) notice.textContent = message;
  }

  function selectedLanguages() {
    const supported = availableLanguages?.();
    return Array.isArray(supported) && supported.length ? supported : Object.keys(languages);
  }

  function validateLanguage() {
    if (direct || context !== 'song') return true;
    if (!language.value) {
      setStatus('songPrompt.languageRequired', true, language);
      language.focus();
      return false;
    }
    if (!selectedLanguages().includes(language.value)) {
      if (step !== 0) showStep(0, false);
      setStatus('songPrompt.languageUnavailable', true, language);
      language.focus();
      return false;
    }
    return true;
  }

  function willRebuild() {
    return editedPreview && fingerprint && (
      fingerprint !== JSON.stringify(values()) ||
      (genres.length < maxGenres && Boolean(preset.value || clean(custom.value)))
    );
  }

  function updateChoices() {
    const full = genres.length === maxGenres;
    const count = byId('genre-count');
    const message = t(full ? 'songPrompt.genreLimit' : 'songPrompt.genreCount', { count: genres.length });
    if (count.textContent !== message) count.textContent = message;
    for (const option of preset.options) {
      option.disabled = Boolean(option.value && genres.some(({ text }) => genreKey(text) === genreKey(presets[option.value][0])));
    }
    // A custom entry can add the same style that was selected in the preset.
    if (preset.selectedOptions[0]?.disabled) preset.value = '';
    preset.disabled = custom.disabled = full;
    addPreset.disabled = full || !preset.value;
    addCustom.disabled = full || !clean(custom.value);
    updateActions();
  }

  function updateGenres() {
    const labels = genres.map(({ id, text }) => id ? t('songPrompt.genre.' + id) : text);
    list.hidden = !genres.length;
    list.replaceChildren(...labels.map((label, index) => {
      const item = document.createElement('li');
      const remove = document.createElement('button');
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
    byId('primary-field').hidden = labels.length < 2;
    primary.replaceChildren(...labels.map((label, index) => new Option(label, String(index))));
    updateChoices();
  }

  function addGenre(id, text, field) {
    if (genres.length === maxGenres) {
      setStatus('songPrompt.genreLimit', true, field);
      return false;
    }
    if (genres.some(genre => genreKey(genre.text) === genreKey(text))) {
      setStatus('songPrompt.duplicateGenre', true, field);
      field.focus();
      return false;
    }
    genres.push({ id, text });
    setStatus();
    updateGenres();
    return true;
  }

  function addSelectedPreset() {
    const id = preset.value;
    if (!id || !addGenre(id, presets[id][0], preset)) return false;
    preset.value = '';
    updateChoices();
    return true;
  }

  function addTypedGenre() {
    const text = clean(custom.value);
    if (!text) {
      setStatus('songPrompt.customRequired', true, custom);
      return false;
    }
    if (!addGenre(null, text, custom)) return false;
    custom.value = '';
    updateChoices();
    return true;
  }

  function updateActions() {
    back.hidden = direct || step === 0;
    const rebuilding = step === 1 && willRebuild();
    byId('rebuild-notice').hidden = !rebuilding;
    next.textContent = t(step === 0 ? (context === 'repaint' ? 'songPrompt.build' : 'songPrompt.next') :
      step === 1 ? (rebuilding ? 'songPrompt.rebuild' : 'songPrompt.build') :
      applyLyrics() ? 'songPrompt.useBoth' : hasDescription() ? 'songPrompt.replace' : 'songPrompt.use');
    next.disabled = step === 2 && (!preview.value.trim() || Boolean(inference) || (applyLyrics() && !words.value.trim()));
  }

  function currentModel() {
    const capability = refinement();
    return !direct && context === 'song' ? capability?.languages?.[language.value] ?? capability : capability;
  }

  function refreshModel() {
    const supported = selectedLanguages();
    for (const option of language.options) {
      option.disabled = Boolean(option.value && !supported.includes(option.value));
    }
    const model = currentModel();
    refine.hidden = inference ? inference.button !== refine : !model?.ready;
    expand.hidden = !canWriteLyrics() || (inference ? inference.button !== expand : !model?.ready);
    restore.hidden = !previousPreview || Boolean(inference);
    byId('ai').hidden = refine.hidden && expand.hidden && restore.hidden;
    byId('setup').hidden = !model || model.ready || Boolean(inference);
    byId('model-unavailable').hidden = model !== null;
    words.readOnly = useLyrics.disabled = preview.readOnly = Boolean(inference);
    expand.disabled = refine.disabled = !inference && !hasBrief();
    refine.textContent = t(inference ? 'songPrompt.refineCancel' : 'conditioning.aceFormat');
    expand.textContent = t(inference ? 'songPrompt.refineCancel' : 'conditioning.aceExpand');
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
    if (step === 2) paintSuggestions();
    refreshModel();
    if (focus) [topic, preset.disabled ? next : preset, preview][step].focus();
  }

  function values() {
    return { topic: clean(topic.value), language: context === 'song' ? language.value : '',
      genres: genres.map(({ text }) => text), ...(context !== 'song' && { context }) };
  }

  function buildPreview() {
    const input = values();
    const built = buildSongPrompt(input);
    const key = JSON.stringify(input);
    if (key !== fingerprint) {
      preview.value = built;
      previousPreview = undefined;
      suggestions = undefined;
      editedPreview = false;
      prepared = false;
    }
    fingerprint = key;
    showStep(2);
  }

  function stopRefinement() {
    inference?.controller.abort();
    inference = undefined;
  }

  function clearFieldError(event) {
    if (status?.field === event.target) setStatus();
  }

  topic.addEventListener('input', clearFieldError);
  language.addEventListener('change', event => {
    languageEdited = true;
    clearFieldError(event);
  });
  preset.addEventListener('change', event => {
    clearFieldError(event);
    updateChoices();
  });
  custom.addEventListener('input', event => {
    clearFieldError(event);
    updateChoices();
  });
  primary.addEventListener('change', () => {
    const [selected] = genres.splice(Number(primary.value), 1);
    if (!selected) return;
    genres.unshift(selected);
    setStatus();
    updateGenres();
  });
  addPreset.addEventListener('click', () => {
    if (addSelectedPreset()) (preset.disabled ? next : preset).focus();
  });
  addCustom.addEventListener('click', () => {
    if (addTypedGenre()) (custom.disabled ? next : custom).focus();
  });
  custom.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.isComposing && clean(custom.value)) {
      event.preventDefault();
      if (addTypedGenre() && custom.disabled) next.focus();
    }
  });
  preview.addEventListener('input', () => {
    editedPreview = true;
    setStatus();
    refreshModel();
  });
  words.addEventListener('input', () => {
    suggestions.words = words.value;
    editedPreview = true;
    updateActions();
  });
  useLyrics.addEventListener('change', () => {
    suggestions.include = useLyrics.checked;
    updateActions();
  });
  back.addEventListener('click', () => {
    stopRefinement();
    showStep(context === 'repaint' ? 0 : step - 1);
  });
  byId('close').addEventListener('submit', stopRefinement);
  byId('setup-link').addEventListener('click', openSetup);
  dialog.addEventListener('cancel', stopRefinement);
  dialog.addEventListener('close', stopRefinement);
  form.addEventListener('submit', event => {
    event.preventDefault();
    if (step === 0) {
      if (!clean(topic.value)) {
        setStatus(context === 'song' ? 'songPrompt.topicRequired' : 'songPrompt.describeRequired', true, topic);
        topic.focus();
      } else if (context === 'repaint') buildPreview();
      else if (validateLanguage()) showStep(1);
      return;
    }
    if (step === 1) {
      if (!validateLanguage()) return;
      const pending = Number(Boolean(preset.value)) + Number(Boolean(clean(custom.value)));
      const skipped = genres.length + pending > maxGenres;
      if (!skipped) {
        if (preset.value && !addSelectedPreset()) return;
        if (clean(custom.value) && !addTypedGenre()) return;
      }
      try {
        buildPreview();
        if (skipped) setStatus('songPrompt.pendingSkipped');
      } catch (error) {
        setStatus(error.message, true, preset);
        preset.focus();
      }
      return;
    }
    if (next.disabled || !preview.value.trim() || inference || !validateLanguage()) return;
    languageEdited = false;
    dialog.close();
    apply(preview.value.trim(), !direct && context === 'song' ? language.value : '', prepared,
      applyLyrics() ? words.value.trim() : undefined);
  });

  async function improve(button) {
    if (inference) {
      stopRefinement();
      setStatus('songPrompt.refineCancelled');
      refreshModel();
      return;
    }
    if (!currentModel()?.ready || !hasBrief() || !validateLanguage()) return;
    const full = button === expand && canWriteLyrics();
    const mode = full ? 'ace_expand' : 'ace_format';
    const controller = new AbortController();
    inference = { button, controller };
    const timeout = AbortSignal.timeout(full ? expansionTimeout : 190000);
    const signal = AbortSignal.any([controller.signal, timeout]);
    const body = { ...getBrief(mode), prompt: preview.value.trim(), rewrite_mode: mode };
    if (applyLyrics()) body.lyrics = words.value.trim();
    if (!direct) {
      const input = values();
      body.topic = input.topic;
      if (input.genres.length) body.genres = input.genres;
      if (input.language) {
        body.language = input.language;
        body.musical.language = input.language;
      }
    }
    setStatus(full ? 'songPrompt.expanding' : 'songPrompt.refining');
    refreshModel();
    try {
      const result = await request('/song-prompt/refine', {
        method: 'POST', body, signal,
      });
      if (inference?.controller !== controller || !dialog.open || controller.signal.aborted) return;
      const refined = typeof result?.caption === 'string' ? result.caption.trim() : '';
      const revisedWords = full && result?.provider?.kind !== 'ace_format' &&
        typeof result?.lyrics === 'string' ? result.lyrics.trim() : '';
      if (!refined || refined.length > maxPrompt || revisedWords.length > words.maxLength) {
        setStatus('songPrompt.refineFailed', true);
        return;
      }
      const changed = refined !== body.prompt || Boolean(revisedWords && revisedWords !== body.lyrics);
      if (changed) previousPreview = { value: preview.value, edited: editedPreview, prepared, suggestions };
      suggestions = { tags: result.tags, tips: result.prompt_tips, metadata: result.suggested_metadata,
        words: revisedWords || suggestions?.words,
        include: revisedWords ? !getBrief().lyrics : suggestions?.include };
      preview.value = refined;
      prepared = true;
      editedPreview ||= changed;
      paintSuggestions();
      setStatus(!changed ? 'songPrompt.refineUnchanged' : revisedWords ? 'songPrompt.expanded' : 'songPrompt.refined');
    } catch (error) {
      if (inference?.controller !== controller || controller.signal.aborted || !dialog.open) return;
      setStatus(timeout.aborted || error?.status === 504 ? 'songPrompt.refineTimeout'
        : error?.status === 429 ? 'songPrompt.refineBusy'
        : error?.status === 404 ? 'songPrompt.modelUnavailable' : 'songPrompt.refineFailed', true);
    } finally {
      if (inference?.controller === controller) {
        inference = undefined;
        refreshModel();
      }
    }
  }
  for (const button of [refine, expand]) button.addEventListener('click', () => improve(button));
  restore.addEventListener('click', () => {
    if (!previousPreview || inference) return;
    preview.value = previousPreview.value;
    editedPreview = previousPreview.edited;
    prepared = previousPreview.prepared;
    suggestions = previousPreview.suggestions;
    paintSuggestions();
    previousPreview = undefined;
    setStatus('songPrompt.restored');
    refreshModel();
    preview.focus();
  });

  return {
    improve(text) {
      if (dialog.open || (!text.trim() && !getBrief().lyrics)) return;
      chooseContext(true);
      paintContext();
      preview.value = text;
      showStep(2, false);
      dialog.showModal();
      const existing = canWriteLyrics() && Boolean(getBrief().lyrics);
      const action = context === 'song' && !existing ? expand : refine;
      if (currentModel()?.ready) {
        if (existing) setStatus('songPrompt.chooseScope');
        else action.click();
      }
      (action.hidden ? preview : action).focus();
    },
    open() {
      if (dialog.open) return;
      chooseContext();
      if (getBrief().lyrics) {
        if (suggestions) suggestions.include = false;
        if (previousPreview?.suggestions) previousPreview.suggestions.include = false;
      }
      paintContext();
      const selected = currentLanguage();
      if (!languageEdited) language.value = selectedLanguages().includes(selected) ? selected : '';
      updateGenres();
      showStep(0, false);
      dialog.showModal();
      topic.focus();
    },
    localize() {
      paintContext();
      updateGenres();
      refreshModel();
      if (status) setStatus(status.key, status.error, status.field);
    },
    refreshModel,
  };
}
