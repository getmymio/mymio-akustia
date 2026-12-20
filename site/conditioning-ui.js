import { getLanguage, LANGUAGES, t } from './locale.js';

const byId = id => document.getElementById(id);
// Match the aliases accepted by the lyric parser, keeping arrangement cues in place.
const sectionNames = new Map([
  ['Intro', 'wstęp', 'einleitung', 'introducción', 'inledning'],
  ['Verse', 'zwrotka', 'strophe', 'couplet', 'estrofa', 'verso', 'strofa', 'vers'],
  ['Pre-Chorus', 'pre chorus', 'przedrefren'],
  ['Chorus', 'refren', 'refrain', 'coro', 'refräng', 'ritornello'],
  ['Post-Chorus', 'post chorus'], ['Bridge', 'mostek', 'brücke', 'pont', 'puente', 'ponte', 'brygga'],
  ['Solo'], ['Interlude'], ['Break'], ['Hook'], ['Instrumental'], ['Drop'], ['Build'], ['Breakdown'],
  ['Outro', 'zakończenie', 'schluss', 'fin', 'cierre', 'finale', 'avslutning'],
].flatMap(names => names.map(alias => [alias.toLowerCase(), names[0]])));
export const musicalKey = /^[A-G][#b♯♭]? +(?:major|minor)$/i;

export function sectionMarkers(value) {
  const text = String(value ?? '').trim();
  if (!text) return [];
  const token = /\[([^\[\]\r\n]+)\]/g;
  if (text.replace(token, '').trim()) return null;
  const sections = [];
  for (const [, body] of text.matchAll(token)) {
    const match = body.trim().match(/^(\p{L}+(?:[- ]chorus)?)\s*(\d{0,2})(?:\s+[-–—]\s+(.+))?$/iu);
    const name = match && sectionNames.get(match[1].toLowerCase());
    if (!name) return null;
    const section = name + (match[2] ? ' ' + match[2] : '') + (match[3] ? ' - ' + match[3] : '');
    if (section.length > 30 || sections.length >= 32) return null;
    sections.push(section);
  }
  return sections;
}

export function referenceRole(workflow) {
  return ({ cover: 'structure_source', repaint: 'inpaint_base', vocal2bgm: 'vocal_stem' })[workflow] || 'style_reference';
}

export function promptMetadata({ bpm, key, meter, duration, sections, language }) {
  const number = input => input?.validity.valid && input.value ? input.valueAsNumber : undefined;
  return conditioningOptions({
    bpm: number(bpm), keyscale: musicalKey.test(key.value.trim()) ? key.value.trim() : undefined,
    timesignature: meter.value ? Number(meter.value) : undefined, duration: number(duration),
    sections: sections.value, language,
  }).musical;
}

export const promptSeed = input => input.value && input.validity.valid ? input.valueAsNumber : undefined;
export const promptMode = mode => mode === 'creative_expand' ? 'ace_expand' : mode || 'off';
export const expansionTimeout = 620000;

export function paintExpansionOption(select, withVocals) {
  const option = select.querySelector('[value="ace_expand"]');
  if (!withVocals && option.selected) select.value = 'ace_format';
  option.disabled = option.hidden = !withVocals;
}

export function paintPromptTips(list, tips) {
  const known = ['long_lines', 'unstructured', 'dense_lyrics', 'missing_detail'];
  const shown = known.filter(key => Array.isArray(tips) && tips.includes(key));
  list.hidden = !shown.length;
  list.replaceChildren(...shown.map(key => {
    const item = document.createElement('li');
    item.dataset.i18n = 'conditioning.tip.' + key;
    item.textContent = t(item.dataset.i18n);
    return item;
  }));
}

export function paintPromptTags(node, tags) {
  const descriptors = Array.isArray(tags) ? tags.filter(tag => typeof tag === 'string' && tag.trim()) : [];
  node.hidden = !descriptors.length;
  node.textContent = new Intl.ListFormat(getLanguage()).format(descriptors);
}

// Older drafts can contain the previous renderer's solver. Keep those drafts editable.
export function musicSolver(value) {
  return value === 'dpm3m' ? 'euler' : ['euler', 'heun'].includes(value) ? value : '';
}

export function paintMusicSolver(control, container, capabilities, locked = false) {
  const allowed = capabilities?.solvers || [];
  for (const choice of control.options) {
    choice.disabled = Boolean(choice.value && !allowed.includes(choice.value));
  }
  if (capabilities && !allowed.includes(control.value)) control.value = '';
  container.hidden = locked || !allowed.includes('heun');
}

export function paintMusicSteps(control, profile, capabilities) {
  const compact = profile === 'compact';
  control.max = String(capabilities?.max_steps ?? (compact ? 8 : 100));
  control.placeholder = String(capabilities?.default_steps ?? (compact ? 8 : t('automatic')));
}

export function needsSongLyrics(capabilities, { instrumental, lyrics }) {
  return capabilities?.auto_lyrics === false && !instrumental && !lyrics?.trim();
}

// Create and Remix share the controls, but submit to separate API fields.
export function bindMusicTuning(scope, onPreset) {
  const container = byId(scope + '-tuning');
  container.append(byId('music-tuning-template').content.cloneNode(true));
  const fields = {};
  for (const input of container.querySelectorAll('[data-param]')) {
    const key = input.dataset.param;
    input.id = scope + '-' + key;
    if (scope === 'transform') input.name = key;
    fields[key] = input;
  }
  const directed = container.querySelector('[data-directed]');
  const button = directed.querySelector('button');
  const note = directed.querySelector('p');
  note.id = scope + '-directed-info';
  button.setAttribute('aria-describedby', note.id);
  const control = (id, name = id) => scope === 'music' ? byId('music-' + id) : container.closest('form').elements.namedItem(name);
  // Limit changes to the recipe. The retake, seed and source settings stay independent.
  const recipe = [
    [control('steps'), '64'], [control('guidance', 'guidance_scale'), '8'], [control('solver'), 'euler'],
    [fields.shift, '3'], [fields.infer_method, ''], [fields.dcw_enabled, 'true'], [fields.use_adg, true],
    [fields.cfg_interval_start, '0'], [fields.cfg_interval_end, '1'],
  ];
  const applied = () => recipe.every(([input, value]) => input.type === 'checkbox' ? input.checked === value :
    input.type === 'number' ? input.valueAsNumber === Number(value) : input.value === value);
  function refreshPreset() {
    if (directed.hidden) return;
    const active = applied();
    const label = t(active ? 'transform.directedReset' : 'transform.directedApply');
    const help = t(active ? 'transform.directedActive' : 'transform.directedHelp');
    if (button.textContent !== label) button.textContent = label;
    if (note.textContent !== help) note.textContent = help;
  }
  for (const [input] of recipe) input.addEventListener('input', refreshPreset);
  button.addEventListener('click', () => {
    if (directed.hidden || button.disabled) return;
    const reset = applied();
    for (const [input, value] of recipe) {
      if (input.type === 'checkbox') input.checked = !reset && value;
      else input.value = reset ? '' : value;
    }
    refreshPreset();
    onPreset();
  });
  return {
    paint(profile, flow = false, busy = false) {
      const guided = profile !== 'compact' && control('guidance', 'guidance_scale').valueAsNumber !== 1;
      container.querySelector('[data-guided]').hidden = !guided;
      const adaptive = !flow && ['base', 'xl-base'].includes(profile);
      container.querySelector('[data-adaptive]').hidden = !guided || !adaptive;
      directed.hidden = !adaptive;
      button.disabled = busy;
      refreshPreset();
      for (const el of container.querySelectorAll('[data-hide-flow]')) el.hidden = flow;
      return flow || fields.infer_method.value === 'sde';
    },
    values() {
      return Object.fromEntries(Object.entries(fields).map(([key, input]) =>
        [key, input.type === 'checkbox' ? input.checked : input.value]));
    },
    problem() {
      const bad = Object.values(fields).find(input => !input.closest('[hidden]') && !input.validity.valid);
      if (bad) return { key: 'transform.numberError', input: bad };
      const { cfg_interval_start: start, cfg_interval_end: end } = fields;
      if (!end.closest('[hidden]') && Number(start.value || 0) >= Number(end.value || 1)) {
        return { key: 'transform.intervalError', input: end };
      }
    },
  };
}

export function tuningSettings(values, profile, flow = false) {
  const result = {};
  const numeric = key => {
    if (values[key] !== '' && values[key] != null) result[key] = Number(values[key]);
  };
  numeric('shift');
  const guided = profile !== 'compact' && Number(values.guidance_scale) !== 1;
  if (guided) {
    numeric('cfg_interval_start');
    numeric('cfg_interval_end');
  }
  if (flow) return { ...result, solver: 'euler', infer_method: 'ode', use_adg: false, dcw_enabled: false, retake_variance: 0 };
  numeric('retake_variance');
  if (values.infer_method === 'sde') Object.assign(result, { infer_method: 'sde', solver: 'euler' });
  if (values.dcw_enabled === 'true' || values.dcw_enabled === 'false') result.dcw_enabled = values.dcw_enabled === 'true';
  if (guided && values.use_adg && ['base', 'xl-base'].includes(profile)) result.use_adg = true;
  return result;
}

export function conditioningOptions(values) {
  const musical = {};
  for (const [key, value] of Object.entries({ bpm: values.bpm, key_scale: values.keyscale,
    time_signature: values.timesignature, duration_seconds: values.duration, language: values.language })) {
    if (value != null && value !== '' && value !== 'auto') musical[key] = value;
  }
  const sections = sectionMarkers(values.sections);
  if (sections?.length) musical.sections = sections;
  const inference = {};
  if (values.music_profile) inference.music_profile = values.music_profile;
  const solver = musicSolver(values.solver);
  if (solver) inference.solver = solver;
  for (const key of ['seed', 'steps', 'guidance_scale']) {
    if (values[key] != null && values[key] !== '') inference[key] = Number(values[key]);
  }
  if (values.strength != null && values.role) inference.strengths = { [values.role]: values.strength };
  return { musical, inference, rewrite_mode: values.rewrite_mode || 'off' };
}

export function clipBounds(firstValue, lastValue, length) {
  const first = firstValue ? Number(firstValue) : 0;
  const last = lastValue ? Number(lastValue) : Number.isFinite(length) ? length : undefined;
  if ((last != null && (!Number.isFinite(last) || last - first + 1e-9 < .25)) ||
      (Number.isFinite(length) && (first >= length || last > length + .005))) return null;
  return { ...(firstValue !== '' && { start_time: first }),
    ...(lastValue !== '' && { end_time: Number.isFinite(length) ? Math.min(last, length) : last }) };
}

function requiresLyricReview(payload) {
  return promptMode(payload.conditioning?.rewrite_mode) === 'ace_expand' && Boolean(payload.lyrics?.trim()) &&
    !payload.instrumental && payload.workflow !== 'vocal2bgm';
}

export function createPreparationApproval() {
  let stored;
  const matches = payload => stored && stored.workflow === payload.workflow && stored.key === JSON.stringify(payload);
  return {
    clear() { stored = undefined; },
    remember(receipt, payload) {
      stored = receipt.preview_id ? { id: receipt.preview_id, workflow: payload.workflow, key: JSON.stringify(payload),
        lyrics: Boolean((receipt.rewritten ?? receipt).lyrics?.trim()) } : undefined;
    },
    includesLyrics(payload) { return Boolean(matches(payload) && stored.lyrics); },
    select(payload) {
      const sameWorkflow = stored && stored.workflow === payload.workflow;
      if (matches(payload)) return { id: stored.id };
      if (sameWorkflow) stored = undefined;
      // A restored setting alone must never authorize replacing the writer's words.
      if (requiresLyricReview(payload)) return { needsReview: true };
      return sameWorkflow ? { changed: true } : {};
    },
  };
}

export function paintMusicalMetadata(metadata, musical, provenance = {}) {
  metadata.replaceChildren();
  const labels = { bpm: 'transform.bpm', key_scale: 'transform.key', time_signature: 'transform.meter',
    duration_seconds: 'transform.duration', language: 'vocalLanguage', sections: 'conditioning.sections' };
  const meter = { 2: '2/4', 3: '3/4', 4: '4/4', 6: '6/8' };
  for (const [key, label] of Object.entries(labels)) {
    if (!musical[key]) continue;
    const term = document.createElement('dt');
    term.textContent = t(label);
    const description = document.createElement('dd');
    const value = Array.isArray(musical[key]) ? musical[key].join(' · ') : musical[key];
    description.textContent = key === 'time_signature' ? meter[value] || String(value) :
      key === 'language' ? LANGUAGES[value] || String(value) : String(value);
    const marker = provenance[key];
    if (['manual', 'user', 'locked', 'explicit', 'reference', 'detected', 'rewrite', 'rewriter', 'suggested', 'default', 'lyrics'].includes(marker)) {
      const note = document.createElement('small');
      const source = ({ user: 'manual', locked: 'manual', explicit: 'manual', detected: 'reference',
        rewriter: 'rewrite', suggested: 'rewrite' })[marker] || marker;
      note.textContent = t('conditioning.source.' + source);
      description.append(note);
    }
    metadata.append(term, description);
  }
}

export function bindConditioningPreview({ request, localizeRequestError }) {
  const dialog = byId('conditioning-preview');
  const status = byId('conditioning-preview-status');
  const content = byId('conditioning-preview-content');
  const useSeed = byId('conditioning-use-seed');
  let session;

  function message(text, error = false) {
    status.textContent = text;
    status.hidden = !text;
    status.classList.toggle('error', error);
    status.setAttribute('role', error ? 'alert' : 'status');
  }

  function display(receipt, payload) {
    const revised = receipt.rewritten ?? receipt;
    const original = receipt.original ?? payload;
    byId('conditioning-original').textContent = original.prompt || t('conditioning.emptyBrief');
    byId('conditioning-caption').textContent = revised.caption || t('conditioning.emptyBrief');
    const rewrite = receipt.rewrite_state || receipt.rewrite_status;
    const vocal = !payload.instrumental && payload.workflow !== 'vocal2bgm';
    const expanded = vocal && rewrite === 'expanded';
    const words = vocal ? revised.lyrics : original.lyrics;
    const changedWords = expanded && words && words !== original.lyrics;
    paintPromptTags(byId('conditioning-tags'), revised.tags);
    paintPromptTips(byId('conditioning-tips'), receipt.prompt_tips);
    const before = byId('conditioning-original-lyrics');
    before.hidden = !changedWords || !original.lyrics;
    before.open = false;
    before.querySelector('pre').textContent = original.lyrics || '';
    byId('conditioning-preview-lyrics').hidden = !words;
    byId('conditioning-preview-lyrics').open = expanded;
    byId('conditioning-lyrics').textContent = words || '';
    const musical = receipt.musical ?? receipt.metadata ?? {};
    const provenance = receipt.provenance?.musical ?? receipt.provenance ?? {};
    const metadata = byId('conditioning-metadata');
    paintMusicalMetadata(metadata, musical, provenance);
    const seed = receipt.inference?.seed;
    if (Number.isInteger(seed)) {
      const term = document.createElement('dt');
      term.textContent = t('transform.seed');
      const description = document.createElement('dd');
      description.textContent = String(seed);
      metadata.append(term, description);
    }
    if (receipt.accompaniment_tracks?.length) {
      const term = document.createElement('dt');
      term.textContent = t('transform.instruments');
      const description = document.createElement('dd');
      description.textContent = new Intl.ListFormat(getLanguage()).format(
        receipt.accompaniment_tracks.map(track => t('transform.instrument.' + track)));
      if (receipt.accompaniment_tracks_source === 'automatic') {
        const automatic = document.createElement('small');
        automatic.textContent = t('automatic');
        description.append(automatic);
      }
      metadata.append(term, description);
    }
    const missingApproval = !receipt.preview_id && requiresLyricReview(payload);
    useSeed.hidden = missingApproval || !session?.apply || (!receipt.preview_id && !Number.isInteger(seed));
    useSeed.textContent = t(!receipt.preview_id ? 'conditioning.useSeed' :
      changedWords ? 'songPrompt.useBoth' : 'conditioning.usePreview');
    if (session) Object.assign(session, { receipt, payload });
    metadata.hidden = !metadata.children.length;
    content.hidden = false;
    if (missingApproval) message(t('conditioning.previewUnavailable'), true);
    else message(/fallback|timeout|failed|unavailable/.test(rewrite || '') ? t('conditioning.fallback') : '');
  }

  dialog.addEventListener('close', () => {
    session?.controller.abort();
    session?.opener.focus();
    session = undefined;
  });
  useSeed.addEventListener('click', () => {
    if (!session?.receipt) return;
    session.apply?.(session.receipt, session.payload);
    dialog.close();
  });
  return async (opener, makePayload, apply) => {
    if (dialog.open) return;
    const active = { controller: new AbortController(), opener, apply };
    session = active;
    const signal = active.controller.signal;
    content.hidden = true;
    message(t('conditioning.preparing'));
    dialog.showModal();
    let timeout;
    try {
      const payload = await makePayload(signal);
      if (signal.aborted) return;
      if (payload.conditioning?.rewrite_mode === 'ace_expand') timeout = AbortSignal.timeout(expansionTimeout);
      const receipt = await request('/conditioning/preview', { method: 'POST', body: payload,
        signal: timeout ? AbortSignal.any([signal, timeout]) : signal });
      if (!signal.aborted) display(receipt, payload);
    } catch (error) {
      if (!signal.aborted) message(timeout?.aborted ? t('songPrompt.refineTimeout')
        : error?.status === 429 ? t('songPrompt.refineBusy') : localizeRequestError(error), true);
    }
  };
}
