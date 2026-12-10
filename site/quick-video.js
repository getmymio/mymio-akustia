import { localizeRequestError, request } from './jobs.js';
import { getLanguage, t } from './locale.js';
import { bindLyricsVideo } from './lyrics-video.js';
import { createVideoPreview, videoFrameSize, visualizerPaletteGradient } from './video-preview.js';

const maxImages = 12;
const previewHold = 4.2;
const previewTransition = .65;
const byId = id => document.getElementById(id);
const isAudio = file => Boolean(file && /\.(wav|mp3)$/i.test(file.name));
const isImage = file => /\.(png|jpe?g|webp)$/i.test(file.name) ||
  ['image/png', 'image/jpeg', 'image/webp'].includes(file.type);

const motionInfo = {
  none: 'stillHelp', bounce: 'bounceHelp', float: 'floatHelp', 'ken-burns': 'zoomHelp', pan: 'panHelp',
  'audio-reactive': 'audioPulseHelp',
};

async function prepareImage(file) {
  const bitmap = await createImageBitmap(file);
  try {
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('2d', { willReadFrequently: true });
    let ratio = Math.min(1, 1920 / Math.max(bitmap.width, bitmap.height));
    let type = 'image/jpeg';
    for (let attempt = 0; attempt < 6; attempt += 1) {
      canvas.width = Math.max(2, Math.round(bitmap.width * ratio));
      canvas.height = Math.max(2, Math.round(bitmap.height * ratio));
      context.imageSmoothingQuality = 'high';
      context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      if (!attempt && !/jpe?g$/i.test(file.type)) {
        const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
        for (let channel = 3; channel < rgba.length; channel += 4) {
          if (rgba[channel] < 255) {
            type = 'image/png';
            break;
          }
        }
      }
      const blob = await new Promise(resolve => canvas.toBlob(resolve, type, .93));
      if (blob && blob.size <= 2 * 1024 * 1024) return blob;
      ratio *= .76;
    }
    throw new Error(t('video.invalidImage'));
  } finally {
    bitmap.close();
  }
}

function normaliseMix(value) {
  if (!value || typeof value.jobId !== 'string' || !/^[0-9a-z_-]+$/i.test(value.jobId) ||
      typeof value.name !== 'string' || !/^[\w.-]+\.(wav|mp3)$/i.test(value.name)) return null;
  return { ...value, label: value.label || t('video.finishedMix') };
}

function timeLabel(duration) {
  if (!Number.isFinite(duration) || duration <= 0) return '';
  const seconds = Math.round(duration);
  return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
}

export function bindQuickVideo(upload, refresh, {
  loadMixes, motionAvailable = () => false, lyricsAvailable = () => false, reactiveAvailable = () => false,
  availablePalettes = () => [],
} = {}) {
  const dialog = byId('quick-video-dialog');
  const form = byId('quick-video-form');
  const sourceKind = byId('video-source-kind');
  const browser = byId('video-mix-browser');
  const search = byId('video-mix-search');
  const mixes = byId('video-mix-list');
  const mixStatus = byId('video-mix-status');
  const loadMore = byId('video-load-mixes');
  const mode = byId('video-mode');
  const position = byId('video-position');
  const transition = byId('video-transition');
  const motion = byId('video-motion');
  const speed = byId('video-speed');
  const bounceSize = byId('video-bounce-size');
  const aspect = byId('video-aspect');
  const background = byId('video-background');
  const audioMotionStrength = byId('video-audio-motion-strength');
  const visualizer = byId('video-visualizer-style');
  const visualizerPalette = byId('video-visualizer-palette');
  const visualizerPosition = byId('video-visualizer-position');
  const backgroundOnly = byId('video-background-only');
  const solidBackground = byId('video-solid-background');
  const preview = byId('video-preview');
  const play = byId('video-play-preview');
  const files = byId('video-images');
  const order = byId('video-image-order');
  const status = byId('video-status');
  const close = byId('close-quick-video');
  const audio = byId('video-audio');
  const player = byId('video-audio-player');
  const paintPreview = createVideoPreview(byId('video-preview-canvas'), player);
  const keepVocal = byId('video-keep-vocal');
  const keepVocalField = byId('video-keep-vocal-field');
  const submit = byId('video-export');
  let source = null;
  let mixesFound = [];
  let nextCursor = null;
  let cursorQuery = '';
  let queryTimer;
  let queryId = 0;
  let mixLoading = false;
  let mixError = '';
  let searched = false;
  let artwork = [];
  let session = 0;
  let audioUrl;
  let busy = false;
  let preparingArtwork = false;
  let supportsMotion = false;
  let supportsReactive = false;
  let previewStart = 0;
  let elapsed = 0;
  let animating = false;
  let frame;
  let previousTime;
  const lyrics = bindLyricsVideo({ request, localizeRequestError, available: lyricsAvailable, onChange: updateRequirements });

  function notice(message, error = false) {
    status.hidden = !message;
    status.textContent = message;
    status.classList.toggle('error', error);
  }

  function updateRequirements() {
    const message = sourceKind.value === 'mix'
      ? (!source ? 'video.chooseMix' : '')
      : (!isAudio(audio.files[0]) ? 'video.chooseAudio' : '');
    const hasVisuals = artwork.length || settings().backgroundOnly;
    const reminder = message ? t(message) : (!hasVisuals ? t('video.chooseImages') : lyrics.issue());
    const requirement = byId('video-requirements');
    requirement.textContent = !busy && !preparingArtwork ? reminder : '';
    requirement.hidden = !requirement.textContent;
    submit.disabled = busy || preparingArtwork || Boolean(reminder);
  }

  function updateAudio() {
    player.pause();
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = undefined;
    const usingMix = sourceKind.value === 'mix';
    const track = byId('video-source-label');
    byId('video-mix-field').hidden = !usingMix;
    byId('video-file-field').hidden = usingMix;
    keepVocalField.hidden = usingMix || !source?.hasVocals || !lyricsAvailable();
    byId('video-keep-vocal-help').textContent = keepVocalField.hidden ? '' : t('video.keepVocalHelp', { name: source.label });
    track.hidden = !usingMix || !source;
    track.textContent = source ? t('video.source', { name: source.label }) : '';
    if (usingMix && source) {
      player.src = '/api/akustia/jobs/' + encodeURIComponent(source.jobId) + '/assets/' + encodeURIComponent(source.name);
    } else if (!usingMix && isAudio(audio.files[0])) {
      audioUrl = URL.createObjectURL(audio.files[0]);
      player.src = audioUrl;
    } else player.removeAttribute('src');
    player.hidden = !player.getAttribute('src');
    player.load();
    updateLyricSource();
    updateLayout();
  }

  function updateLyricSource() {
    const useSaved = !keepVocalField.hidden && keepVocal.checked && isAudio(audio.files[0]);
    lyrics.setSource(sourceKind.value === 'mix' ? source : useSaved ? { ...source, alternateSoundtrack: true } : null);
  }

  function paintMixes() {
    const focused = mixes.contains(document.activeElement) ? document.activeElement.dataset.mixId : null;
    mixes.replaceChildren();
    for (const mix of mixesFound) {
      const item = document.createElement('li');
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.mixId = mix.jobId;
      button.setAttribute('aria-pressed', String(source?.jobId === mix.jobId && source.name === mix.name));
      const title = document.createElement('strong');
      title.textContent = mix.label;
      button.append(title);
      const subline = [];
      if (mix.source && mix.source !== mix.label) subline.push(mix.source);
      if (timeLabel(mix.duration)) subline.push(timeLabel(mix.duration));
      const date = new Date(mix.createdAt);
      if (mix.createdAt != null && Number.isFinite(date.getTime())) {
        subline.push(new Intl.DateTimeFormat(getLanguage(), { dateStyle: 'medium', timeStyle: 'short' }).format(date));
      }
      if (subline.length) {
        const detail = document.createElement('span');
        detail.className = 'input-note';
        detail.textContent = subline.join(' · ');
        button.append(detail);
      }
      button.addEventListener('click', () => {
        source = mix;
        updateAudio();
        paintMixes();
        browser.open = false;
        browser.querySelector('summary').focus();
      });
      item.append(button);
      mixes.append(item);
      if (mix.jobId === focused) button.focus({ preventScroll: true });
    }
    const hint = mixLoading && !mixesFound.length ? t('video.loadingMixes') :
      mixError || (!mixesFound.length && searched ? t(search.value.trim() ? 'video.noMatches' : 'video.noMixes') : '');
    mixStatus.hidden = !hint;
    if (mixStatus.textContent !== hint) mixStatus.textContent = hint;
    loadMore.hidden = !nextCursor && !mixError;
    loadMore.disabled = mixLoading;
    loadMore.textContent = mixError ? t('results.retry') : t('video.loadMixes');
  }

  async function fetchMixes(append = false) {
    const requested = ++queryId;
    if (!loadMixes) {
      mixesFound = [];
      searched = true;
      paintMixes();
      return;
    }
    const q = search.value.trim();
    const before = append && q === cursorQuery ? nextCursor : null;
    if (!before) mixesFound = [];
    mixLoading = true;
    mixError = '';
    paintMixes();
    try {
      const result = await loadMixes({ q, before });
      if (requested !== queryId || !dialog.open) return;
      const unique = new Map(mixesFound.map(mix => [mix.jobId, mix]));
      for (const row of result?.mixes || []) {
        const mix = normaliseMix(row);
        if (mix) unique.set(mix.jobId, mix);
      }
      mixesFound = [...unique.values()];
      nextCursor = result?.nextCursor || null;
      cursorQuery = q;
      searched = true;
    } catch (error) {
      if (requested === queryId) mixError = localizeRequestError(error);
    } finally {
      if (requested === queryId) {
        mixLoading = false;
        paintMixes();
      }
    }
  }

  function settings() {
    const effect = supportsReactive ? visualizer.value : 'none';
    const solid = effect !== 'none' && backgroundOnly.checked;
    return {
      motion: supportsMotion && !solid ? motion.value : 'none', speed: speed.value, size: Number(bounceSize.value),
      aspect: supportsMotion ? aspect.value : 'landscape', background: supportsMotion ? background.value : '#161616',
      transition: artwork.length > 1 && !solid ? transition.value : 'cut',
      audioMotionStrength: Number(audioMotionStrength.value), visualizer: effect,
      visualizerPalette: visualizerPalette.value, visualizerPosition: visualizerPosition.value, backgroundOnly: solid,
    };
  }

  const followsSoundtrack = current => current.motion === 'audio-reactive' || current.visualizer !== 'none';

  function canPlay(current) {
    if (!artwork.length && !current.backgroundOnly) return false;
    return followsSoundtrack(current) ? Boolean(player.getAttribute('src')) :
      current.motion !== 'none' || artwork.length > 1;
  }

  function draw() {
    const currentSettings = settings();
    const time = followsSoundtrack(currentSettings) ? player.currentTime : elapsed;
    const step = Math.floor(time / previewHold);
    const imagesVisible = !currentSettings.backgroundOnly && artwork.length > 0;
    const current = imagesVisible ? (previewStart + step) % artwork.length : -1;
    const within = time % previewHold;
    const before = imagesVisible && step > 0 && artwork.length > 1 && within < previewTransition
      ? artwork[(current - 1 + artwork.length) % artwork.length]?.image : undefined;
    const sceneClock = imagesVisible && artwork.length > 1 && ['ken-burns', 'pan'].includes(currentSettings.motion);
    paintPreview(artwork[current]?.image, before, sceneClock ? within : time, currentSettings,
      within / previewTransition, sceneClock ? previewHold + within : time);
  }

  function syncPlay() {
    const current = settings();
    const sound = followsSoundtrack(current);
    const isPlaying = sound ? !player.paused : animating;
    play.disabled = busy || !canPlay(current);
    play.textContent = t(isPlaying ? 'video.pausePreview' : 'video.playPreview');
    play.setAttribute('aria-pressed', String(isPlaying));
    byId('video-preview-help').textContent = t(sound ?
      (player.getAttribute('src') ? 'video.previewWithSound' : 'video.previewChooseSound') : 'video.previewHelp');
  }

  function stopPreview(reset = false) {
    animating = false;
    previousTime = undefined;
    cancelAnimationFrame(frame);
    if (reset) elapsed = 0;
    syncPlay();
  }

  function animate(time) {
    if (!animating) return;
    if (previousTime != null) elapsed += Math.min(.05, (time - previousTime) / 1000);
    previousTime = time;
    draw();
    frame = requestAnimationFrame(animate);
  }

  function startPreview() {
    if (animating || busy || !dialog.open || !canPlay(settings())) return;
    animating = true;
    previousTime = undefined;
    syncPlay();
    frame = requestAnimationFrame(animate);
  }

  function updateLayout() {
    const currentSettings = settings();
    const branded = mode.value === 'artwork';
    const hasVisuals = artwork.length || currentSettings.backgroundOnly;
    const sound = followsSoundtrack(currentSettings);
    const visualizerEnabled = currentSettings.visualizer !== 'none';
    const pulse = currentSettings.motion === 'audio-reactive';
    const percent = new Intl.NumberFormat(getLanguage(), { style: 'percent' });
    byId('video-artwork-settings').hidden = currentSettings.backgroundOnly;
    byId('video-motion-settings').hidden = !supportsMotion || currentSettings.backgroundOnly;
    byId('video-visualizer-options').hidden = !visualizerEnabled;
    byId('video-solid-background-field').hidden = !currentSettings.backgroundOnly;
    byId('video-artwork-background-field').hidden = !supportsMotion || currentSettings.backgroundOnly;
    byId('video-palette-swatch').style.backgroundImage = visualizerPaletteGradient(currentSettings.visualizerPalette);
    byId('video-position-field').hidden = !branded;
    byId('video-cards-note').hidden = branded;
    byId('video-preview-label').hidden = !branded || !hasVisuals;
    byId('video-transition-field').hidden = artwork.length < 2;
    byId('video-motion-controls').hidden = pulse || currentSettings.motion === 'none';
    byId('video-audio-motion-field').hidden = !pulse;
    byId('video-size-field').hidden = !['bounce', 'float'].includes(currentSettings.motion);
    byId('video-bounce-value').textContent = percent.format(currentSettings.size / 100);
    byId('video-audio-motion-value').textContent = percent.format(currentSettings.audioMotionStrength / 100);
    byId('video-motion-description').textContent = t('video.' + motionInfo[currentSettings.motion]);
    byId('video-preview-empty').hidden = Boolean(hasVisuals);
    byId('video-image-count').textContent = t('video.imageCount', { count: artwork.length, max: maxImages });
    byId('video-frame-size').textContent = videoFrameSize(currentSettings.aspect).join(' × ');
    preview.dataset.aspect = currentSettings.aspect;
    preview.dataset.position = position.value;
    if (!canPlay(currentSettings) || sound && player.paused) stopPreview();
    else if (sound) startPreview();
    syncPlay();
    draw();
    updateRequirements();
  }

  function renderOrder(focusIndex, focusAction) {
    const activeArtwork = artwork[previewStart];
    order.replaceChildren();
    order.hidden = !artwork.length;
    artwork.forEach((entry, index) => {
      const li = document.createElement('li');
      const choose = document.createElement('button');
      choose.type = 'button';
      choose.className = 'video-image-choice';
      choose.setAttribute('aria-label', t('video.previewImage', { file: entry.file.name }));
      choose.setAttribute('aria-pressed', String(entry === activeArtwork));
      const thumb = document.createElement('img');
      thumb.alt = '';
      thumb.src = entry.url;
      const name = document.createElement('span');
      name.textContent = entry.file.name;
      name.title = entry.file.name;
      choose.append(thumb, name);
      choose.addEventListener('click', () => {
        previewStart = index;
        stopPreview(true);
        for (const [position, item] of [...order.querySelectorAll('.video-image-choice')].entries()) {
          item.setAttribute('aria-pressed', String(position === index));
        }
        draw();
        if (followsSoundtrack(settings()) && !player.paused) startPreview();
      });
      const actions = document.createElement('span');
      actions.className = 'video-image-actions';
      const controls = [[-1, '↑', 'video.earlier'], [1, '↓', 'video.later'], [0, '×', 'video.removeImage']];
      for (const [delta, symbol, label] of controls) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'text-button';
        button.textContent = symbol;
        button.setAttribute('aria-label', t(label, { file: entry.file.name }));
        const destination = index + delta;
        button.disabled = delta !== 0 && (destination < 0 || destination >= artwork.length);
        button.addEventListener('click', () => {
          if (delta) [artwork[index], artwork[destination]] = [artwork[destination], artwork[index]];
          else {
            artwork.splice(index, 1);
            URL.revokeObjectURL(entry.url);
          }
          const moved = artwork.indexOf(activeArtwork);
          previewStart = moved < 0 ? Math.max(0, Math.min(index, artwork.length - 1)) : moved;
          stopPreview(true);
          if (!artwork.length) files.focus();
          renderOrder(Math.min(destination, artwork.length - 1), delta);
        });
        actions.append(button);
        if (index === focusIndex && delta === focusAction) {
          queueMicrotask(() => (button.disabled ? choose : button).focus());
        }
      }
      li.append(choose, actions);
      order.append(li);
    });
    updateLayout();
  }

  async function addArtwork() {
    const picked = [...files.files];
    files.value = '';
    if (!picked.length || preparingArtwork || busy) return;
    if (artwork.length + picked.length > maxImages ||
        picked.some(file => file.size > 25 * 1024 * 1024 || !isImage(file))) {
      notice(t('video.fileLimit'), true);
      return;
    }
    const opened = session;
    preparingArtwork = true;
    files.disabled = true;
    notice(t('video.preparingImages'));
    updateRequirements();
    let failures = 0;
    for (const file of picked) {
      try {
        const blob = await prepareImage(file);
        if (opened !== session) return;
        const url = URL.createObjectURL(blob);
        const image = new Image();
        image.src = url;
        try { await image.decode(); }
        catch (error) { URL.revokeObjectURL(url); throw error; }
        if (opened !== session) {
          URL.revokeObjectURL(url);
          return;
        }
        artwork.push({ file, blob, url, image });
      } catch { failures += 1; }
    }
    if (opened !== session) return;
    preparingArtwork = false;
    files.disabled = false;
    notice(failures ? t('video.invalidImage') : '', Boolean(failures));
    renderOrder();
  }

  function resetDraft() {
    session += 1;
    queryId += 1;
    clearTimeout(queryTimer);
    mixLoading = false;
    preparingArtwork = false;
    files.disabled = false;
    artwork.forEach(entry => URL.revokeObjectURL(entry.url));
    artwork = [];
    previewStart = 0;
    stopPreview(true);
    lyrics.close();
    form.reset();
    source = null;
  }

  function open(result = null) {
    if (busy || dialog.open) return;
    resetDraft();
    source = normaliseMix(result);
    supportsMotion = Boolean(motionAvailable());
    supportsReactive = supportsMotion && Boolean(reactiveAvailable());
    byId('video-visualizer-settings').hidden = !supportsReactive;
    byId('video-visualizer-settings').open = false;
    const reactiveOption = byId('video-motion-reactive-option');
    reactiveOption.hidden = reactiveOption.disabled = !supportsReactive;
    const palettes = availablePalettes();
    for (const option of visualizerPalette.querySelectorAll('[data-video-expanded-palette]')) {
      option.hidden = option.disabled = !(Array.isArray(palettes) && palettes.includes(option.value));
    }
    if (visualizerPalette.selectedOptions[0]?.disabled) visualizerPalette.value = 'ice';
    for (const control of form.querySelectorAll('[data-video-motion-feature]')) {
      control.hidden = !supportsMotion;
      if (control instanceof HTMLOptionElement) control.disabled = !supportsMotion;
    }
    sourceKind.value = source || loadMixes ? 'mix' : 'file';
    browser.hidden = !loadMixes;
    browser.open = !source;
    nextCursor = null;
    mixesFound = [];
    searched = false;
    mixError = '';
    notice('');
    lyrics.open(source);
    updateAudio();
    renderOrder();
    paintMixes();
    dialog.showModal();
    (source ? files : sourceKind).focus();
    if (!source && sourceKind.value === 'mix') void fetchMixes();
  }

  byId('open-quick-video').addEventListener('click', () => open());
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('cancel', event => { if (busy) event.preventDefault(); });
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    resetDraft();
    updateAudio();
    renderOrder();
  });
  browser.addEventListener('toggle', () => {
    if (dialog.open && browser.open && !searched && !mixLoading) void fetchMixes();
  });
  sourceKind.addEventListener('change', () => {
    updateAudio();
    if (sourceKind.value === 'mix' && !searched && !mixLoading && browser.open) void fetchMixes();
  });
  keepVocal.addEventListener('change', updateLyricSource);
  audio.addEventListener('change', () => {
    notice(audio.files[0] && !isAudio(audio.files[0]) ? t('video.chooseAudio') : '',
      Boolean(audio.files[0] && !isAudio(audio.files[0])));
    updateAudio();
  });
  player.addEventListener('play', () => {
    if (followsSoundtrack(settings())) startPreview();
  });
  for (const event of ['pause', 'ended', 'seeked', 'loadedmetadata']) {
    player.addEventListener(event, () => {
      if (!dialog.open || !followsSoundtrack(settings())) return;
      if (player.paused) stopPreview();
      draw();
    });
  }
  search.addEventListener('input', () => {
    clearTimeout(queryTimer);
    queryId += 1;
    mixLoading = true;
    nextCursor = null;
    mixesFound = [];
    mixError = '';
    paintMixes();
    queryTimer = setTimeout(() => void fetchMixes(), 240);
  });
  search.addEventListener('keydown', event => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    clearTimeout(queryTimer);
    void fetchMixes();
  });
  loadMore.addEventListener('click', () => void fetchMixes(true));
  for (const control of [mode, position, transition, motion, speed, aspect, visualizer, visualizerPalette,
    visualizerPosition, backgroundOnly]) control.addEventListener('change', updateLayout);
  for (const control of [bounceSize, audioMotionStrength]) control.addEventListener('input', updateLayout);
  for (const [control, other] of [[background, solidBackground], [solidBackground, background]]) {
    control.addEventListener('input', () => {
      other.value = control.value;
      updateLayout();
    });
  }
  files.addEventListener('change', () => void addArtwork());
  play.addEventListener('click', () => {
    if (followsSoundtrack(settings())) {
      if (player.paused) void player.play().catch(() => notice(t('video.previewSoundFailed'), true));
      else player.pause();
      return;
    }
    if (animating) stopPreview();
    else startPreview();
  });

  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const usingMix = sourceKind.value === 'mix';
    const audioFile = audio.files[0];
    const body = new FormData();
    body.append('mode', mode.value);
    body.append('position', position.value);
    const current = settings();
    body.append('transition', current.transition);
    const versionName = byId('video-version-name').value.trim();
    if (versionName) body.append('version_name', versionName);
    if (supportsMotion) {
      body.append('motion', current.motion);
      body.append('motion_speed', current.speed);
      body.append('bounce_size', String(current.size));
      body.append('background', current.background);
      body.append('aspect', current.aspect);
    }
    if (supportsReactive) {
      if (current.motion === 'audio-reactive') body.append('audio_motion_strength', String(current.audioMotionStrength));
      if (current.visualizer !== 'none') {
        body.append('visualizer', current.visualizer);
        body.append('visualizer_palette', current.visualizerPalette);
        body.append('visualizer_position', current.visualizerPosition);
        if (current.backgroundOnly) body.append('background_only', 'true');
      }
    }
    if (!current.backgroundOnly) {
      for (const entry of artwork) body.append('images', entry.blob, entry.file.name);
    }
    busy = true;
    stopPreview();
    player.pause();
    const controls = [...form.elements, close].filter(control => !control.disabled);
    controls.forEach(control => { control.disabled = true; });
    updateRequirements();
    notice(t('video.preparing'));
    try {
      if (usingMix) {
        body.append('job_id', source.jobId);
        body.append('name', source.name);
      } else body.append('upload_id', await upload(audioFile));
      await lyrics.appendTo(body);
      const queued = await request('/videos', { method: 'POST', body });
      dialog.close();
      await refresh(queued);
    } catch (error) {
      notice(localizeRequestError(error), true);
    } finally {
      busy = false;
      controls.forEach(control => { control.disabled = false; });
      updateRequirements();
      syncPlay();
    }
  });
  return open;
}
