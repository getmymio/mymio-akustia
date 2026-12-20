import { localizeRequestError, request } from './jobs.js';
import { getLanguage, t } from './locale.js';
import { bindLyricsVideo } from './lyrics-video.js';
import { createVideoPreview, videoFrameSize, visualizerPaletteGradient } from './video-preview.js';
import { bindVideoCropEditor } from './video-crop.js';
import { bindVideoTrimEditor, formatVideoClock, readVideoTrim } from './video-trim.js';
import { importYoutubeAudio, importedYoutubeSource, youtubeAudioSelection } from './youtube-audio.js';

const maxImages = 12;
const previewHold = 4.2;
const previewTransition = .65;
const byId = id => document.getElementById(id);
const isAudio = file => Boolean(file && /\.(wav|mp3|flac)$/i.test(file.name));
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
  if (value && typeof value.uploadId === 'string' && /^[0-9a-z_-]+$/i.test(value.uploadId)) {
    return { ...value, jobId: undefined, name: 'mix.wav', label: value.label || t('video.audio') };
  }
  if (!value || typeof value.jobId !== 'string' || !/^[0-9a-z_-]+$/i.test(value.jobId) ||
      typeof value.name !== 'string' || !/^[\w.-]+\.(wav|mp3|flac)$/i.test(value.name)) return null;
  return { ...value, label: value.label || t('video.finishedMix') };
}

function renderSoundtrackKey(soundtrack) {
  return soundtrack.uploadId ? 'upload/' + soundtrack.uploadId : `render/${soundtrack.jobId}/${soundtrack.name}`;
}

function timeLabel(duration) {
  if (!Number.isFinite(duration) || duration <= 0) return '';
  const seconds = Math.round(duration);
  return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
}

export function bindQuickVideo(upload, refresh, {
  loadMixes, motionAvailable = () => false, lyricsAvailable = () => false, reactiveAvailable = () => false,
  lrcAvailable = () => false, lyricIsolation = () => false, youtubeAvailable = () => false, availablePalettes = () => [],
  lyricDrafts = () => false, timelineAvailable = () => false, cropAvailable = () => false,
  trimAvailable = () => false,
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
  const cropButton = byId('video-crop-open');
  const cropControls = byId('video-crop-controls');
  const trimButton = byId('video-trim-open');
  const trimControls = byId('video-trim-controls');
  const trimSummary = byId('video-trim-summary');
  const sourceRange = byId('video-source-range');
  const retryTimeline = byId('video-timeline-retry');
  const resumeDraft = byId('video-resume-draft');
  const auditionTransition = byId('video-preview-transition');
  const play = byId('video-play-preview');
  const files = byId('video-images');
  const order = byId('video-image-order');
  const status = byId('video-status');
  const close = byId('close-quick-video');
  const audio = byId('video-audio');
  const youtubeField = byId('video-youtube-field');
  const youtubeFields = {
    url: byId('video-youtube-url'), start: byId('video-youtube-start'), end: byId('video-youtube-end'),
  };
  const youtubeImport = byId('video-youtube-import');
  const youtubeCancel = byId('video-youtube-cancel');
  const youtubeStatus = byId('video-youtube-status');
  const youtubeSelected = byId('video-youtube-selected');
  const player = byId('video-audio-player');
  const paintPreview = createVideoPreview(byId('video-preview-canvas'), player);
  const keepVocal = byId('video-keep-vocal');
  const keepVocalField = byId('video-keep-vocal-field');
  const submit = byId('video-export');
  const withoutLyrics = byId('video-export-without-lyrics');
  const discardDraft = byId('video-discard-draft');
  const discardConfirm = byId('video-discard-confirm');
  const draftFields = [sourceKind, mode, position, transition, motion, speed, bounceSize, aspect, background,
    audioMotionStrength, visualizer, visualizerPalette, visualizerPosition, backgroundOnly, solidBackground, keepVocal,
    byId('video-version-name'), ...Object.values(youtubeFields)];
  const fieldValue = field => field.type === 'checkbox' ? field.checked : field.value;
  const defaultFields = draftFields.map(fieldValue);
  const drafts = new Map();
  const fileKeys = new WeakMap();
  let fileSequence = 0;
  let draftKey = 'manual';
  let resumeKey;
  let lastDraftKey = 'manual';
  let pendingPlayback;
  let source = null;
  let youtubeSource = null;
  let youtubeRequest;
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
  let pendingArtwork = false;
  let transitionAudition;
  let elapsed = 0;
  let animating = false;
  let frame;
  let previousTime;
  let timeline;
  let timelineIssue;
  let approximateTimeline = false;
  let timelineRequest;
  let timelineKey;
  let trimRange;
  let trimInvalid = false;
  const cardImages = new Map();
  const cropEditor = bindVideoCropEditor(preview, cropControls, (crop, frame) => {
    byId('video-frame-size').textContent = frame.join(' × ');
    const label = cropControls.hidden ? (crop ? 'video.cropEdit' : 'video.cropFrame') : 'video.cropDone';
    cropButton.dataset.i18n = label;
    cropButton.textContent = t(label);
    cropButton.setAttribute('aria-expanded', String(!cropControls.hidden));
  });
  const trimEditor = bindVideoTrimEditor(trimControls, player, (value, invalid) => {
    trimRange = value;
    trimInvalid = invalid;
    if (!dialog.open) return;
    syncTrimButton();
    updateRequirements();
  });
  const lyrics = bindLyricsVideo({ request, localizeRequestError, available: lyricsAvailable, lrcAvailable, lyricIsolation, lyricDrafts,
    uploadedSoundtrack: () => sourceKind.value === 'file' && isAudio(audio.files[0]) ? audio.files[0] : null,
    draftScope: () => draftKey, stageSoundtrack: upload, onChange: updateRequirements });

  function notice(message, error = false) {
    status.hidden = !message;
    status.textContent = message;
    status.classList.toggle('error', error);
  }

  function updateRequirements() {
    const message = sourceKind.value === 'mix'
      ? (!source ? 'video.chooseMix' : '')
      : sourceKind.value === 'youtube'
        ? (!youtubeSource && !youtubeRequest ? 'video.chooseYouTubeAudio' : '')
        : (!isAudio(audio.files[0]) ? 'video.chooseAudio' : '');
    const hasVisuals = artwork.length || settings().backgroundOnly;
    const loadingRange = trimAvailable() && (pendingPlayback?.region || pendingPlayback?.trim);
    const required = message ? t(message) : loadingRange ? t(player.error ? 'video.previewSoundFailed' : 'video.loadingTrim') :
      !hasVisuals ? t('video.chooseImages') :
      trimAvailable() && trimInvalid ? t('video.trimInvalid') : timelineIssue;
    const lyricIssue = !required && lyrics.issue(trimRange);
    const requirement = byId('video-requirements');
    const pending = busy || preparingArtwork || Boolean(youtubeRequest);
    requirement.textContent = pending ? '' : required || lyricIssue || '';
    requirement.hidden = !requirement.textContent;
    submit.disabled = pending || Boolean(required || lyricIssue);
    withoutLyrics.hidden = !lyricIssue;
    withoutLyrics.disabled = pending || Boolean(required || !lyricIssue);
    discardDraft.hidden = !hasDraft() || !discardConfirm.hidden;
    discardDraft.disabled = pending;
    resumeDraft.disabled = pending;
  }

  function youtubeNotice(message, error = false) {
    youtubeStatus.hidden = !message;
    youtubeStatus.textContent = message;
    youtubeStatus.classList.toggle('error', error);
  }

  function youtubeControls() {
    const pending = Boolean(youtubeRequest);
    for (const control of Object.values(youtubeFields)) control.disabled = pending;
    youtubeCancel.hidden = !pending;
    youtubeImport.disabled = pending || Boolean(youtubeSource);
  }

  function stopYoutubeImport() {
    if (!youtubeRequest) return;
    const pending = youtubeRequest;
    youtubeRequest = undefined;
    pending.abort();
    youtubeNotice('');
    youtubeControls();
    updateRequirements();
  }

  async function importYoutube() {
    if (busy || youtubeRequest || youtubeSource || sourceKind.value !== 'youtube') return;
    const selection = youtubeAudioSelection(youtubeFields.url.value, youtubeFields.start.value, youtubeFields.end.value);
    if (selection.error) {
      youtubeNotice(t(selection.error), true);
      if (selection.field !== 'url') youtubeField.querySelector('details').open = true;
      youtubeFields[selection.field].focus();
      return;
    }
    const controller = new AbortController();
    youtubeRequest = controller;
    youtubeControls();
    youtubeNotice(t('split.downloading'));
    updateRequirements();
    try {
      const data = await importYoutubeAudio(request, selection.body, controller.signal);
      if (youtubeRequest !== controller) return;
      youtubeSource = importedYoutubeSource(data);
      youtubeNotice(t(youtubeSource ? 'video.youtubeExcerptClock' : 'split.youtubeFailed'), !youtubeSource);
      updateAudio();
    } catch (error) {
      if (youtubeRequest === controller) youtubeNotice(localizeRequestError(error), true);
    } finally {
      if (youtubeRequest === controller) {
        youtubeRequest = undefined;
        youtubeControls();
        updateRequirements();
      }
    }
  }

  function updateAudio(openingLyrics = false, restoredPlayback = null) {
    draftKey = soundtrackKey();
    pendingPlayback = restoredPlayback;
    player.pause();
    trimEditor.setDuration(NaN);
    setTrimEditing(false);
    resetTimeline();
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    audioUrl = undefined;
    const usingMix = sourceKind.value === 'mix';
    const usingFile = sourceKind.value === 'file';
    const track = byId('video-source-label');
    byId('video-mix-field').hidden = !usingMix;
    byId('video-file-field').hidden = !usingFile;
    youtubeField.hidden = sourceKind.value !== 'youtube';
    keepVocalField.hidden = !usingFile || !source?.hasVocals || !lyricsAvailable();
    byId('video-keep-vocal-help').textContent = keepVocalField.hidden ? '' : t('video.keepVocalHelp', { name: source.label });
    track.hidden = !usingMix || !source;
    track.textContent = source ? t('video.source', { name: source.label }) : '';
    youtubeSelected.hidden = !youtubeSource;
    youtubeSelected.textContent = youtubeSource
      ? t('video.source', { name: [youtubeSource.file_name, timeLabel(youtubeSource.duration)].filter(Boolean).join(' · ') }) : '';
    if (usingMix && source) {
      player.src = source.uploadId ? '/api/akustia/uploads/' + encodeURIComponent(source.uploadId) + '/audio' :
        '/api/akustia/jobs/' + encodeURIComponent(source.jobId) + '/assets/' + encodeURIComponent(source.name);
    } else if (usingFile && isAudio(audio.files[0])) {
      audioUrl = URL.createObjectURL(audio.files[0]);
      player.src = audioUrl;
    } else if (sourceKind.value === 'youtube' && youtubeSource) {
      player.src = youtubeSource.url;
    } else player.removeAttribute('src');
    player.hidden = !player.getAttribute('src');
    player.preload = !player.hidden && (timelineAvailable() || trimAvailable()) ? 'metadata' : 'none';
    player.load();
    updateLyricSource(openingLyrics);
    updateResumeDraft();
    updateLayout();
  }

  function updateLyricSource(opening = false) {
    const update = selected => opening === true ? lyrics.open(selected) : lyrics.setSource(selected);
    if (sourceKind.value === 'youtube') {
      update(youtubeSource ? { uploadId: youtubeSource.upload_id, duration: youtubeSource.duration } : null);
      return;
    }
    const useSaved = !keepVocalField.hidden && keepVocal.checked && isAudio(audio.files[0]);
    update(sourceKind.value === 'mix' ? source : useSaved ? { ...source, alternateSoundtrack: true } : null);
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
        const sameTrack = source?.jobId === mix.jobId && source.name === mix.name;
        source = mix;
        if (!sameTrack) updateAudio();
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

  const followsSoundtrack = current => Boolean(timeline || trimRange) ||
    current.motion === 'audio-reactive' || current.visualizer !== 'none';

  function resetTimeline() {
    timelineRequest?.abort();
    timelineRequest = timelineKey = timeline = timelineIssue = undefined;
    approximateTimeline = false;
    retryTimeline.hidden = true;
  }

  function refreshTimeline(current) {
    if (!timelineAvailable() || player.hidden || !Number.isFinite(player.duration) ||
        !(current.backgroundOnly || artwork.length)) return resetTimeline();
    const params = new URLSearchParams({
      duration: String(player.duration), image_count: current.backgroundOnly ? '0' : String(artwork.length),
      mode: mode.value, transition: current.transition,
    });
    const key = params.toString();
    if (timelineKey === key) return;
    resetTimeline();
    timelineKey = key;
    timelineRequest = new AbortController();
    const controller = timelineRequest;
    void request('/videos/timeline?' + key, { signal: controller.signal }).then(plan => {
      if (controller.signal.aborted) return;
      timeline = plan;
      if (pendingArtwork) seekArtwork();
      if (player.paused && !transitionAudition) stopPreview();
      else startPreview();
      syncPlay();
      draw();
    }).catch(error => {
      if (controller.signal.aborted) return;
      timeline = undefined;
      if (error.status === 422) {
        timelineIssue = t(player.duration > 600 ? 'video.soundtrackTooLong' : 'video.tooManyForDuration');
        updateRequirements();
      } else {
        approximateTimeline = true;
        retryTimeline.hidden = false;
        syncPlay();
        draw();
      }
    });
  }

  function cardImage(name) {
    if (!/^\d{2}-[a-z-]+\.png$/.test(name)) return undefined;
    if (!cardImages.has(name)) {
      const image = new Image();
      image.addEventListener('load', draw, { once: true });
      image.src = new URL('./quick-video/' + name, import.meta.url).href;
      cardImages.set(name, image);
    }
    return cardImages.get(name);
  }

  function canPlay(current) {
    if (!artwork.length && !current.backgroundOnly) return false;
    return followsSoundtrack(current) ? Boolean(player.getAttribute('src')) :
      current.motion !== 'none' || artwork.length > 1;
  }

  function draw() {
    const currentSettings = settings();
    if (transitionAudition) {
      const { duration, start, previousStart } = transitionAudition;
      paintPreview(artwork[previewStart]?.image, artwork[previewStart - 1]?.image,
        start + elapsed, currentSettings, elapsed / duration, previousStart + elapsed);
      return;
    }
    if (pendingArtwork && !animating) {
      paintPreview(artwork[previewStart]?.image, undefined, 0, currentSettings);
      return;
    }
    const time = followsSoundtrack(currentSettings) ? player.currentTime : elapsed;
    if (timeline) {
      const { fps, total_frames: total, content_start: start, content_end: end, card_frames: cardFrames,
        cards, edges, overlap_frames: overlap } = timeline;
      const progressFrame = Math.max(0, Math.min(total - 1, Math.floor(time * fps)));
      if (cardFrames && (progressFrame < start || progressFrame >= end)) {
        const card = progressFrame >= end ? cards.at(-1) : cards[Math.floor(progressFrame / cardFrames)];
        paintPreview(cardImage(card), undefined, 0, {
          ...currentSettings, backgroundOnly: false, motion: 'none', visualizer: 'none',
        });
        return;
      }
      const relative = progressFrame - start;
      const index = Math.min(edges.length - 2, edges.findLastIndex(edge => relative >= edge));
      const within = relative - edges[index];
      const blend = index > 0 && overlap > 0 && within < overlap;
      const localClock = ['ken-burns', 'pan'].includes(currentSettings.motion);
      paintPreview(artwork[index]?.image, blend ? artwork[index - 1]?.image : undefined,
        (localClock ? within : relative) / fps, currentSettings, blend ? within / overlap : 1,
        (localClock ? relative - edges[index - 1] : relative) / fps);
      return;
    }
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
    const isPlaying = transitionAudition ? animating : sound ? !player.paused : animating;
    play.disabled = busy || !(transitionAudition || canPlay(current));
    play.textContent = t(isPlaying ? 'video.pausePreview' : 'video.playPreview');
    play.setAttribute('aria-pressed', String(isPlaying));
    auditionTransition.hidden = artwork.length < 2 || current.transition === 'cut' || timeline?.overlap_frames === 0;
    auditionTransition.disabled = busy;
    auditionTransition.dataset.i18n = transitionAudition ? 'video.pausePreview' : 'video.previewTransition';
    auditionTransition.textContent = t(auditionTransition.dataset.i18n);
    auditionTransition.setAttribute('aria-pressed', String(Boolean(transitionAudition)));
    byId('video-preview-help').textContent = t(approximateTimeline ? 'video.timelineApproximate' : sound ?
      (player.getAttribute('src') ? 'video.previewWithSound' : 'video.previewChooseSound') : 'video.previewHelp');
  }

  function stopPreview(reset = false) {
    animating = false;
    transitionAudition = undefined;
    previousTime = undefined;
    cancelAnimationFrame(frame);
    if (reset) elapsed = 0;
    syncPlay();
  }

  function animate(time) {
    if (!animating) return;
    if (trimRange) trimEditor.constrainPlayback();
    if (!animating) return;
    if (previousTime != null) elapsed += Math.min(.05, (time - previousTime) / 1000);
    previousTime = time;
    if (transitionAudition && elapsed >= transitionAudition.duration) {
      stopPreview(true);
      draw();
      return;
    }
    draw();
    frame = requestAnimationFrame(animate);
  }

  function startPreview() {
    if (animating || busy || !dialog.open || !(transitionAudition || canPlay(settings()))) return;
    animating = true;
    previousTime = undefined;
    syncPlay();
    frame = requestAnimationFrame(animate);
  }

  function updateLayout() {
    const currentSettings = settings();
    refreshTimeline(currentSettings);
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
    cropEditor.setFrame(...videoFrameSize(currentSettings.aspect));
    cropButton.hidden = !cropAvailable() || !hasVisuals;
    if (cropButton.hidden && !cropControls.hidden) cropEditor.setEditing(false);
    trimButton.hidden = !trimAvailable() || player.hidden;
    if (trimButton.hidden && !trimControls.hidden) setTrimEditing(false);
    syncTrimButton();
    preview.dataset.aspect = currentSettings.aspect;
    preview.dataset.position = position.value;
    if (!canPlay(currentSettings) || sound && player.paused) stopPreview();
    else if (sound) startPreview();
    syncPlay();
    draw();
    updateRequirements();
  }

  function syncTrimButton() {
    const label = trimControls.hidden ? trimRange ? 'video.trimEdit' : 'video.trimTime' : 'video.trimDone';
    trimButton.dataset.i18n = label;
    trimButton.textContent = t(label);
    trimButton.setAttribute('aria-expanded', String(!trimControls.hidden));
    sourceRange.hidden = !trimRange || !trimControls.hidden || trimButton.hidden;
    if (trimRange) trimSummary.textContent = t('video.trimSelection', {
      start: formatVideoClock(trimRange.start), end: formatVideoClock(trimRange.end),
      length: formatVideoClock(trimRange.end - trimRange.start),
    });
  }

  function setTrimEditing(editing) {
    trimControls.hidden = !editing;
    trimControls.closest('.video-screen').toggleAttribute('data-trim-editing', editing);
    syncTrimButton();
  }

  function seekArtwork() {
    if (!timeline || timeline.edges[previewStart] === undefined) return;
    pendingArtwork = false;
    const edge = timeline.edges[previewStart];
    const overlap = previewStart ? timeline.overlap_frames : 0;
    const safeFrame = Math.min(timeline.edges[previewStart + 1] - 1, edge + overlap);
    player.currentTime = (timeline.content_start + safeFrame + .001) / timeline.fps;
  }

  function selectArtwork(index) {
    player.pause();
    stopPreview(true);
    previewStart = index;
    pendingArtwork = !timeline;
    seekArtwork();
    for (const [position, item] of [...order.querySelectorAll('.video-image-choice')].entries()) {
      item.setAttribute('aria-pressed', String(position === index));
    }
    draw();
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
      choose.addEventListener('click', () => selectArtwork(index));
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
            releaseArtwork([entry]);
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
    if (!dialog.open) rememberDraft();
  }

  function hasDraft() {
    return Boolean(source || youtubeSource || audio.files[0] || artwork.length ||
      draftFields.some((field, index) => fieldValue(field) !== defaultFields[index]) ||
      byId('video-lyrics-enabled').checked || cropEditor.value || trimRange);
  }

  function soundtrackKey() {
    if (sourceKind.value === 'mix' && source) return renderSoundtrackKey(source);
    if (sourceKind.value === 'youtube' && youtubeSource) return 'upload/' + youtubeSource.upload_id;
    const file = audio.files[0];
    if (sourceKind.value !== 'file' || !isAudio(file)) return 'manual';
    if (!fileKeys.has(file)) fileKeys.set(file, 'file/' + ++fileSequence);
    return fileKeys.get(file);
  }

  function soundtrackLabel() {
    if (sourceKind.value === 'mix') return source?.label;
    if (sourceKind.value === 'youtube') return youtubeSource?.file_name;
    return isAudio(audio.files[0]) ? audio.files[0].name : '';
  }

  function updateResumeDraft() {
    const label = resumeKey !== draftKey && drafts.get(resumeKey)?.soundtrackLabel;
    resumeDraft.hidden = !label;
    if (label) resumeDraft.textContent = t('video.resumeSoundtrackDraft', { name: label });
  }

  function releaseArtwork(entries) {
    const used = new Set(artwork.map(entry => entry.url));
    for (const draft of drafts.values()) {
      for (const entry of draft.artwork) used.add(entry.url);
    }
    for (const entry of entries) {
      if (!used.has(entry.url)) URL.revokeObjectURL(entry.url);
    }
  }

  function rememberDraft() {
    if (!hasDraft()) return;
    const key = soundtrackKey();
    const previous = drafts.get(key);
    const snapshot = {
      source, youtubeSource, artwork: [...artwork], previewStart, file: audio.files[0],
      soundtrackLabel: soundtrackLabel(),
      crop: cropEditor.snapshot(), visualizerOpen: byId('video-visualizer-settings').open,
      layoutOpen: byId('video-mode').closest('details').open,
      playback: pendingPlayback || { time: player.currentTime, trim: trimEditor.snapshot() },
      fields: draftFields.map(fieldValue),
    };
    drafts.delete(key);
    drafts.set(key, snapshot);
    lastDraftKey = key;
    releaseArtwork(previous?.artwork || []);
    if (drafts.size > 5) {
      const [oldestKey, oldest] = drafts.entries().next().value;
      drafts.delete(oldestKey);
      releaseArtwork(oldest.artwork);
    }
    return key;
  }

  function resetDraft(discard = false) {
    session += 1;
    queryId += 1;
    clearTimeout(queryTimer);
    mixLoading = false;
    stopYoutubeImport();
    youtubeSource = null;
    youtubeNotice('');
    youtubeControls();
    preparingArtwork = false;
    files.disabled = false;
    const clearedArtwork = artwork;
    artwork = [];
    if (discard) releaseArtwork(clearedArtwork);
    resetTimeline();
    previewStart = 0;
    pendingArtwork = false;
    stopPreview(true);
    if (discard) lyrics.discardDraft();
    lyrics.close();
    form.reset();
    cropEditor.clear();
    cropEditor.setEditing(false);
    trimEditor.clear();
    setTrimEditing(false);
    discardConfirm.hidden = true;
    pendingPlayback = null;
    source = null;
  }

  function open(result = null) {
    if (busy || dialog.open) return;
    const requested = normaliseMix(result);
    const key = requested ? renderSoundtrackKey(requested) : lastDraftKey;
    resumeKey = requested && key !== lastDraftKey ? lastDraftKey : undefined;
    loadDraft(key, requested);
  }

  function loadDraft(key, requested = null) {
    resetDraft();
    const saved = drafts.get(key);
    source = requested || saved?.source || null;
    supportsMotion = Boolean(motionAvailable());
    supportsReactive = supportsMotion && Boolean(reactiveAvailable());
    byId('video-visualizer-settings').hidden = !supportsReactive;
    byId('video-visualizer-settings').open = saved?.visualizerOpen ?? false;
    byId('video-mode').closest('details').open = saved?.layoutOpen ?? false;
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
    const youtubeOption = byId('video-youtube-option');
    youtubeOption.hidden = youtubeOption.disabled = !youtubeAvailable();
    if (saved) {
      for (const [index, field] of draftFields.entries()) {
        if (field.type === 'checkbox') field.checked = saved.fields[index];
        else field.value = saved.fields[index];
      }
      if (saved.file) {
        const transfer = new DataTransfer();
        transfer.items.add(saved.file);
        audio.files = transfer.files;
      }
      artwork = [...saved.artwork];
      previewStart = saved.previewStart;
      youtubeSource = saved.youtubeSource;
      youtubeControls();
      cropEditor.restore(saved.crop);
    }
    if (requested) sourceKind.value = 'mix';
    browser.hidden = !loadMixes;
    browser.open = !source;
    nextCursor = null;
    mixesFound = [];
    searched = false;
    mixError = '';
    notice('');
    const playback = saved?.playback || {};
    updateAudio(true, requested ? {
      ...playback, time: requested.region?.start ?? requested.position ?? playback.time,
      region: requested.region,
    } : saved?.playback);
    renderOrder();
    paintMixes();
    if (!dialog.open) dialog.showModal();
    (source?.lyricFocus && lyricsAvailable() ? byId('video-lyrics').querySelector('summary') :
      source ? files : sourceKind).focus();
    if (!source && sourceKind.value === 'mix') void fetchMixes();
  }

  resumeDraft.addEventListener('click', () => {
    if (busy || preparingArtwork || !drafts.has(resumeKey)) return;
    const key = resumeKey;
    resumeKey = rememberDraft();
    loadDraft(key);
  });
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('cancel', event => { if (busy) event.preventDefault(); });
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    rememberDraft();
    player.pause();
    stopPreview();
    stopYoutubeImport();
    resetTimeline();
    lyrics.close();
    discardConfirm.hidden = true;
  });
  discardDraft.addEventListener('click', () => {
    discardConfirm.hidden = false;
    updateRequirements();
    byId('video-discard-keep').focus();
  });
  byId('video-discard-keep').addEventListener('click', () => {
    discardConfirm.hidden = true;
    updateRequirements();
    discardDraft.focus();
  });
  byId('video-discard-apply').addEventListener('click', () => {
    if (busy || preparingArtwork) return;
    const discarded = drafts.get(draftKey);
    drafts.delete(draftKey);
    if (lastDraftKey === draftKey) lastDraftKey = 'manual';
    draftKey = 'manual';
    resetDraft(true);
    releaseArtwork(discarded?.artwork || []);
    notice('');
    sourceKind.value = loadMixes ? 'mix' : 'file';
    browser.open = true;
    updateAudio(true);
    renderOrder();
    sourceKind.focus();
  });
  browser.addEventListener('toggle', () => {
    if (dialog.open && browser.open && !searched && !mixLoading) void fetchMixes();
  });
  sourceKind.addEventListener('change', () => {
    if (sourceKind.value !== 'youtube') stopYoutubeImport();
    updateAudio();
    if (sourceKind.value === 'mix' && !searched && !mixLoading && browser.open) void fetchMixes();
  });
  youtubeImport.addEventListener('click', () => void importYoutube());
  youtubeCancel.addEventListener('click', () => {
    stopYoutubeImport();
    youtubeImport.focus();
  });
  for (const control of Object.values(youtubeFields)) {
    control.addEventListener('input', () => {
      if (youtubeSource) {
        youtubeSource = null;
        updateAudio();
      }
      youtubeNotice('');
      youtubeControls();
      updateRequirements();
    });
    control.addEventListener('keydown', event => {
      if (event.key !== 'Enter') return;
      event.preventDefault();
      void importYoutube();
    });
  }
  keepVocal.addEventListener('change', updateLyricSource);
  audio.addEventListener('change', () => {
    notice(audio.files[0] && !isAudio(audio.files[0]) ? t('video.chooseAudio') : '',
      Boolean(audio.files[0] && !isAudio(audio.files[0])));
    updateAudio();
  });
  player.addEventListener('play', () => {
    pendingArtwork = false;
    if (transitionAudition) stopPreview();
    if (followsSoundtrack(settings())) startPreview();
  });
  player.addEventListener('error', updateRequirements);
  for (const event of ['pause', 'ended', 'seeked', 'loadedmetadata']) {
    player.addEventListener(event, () => {
      if (!dialog.open) return;
      if (event === 'loadedmetadata') {
        if (pendingPlayback) {
          const { time, trim, region } = pendingPlayback;
          pendingPlayback = null;
          const requestedTrim = region && readVideoTrim(region.start, region.end, player.duration);
          const selection = requestedTrim?.invalid ? region : requestedTrim?.value;
          if (!requestedTrim) trimEditor.restore(trim);
          else if (selection) trimEditor.restore({ start: String(selection.start), end: String(selection.end) });
          else trimEditor.clear();
          if (Number.isFinite(time)) player.currentTime = Math.max(0, Math.min(time, player.duration));
        }
        refreshTimeline(settings());
        updateRequirements();
      }
      if (!followsSoundtrack(settings())) return;
      if (player.paused && !transitionAudition) stopPreview();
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
  byId('video-use-full-source').addEventListener('click', () => {
    trimEditor.clear();
    trimButton.focus();
  });
  byId('video-version-name').addEventListener('input', updateRequirements);
  retryTimeline.addEventListener('click', () => {
    resetTimeline();
    refreshTimeline(settings());
    syncPlay();
  });
  cropButton.addEventListener('click', () => {
    const editing = cropControls.hidden;
    if (editing) setTrimEditing(false);
    cropEditor.setEditing(editing);
  });
  trimButton.addEventListener('click', () => {
    const editing = trimControls.hidden;
    if (editing) cropEditor.setEditing(false);
    if (!editing && trimInvalid) return;
    setTrimEditing(editing);
    if (editing) requestAnimationFrame(() => {
      const start = trimControls.querySelector('[data-trim-start]');
      if (start.disabled) return;
      trimControls.scrollIntoView({ block: 'nearest' });
      const footer = form.querySelector('.video-footer').getBoundingClientRect();
      const covered = trimControls.getBoundingClientRect().bottom - footer.top;
      if (covered > 0) dialog.scrollTop += covered + 8;
      start.focus({ preventScroll: true });
    });
  });
  auditionTransition.addEventListener('click', () => {
    if (transitionAudition) {
      stopPreview(true);
      draw();
      return;
    }
    const index = Math.max(1, previewStart);
    selectArtwork(index);
    const fps = timeline?.fps;
    const edge = fps ? timeline.edges[index] / fps : previewHold;
    const previousEdge = fps ? timeline.edges[index - 1] / fps : edge - previewHold;
    const local = ['ken-burns', 'pan'].includes(settings().motion);
    transitionAudition = {
      duration: fps ? timeline.overlap_frames / fps : previewTransition,
      start: local ? 0 : edge,
      previousStart: local ? edge - previousEdge : edge,
    };
    startPreview();
    draw();
  });
  play.addEventListener('click', () => {
    if (transitionAudition) {
      stopPreview(true);
      draw();
      return;
    }
    pendingArtwork = false;
    if (followsSoundtrack(settings())) {
      if (!player.paused) player.pause();
      else if (trimRange) void trimEditor.preview();
      else void player.play().catch(() => notice(t('video.previewSoundFailed'), true));
      return;
    }
    if (animating) stopPreview();
    else startPreview();
  });

  form.addEventListener('submit', async event => {
    event.preventDefault();
    const skipLyrics = event.submitter === withoutLyrics;
    if ((skipLyrics ? withoutLyrics : submit).disabled) return;
    const usingMix = sourceKind.value === 'mix';
    const imported = sourceKind.value === 'youtube' ? youtubeSource : null;
    const audioFile = audio.files[0];
    const body = new FormData();
    body.append('mode', mode.value);
    body.append('position', position.value);
    const current = settings();
    body.append('transition', current.transition);
    if (cropAvailable() && cropEditor.value) body.append('crop', JSON.stringify(cropEditor.value));
    if (trimAvailable() && trimRange) body.append('trim', JSON.stringify(trimRange));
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
      if (usingMix && source.jobId) {
        body.append('job_id', source.jobId);
        body.append('name', source.name);
      } else body.append('upload_id', (usingMix && source.uploadId) || imported?.upload_id || await upload(audioFile));
      if (!skipLyrics) await lyrics.appendTo(body, trimRange);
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
