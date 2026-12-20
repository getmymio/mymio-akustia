import { getLanguage, t } from './locale.js';

const minimumClip = 1 / 24;
const milliseconds = seconds => Math.round(seconds * 1000) / 1000;
const clamp = (value, min, max) => Math.min(Math.max(value, min), max);

export function readVideoTrim(start, end, duration) {
  if (!Number.isFinite(duration) || duration <= 0) return { value: null, invalid: false };
  if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end - duration > 0.000501) {
    return { value: null, invalid: true };
  }
  const finalEnd = Math.min(end, duration);
  if (start === 0 && duration - finalEnd <= 0.000501) return { value: null, invalid: false };
  if (finalEnd - start < minimumClip - Number.EPSILON) return { value: null, invalid: true };
  return { value: { start, end: finalEnd }, invalid: false };
}

export function formatVideoClock(seconds) {
  const rounded = Math.floor(Math.round(seconds * 1000) / 10);
  const minutes = Math.floor(rounded / 6000);
  const wholeSeconds = Math.floor((rounded % 6000) / 100);
  const formatter = new Intl.NumberFormat(getLanguage(), { minimumIntegerDigits: 2 });
  const fraction = new Intl.NumberFormat(getLanguage(), {
    minimumIntegerDigits: 2, minimumFractionDigits: 2, maximumFractionDigits: 2,
  });
  return formatter.format(minutes) + ':' + fraction.format(wholeSeconds + (rounded % 100) / 100);
}

export function bindVideoTrimEditor(controls, player, onChange = () => {}, { inlineValidation = true } = {}) {
  controls.append(document.getElementById('video-trim-template').content.cloneNode(true));
  for (const node of controls.querySelectorAll('[data-i18n]')) node.textContent = t(node.dataset.i18n);
  for (const node of controls.querySelectorAll('[data-i18n-aria]')) node.setAttribute('aria-label', t(node.dataset.i18nAria));
  const get = attribute => controls.querySelector(`[data-trim-${attribute}]`);
  const start = get('start');
  const end = get('end');
  const first = get('first');
  const last = get('last');
  const rail = get('rail');
  const reset = get('reset');
  const play = get('preview');
  const setStart = get('set-start');
  const setEnd = get('set-end');
  const summary = get('summary');
  const error = get('error');
  let duration = NaN;
  let disabled = false;
  let previewing = false;
  let previewRun = 0;
  let animation;
  const state = () => readVideoTrim(start.valueAsNumber, end.valueAsNumber, duration);

  function render(notify = true) {
    const { value, invalid } = state();
    const ready = Number.isFinite(duration) && duration > 0;
    for (const field of [start, end, first, last]) {
      field.max = ready ? String(duration) : '1';
      field.disabled = disabled || !ready;
    }
    for (const field of [start, end]) field.setAttribute('aria-invalid', String(invalid));
    const left = value?.start ?? start.valueAsNumber;
    const right = value?.end ?? end.valueAsNumber;
    if (ready) {
      first.value = Number.isFinite(left) ? String(clamp(left, 0, duration)) : '0';
      last.value = Number.isFinite(right) ? String(clamp(right, 0, duration)) : String(duration);
      rail.style.setProperty('--trim-start', `${first.valueAsNumber / duration * 100}%`);
      rail.style.setProperty('--trim-end', `${last.valueAsNumber / duration * 100}%`);
      first.setAttribute('aria-valuetext', formatVideoClock(first.valueAsNumber));
      last.setAttribute('aria-valuetext', formatVideoClock(last.valueAsNumber));
    }
    setStart.disabled = setEnd.disabled = disabled || !ready;
    reset.disabled = disabled || !ready || (!value && !invalid);
    play.disabled = disabled || !ready || !value;
    play.dataset.i18n = previewing ? 'video.pausePreview' : 'video.trimPreview';
    play.textContent = t(play.dataset.i18n);
    play.setAttribute('aria-pressed', String(previewing));
    summary.textContent = !ready ? '' : value
      ? t('video.trimSelection', { start: formatVideoClock(value.start), end: formatVideoClock(value.end), length: formatVideoClock(value.end - value.start) })
      : invalid ? '' : t('video.trimFull', { length: formatVideoClock(duration) });
    error.hidden = !invalid || !inlineValidation;
    error.textContent = invalid ? t('video.trimInvalid') : '';
    if (notify) onChange(value, invalid);
  }

  function stopPreview(pause = true) {
    if (!previewing) return;
    previewing = false;
    previewRun += 1;
    cancelAnimationFrame(animation);
    if (pause) player.pause();
    render(false);
  }

  function constrainPlayback() {
    if (!previewing) return false;
    const { value } = state();
    if (!value || player.currentTime < value.start - 0.05) {
      stopPreview();
      return true;
    }
    if (player.currentTime < value.end) return false;
    stopPreview();
    player.currentTime = value.end;
    return true;
  }

  function watchPreview() {
    if (previewing && !constrainPlayback()) animation = requestAnimationFrame(watchPreview);
  }

  function preview() {
    const { value } = state();
    if (disabled || !value || !Number.isFinite(player.duration)) return;
    if (previewing) {
      stopPreview();
      return;
    }
    player.currentTime = value.start;
    previewing = true;
    const run = ++previewRun;
    render(false);
    animation = requestAnimationFrame(watchPreview);
    void player.play().catch(() => {
      if (run !== previewRun) return;
      stopPreview(false);
      error.textContent = t('video.previewSoundFailed');
      error.hidden = false;
    });
  }

  function clear() {
    stopPreview();
    start.value = '0';
    end.value = Number.isFinite(duration) ? String(milliseconds(duration)) : '';
    render();
  }

  function setDuration(seconds) {
    const next = Number.isFinite(seconds) && seconds > 0 ? seconds : NaN;
    if (Object.is(next, duration)) return;
    duration = next;
    clear();
  }

  for (const field of [start, end]) field.addEventListener('input', () => {
    stopPreview();
    render();
  });
  for (const [slider, field, other] of [[first, start, end], [last, end, start]]) {
    slider.addEventListener('input', () => {
      const isStart = field === start;
      const gap = Math.ceil(minimumClip * 1000) / 1000;
      const otherTime = Number.isFinite(other.valueAsNumber) ? other.valueAsNumber : isStart ? duration : 0;
      const min = isStart ? 0 : clamp(otherTime + gap, 0, duration);
      const max = isStart ? clamp(otherTime - gap, 0, duration) : duration;
      stopPreview();
      field.value = String(milliseconds(clamp(slider.valueAsNumber, min, max)));
      render();
    });
  }
  for (const [button, field] of [[setStart, start], [setEnd, end]]) {
    button.addEventListener('click', () => {
      stopPreview();
      field.value = String(milliseconds(clamp(player.currentTime, 0, duration)));
      render();
      field.focus();
    });
  }
  for (const event of ['loadedmetadata', 'durationchange']) {
    player.addEventListener(event, () => setDuration(player.duration));
  }
  player.addEventListener('emptied', () => setDuration(NaN));
  player.addEventListener('timeupdate', constrainPlayback);
  player.addEventListener('pause', () => stopPreview(false));
  player.addEventListener('ended', () => stopPreview(false));
  play.addEventListener('click', preview);
  reset.addEventListener('click', clear);
  render(false);

  return {
    clear, setDuration, preview, constrainPlayback,
    snapshot: () => Number.isFinite(duration) ? { start: start.value, end: end.value } : null,
    restore(selection) {
      if (!selection || !Number.isFinite(duration)) return;
      start.value = selection.start;
      end.value = selection.end;
      render();
    },
    get value() { return state().value; },
    get invalid() { return state().invalid; },
    setDisabled(value) {
      disabled = value;
      if (value) stopPreview();
      render(false);
    },
  };
}

export function bindFinishedVideoTrim({ available, request, onQueued, localizeRequestError }) {
  const dialog = document.getElementById('finished-video-trim');
  const form = dialog.querySelector('form');
  const player = dialog.querySelector('video');
  const close = dialog.querySelector('[data-trim-close]');
  const save = dialog.querySelector('[data-trim-save]');
  const status = dialog.querySelector('[role="status"]');
  let track;
  let busy = false;
  const editor = bindVideoTrimEditor(dialog.querySelector('[data-trim-controls]'), player, (trim, invalid) => {
    save.disabled = busy || invalid || !trim;
  });

  function notice(message, error = false) {
    status.textContent = message;
    status.hidden = !message;
    status.classList.toggle('error', error);
  }

  function setBusy(value) {
    busy = value;
    close.disabled = form.elements.version_name.disabled = busy;
    save.disabled = busy || editor.invalid || !editor.value;
    editor.setDisabled(value);
  }

  player.addEventListener('error', () => {
    if (!dialog.open) return;
    editor.setDuration(NaN);
    notice(t('video.trimLoadError'), true);
  });
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('cancel', event => { if (busy) event.preventDefault(); });
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    player.pause();
    player.removeAttribute('src');
    player.load();
    track = undefined;
  });
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (save.disabled || !editor.value || !track) return;
    const body = { trim: editor.value };
    const versionName = form.elements.version_name.value.trim();
    if (versionName) body.version_name = versionName;
    const id = track.job.id;
    setBusy(true);
    player.pause();
    notice(t('video.trimSaving'));
    let job;
    try {
      job = await request(`/jobs/${encodeURIComponent(id)}/trim-video`, { method: 'POST', body });
    } catch (error) {
      notice(localizeRequestError(error), true);
    } finally {
      setBusy(false);
    }
    if (!job) return;
    dialog.close();
    await onQueued?.(job);
  });

  return candidate => {
    if (!available() || busy || dialog.open || !candidate?.job?.id || candidate.name !== 'quick-video.mp4') return false;
    let url;
    try { url = new URL(candidate.url, location.href); } catch { return false; }
    const path = `/api/akustia/jobs/${encodeURIComponent(candidate.job.id)}/assets/quick-video.mp4`;
    if (url.origin !== location.origin || url.pathname !== path) return false;
    track = candidate;
    form.reset();
    editor.setDuration(NaN);
    editor.clear();
    notice('');
    dialog.showModal();
    player.src = url.href;
    close.focus();
    return true;
  };
}
