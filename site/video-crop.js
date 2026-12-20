import { t } from './locale.js';
import { bindVideoTrimEditor, formatVideoClock } from './video-trim.js';

const minimum = .05;
const full = Object.freeze({ x: 0, y: 0, width: 1, height: 1 });
const edges = ['nw', 'ne', 'sw', 'se'];
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
const isFull = (crop) => Object.keys(full).every(key => Math.abs(crop[key] - full[key]) < 1e-8);

export function centeredCrop(preset, frame) {
  if (preset === 'inset') return { x: .1, y: .1, width: .8, height: .8 };
  const ratio = { square: 1, portrait: 9 / 16, landscape: 16 / 9 }[preset];
  if (!ratio || !frame[0] || !frame[1]) return { ...full };
  const desired = ratio * frame[1] / frame[0];
  const width = clamp(desired, minimum, 1);
  const height = clamp(1 / desired, minimum, 1);
  return { x: (1 - width) / 2, y: (1 - height) / 2, width, height };
}

export function adjustCrop(crop, grip, x, y) {
  if (grip === 'move') {
    return { ...crop, x: clamp(crop.x + x, 0, 1 - crop.width), y: clamp(crop.y + y, 0, 1 - crop.height) };
  }
  let left = crop.x;
  let top = crop.y;
  let right = crop.x + crop.width;
  let bottom = crop.y + crop.height;
  if (grip.includes('w')) left = clamp(left + x, 0, right - minimum);
  if (grip.includes('e')) right = clamp(right + x, left + minimum, 1);
  if (grip.includes('n')) top = clamp(top + y, 0, bottom - minimum);
  if (grip.includes('s')) bottom = clamp(bottom + y, top + minimum, 1);
  return { x: left, y: top, width: right - left, height: bottom - top };
}

function pixelCrop(crop, frame) {
  const even = (coordinate, length) => Math.round(coordinate * length / 2) * 2;
  const left = even(crop.x, frame[0]);
  const top = even(crop.y, frame[1]);
  return [left, top, even(crop.x + crop.width, frame[0]) - left, even(crop.y + crop.height, frame[1]) - top];
}

export function bindVideoCropEditor(stage, controls, onChange = () => {}) {
  controls.append(document.getElementById('video-crop-template').content.cloneNode(true));
  const preset = controls.querySelector('[data-crop-preset]');
  const inspect = controls.querySelector('[data-crop-inspect]');
  const reset = controls.querySelector('[data-crop-reset]');
  const selection = document.createElement('div');
  selection.className = 'video-crop-selection';
  selection.dataset.cropGrip = 'move';
  selection.setAttribute('aria-hidden', 'true');
  for (const grip of edges) {
    const handle = document.createElement('span');
    handle.className = 'video-crop-grip';
    handle.dataset.cropGrip = grip;
    selection.append(handle);
  }
  stage.append(selection);
  const fields = [...controls.querySelectorAll('[data-crop-field]')];
  let frame = [1920, 1080];
  let crop = { ...full };
  let editing = false;
  let drag;

  function draw(notify = true) {
    const [left, top, width, height] = pixelCrop(crop, frame);
    const cropped = !isFull(crop);
    const showingOutput = cropped && (!editing || inspect.checked);
    stage.style.setProperty('--crop-frame-ratio', String(frame[0] / frame[1]));
    stage.style.setProperty('--crop-output-ratio', String(width / height));
    stage.style.setProperty('--crop-media-width', `${100 * frame[0] / width}%`);
    stage.style.setProperty('--crop-media-height', `${100 * frame[1] / height}%`);
    stage.style.setProperty('--crop-media-left', `${-100 * left / width}%`);
    stage.style.setProperty('--crop-media-top', `${-100 * top / height}%`);
    stage.toggleAttribute('data-crop-preview', showingOutput);
    selection.hidden = !editing || showingOutput;
    selection.style.left = `${crop.x * 100}%`;
    selection.style.top = `${crop.y * 100}%`;
    selection.style.width = `${crop.width * 100}%`;
    selection.style.height = `${crop.height * 100}%`;
    inspect.disabled = reset.disabled = !cropped;
    if (!cropped) inspect.checked = false;
    for (const field of fields) {
      const key = field.dataset.cropField;
      const limits = { x: 1 - minimum, y: 1 - minimum, width: 1 - crop.x, height: 1 - crop.y };
      field.max = String(Math.ceil(limits[key] * 1e4) / 100);
      field.value = String(Math.round(crop[key] * 1e4) / 100);
    }
    if (notify) onChange(cropped ? { ...crop } : null, cropped ? [width, height] : frame);
  }

  function setEditing(active) {
    editing = active;
    if (!active) drag = undefined;
    controls.hidden = !active;
    inspect.checked = false;
    draw();
  }

  function clear(notify = true) {
    crop = { ...full };
    preset.value = 'full';
    inspect.checked = false;
    draw(notify);
  }

  for (const field of fields) field.addEventListener('change', () => {
    const key = field.dataset.cropField;
    const value = field.valueAsNumber / 100;
    if (Number.isFinite(value)) {
      const axis = key === 'width' || key === 'x' ? 'x' : 'y';
      const size = axis === 'x' ? 'width' : 'height';
      if (key === axis) {
        crop[key] = clamp(value, 0, 1 - minimum);
        crop[size] = clamp(crop[size], minimum, 1 - crop[key]);
      } else crop[key] = clamp(value, minimum, 1 - crop[axis]);
      preset.value = isFull(crop) ? 'full' : 'custom';
    }
    draw();
  });
  preset.addEventListener('change', () => {
    if (preset.value !== 'custom') crop = centeredCrop(preset.value, frame);
    draw();
  });
  reset.addEventListener('click', () => clear());
  inspect.addEventListener('change', () => draw());
  stage.addEventListener('pointerdown', event => {
    const grip = event.target.dataset.cropGrip;
    if (!grip || event.button !== 0 || drag || fields[0].disabled) return;
    if (fields.includes(document.activeElement)) document.activeElement.blur();
    const { width, height } = stage.getBoundingClientRect();
    drag = { id: event.pointerId, grip, x: event.clientX, y: event.clientY, width, height, crop };
    stage.setPointerCapture(event.pointerId);
    event.preventDefault();
  });
  stage.addEventListener('pointermove', event => {
    if (drag?.id !== event.pointerId) return;
    crop = adjustCrop(drag.crop, drag.grip, (event.clientX - drag.x) / drag.width, (event.clientY - drag.y) / drag.height);
    preset.value = isFull(crop) ? 'full' : 'custom';
    draw();
  });
  for (const event of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    stage.addEventListener(event, event => { if (drag?.id === event.pointerId) drag = undefined; });
  }
  draw(false);
  return {
    clear, setEditing,
    snapshot: () => ({ crop: { ...crop }, preset: preset.value }),
    restore(snapshot) {
      crop = { ...(snapshot?.crop ?? full) };
      preset.value = snapshot?.preset ?? 'full';
      inspect.checked = false;
      draw();
    },
    get value() {
      return isFull(crop) ? null : Object.fromEntries(Object.entries(crop).map(([key, value]) => [key, Number(value.toFixed(10))]));
    },
    setFrame(width, height) {
      if (!width || !height || width === frame[0] && height === frame[1]) return;
      frame = [width, height];
      if (preset.value !== 'custom') crop = centeredCrop(preset.value, frame);
      draw();
    },
  };
}

export function bindFinishedVideoCrop(options) {
  return bindFinishedVideoEditor(options, false);
}

export function bindFinishedVideoEdit(options) {
  return bindFinishedVideoEditor(options, true);
}

function bindFinishedVideoEditor({ available, request, onQueued, localizeRequestError }, combined) {
  const dialog = document.getElementById(combined ? 'finished-video-edit' : 'finished-video-crop');
  const form = dialog.querySelector('form');
  const player = dialog.querySelector('video');
  const seek = dialog.querySelector('input[type="range"]');
  const play = dialog.querySelector('[data-crop-play]');
  const save = dialog.querySelector('[data-crop-save]');
  const size = dialog.querySelector('[data-crop-size]');
  const close = dialog.querySelector('[data-crop-close]');
  const status = dialog.querySelector('[role="status"]');
  const validation = dialog.querySelector('[data-edit-validation]');
  const editSummary = dialog.querySelector('[data-edit-summary]');
  let track;
  let busy = false;
  let ready = false;
  const cropControls = dialog.querySelector('[data-crop-controls]');
  const trimControls = dialog.querySelector('[data-edit-time-controls]');
  let trimEditor;
  let editMode = 'crop';
  const editor = bindVideoCropEditor(dialog.querySelector('figure'), cropControls, (_crop, frame) => {
    size.textContent = ready ? frame.join(' × ') : '';
    if (ready) syncSave();
  });
  if (trimControls) trimEditor = bindVideoTrimEditor(trimControls, player, syncSave, { inlineValidation: false });
  const modeOptions = [...dialog.querySelectorAll('[data-video-edit-mode]')];
  for (const option of modeOptions) {
    option.addEventListener('click', () => showMode(option.dataset.videoEditMode));
  }
  validation?.querySelector('button').addEventListener('click', () => {
    showMode('trim');
    trimControls.querySelector('[data-trim-start]').focus();
  });

  function syncSave() {
    const trim = trimEditor?.value;
    const crop = editor.value;
    const invalid = Boolean(ready && trimEditor?.invalid);
    save.disabled = busy || !ready || invalid || !(crop || trim);
    if (validation) validation.hidden = !invalid;
    if (editSummary) {
      const summary = [];
      if (ready && crop) summary.push(size.textContent);
      if (ready && trim) summary.push(t('video.trimSelection', {
        start: formatVideoClock(trim.start), end: formatVideoClock(trim.end),
        length: formatVideoClock(trim.end - trim.start),
      }));
      editSummary.textContent = summary.join(' · ');
      editSummary.hidden = !summary.length;
    }
  }

  function showMode(mode) {
    editMode = mode;
    if (trimControls) trimControls.hidden = !ready || mode === 'crop';
    editor.setEditing(ready && mode === 'crop');
    for (const option of modeOptions) option.setAttribute('aria-pressed', String(mode === option.dataset.videoEditMode));
  }

  function notice(message, error = false) {
    status.textContent = message;
    status.hidden = !message;
    status.classList.toggle('error', error);
  }

  player.addEventListener('loadedmetadata', () => {
    ready = Boolean(player.videoWidth && player.videoHeight && Number.isFinite(player.duration));
    if (!ready) return notice(t('video.cropLoadError'), true);
    editor.setFrame(player.videoWidth, player.videoHeight);
    showMode(editMode);
    seek.value = '0';
    seek.max = String(player.duration);
    play.disabled = seek.disabled = false;
    syncSave();
  });
  player.addEventListener('error', () => { if (dialog.open) notice(t('video.cropLoadError'), true); });
  player.addEventListener('timeupdate', () => { seek.value = String(player.currentTime); });
  for (const event of ['play', 'pause', 'ended']) {
    player.addEventListener(event, () => {
      play.textContent = t(player.paused ? 'video.playPreview' : 'video.pausePreview');
      play.setAttribute('aria-pressed', String(!player.paused));
    });
  }
  play.addEventListener('click', () => {
    if (!player.paused) player.pause();
    else if (trimEditor?.value) trimEditor.preview();
    else void player.play().catch(() => notice(t('video.cropLoadError'), true));
  });
  seek.addEventListener('input', () => { if (ready) player.currentTime = seek.valueAsNumber; });
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('cancel', event => { if (busy) event.preventDefault(); });
  dialog.addEventListener('close', () => {
    if (dialog.open) return;
    player.pause();
    player.removeAttribute('src');
    player.load();
  });
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (save.disabled || !track) return;
    const body = {};
    if (editor.value) body.crop = editor.value;
    if (trimEditor?.value) body.trim = trimEditor.value;
    const versionName = form.elements.version_name.value.trim();
    if (versionName) body.version_name = versionName;
    busy = true;
    player.pause();
    const controls = [...form.elements, close].filter(control => !control.disabled);
    controls.forEach(control => { control.disabled = true; });
    trimEditor?.setDisabled(true);
    notice(t(combined ? 'video.editSaving' : 'video.cropSaving'));
    try {
      const job = await request(`/jobs/${encodeURIComponent(track.job.id)}/${combined ? 'edit-video' : 'crop-video'}`,
        { method: 'POST', body });
      dialog.close();
      await onQueued?.(job);
    } catch (error) {
      notice(localizeRequestError(error), true);
    } finally {
      busy = false;
      controls.forEach(control => { control.disabled = false; });
      trimEditor?.setDisabled(false);
      syncSave();
    }
  });

  return candidate => {
    if (!available() || busy || dialog.open || !candidate?.job?.id || !candidate.name?.endsWith('.mp4')) return false;
    let url;
    try { url = new URL(candidate.url, location.href); } catch { return false; }
    const path = `/api/akustia/jobs/${encodeURIComponent(candidate.job.id)}/assets/${encodeURIComponent(candidate.name)}`;
    if (url.origin !== location.origin || url.pathname !== path) return false;
    track = candidate;
    ready = false;
    form.reset();
    editor.clear();
    trimEditor?.setDuration(NaN);
    showMode('crop');
    syncSave();
    play.disabled = seek.disabled = true;
    notice('');
    player.src = url.href;
    dialog.showModal();
    close.focus();
    return true;
  };
}
