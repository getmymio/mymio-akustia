import { localizeRequestError, request } from './jobs.js';
import { t } from './locale.js';

const maxImages = 12;
const byId = id => document.getElementById(id);

async function prepareImage(file) {
  const bitmap = await createImageBitmap(file);
  try {
    const ratio = Math.min(1, 1920 / bitmap.width, 1080 / bitmap.height);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(2, Math.round(bitmap.width * ratio));
    canvas.height = Math.max(2, Math.round(bitmap.height * ratio));
    const ctx = canvas.getContext('2d', { alpha: false });
    ctx.fillStyle = '#161616';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .94));
    if (!blob || blob.size > 2 * 1024 * 1024) throw new Error(t('video.invalidImage'));
    return blob;
  } finally {
    bitmap.close();
  }
}

export function bindQuickVideo(upload, refresh) {
  const dialog = byId('quick-video-dialog');
  const form = byId('quick-video-form');
  const mode = byId('video-mode');
  const position = byId('video-position');
  const preview = byId('video-preview');
  const still = byId('video-preview-image');
  const files = byId('video-images');
  const order = byId('video-image-order');
  const status = byId('video-status');
  const close = byId('close-quick-video');
  const audio = byId('video-audio');
  let source = null;
  let images = [];
  let previewUrl;
  let previewFile;
  let busy = false;

  function notice(message, error = false) {
    status.hidden = !message;
    status.textContent = message;
    status.classList.toggle('error', error);
  }

  function updateLayout() {
    const branded = mode.value === 'artwork';
    byId('video-position-field').hidden = !branded;
    byId('video-cards-note').hidden = branded;
    byId('video-preview-label').hidden = !branded;
    byId('video-transition-field').hidden = images.length < 2;
    preview.dataset.position = position.value;
    preview.hidden = !images.length;
    if (previewFile !== images[0]) {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewFile = images[0];
      previewUrl = previewFile ? URL.createObjectURL(previewFile) : undefined;
      if (previewUrl) still.src = previewUrl;
      else still.removeAttribute('src');
    }
  }

  function renderOrder(focusIndex, direction) {
    order.replaceChildren();
    order.hidden = images.length < 2;
    if (!order.hidden) {
      images.forEach((file, index) => {
        const li = document.createElement('li');
        const name = document.createElement('span');
        name.textContent = file.name;
        li.append(name);
        const actions = document.createElement('span');
        for (const [delta, arrow, label] of [[-1, '↑', 'video.earlier'], [1, '↓', 'video.later']]) {
          const button = document.createElement('button');
          button.type = 'button';
          button.className = 'text-button';
          button.textContent = arrow;
          button.setAttribute('aria-label', t(label, { file: file.name }));
          const destination = index + delta;
          button.disabled = destination < 0 || destination >= images.length;
          button.addEventListener('click', () => {
            [images[index], images[destination]] = [images[destination], images[index]];
            renderOrder(destination, delta);
          });
          actions.append(button);
          if (index === focusIndex && delta === direction) {
            queueMicrotask(() => (button.disabled ? [...actions.children].find(item => !item.disabled) : button)?.focus());
          }
        }
        li.append(actions);
        order.append(li);
      });
    }
    updateLayout();
  }

  function open(result = null) {
    source = result;
    form.reset();
    images = [];
    byId('video-file-field').hidden = Boolean(source);
    audio.required = !source;
    const track = byId('video-source-label');
    track.hidden = !source;
    track.textContent = source ? t('video.source', { name: source.label }) : '';
    notice('');
    renderOrder();
    dialog.showModal();
  }

  byId('open-quick-video').addEventListener('click', () => open());
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('cancel', event => { if (busy) event.preventDefault(); });
  dialog.addEventListener('close', () => {
    images = [];
    form.reset();
    renderOrder();
  });
  mode.addEventListener('change', updateLayout);
  position.addEventListener('change', updateLayout);
  files.addEventListener('change', () => {
    images = [...files.files];
    if (images.length > maxImages || images.some(file => file.size > 25 * 1024 * 1024
      || !['image/png', 'image/jpeg', 'image/webp'].includes(file.type))) {
      notice(t('video.fileLimit'), true);
      files.value = '';
      images = [];
    } else notice('');
    renderOrder();
  });
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (busy) return;
    if (!images.length) return notice(t('video.chooseImages'), true);
    if (!source && !/\.(wav|mp3)$/i.test(audio.files[0]?.name || '')) {
      return notice(t('video.chooseAudio'), true);
    }
    const body = new FormData();
    body.append('mode', mode.value);
    body.append('position', position.value);
    body.append('transition', images.length > 1 ? byId('video-transition').value : 'cut');
    busy = true;
    const controls = [...form.elements, close].filter(control => !control.disabled);
    controls.forEach(control => { control.disabled = true; });
    notice(t('video.preparing'));
    try {
      for (const file of images) {
        let image;
        try { image = await prepareImage(file); }
        catch { throw new Error(t('video.invalidImage')); }
        body.append('images', image, 'image.jpg');
      }
      if (source) {
        body.append('job_id', source.jobId);
        body.append('name', source.name);
      } else body.append('upload_id', await upload(audio.files[0]));
      await request('/videos', { method: 'POST', body });
      dialog.close();
      await refresh();
    } catch (error) {
      notice(localizeRequestError(error), true);
    } finally {
      busy = false;
      controls.forEach(control => { control.disabled = false; });
    }
  });
  return open;
}
