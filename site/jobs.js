import { getLanguage, t } from './locale.js';

const api = '/api/akustia';
const byId = id => document.getElementById(id);
const descriptions = [
  ['ace-step', 'ACE-Step', 'queue.engine.ace'],
  ['demucs', 'Demucs', 'queue.engine.demucs'],
  ['seed-vc', 'Seed-VC', 'queue.engine.seed'],
];
const engineNames = new Map(descriptions.map(([id, name]) => [id, name]));
const jobKinds = new Set(['music', 'vocals', 'replace']);
const statuses = new Set(['queued', 'running', 'cancelling', 'completed', 'failed', 'cancelled']);
const active = new Set(['queued', 'running', 'cancelling']);
const artifactKeys = {
  'mix.wav': 'queue.artifact.mix',
  'vocals.wav': 'queue.artifact.vocals',
  'backing.wav': 'queue.artifact.backing',
  'guide.wav': 'queue.artifact.guide',
  'original-vocals.wav': 'queue.artifact.original',
};
const phaseKeys = {
  queued: 'queue.phase.waiting',
  starting: 'queue.phase.starting',
  cancelled: 'queue.phase.cancelled',
  interrupted: 'queue.phase.interrupted',
  download: 'queue.phase.download',
  setup: 'queue.phase.setup',
  arrangement: 'queue.phase.arrangement',
  synthesis: 'queue.phase.synthesis',
  'generating music': 'queue.phase.synthesis',
  separation: 'queue.phase.separation',
  'separating vocals': 'queue.phase.separation',
  'finding singing': 'queue.phase.finding',
  conversion: 'queue.phase.conversion',
  'converting the vocal': 'queue.phase.conversion',
  exporting: 'queue.phase.export',
  'exporting stems': 'queue.phase.export',
  mixing: 'queue.phase.mix',
};
const detailKeys = new Map([
  ['Waiting for the audio worker.', 'queue.phase.waiting'],
  ['Preparing the audio workspace.', 'queue.phase.starting'],
  ['The model is ready.', 'queue.phase.modelReady'],
  ['Your audio is ready.', 'queue.phase.audioReady'],
  ['The job was cancelled.', 'queue.phase.cancelled'],
  ['Mymio closed before this job finished. Submit the job again.', 'queue.phase.interrupted'],
  ['Writing lyrics and planning the song', 'queue.phase.lyrics'],
  ['Decoding the generated music into audio', 'queue.phase.decode'],
  ['Checking the converted audio before export', 'queue.phase.checkAudio'],
  ['Model files are missing. Open setup to download them.', 'queue.setup.weightsMissing'],
  ['Install the local ACE-Step runner and compact models.', 'queue.setup.install'],
  ['Install the Demucs runtime and the vocal separation model.', 'queue.setup.install'],
  ['Install Seed-VC and its singing conversion models.', 'queue.setup.install'],
  ['Set AKUSTIA_ACE_BIN to a source-built ACE-Step runtime folder, then open setup again.', 'queue.setup.externalAce'],
  ['Install Akustia from Mymio Live → Settings → Extensions.', 'queue.error.unavailable'],
  ['That Akustia recording or result is no longer available.', 'queue.error.missingAudio'],
  ['Open Akustia in Mymio Live on this computer.', 'queue.error.localAccess'],
  ['Akustia could not open. Check its installation in Extensions.', 'queue.error.open'],
  ['Akustia could not read or save the audio. Check available disk space and try again.', 'queue.error.storage'],
  ['Choose an audio file smaller than 200 MB.', 'queue.error.uploadLimit'],
  ['Choose an audio file to upload.', 'queue.error.uploadMissing'],
  ['Choose Auto or a supported singing language.', 'queue.error.singingLanguage'],
  ['This model already has a setup job.', 'queue.error.setupInProgress'],
  ['Audio processing took too long. Try a shorter clip.', 'queue.error.audioTimeout'],
  ['The installed CPU audio libraries produced incorrect results. Repair this model in Akustia setup.', 'queue.error.cpuRepair'],
  ['Choose an available recording from the selected My Voices profile.', 'queue.error.reference'],
  ['Choose an available recording from My Voices.', 'queue.error.reference'],
  ['Confirm that you have permission to use the selected recording or voice.', 'queue.error.permission'],
  ['FFmpeg is unavailable. Install the Mymio audio tools and reopen Akustia.', 'queue.repairAudio'],
  ['No clear singing was found in the generated guide. Add lyrics or describe a clear lead vocal, then try again.', 'queue.error.noSinging'],
  ['The voice model returned invalid audio. Try a different clean recording and render again.', 'queue.error.invalidAudio'],
  ['The voice model returned silent or severely distorted audio. Try a different clean recording and render again.', 'queue.error.invalidAudio'],
  ['Akustia could not finish this job.', 'queue.error.render'],
]);

function localizedNumber(value) {
  return new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 1 }).format(value);
}

function deviceLabel(value) {
  const id = String(value).toLowerCase();
  if (id === 'metal' || id === 'mps') return t('queue.device.apple');
  return ['auto', 'cpu', 'cuda', 'vulkan'].includes(id) ? t('queue.device.' + id) : value;
}

function backendText(value) {
  if (!value) return null;
  const key = detailKeys.get(value);
  if (key) return t(key);
  const steps = /^(?:Converting|Converted) section (\d+) · (\d+) of (\d+) processing steps$/.exec(value);
  if (steps) return t('queue.phase.conversionStep', {
    section: localizedNumber(Number(steps[1])),
    current: localizedNumber(Number(steps[2])),
    total: localizedNumber(Number(steps[3])),
  });
  const device = /^Ready on (\S+)\.$/.exec(value);
  if (device) return t('queue.setup.readyOn', { device: deviceLabel(device[1]) });
  if (value.startsWith('The selected ') && value.endsWith('device is unavailable. Open setup and choose CPU.')) {
    return t('queue.setup.deviceUnavailable');
  }
  if (value.startsWith('There is not enough disk space')) return t('queue.error.diskSpace');
  const failedDownload = /^Could not download (.+)\. Check the internet connection and free disk space\.$/.exec(value);
  if (failedDownload) return t('queue.error.downloadFile', { file: failedDownload[1] });
  return null;
}

function appendTechnicalDetails(parent, detail) {
  if (!detail) return;
  const disclosure = element('details', 'input-note');
  disclosure.append(element('summary', '', t('queue.technicalDetails')), element('p', '', detail));
  parent.append(disclosure);
}

function showBackend(parent, raw, fallback) {
  if (!raw && !fallback) return;
  const localized = backendText(raw);
  const english = getLanguage() === 'en';
  parent.append(element('p', '', localized || (raw && english ? raw : fallback || raw)));
  if (raw && !localized && fallback && !english) appendTechnicalDetails(parent, raw);
}

class RequestError extends Error {
  constructor(key, status, detail) {
    super();
    this.key = key;
    this.status = status;
    this.detail = detail;
  }

  get message() {
    return localizeRequestError(this);
  }
}

export function localizeRequestError(error) {
  if (!(error instanceof RequestError)) return error?.message || t('queue.error.request');
  return backendText(error.detail) || (error.detail && getLanguage() === 'en' ? error.detail : t(error.key));
}

export function requestErrorDetails(error) {
  return error instanceof RequestError && getLanguage() !== 'en' && !backendText(error.detail) ? error.detail : null;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export async function request(path, { method = 'GET', body } = {}) {
  const headers = {};
  if (method !== 'GET') headers['X-Mymio-Launchpad'] = '1';
  if (body !== undefined && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(api + path, {
      method, body, headers, cache: 'no-store',
      signal: method === 'GET' ? AbortSignal.timeout(8000) : undefined,
    });
  } catch {
    throw new RequestError('queue.error.offline');
  }
  let data;
  try { data = await response.json(); } catch { /* Report an unreadable response. */ }
  if (!response.ok) {
    const detail = typeof data?.detail === 'string' ? data.detail :
      Array.isArray(data?.detail) ? data.detail.map(issue => issue.msg).filter(Boolean).join(' ') : data?.message;
    throw new RequestError(response.status === 404 ? 'queue.error.unavailable' : 'queue.error.request',
      response.status, typeof detail === 'string' && detail ? detail : null);
  }
  if (!data || typeof data !== 'object') throw new RequestError('queue.error.unreadable');
  return data;
}

function buildOutput(artifact, previousAudio) {
  let url;
  try { url = new URL(artifact.url, location.href); } catch { return null; }
  if (url.origin !== location.origin || !url.pathname.startsWith(api + '/')) return null;
  const label = Object.hasOwn(artifactKeys, artifact.name)
    ? t(artifactKeys[artifact.name]) : artifact.label || artifact.name || t('queue.artifact.generic');
  const output = element('div', 'artifact');
  const title = element('div');
  const download = element('a', '', t('queue.download'));
  const player = previousAudio.get(url.href) || element('audio');
  if (!player.src) {
    player.controls = true;
    player.preload = 'none';
    player.src = url.href;
  }
  player.setAttribute('aria-label', t('queue.listenArtifact', { label }));
  url.searchParams.set('download', 'true');
  download.href = url.href;
  download.download = artifact.name || '';
  download.setAttribute('aria-label', t('queue.downloadArtifact', { label }));
  title.append(element('strong', '', label), download);
  output.append(title, player);
  return output;
}

function deviceOptions(engine) {
  const devices = Array.isArray(engine?.devices) && engine.devices.length ? engine.devices : ['auto'];
  return devices.map(device => {
    if (typeof device === 'string') return [device, deviceLabel(device)];
    const value = device?.id || device?.value;
    return [value, deviceLabel(value) || device?.label];
  }).filter(([value]) => value);
}

function downloadSize(engine) {
  const stated = /^(\d+(?:\.\d+)?)\s*(GB|MB)\b/.exec(engine?.download_size_label || '');
  let size;
  if (stated) {
    size = localizedNumber(Number(stated[1])) + ' ' + stated[2];
  } else if (!engine?.model_ready && engine?.download_gb > 0) {
    size = engine.download_gb >= 1 ? localizedNumber(engine.download_gb) + ' GB'
      : localizedNumber(Math.round(engine.download_gb * 1024)) + ' MB';
  } else {
    return null;
  }
  return engine?.download_size_label?.includes('PyTorch') ? t('queue.sizeRuntime', { size }) : size;
}

export function attachQueue(updateCatalog) {
  const cards = new Map();
  const setupRequests = new Set();
  const cancelRequests = new Set();
  const notices = new Map();
  const noticeSignatures = new Map();
  let jobs = [];
  let catalog;
  let timer;
  let refreshRequest;
  let setupSignature;
  let activePage = true;
  let connected = null;

  function showNotice(id, notice) {
    notices.set(id, notice);
    const node = byId(id);
    const failure = notice instanceof Error;
    const text = failure ? localizeRequestError(notice) : notice ? t(notice) : '';
    const raw = failure ? requestErrorDetails(notice) : '';
    const signature = JSON.stringify([getLanguage(), text, raw, failure]);
    if (signature === noticeSignatures.get(id)) return;
    noticeSignatures.set(id, signature);
    node.textContent = text;
    node.hidden = !text;
    node.classList.toggle('error', failure);
    appendTechnicalDetails(node, raw);
  }

  function renderConnection() {
    if (connected === null) return;
    const node = byId('connection');
    const message = t(connected ? 'queue.connected' : 'queue.disconnected');
    if (node.textContent !== message) node.textContent = message;
    node.className = connected ? 'connection online' : 'connection offline';
  }

  function cancelButton(job, title, statusId) {
    const cancel = element('button', 'text-button', t(cancelRequests.has(job.id) ? 'queue.cancelBusy' : 'queue.cancel'));
    cancel.type = 'button';
    cancel.disabled = cancelRequests.has(job.id);
    cancel.setAttribute('aria-label', job.kind === 'setup'
      ? t('queue.cancelSetup', { model: engineNames.get(job.engine) || job.engine })
      : t('queue.cancelJob', { title }));
    cancel.addEventListener('click', async () => {
      if (cancelRequests.has(job.id)) return;
      cancelRequests.add(job.id);
      renderJobs();
      renderSetup();
      try {
        await request('/jobs/' + encodeURIComponent(job.id) + '/cancel', { method: 'POST' });
        await refreshAfterChange();
      } catch (error) {
        cancelRequests.delete(job.id);
        renderJobs();
        renderSetup();
        showNotice(statusId, error);
      }
    });
    return cancel;
  }

  function updateJob(row, job) {
    const engine = engineNames.get(job.engine) || job.engine || t('queue.model');
    const title = job.kind === 'setup' ? t('queue.job.setup', { model: engine }) :
      t(jobKinds.has(job.kind) ? 'queue.job.' + job.kind : 'queue.job.generic');
    const created = typeof job.created_at === 'number' && job.created_at < 1e12 ? job.created_at * 1000 : job.created_at;
    const when = new Date(created);
    const heading = element('div', 'job-heading');
    const identity = element('div');
    identity.append(element('h3', '', title));
    if (created != null && Number.isFinite(when.getTime())) {
      const label = when.toLocaleString(getLanguage(), { dateStyle: 'medium', timeStyle: 'short' });
      const time = element('time', '', label);
      time.dateTime = when.toISOString();
      identity.append(time);
    }
    const cancelFocused = row.contains(document.activeElement) && document.activeElement.matches('button');
    const jobStatus = cancelRequests.has(job.id) ? 'cancelling' : statuses.has(job.status) ? job.status : 'pending';
    heading.append(identity, element('span', 'badge ' + jobStatus, t('queue.status.' + jobStatus)));
    const previousAudio = new Map([...row.querySelectorAll('audio')].map(player => [player.src, player]));
    row.replaceChildren(heading);
    const phase = String(job.phase || '').toLowerCase();
    let phaseKey = Object.hasOwn(phaseKeys, phase) ? phaseKeys[phase] : null;
    if (job.status === 'failed' && phase !== 'interrupted') phaseKey = 'queue.error.render';
    else if (job.status === 'completed') phaseKey = job.kind === 'setup' ? 'queue.phase.modelReady' : 'queue.phase.audioReady';
    else if (!phaseKey && job.status === 'running') phaseKey = 'queue.phase.starting';
    showBackend(row, job.message || job.phase, phaseKey && t(phaseKey));
    if (job.status === 'running') {
      const progress = element('progress');
      progress.max = 100;
      if (Number.isFinite(job.progress)) progress.value = Math.max(0, Math.min(100, job.progress));
      progress.setAttribute('aria-label', t('queue.progress', { title }));
      row.append(progress);
    }
    if (job.status === 'queued' || job.status === 'running') {
      const cancel = cancelButton(job, title, 'queue-status');
      row.append(cancel);
      if (cancelFocused && !cancel.disabled) cancel.focus({ preventScroll: true });
    }
    const outputs = (Array.isArray(job.artifacts) ? job.artifacts : [])
      .map(artifact => buildOutput(artifact, previousAudio)).filter(Boolean);
    if (outputs.length) {
      const list = element('div', 'artifacts');
      list.append(...outputs);
      row.append(list);
    }
  }

  function renderJobs() {
    const target = byId('jobs');
    const ids = new Set(jobs.map(job => job.id));
    for (const [id, card] of cards) {
      if (!ids.has(id)) {
        card.node.remove();
        cards.delete(id);
      }
    }
    jobs.forEach((job, index) => {
      let card = cards.get(job.id);
      if (!card) {
        card = { node: element('article', 'job'), signature: '' };
        cards.set(job.id, card);
      }
      const signature = JSON.stringify([getLanguage(), job, cancelRequests.has(job.id)]);
      if (card.signature !== signature) {
        updateJob(card.node, job);
        card.signature = signature;
      }
      if (target.children[index] !== card.node) target.insertBefore(card.node, target.children[index] ?? null);
    });
    byId('empty-jobs').hidden = jobs.length > 0;
  }

  function renderSetup() {
    const target = byId('setup-engines');
    if (!catalog) {
      const message = t('queue.waitingCatalog');
      if (target.textContent !== message) target.replaceChildren(element('p', 'input-note', message));
      return;
    }
    const latestSetup = new Map();
    for (const job of jobs) {
      if (job.kind === 'setup' && !latestSetup.has(job.engine)) latestSetup.set(job.engine, job);
    }
    const signature = JSON.stringify([getLanguage(), catalog.engines, catalog.ffmpeg_available,
      [...latestSetup], [...setupRequests], [...cancelRequests]]);
    if (signature === setupSignature) return;
    setupSignature = signature;
    const previous = new Map([...target.querySelectorAll('select[data-engine]')].map(select => [select.dataset.engine, select.value]));
    const focused = target.contains(document.activeElement) ? document.activeElement.dataset.setupControl : '';
    target.replaceChildren();
    if (catalog.ffmpeg_available === false) {
      target.append(element('p', 'queue-status error', t('queue.repairAudio')));
    }
    for (const [id, name, description] of descriptions) {
      const engine = catalog.engines?.[id];
      const setupJob = latestSetup.get(id);
      const running = setupJob && active.has(setupJob.status);
      const cancelling = running && (cancelRequests.has(setupJob.id) || setupJob.status === 'cancelling');
      const settingUp = running || setupRequests.has(id);
      const section = element('section', 'engine');
      const heading = element('div', 'engine-head');
      const readiness = cancelling ? 'cancelling' : running ? setupJob.status :
        settingUp ? 'preparing' : engine?.ready ? 'completed' : 'setupNeeded';
      heading.append(element('h3', '', name),
        element('span', engine?.ready && !settingUp ? 'badge ready' : 'badge', t('queue.status.' + readiness)));
      section.append(heading, element('p', '', t(description)));
      const message = running ? setupJob.message : engine?.message;
      const phase = String(setupJob?.phase || '').toLowerCase();
      const setupStage = Object.hasOwn(phaseKeys, phase) ? phaseKeys[phase] : 'queue.phase.setup';
      if (message || running) showBackend(section, message, t(running ? setupStage : 'queue.setup.install'));
      if (!settingUp && (setupJob?.status === 'failed' || setupJob?.status === 'cancelled')) {
        const failed = setupJob.status === 'failed';
        section.append(element('p', failed ? 'form-status error' : 'input-note',
          t(failed ? 'queue.lastSetupFailed' : 'queue.lastSetupCancelled')));
        showBackend(section, setupJob.message, failed ? t('queue.error.render') : '');
      }
      const size = downloadSize(engine);
      if (size) section.append(element('p', '', t('queue.size', { size })));
      if (settingUp) {
        const progress = element('progress');
        progress.max = 100;
        if (Number.isFinite(setupJob?.progress)) progress.value = Math.max(0, Math.min(100, setupJob.progress));
        progress.setAttribute('aria-label', t('queue.setupProgress', { model: name }));
        section.append(progress);
        if (running && setupJob.status !== 'cancelling') {
          const cancel = cancelButton(setupJob, name, 'setup-status');
          cancel.dataset.setupControl = id + '-cancel';
          section.append(cancel);
        }
      }
      const devices = deviceOptions(engine);
      if (engine && engine.can_setup !== false && (!engine.ready || devices.length > 1)) {
        const controls = element('div', 'engine-controls');
        const label = element('label', '', t('queue.device'));
        const select = element('select');
        select.dataset.engine = id;
        select.dataset.setupControl = id + '-device';
        devices.forEach(([value, title]) => select.add(new Option(title, value)));
        const selected = previous.get(id) || engine.device;
        if (devices.some(([value]) => value === selected)) select.value = selected;
        const action = engine.ready ? 'queue.changeDeviceFor' : 'queue.job.setup';
        const install = element('button', 'button secondary',
          t(settingUp ? 'queue.preparingAction' : engine.ready ? 'queue.changeDevice' : 'queue.setUpModel'));
        install.type = 'button';
        install.dataset.setupControl = id + '-install';
        select.disabled = settingUp;
        const updateButton = () => { install.disabled = settingUp || (engine.ready && select.value === engine.device); };
        select.addEventListener('change', updateButton);
        updateButton();
        install.setAttribute('aria-label', t(action, { model: name }));
        install.addEventListener('click', () => void installEngine(id, select.value));
        label.append(select);
        controls.append(label, install);
        section.append(controls);
      }
      target.append(section);
    }
    if (focused) {
      const control = [...target.querySelectorAll('[data-setup-control]')]
        .find(item => item.dataset.setupControl === focused && !item.disabled);
      (control || byId('setup').querySelector('button[type="submit"]'))?.focus({ preventScroll: true });
    }
  }

  async function installEngine(id, device) {
    if (setupRequests.has(id)) return;
    setupRequests.add(id);
    renderSetup();
    showNotice('setup-status', 'queue.preparingSetup');
    try {
      await request('/engines/' + encodeURIComponent(id) + '/setup', { method: 'POST', body: { device } });
      showNotice('setup-status', null);
      await refreshAfterChange();
    } catch (error) {
      showNotice('setup-status', error);
    } finally {
      setupRequests.delete(id);
      renderSetup();
    }
  }

  function refresh() {
    clearTimeout(timer);
    if (refreshRequest) return refreshRequest;
    refreshRequest = Promise.allSettled([request('/catalog'), request('/jobs')]).then(([info, queue]) => {
      connected = info.status === 'fulfilled';
      if (connected) {
        const data = info.value;
        const engines = Array.isArray(data.engines)
          ? Object.fromEntries(data.engines.filter(engine => engine?.id).map(engine => [engine.id, engine]))
          : data.engines;
        catalog = { ...data, engines };
      }
      renderConnection();
      if (queue.status === 'fulfilled') {
        jobs = Array.isArray(queue.value.jobs) ? queue.value.jobs : [];
        for (const id of cancelRequests) {
          if (!jobs.some(job => job.id === id && active.has(job.status))) cancelRequests.delete(id);
        }
        renderJobs();
      }
      const error = !connected ? info.reason : queue.status === 'rejected' ? queue.reason : null;
      showNotice('queue-status', error);
      renderSetup();
      updateCatalog(catalog, connected);
    }).finally(() => {
      refreshRequest = undefined;
      if (activePage) timer = setTimeout(refresh, jobs.some(job => active.has(job.status)) ? 1400 : 6000);
    });
    return refreshRequest;
  }

  async function refreshAfterChange() {
    if (refreshRequest) await refreshRequest;
    return refresh();
  }

  byId('refresh').addEventListener('click', () => void refresh());
  for (const button of document.querySelectorAll('.setup-link')) {
    button.addEventListener('click', () => {
      renderSetup();
      const dialog = byId('setup');
      if (!dialog.open) dialog.showModal();
    });
  }
  window.addEventListener('pagehide', () => { activePage = false; clearTimeout(timer); });
  window.addEventListener('pageshow', event => {
    if (!event.persisted) return;
    activePage = true;
    void refresh();
  });
  return { refresh: refreshAfterChange, localize() {
    renderConnection();
    renderJobs();
    renderSetup();
    for (const [id, notice] of notices) showNotice(id, notice);
  } };
}
