const api = '/api/akustia';
const byId = id => document.getElementById(id);
const descriptions = [
  ['ace-step', 'ACE-Step', 'Generates music and sung performances.'],
  ['demucs', 'Demucs', 'Separates vocals from the backing track.'],
  ['seed-vc', 'Seed-VC', 'Uses a reference recording to change a singer’s voice.'],
];
const jobTitles = { music: 'Music', vocals: 'Vocals', replace: 'Vocal replacement' };
const statuses = {
  queued: 'Queued', running: 'Running', cancelling: 'Cancelling',
  completed: 'Ready', failed: 'Failed', cancelled: 'Cancelled',
};
const active = new Set(['queued', 'running', 'cancelling']);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function status(id, text, error = false) {
  const node = byId(id);
  if (node.textContent !== text) node.textContent = text;
  node.hidden = !text;
  node.classList.toggle('error', error);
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
    throw new Error('Could not reach Mymio. Check that it is running and try again.');
  }
  let data;
  try { data = await response.json(); } catch { /* Report an unreadable response. */ }
  if (!response.ok) {
    const detail = typeof data?.detail === 'string' ? data.detail :
      Array.isArray(data?.detail) ? data.detail.map(issue => issue.msg).filter(Boolean).join(' ') : data?.message;
    const error = new Error(detail || (response.status === 404
      ? 'Akustia is unavailable. Open it from Extensions in Mymio Live.'
      : 'Mymio could not complete that request.'));
    error.status = response.status;
    throw error;
  }
  if (!data || typeof data !== 'object') throw new Error('Mymio returned an unreadable response.');
  return data;
}

function buildOutput(artifact) {
  let url;
  try { url = new URL(artifact.url, location.href); } catch { return null; }
  if (url.origin !== location.origin || !url.pathname.startsWith(api + '/')) return null;
  const label = artifact.label || artifact.name || 'Audio';
  const output = element('div', 'artifact');
  const title = element('div');
  const download = element('a', '', 'Download');
  const player = element('audio');
  player.src = url.href;
  player.controls = true;
  player.preload = 'none';
  player.setAttribute('aria-label', 'Listen to ' + label);
  url.searchParams.set('download', 'true');
  download.href = url.href;
  download.download = artifact.name || '';
  download.setAttribute('aria-label', 'Download ' + label);
  title.append(element('strong', '', label), download);
  output.append(title, player);
  return output;
}

function deviceOptions(engine) {
  const devices = Array.isArray(engine?.devices) && engine.devices.length ? engine.devices : ['auto'];
  const labels = {
    auto: 'Automatic', cpu: 'CPU', cuda: 'NVIDIA GPU', vulkan: 'Vulkan GPU', metal: 'Apple GPU', mps: 'Apple GPU',
  };
  return devices.map(device => {
    if (typeof device === 'string') return [device, labels[device] || device];
    const value = device?.id || device?.value;
    return [value, device?.label || labels[value] || value];
  }).filter(([value]) => value);
}

export function attachQueue(updateCatalog) {
  const cards = new Map();
  const setupRequests = new Set();
  const cancelRequests = new Set();
  let jobs = [];
  let catalog;
  let timer;
  let refreshRequest;
  let setupSignature;
  let activePage = true;

  function cancelButton(job, title, statusId) {
    const cancel = element('button', 'text-button', cancelRequests.has(job.id) ? 'Cancelling…' : 'Cancel');
    cancel.type = 'button';
    cancel.disabled = cancelRequests.has(job.id);
    cancel.setAttribute('aria-label', 'Cancel ' + title);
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
        status(statusId, error.message, true);
      }
    });
    return cancel;
  }

  function updateJob(row, job) {
    const engine = catalog?.engines?.[job.engine]?.label || job.engine;
    const title = job.kind === 'setup' ? 'Set up ' + (engine || 'model') : (jobTitles[job.kind] || 'Render');
    const created = typeof job.created_at === 'number' && job.created_at < 1e12 ? job.created_at * 1000 : job.created_at;
    const when = new Date(created);
    const heading = element('div', 'job-heading');
    const identity = element('div');
    identity.append(element('h3', '', title));
    if (created != null && Number.isFinite(when.getTime())) {
      const label = when.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' });
      const time = element('time', '', label);
      time.dateTime = when.toISOString();
      identity.append(time);
    }
    const cancelFocused = row.contains(document.activeElement) && document.activeElement.matches('button');
    const jobStatus = cancelRequests.has(job.id) ? 'cancelling' : Object.hasOwn(statuses, job.status) ? job.status : '';
    heading.append(identity, element('span', 'badge ' + jobStatus, statuses[jobStatus] || 'Pending'));
    row.replaceChildren(heading);
    if (job.message || job.phase) row.append(element('p', '', job.message || job.phase));
    if (job.status === 'running') {
      const progress = element('progress');
      progress.max = 100;
      if (Number.isFinite(job.progress)) progress.value = Math.max(0, Math.min(100, job.progress));
      progress.setAttribute('aria-label', title + ' progress');
      row.append(progress);
    }
    if (job.status === 'queued' || job.status === 'running') {
      const cancel = cancelButton(job, title, 'queue-status');
      row.append(cancel);
      if (cancelFocused && !cancel.disabled) cancel.focus({ preventScroll: true });
    }
    const outputs = (Array.isArray(job.artifacts) ? job.artifacts : []).map(buildOutput).filter(Boolean);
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
      const signature = JSON.stringify([job, cancelRequests.has(job.id)]);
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
      if (!target.childElementCount) target.append(element('p', 'input-note', 'Model status will appear when Mymio connects.'));
      return;
    }
    const latestSetup = new Map();
    for (const job of jobs) {
      if (job.kind === 'setup' && !latestSetup.has(job.engine)) latestSetup.set(job.engine, job);
    }
    const signature = JSON.stringify([catalog.engines, catalog.ffmpeg_available,
      [...latestSetup], [...setupRequests], [...cancelRequests]]);
    if (signature === setupSignature) return;
    setupSignature = signature;
    const previous = new Map([...target.querySelectorAll('select[data-engine]')].map(select => [select.dataset.engine, select.value]));
    const focused = target.contains(document.activeElement) ? document.activeElement.dataset.setupControl : '';
    target.replaceChildren();
    if (catalog.ffmpeg_available === false) {
      target.append(element('p', 'queue-status error', 'Mymio’s audio tools need repair. Use the setup or repair action in the Mymio launcher.'));
    }
    for (const [id, name, description] of descriptions) {
      const engine = catalog.engines?.[id];
      const setupJob = latestSetup.get(id);
      const running = setupJob && active.has(setupJob.status);
      const cancelling = running && (cancelRequests.has(setupJob.id) || setupJob.status === 'cancelling');
      const settingUp = running || setupRequests.has(id);
      const section = element('section', 'engine');
      const heading = element('div', 'engine-head');
      const readiness = cancelling ? 'Cancelling' : running ? statuses[setupJob.status] :
        settingUp ? 'Preparing' : engine?.ready ? 'Ready' : 'Setup needed';
      heading.append(element('h3', '', engine?.label || name), element('span', engine?.ready && !settingUp ? 'badge ready' : 'badge', readiness));
      section.append(heading, element('p', '', description));
      const message = running ? setupJob.message : engine?.message;
      if (message) section.append(element('p', '', message));
      if (!settingUp && (setupJob?.status === 'failed' || setupJob?.status === 'cancelled')) {
        const result = setupJob.status === 'failed' ? 'Last setup failed.' : 'Last setup was cancelled.';
        const detail = [result, setupJob.message].filter(Boolean).join(' ');
        section.append(element('p', setupJob.status === 'failed' ? 'form-status error' : 'input-note', detail));
      }
      if (engine?.download_size_label) section.append(element('p', '', 'Download size ' + engine.download_size_label));
      else if (!engine?.model_ready && engine?.download_gb > 0) {
        const size = engine.download_gb >= 1 ? engine.download_gb + ' GB' : Math.round(engine.download_gb * 1024) + ' MB';
        section.append(element('p', '', 'Model files about ' + size));
      }
      if (settingUp) {
        const progress = element('progress');
        progress.max = 100;
        if (Number.isFinite(setupJob?.progress)) progress.value = Math.max(0, Math.min(100, setupJob.progress));
        progress.setAttribute('aria-label', (engine?.label || name) + ' setup progress');
        section.append(progress);
        if (running && setupJob.status !== 'cancelling') {
          const cancel = cancelButton(setupJob, 'setup for ' + (engine?.label || name), 'setup-status');
          cancel.dataset.setupControl = id + '-cancel';
          section.append(cancel);
        }
      }
      const devices = deviceOptions(engine);
      if (engine && engine.can_setup !== false && (!engine.ready || devices.length > 1)) {
        const controls = element('div', 'engine-controls');
        const label = element('label', '', 'Device');
        const select = element('select');
        select.dataset.engine = id;
        select.dataset.setupControl = id + '-device';
        devices.forEach(([value, title]) => select.add(new Option(title, value)));
        const selected = previous.get(id) || engine.device;
        if (devices.some(([value]) => value === selected)) select.value = selected;
        const action = engine.ready ? 'Change device for ' : 'Set up ';
        const install = element('button', 'button secondary', settingUp ? 'Preparing…' : engine.ready ? 'Change device' : 'Set up model');
        install.type = 'button';
        install.dataset.setupControl = id + '-install';
        select.disabled = settingUp;
        const updateButton = () => { install.disabled = settingUp || (engine.ready && select.value === engine.device); };
        select.addEventListener('change', updateButton);
        updateButton();
        install.setAttribute('aria-label', action + (engine.label || name));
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
    status('setup-status', 'Preparing model setup…');
    try {
      await request('/engines/' + encodeURIComponent(id) + '/setup', { method: 'POST', body: { device } });
      status('setup-status', '');
      await refreshAfterChange();
    } catch (error) {
      status('setup-status', error.message, true);
    } finally {
      setupRequests.delete(id);
      renderSetup();
    }
  }

  function refresh() {
    clearTimeout(timer);
    if (refreshRequest) return refreshRequest;
    refreshRequest = Promise.allSettled([request('/catalog'), request('/jobs')]).then(([info, queue]) => {
      const connected = info.status === 'fulfilled';
      if (connected) {
        const data = info.value;
        const engines = Array.isArray(data.engines)
          ? Object.fromEntries(data.engines.filter(engine => engine?.id).map(engine => [engine.id, engine]))
          : data.engines;
        catalog = { ...data, engines };
      }
      const connection = byId('connection');
      const message = connected ? 'Connected to Mymio' : 'Mymio unavailable';
      if (connection.textContent !== message) connection.textContent = message;
      connection.className = connected ? 'connection online' : 'connection offline';
      if (queue.status === 'fulfilled') {
        jobs = Array.isArray(queue.value.jobs) ? queue.value.jobs : [];
        for (const id of cancelRequests) {
          if (!jobs.some(job => job.id === id && active.has(job.status))) cancelRequests.delete(id);
        }
        renderJobs();
      }
      const error = !connected ? info.reason : queue.status === 'rejected' ? queue.reason : null;
      status('queue-status', error?.message || '', Boolean(error));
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
  return { refresh: refreshAfterChange };
}
