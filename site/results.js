import { getLanguage, t } from './locale.js';
import { canRecover, queueRecovery, recoveryHelp, recoveryModes, recoveryPending } from './recovery.js';
import { remixSources } from './mix-controls.js';
import { savedGuidePitch } from './pre-swap-pitch.js';
import { renderVersionRecipe, versionRecipe } from './version-recipe.js';
import { musicDraftFromRender } from './music-drafts.js';
import { vocalDraftFromRender } from './vocal-drafts.js';
import { canEditMusicTransform } from './music-transform.js';
import { vocalMaskRevision } from './vocal-masks.js';
import { isVocalStemArtifact, MASTERING_ENGINE, masteringPresets } from './workflows.js';

const api = '/api/akustia';
const get = id => document.getElementById('results-' + id);
const clamp = (number, max) => Math.min(Math.max(number, 0), max);
const trackPriority = ['mix.wav', 'pitch-adjusted.wav', 'vocals.wav', 'backing.wav', 'quick-video.mp4'];
const stageOrder = ['original-vocals.wav', 'vocal-stage-input.wav', 'vocal-stage-echo.wav', 'vocal-stage-high-pass.wav',
  'vocal-stage-dereverb.wav', 'vocal-stage-denoise.wav', 'vocal-stage-low-pass.wav',
  'vocal-stage-restoration.wav', 'vocal-stage-auto-gain.flac', 'vocal-stage-gain-rider.flac',
  'vocal-stage-dynamics.flac', 'vocal-stage-pre-swap-pitch.flac', 'vocal-stage-converted.flac'];
const stageRank = name => stageOrder.includes(name) ? stageOrder.indexOf(name) : stageOrder.length;
const singer = /^(singer-\d{2}|singers-shared)\.wav$/;
const mediaStage = /^(vocal-stage-|original-vocals\.wav|guide\.wav|dry-vocals\.wav|mix-pitched-vocals\.wav|mashup-guide\.wav|repaint-original\.wav|(?:prepared|pitched|converted)-)/;
const active = new Set(['queued', 'running', 'cancelling']);
const outputKind = job => job?.kind === 'video' ? 'video' : 'audio';
const showPreviewOnCompletion = job => (job?.kind === 'split' && (job.assignment?.prepare_only || job.assignment?.vocal_masks))
  || (job?.kind === 'video' && (job.assignment?.video_options?.trim_only || job.assignment?.video_options?.edit_only));

export const safeFileName = value => value.replace(/[<>:"/\\|?*\u0000-\u001f]/g, '-').replace(/[.\s]+$/, '').trim();

export function videoDownloadName(job, sourceName, versionLabel) {
  const explicitName = safeFileName((job.version_name || '').replace(/\.mp4$/i, ''));
  if (explicitName) return explicitName.slice(0, 110).trimEnd() + '.mp4';
  const source = safeFileName((sourceName || '').replace(/\.(?:wav|flac|mp3|m4a|aac|ogg|opus|aiff?|mp4)$/i, ''));
  const version = safeFileName(versionLabel || t('video.title'));
  const name = [...new Set([source, version].filter(Boolean))].join(' - ') || 'Akustia';
  const reference = job.id ? ' - ' + safeFileName(job.id).slice(-8) : '';
  return name.slice(0, 110 - reference.length).trimEnd() + reference + '.mp4';
}

export function versionTime(job) {
  const raw = job.created_at;
  const value = new Date(typeof raw === 'number' && raw < 1e12 ? raw * 1000 : raw);
  return raw != null && Number.isFinite(value.getTime()) ? value : null;
}

export function latestVersion(jobs, media) {
  return jobs.filter(job => job.status === 'completed' && job.kind !== 'lyric-timing' && job.artifacts?.length &&
    (!media || outputKind(job) === media))
    .sort((a, b) => (versionTime(b)?.getTime() || 0) - (versionTime(a)?.getTime() || 0))
    .at(0);
}

export function videoBranchRoot(job, jobsById) {
  const visited = new Set();
  while (job?.kind === 'video') {
    if (visited.has(job.id)) return job.id;
    visited.add(job.id);
    const parentId = job.parent_job_id;
    const parent = jobsById.get(parentId);
    if (parent?.kind === 'video') {
      job = parent;
    } else {
      const options = job.assignment?.video_options;
      return !parent && parentId && (options?.trim_only || options?.crop_only || options?.edit_only || job.recovery_action)
        ? parentId : job.id;
    }
  }
  return job?.id;
}

export function resultBranch(jobs, job) {
  if (job?.kind !== 'video') return jobs.filter(item => item.kind !== 'video');
  const known = new Map(jobs.map(item => [item.id, item]));
  const root = videoBranchRoot(job, known);
  return jobs.filter(item => item.kind === 'video' && videoBranchRoot(item, known) === root);
}

const processingKinds = new Set(['pitch', 'split', 'audio-import', 'lyric-timing', 'setup']);
const creativeKinds = new Set(['cover', 'mashup', 'repaint', 'vocal2bgm']);

function audioDescendants(jobs, selected, byId) {
  if (!selected) return jobs;
  return jobs.filter(item => {
    const seen = new Set();
    for (let node = item; node && !seen.has(node.id); node = byId.get(node.parent_job_id)) {
      if (node.id === selected.id) return true;
      // A new transformation creates its own output branch. Its retries stay with that branch.
      if (creativeKinds.has(node.kind) && !node.recovery_action) return false;
      seen.add(node.id);
    }
    return false;
  });
}

function audioAncestors(selected, byId) {
  const lineage = [];
  const seen = new Set([selected?.id]);
  for (let node = byId.get(selected?.parent_job_id); node && !seen.has(node.id); node = byId.get(node.parent_job_id)) {
    lineage.push(node);
    seen.add(node.id);
  }
  return lineage;
}

function deliverable(job) {
  if (!job || processingKinds.has(job.kind)) return null;
  if (job.kind === 'video') return 'video';
  const names = new Set((job.artifacts || []).map(artifact => artifact.name));
  if (job.assignment?.instrumental && names.has('mix.wav')) return 'backing';
  if (names.has('mix.wav') || job.dry_artifact?.name === 'mix.wav') return 'mix';
  if (names.has('vocals.wav')) return 'vocals';
  if (names.has('backing.wav')) return 'backing';
  return names.size ? 'audio' : null;
}

export function preferredResult(jobs, reference) {
  const branch = reference?.kind === 'video' ? jobs :
    audioDescendants(jobs, reference, new Map(jobs.map(job => [job.id, job])));
  const type = deliverable(reference);
  const same = type && latestVersion(branch.filter(job => deliverable(job) === type));
  return same || latestVersion(branch.filter(job => deliverable(job))) ||
    latestVersion(jobs.filter(job => deliverable(job))) || latestVersion(branch) || latestVersion(jobs);
}

export function latestForSelection(jobs, selected, omitSelected = false) {
  const candidates = resultBranch(jobs, selected).filter(job => !omitSelected || job.id !== selected?.id);
  if (selected?.kind === 'video') return latestVersion(candidates, 'video');
  const byId = new Map(jobs.map(job => [job.id, job]));
  const branch = audioDescendants(candidates, selected, byId);
  if (processingKinds.has(selected?.kind)) {
    return latestVersion(branch.filter(job => job.kind === selected.kind), 'audio');
  }
  const type = deliverable(selected);
  const matches = job => type ? deliverable(job) === type : Boolean(deliverable(job));
  const latest = latestVersion(branch.filter(matches), 'audio');
  if (latest || !omitSelected) return latest;
  const ancestors = audioAncestors(selected, byId);
  return ancestors.find(job => matches(job) && latestVersion([job], 'audio')) ||
    (!type ? ancestors.find(job => latestVersion([job], 'audio')) : undefined);
}

function mediaFor(job) {
  const artifacts = job.artifacts || [];
  const dry = job.dry_artifact;
  const candidates = dry && !artifacts.some(item => item.name === dry.name) ? [dry, ...artifacts] : artifacts;
  return candidates.flatMap(artifact => {
    if (typeof artifact.name !== 'string' || !/\.(wav|flac|mp3|mp4)$/i.test(artifact.name)) return [];
    if (typeof artifact.url !== 'string') return [];
    let url;
    try { url = new URL(artifact.url, location.href); } catch { return []; }
    if (url.origin !== location.origin || !url.pathname.startsWith(api + '/')) return [];
    const preview = artifact === dry;
    if (preview) url.searchParams.set('preview', 'dry');
    return [{ ...artifact, url: url.href, key: job.id + '/' + artifact.name + (preview ? '#dry' : ''), job, preview }];
  });
}

const handoffLabels = {
  'quick-video': 'video.title',
  'edit-lyrics': 'resultsWorkspace.editLyrics',
  polish: 'mix.mastering',
  repaint: 'transform.repaint',
  cover: 'transform.cover',
  mashup: 'transform.mashup',
  vocal2bgm: 'transform.vocal2bgm',
  'style-reference': 'resultsWorkspace.styleReference',
  split: 'split.title',
  prepare: 'split.prepareLater',
  replace: 'replaceHeading',
  guide: 'resultsWorkspace.useAsVocalGuide',
  replacement: 'resultsWorkspace.useAsReplacement',
  pitch: 'pitch.title',
};

export function resultAudioSource(track, label = track?.name) {
  const job = track?.job;
  const name = track?.name;
  if (job?.status !== 'completed' || job.kind === 'lyric-timing' || track.preview ||
      !/^[\w.-]+\.(?:wav|flac|mp3)$/i.test(name || '') ||
      !job.artifacts?.some(artifact => artifact.name === name)) return null;
  const available = new Set(job.artifacts.map(artifact => artifact.name));
  const assignment = job.assignment || {};
  const generated = job.render_details?.source || {};
  const receipt = assignment.conditioning_receipt || {};
  const instrumental = assignment.instrumental === true || generated.instrumental === true;
  const published = job.artifacts.find(artifact => artifact.name === name);
  const isVocal = asset => asset.role ? asset.role.endsWith('vocal') : isVocalStemArtifact(asset.name);
  const vocal = isVocal(published);
  const backing = (published.role ? published.role === 'backing' : /^(?:unmastered-)?backing\.wav$/.test(name)) ||
    (instrumental && /^(?:unmastered-)?mix\.wav$/.test(name));
  const role = vocal ? 'vocal' : backing ? 'backing' : 'mix';
  const hasVocals = vocal || (role === 'mix' && job.artifacts.some(isVocal));
  const hasTiming = available.has('lyrics-timing.json') &&
    name === (job.lyric_export?.target || 'mix.wav');
  const hasReusableStems = name === 'mix.wav' && ['vocals.wav', 'backing.wav'].every(stem => available.has(stem)) &&
    job.mastering_result?.status !== 'completed' && (published.role ? job.stems_reconstruct_mix === true :
      job.stems_reconstruct_mix !== false);
  const sampledDuration = track.audio_format?.frames / track.audio_format?.sample_rate;
  return {
    jobId: job.id, name, label, duration: Number.isFinite(sampledDuration) && sampledDuration > 0 ? sampledDuration : track.duration,
    jobKind: job.kind, role, hasVocals: Boolean(hasVocals),
    hasTiming, hasReusableStems,
    lyrics: role === 'backing' ? '' : receipt.lyrics || assignment.lyrics || generated.lyrics ||
      job.transform_details?.generated_lyrics || '',
    language: receipt.metadata?.language || assignment.language || generated.language ||
      job.transform_details?.vocal_language,
  };
}

export function audioHandoffActions(source, catalog) {
  if (!source || !catalog) return [];
  const { role } = source;
  const actions = [];
  if (catalog.quick_video && catalog.ffmpeg_available) {
    actions.push('quick-video');
    if (source.hasTiming && catalog.lrc_available) actions.push('edit-lyrics');
  }
  if (catalog.mastering_available && catalog.ffmpeg_available && catalog.engines?.[MASTERING_ENGINE] &&
      /^(?:unmastered-)?(?:mix|backing)\.wav$/.test(source.name)) actions.push('polish');
  if (catalog.remix_available) {
    if (role === 'vocal') actions.push('vocal2bgm');
    else {
      actions.push('repaint', 'cover', 'mashup');
      if (role === 'mix') actions.push('vocal2bgm');
    }
  }
  if (catalog.conditioning_available) actions.push('style-reference');
  if (catalog.linked_audio_results) {
    if (role === 'mix') actions.push('split', 'replace');
    if (role === 'vocal') actions.push('guide', 'replacement', 'split');
    if (catalog.vocal_masks && source.jobKind !== 'split' && (role === 'mix' || role === 'vocal')) actions.push('prepare');
  }
  if (role === 'vocal' && catalog.engines?.['vocal-pitch']) actions.push('pitch');
  return actions;
}

export function lyricResultSource(job, label) {
  if (job?.kind !== 'lyric-timing' || job.status !== 'completed' ||
      !job.artifacts?.some(item => item.name === 'lyrics-timing.json')) return null;
  const { source_job: jobId, target: name, upload_id: uploadId, lyrics, language } = job.assignment || {};
  if (Boolean(jobId) === Boolean(uploadId) || (jobId && !name)) return null;
  return {
    ...(jobId ? { jobId, name, hasVocals: isVocalStemArtifact(name) } : { uploadId }),
    timingJobId: job.id, hasTiming: true, lyricFocus: true, label, lyrics, language,
  };
}

function node(tag, label, className) {
  const item = document.createElement(tag);
  if (label) item.textContent = label;
  if (className) item.className = className;
  return item;
}

function button(label, handler, className = 'button secondary') {
  const item = node('button', label, className);
  item.type = 'button';
  item.addEventListener('click', handler);
  return item;
}

export function bindResults(options) {
  const { getJobs, getCatalog, jobTitle, versionName, versionChange, artifactLabel, renderLog, openQuickVideo,
    openPitch, assignSingers, openRemix, openPreSwapRetake, openRerun, request, refreshJobs, localizeRequestError,
    phaseLabel, failureInfo, sourceLabel, reuseMusicSettings, reuseVocalSettings, openAudioWorkflow, openMasteringSetup, openFinishedVideoCrop,
    openVocalMasks, openFinishedVideoTrim, openFinishedVideoEdit } = options;
  const dialog = get('dialog');
  const audio = get('audio');
  const video = get('video');
  const canvas = get('waveform');
  const seek = get('seek');
  const play = get('play');
  const startField = get('start');
  const endField = get('end');
  const repeat = get('loop');
  const context = canvas.getContext('2d');
  const waveformCache = new Map();
  const renameForm = get('name-form');
  const renameField = get('name');
  const renameSubmit = renameForm.querySelector('[type=submit]');
  const viewTabs = [...dialog.querySelectorAll('[data-results-view]')];
  const compare = get('compare');
  const polishNotice = node('div', '', 'results-job-state');
  const polishTitle = node('p');
  const polishProgress = node('div', '', 'results-job-progress');
  const polishMeter = node('progress');
  const polishPercent = node('span');
  const polishActions = node('div', '', 'results-actions');
  const polishMessage = node('p', '', 'input-note');
  polishTitle.setAttribute('role', 'status');
  polishMessage.setAttribute('role', 'status');
  polishNotice.hidden = true;
  polishNotice.style.marginBlockEnd = '14px';
  polishMeter.max = 100;
  polishProgress.append(polishMeter, polishPercent);
  polishNotice.append(polishTitle, polishProgress, polishActions, polishMessage);
  get('body').before(polishNotice);
  let history = [];
  let historyRequest = 0;
  let recoveryBusy = false;
  let polishBusy;
  let polishError;
  let polishNoticeState;
  let waveformRequest;
  let waveform;
  let rootId;
  let openedId;
  let selected;
  let previousTrack;
  let preferredTrack;
  let view = 'details';
  let awaitPreview = false;
  let stageTracksOpen = false;
  let historyState;
  let trackListState;
  let trackActionsState;
  let songActionsState;
  let recoveryState;
  let jobLogState;
  let recipeState;
  let recipeJobId;
  let signature;
  let duration = 0;
  let position = 0;
  let ready = false;
  let playing = false;
  let loopStart = 0;
  let loopEnd = null;
  let drag;
  let animation;

  function family() {
    const jobs = new Map(history.map(job => [job.id, job]));
    for (const job of getJobs()) {
      if (job.id !== rootId && job.song_job_id !== rootId) continue;
      const cached = jobs.get(job.id);
      if (!cached || (job.updated_at || '') >= (cached.updated_at || '')) {
        jobs.set(job.id, !job.render_details && cached?.render_details
          ? { ...job, render_details: cached.render_details } : job);
      }
    }
    return [...jobs.values()].sort((a, b) =>
      Number(b.id === rootId) - Number(a.id === rootId)
      || (versionTime(a)?.getTime() || 0) - (versionTime(b)?.getTime() || 0));
  }

  async function loadHistory(latestFrom) {
    const sequence = ++historyRequest;
    const root = rootId;
    const initialVersion = openedId;
    try {
      const payload = await request('/jobs/' + encodeURIComponent(root) + '/versions');
      if (!dialog.open || root !== rootId || sequence !== historyRequest) return;
      if (Array.isArray(payload.jobs)) history = payload.jobs;
      get('history-error').hidden = true;
      if (latestFrom && openedId === initialVersion) {
        const versions = family();
        openedId = latestForSelection(versions, versions.find(job => job.id === latestFrom))?.id || openedId;
      }
      update();
    } catch (error) {
      if (!dialog.open || root !== rootId || sequence !== historyRequest) return;
      const notice = get('history-error');
      notice.textContent = t('results.historyError');
      notice.hidden = false;
    }
  }

  function chooseView(next, focus = false) {
    const tab = get('tab-' + next);
    if (tab.hidden) return;
    if (view === 'listen' && next !== 'listen') pause();
    if (view !== next) dialog.scrollTop = 0;
    view = next;
    for (const item of viewTabs) {
      const isActive = item === tab;
      item.tabIndex = isActive ? 0 : -1;
      item.setAttribute('aria-selected', String(isActive));
      document.getElementById(item.getAttribute('aria-controls')).hidden = !isActive;
    }
    if (focus) tab.focus({ preventScroll: true });
  }

  for (const tab of viewTabs) {
    tab.addEventListener('click', () => chooseView(tab.dataset.resultsView));
    tab.addEventListener('keydown', event => {
      const available = viewTabs.filter(item => !item.hidden);
      const index = available.indexOf(tab);
      const target = ({
        ArrowLeft: available[(index + available.length - 1) % available.length],
        ArrowRight: available[(index + 1) % available.length],
        Home: available[0], End: available.at(-1),
      })[event.key];
      if (!target) return;
      event.preventDefault();
      chooseView(target.dataset.resultsView, true);
    });
  }

  function pickVersion(id, { track, focus = false } = {}) {
    const job = family().find(item => item.id === id);
    if (!job) return;
    if (openedId === id) {
      if (track) showTrack(mediaFor(job).find(item => item.name === track));
      chooseView(mediaFor(job).length ? 'listen' : 'details', focus);
      return;
    }
    openedId = id;
    awaitPreview = showPreviewOnCompletion(job) && active.has(job.status);
    preferredTrack = track;
    renameForm.hidden = true;
    get('recovery-message').hidden = true;
    signature = undefined;
    update();
    chooseView(mediaFor(job).length ? 'listen' : 'details', focus);
  }

  function paintHistory(jobs) {
    const tree = get('tree');
    const current = jobs.find(job => job.id === openedId);
    const versions = resultBranch(jobs, current);
    const latest = latestForSelection(jobs, current);
    const branchIds = new Set(versions.map(job => job.id));
    const known = new Map(jobs.map(job => [job.id, job]));
    const branchRoot = current?.kind === 'video' ? videoBranchRoot(current, known) : rootId;
    const displayRoot = branchIds.has(branchRoot) ? branchRoot : versions[0]?.id;
    const work = versions.filter(job => job.id !== displayRoot && processingKinds.has(job.kind));
    const workIds = new Set(work.map(job => job.id));
    const displayIds = new Set(versions.filter(job => !workIds.has(job.id)).map(job => job.id));
    const latestButton = get('latest');
    latestButton.hidden = !latest || latest.id === openedId;
    const byId = new Map(jobs.map(job => [job.id, job]));
    const next = JSON.stringify([getLanguage(), openedId, latest?.id, rootId, jobs.map(job =>
      [job.id, job.parent_job_id, job.status, versionName(job, byId.get(job.parent_job_id))])]);
    if (historyState === next) return;
    historyState = next;
    const focused = tree.contains(document.activeElement) ? document.activeElement.dataset.version : null;
    const children = new Map([[null, []]]);
    for (const job of versions.filter(item => !workIds.has(item.id))) {
      let parent = job.parent_job_id;
      const visited = new Set([job.id]);
      while (parent && workIds.has(parent) && !visited.has(parent)) {
        visited.add(parent);
        parent = byId.get(parent)?.parent_job_id;
      }
      parent = job.id === displayRoot ? null : displayIds.has(parent) && !visited.has(parent) ? parent : displayRoot;
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent).push(job);
    }
    function branch(parent, depth = 0) {
      const list = node('ul', '', 'results-branches');
      for (const job of children.get(parent) || []) {
        const row = node('li');
        const control = button('', () => pickVersion(job.id, { focus: true }), 'results-version-button');
        const source = byId.get(job.parent_job_id);
        control.dataset.version = job.id;
        if (openedId === job.id) control.setAttribute('aria-current', 'true');
        control.style.setProperty('--version-depth', String(Math.min(depth, 4)));
        control.append(node('strong', versionName(job, source)));
        const badges = node('span', '', 'results-version-badges');
        if (job.id === displayRoot) badges.append(node('span', t('results.original')));
        badges.append(node('span', t(latest?.id === job.id ? 'results.latestCompleted' : 'queue.status.' + job.status),
          'badge ' + job.status));
        control.append(badges);
        row.append(control);
        if (children.has(job.id)) row.append(branch(job.id, depth + 1));
        list.append(row);
      }
      return list;
    }
    const otherVideos = new Map();
    for (const item of jobs) {
      if (item.kind !== 'video' || branchIds.has(item.id) || item.status !== 'completed') continue;
      const id = videoBranchRoot(item, known);
      const previous = otherVideos.get(id);
      if (!previous || versionTime(previous) < versionTime(item)) otherVideos.set(id, item);
    }
    tree.replaceChildren(branch(null));
    if (work.length) {
      const group = node('details', '', 'results-related-videos');
      group.open = workIds.has(openedId);
      group.append(node('summary', t('queueUx.processingVersions')));
      for (const item of work) {
        const control = button(
          versionName(item, byId.get(item.parent_job_id)), () => pickVersion(item.id, { focus: true }), 'results-version-button');
        control.dataset.version = item.id;
        if (item.id === openedId) control.setAttribute('aria-current', 'true');
        control.append(node('span', t('queue.status.' + item.status), 'badge ' + item.status));
        group.append(control);
      }
      tree.append(group);
    }
    if (otherVideos.size || current?.kind === 'video' && byId.get(rootId)?.kind !== 'video' && byId.has(rootId)) {
      const extra = node('section', '', 'results-related-videos');
      if (current?.kind === 'video' && byId.get(rootId)?.kind !== 'video' && byId.has(rootId)) {
        extra.append(button(t('resultsWorkspace.openSourceAudio'), () => pickVersion(rootId, { focus: true }), 'text-button'));
      }
      if (otherVideos.size) {
        extra.append(node('h4', t('resultsWorkspace.relatedVideos')));
        for (const item of otherVideos.values()) {
          const control = button(versionName(item, byId.get(item.parent_job_id)),
            () => pickVersion(item.id, { focus: true }), 'results-version-button');
          control.dataset.version = item.id;
          extra.append(control);
        }
      }
      tree.append(extra);
    }
    if (focused) [...tree.querySelectorAll('button')]
      .find(item => item.dataset.version === focused)?.focus({ preventScroll: true });
  }

  get('latest').addEventListener('click', () => {
    const versions = family();
    const current = versions.find(job => job.id === openedId);
    const latest = latestForSelection(versions, current);
    if (latest) pickVersion(latest.id, { focus: true });
  });
  get('last-playable').addEventListener('click', () => {
    const versions = family();
    const current = versions.find(job => job.id === openedId);
    const latest = latestForSelection(versions, current, true);
    if (latest) pickVersion(latest.id, { focus: true });
  });
  get('listen-ready').addEventListener('click', () => chooseView('listen', true));
  compare.addEventListener('click', () => {
    if (!previousTrack) return;
    if (openedId === previousTrack.job.id) showTrack(previousTrack);
    else pickVersion(previousTrack.job.id, { track: previousTrack.name });
  });
  get('rename').addEventListener('click', () => {
    const jobs = family();
    const job = jobs.find(item => item.id === openedId);
    if (!job || renameSubmit.disabled) return;
    renameField.value = job.version_name || '';
    renameField.placeholder = versionName({ ...job, version_name: '' }, jobs.find(item => item.id === job.parent_job_id));
    get('name-error').hidden = true;
    renameForm.hidden = false;
    renameField.focus();
  });
  get('cancel-rename').addEventListener('click', () => {
    renameForm.hidden = true;
    get('rename').focus();
  });
  renameForm.addEventListener('submit', async event => {
    event.preventDefault();
    const id = openedId;
    renameSubmit.disabled = true;
    get('name-error').hidden = true;
    try {
      const value = await request('/jobs/' + encodeURIComponent(id) + '/version-name', {
        method: 'PATCH', body: { name: renameField.value.trim() },
      });
      history = history.map(job => job.id === id ? { ...job, version_name: value.version_name } : job);
      if (id === openedId) {
        renameForm.hidden = true;
        get('rename').focus();
      }
      await refreshJobs();
      await loadHistory();
    } catch (error) {
      if (id === openedId) {
        get('name-error').textContent = localizeRequestError(error);
        get('name-error').hidden = false;
      }
    } finally {
      renameSubmit.disabled = false;
    }
  });

  function formatTime(value) {
    const seconds = Math.floor(Math.max(0, value));
    return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
  }

  function draw() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!context || !width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    const pixels = [Math.round(width * ratio), Math.round(height * ratio)];
    if (canvas.width !== pixels[0] || canvas.height !== pixels[1]) [canvas.width, canvas.height] = pixels;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const styles = getComputedStyle(canvas);
    const accent = styles.getPropertyValue('--accent');
    const scale = width / (duration || 1);
    const from = drag?.active ? Math.min(drag.from, drag.to) : loopStart;
    const to = drag?.active ? Math.max(drag.from, drag.to) : loopEnd;
    if (to !== null && to > from) {
      context.fillStyle = accent;
      context.globalAlpha = 0.18;
      context.fillRect(from * scale, 0, (to - from) * scale, height);
      context.globalAlpha = 1;
    }
    context.strokeStyle = styles.getPropertyValue('--muted');
    context.beginPath();
    const middle = height / 2;
    if (waveform?.peaks?.length) {
      waveform.peaks.forEach(([low, high], index, peaks) => {
        const x = ((index + 0.5) / peaks.length) * waveform.duration * scale;
        context.moveTo(x, middle - Math.min(1, high) * middle * 0.92);
        context.lineTo(x, middle - Math.max(-1, low) * middle * 0.92);
      });
    } else {
      context.moveTo(0, middle);
      context.lineTo(width, middle);
    }
    context.stroke();
    context.fillStyle = accent;
    context.fillRect(Math.min(width - 2, position * scale), 0, 2, height);
  }

  function updateClock() {
    seek.max = String(duration);
    seek.value = String(position);
    seek.setAttribute('aria-valuetext', formatTime(position) + ' / ' + formatTime(duration));
    get('clock').textContent = formatTime(position) + ' / ' + formatTime(duration);
    draw();
  }

  function updateControls() {
    const unavailable = !ready || !duration;
    play.disabled = unavailable;
    play.textContent = t(playing ? 'results.pause' : 'results.play');
    seek.disabled = startField.disabled = endField.disabled = repeat.disabled = unavailable;
    get('clear-loop').disabled = unavailable || !repeat.checked && loopEnd === null;
    seek.setAttribute('aria-label', t('results.position'));
    startField.max = endField.max = String(duration);
  }

  function selection(from, to) {
    loopStart = clamp(from, duration);
    loopEnd = clamp(to, duration);
    startField.value = String(Math.round(loopStart * 1000) / 1000);
    endField.value = String(Math.round(loopEnd * 1000) / 1000);
    draw();
    updateControls();
  }

  function bounds() {
    const length = audio.duration;
    if (!repeat.checked || !Number.isFinite(length)) return null;
    const end = Math.min(loopEnd ?? length, length);
    return end - loopStart >= 0.05 ? [loopStart, end] : null;
  }

  function go(time) {
    position = clamp(time, duration);
    if (ready) audio.currentTime = clamp(position, audio.duration);
    updateClock();
  }

  function advance() {
    if (!playing || !ready || audio.paused) return;
    const loop = bounds();
    if (loop && audio.currentTime >= loop[1]) audio.currentTime = loop[0];
    position = audio.currentTime;
    updateClock();
    animation = requestAnimationFrame(advance);
  }

  function pause() {
    playing = false;
    cancelAnimationFrame(animation);
    audio.pause();
    video.pause();
    updateControls();
  }

  function resume() {
    const loop = bounds();
    if (loop && (audio.currentTime < loop[0] || audio.currentTime >= loop[1])) go(loop[0]);
    else if (audio.currentTime >= audio.duration) go(0);
    playing = true;
    updateControls();
    const key = selected?.key;
    audio.play().catch(error => {
      if (error.name !== 'AbortError' && selected?.key === key && playing) {
        pause();
        get('play-error').textContent = t('results.playError');
      }
    });
  }

  async function loadWaveform(track) {
    waveformRequest?.abort();
    waveform = waveformCache.get(track?.key);
    draw();
    const status = get('waveform-message');
    status.hidden = true;
    if (!track || waveform || track.name.endsWith('.mp4')) return;
    const controller = new AbortController();
    waveformRequest = controller;
    status.textContent = t('resultsWorkspace.loadingWaveform');
    status.hidden = false;
    try {
      const response = await fetch(api + '/jobs/' + encodeURIComponent(track.job.id)
        + '/waveform/' + encodeURIComponent(track.name) + (track.preview ? '?preview=dry' : ''),
          { signal: controller.signal });
      if (!response.ok) throw new Error('Waveform unavailable');
      const data = await response.json();
      if (!(data.duration > 0) || !Array.isArray(data.peaks) || !data.peaks.length) throw new Error('Waveform unavailable');
      if (waveformCache.size >= 32) waveformCache.delete(waveformCache.keys().next().value);
      waveformCache.set(track.key, data);
      if (controller.signal.aborted || selected?.key !== track.key || !dialog.open) return;
      status.hidden = true;
      waveform = data;
      duration = Math.max(duration, data.duration);
      updateControls();
      updateClock();
    } catch {
      if (!controller.signal.aborted && selected?.key === track.key && dialog.open) {
        status.textContent = t('resultsWorkspace.waveformUnavailable');
      }
    }
  }

  function showTrack(track) {
    if (!track || selected?.key === track.key) return;
    const continuePlaying = playing;
    if (selected && !selected.name.endsWith('.mp4') && !track.name.endsWith('.mp4')) previousTrack = selected;
    pause();
    ready = false;
    selected = track;
    const isVideo = track.name.endsWith('.mp4');
    get('audio-panel').hidden = video.hidden = true;
    get('play-error').textContent = '';
    if (isVideo) {
      video.src = track.url;
      video.hidden = false;
    } else {
      video.removeAttribute('src');
      video.load();
      audio.src = track.url;
      get('audio-panel').hidden = false;
      playing = continuePlaying;
    }
    loadWaveform(track);
    paintTracks(true);
    paintSongActions(family());
    updateControls();
    updateClock();
  }

  function paintTracks(revealStage = false) {
    const buttons = get('tracks').querySelectorAll('button');
    for (const item of buttons) {
      item.setAttribute('aria-pressed', String(item.dataset.track === selected?.key));
      if (revealStage && item.dataset.track === selected?.key) {
        const stages = item.closest('details');
        if (stages) stages.open = true;
      }
    }
    compare.hidden = !selected || selected.name.endsWith('.mp4') || !previousTrack || previousTrack.key === selected.key;
    if (!compare.hidden) {
      const label = trackLabel(previousTrack);
      const version = previousTrack.job.id === openedId ? '' : ' · ' + versionName(previousTrack.job);
      compare.textContent = t('resultsWorkspace.compare', { track: label + version });
    }
    const actions = get('actions');
    const catalog = getCatalog();
    const track = selected;
    const versions = track ? family() : [];
    const job = versions.find(item => item.id === track.job.id);
    const label = track && trackLabel(track);
    const parent = job && versions.find(item => item.id === job.parent_job_id);
    const source = job && job.id === openedId && resultAudioSource({ ...track, job },
      [job.version_name || sourceLabel?.(job) || versionName(job, parent), label].filter(Boolean).join(' · '));
    const handoffs = audioHandoffActions(source, catalog).filter(action => {
      if (action === 'pitch') return Boolean(openPitch);
      if (action === 'quick-video' || action === 'edit-lyrics') return Boolean(openQuickVideo);
      if (action === 'polish') return Boolean(request);
      return Boolean(openAudioWorkflow);
    });
    const compatible = Boolean(catalog?.pcm16_download && track && !track.preview &&
      (/\.flac$/i.test(track.name) || /\.wav$/i.test(track.name) && track.audio_format?.encoding === 'PCM_24'));
    const finishedVideo = track && !track.preview && track.name === 'quick-video.mp4' && track.job.status === 'completed';
    const canEditVideo = Boolean(catalog?.quick_video_edit && openFinishedVideoEdit && finishedVideo);
    const canCrop = !canEditVideo && Boolean(catalog?.quick_video_crop && openFinishedVideoCrop && finishedVideo);
    const canTrim = !canEditVideo && Boolean(catalog?.quick_video_trim && openFinishedVideoTrim && finishedVideo);
    const next = JSON.stringify([track?.key, getLanguage(), track?.job.version_name, label, source, handoffs, compatible,
      canEditVideo, canCrop, canTrim]);
    if (trackActionsState === next) return;
    trackActionsState = next;
    actions.replaceChildren();
    if (!track) return;
    const name = track.name;
    get('track-title').textContent = label;
    const download = node('a', t(track.name.endsWith('.mp4') ? 'resultsWorkspace.exportVideo' : 'resultsWorkspace.exportAudio'),
      'button secondary');
    download.href = track.url;
    const extension = name.slice(name.lastIndexOf('.'));
    const title = safeFileName(track.job.version_name || sourceLabel?.(track.job) || jobTitle(track.job));
    const stem = safeFileName(label);
    download.download = extension === '.mp4'
      ? videoDownloadName(track.job, sourceLabel?.(track.job), versionName(track.job, parent))
      : (title && title !== stem ? title.slice(0, 110) + ' - ' : '') + stem.slice(0, 90) + extension;
    if (canCrop) actions.append(button(t('video.cropFrame'), () => {
      if (selected?.key !== track.key) return;
      pause();
      openFinishedVideoCrop(track);
    }, 'button secondary'));
    if (canTrim) actions.append(button(t('video.trimVideo'), () => {
      if (selected?.key !== track.key) return;
      pause();
      openFinishedVideoTrim(track);
    }, 'button secondary'));
    if (canEditVideo) actions.append(button(t('video.editVideo'), () => {
      if (selected?.key !== track.key) return;
      pause();
      openFinishedVideoEdit(track);
    }, 'button secondary'));
    actions.append(download);
    if (compatible) {
      const link = node('a', t('resultsWorkspace.exportPcm16'), 'text-button');
      const url = new URL(track.url);
      url.searchParams.set('pcm', '16');
      link.href = url.href;
      link.download = download.download.slice(0, -extension.length) + ' - 16-bit.wav';
      actions.append(link);
    }
    if (!handoffs.length) return;
    const route = node('details', '', 'results-use-audio');
    const summary = node('summary', t('resultsWorkspace.useAudio'), 'button secondary');
    const menu = node('div', '', 'results-use-audio-options');
    for (const action of handoffs) {
      menu.append(button(t(handoffLabels[action]), () => {
        if (selected?.key !== track.key || openedId !== job.id) return;
        pause();
        route.open = false;
        summary.focus();
        const duration = ready && Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration :
          waveform?.duration || source.duration;
        const loop = bounds();
        const handoff = {
          ...source, duration, position: ready ? audio.currentTime : position,
          ...(loop && { region: { start: loop[0], end: loop[1] } }),
        };
        if (action === 'pitch') openPitch(job, track, label, position);
        else if (action === 'polish') openPolish(job, handoff);
        else if (action === 'quick-video' || action === 'edit-lyrics') {
          openQuickVideo({ ...handoff, lyricFocus: action === 'edit-lyrics' });
        } else {
          dialog.close();
          openAudioWorkflow(action, handoff);
        }
      }, 'text-button'));
    }
    route.append(summary, menu);
    route.addEventListener('keydown', event => {
      if (event.key !== 'Escape' || !route.open) return;
      event.preventDefault();
      event.stopPropagation();
      route.open = false;
      summary.focus();
    });
    route.addEventListener('focusout', event => {
      if (event.relatedTarget && !route.contains(event.relatedTarget)) route.open = false;
    });
    actions.append(route);
  }

  function paintTrackList(tracks) {
    const next = JSON.stringify([getLanguage(), tracks.map(track => [track.key, track.url, Boolean(track.job.singer_analysis)])]);
    if (trackListState === next) return;
    trackListState = next;
    const trackList = get('tracks');
    const focused = trackList.contains(document.activeElement) ? document.activeElement.dataset.track : null;
    const groups = { outputs: [], singers: [], stages: [] };
    for (const track of tracks) {
      const kind = mediaStage.test(track.name) ? 'stages' :
        singer.test(track.name.replace(/^replacement-/, '')) ? 'singers' : 'outputs';
      groups[kind].push(track);
    }
    trackList.replaceChildren();
    for (const [kind, group] of Object.entries(groups)) {
      if (!group.length) continue;
      const advanced = kind === 'stages' && (groups.outputs.length || groups.singers.length);
      const section = node(advanced ? 'details' : 'section', '', 'results-track-group');
      const title = node(advanced ? 'summary' : 'h3', t('resultsWorkspace.' + kind));
      const items = node('div', '', 'results-track-items');
      section.append(title, items);
      if (kind === 'singers' && group.some(track => track.job.singer_analysis)) {
        const guide = node('p', t('split.routingCaution'), 'input-note');
        items.before(guide);
      }
      if (advanced) {
        section.open = stageTracksOpen || group.some(track => selected?.key === track.key);
        section.addEventListener('toggle', () => {
          if (section.isConnected) stageTracksOpen = section.open;
        });
      }
      for (const track of group) {
        const select = button(trackLabel(track), () => showTrack(track), 'results-track');
        select.dataset.track = track.key;
        items.append(select);
        if (track.key === focused) requestAnimationFrame(() => {
          if (select.isConnected) select.focus({ preventScroll: true });
        });
      }
      trackList.append(section);
    }
  }

  function trackLabel(track) {
    if (track.preview || track.job.mastering_result?.status === 'failed') {
      if (track.name === 'mix.wav') return t('mix.beforeMasteringMix');
      if (track.name === 'backing.wav') return t('mix.beforeMasteringBacking');
    }
    const assignment = track.job.assignment;
    if (assignment?.mask_tracks?.[track.name]) return assignment.mask_tracks[track.name];
    if (assignment?.prepare_only && !assignment.vocal_masks && track.name === 'singer-01.wav') {
      return t('split.preparedTrack');
    }
    return artifactLabel(track.name);
  }

  function polishStatus(job, tracks) {
    if (!job.mastering_result || !tracks.some(track => ['mix.wav', 'backing.wav'].includes(track.name))) return null;
    if (job.mastering_result.status === 'failed') return 'failed';
    if (job.mastering_result.status !== 'running') return null;
    return active.has(job.status) ? 'running' : 'failed';
  }

  const polishPending = (job, jobs) => jobs.some(item =>
    item.parent_job_id === job.id && item.kind === 'mastering' && active.has(item.status));

  async function queuePolish(job, preset, stem, closePicker) {
    const queued = await request('/jobs/' + encodeURIComponent(job.id) + '/polish', {
      method: 'POST', body: { preset, ...(stem && { stem }) },
    });
    closePicker?.();
    if (dialog.open && openedId === job.id && queued?.id) {
      history = [...history.filter(item => item.id !== queued.id), queued];
      pickVersion(queued.id, { focus: true });
    }
    await refreshJobs();
  }

  function openPolish(job, source) {
    const engine = getCatalog()?.engines?.[MASTERING_ENGINE];
    if (!engine || document.getElementById('results-polish-picker')) return;
    const picker = node('dialog');
    picker.id = 'results-polish-picker';
    picker.setAttribute('aria-labelledby', 'results-polish-title');
    const card = node('div', '', 'dialog-inner');
    const header = node('header', '', 'dialog-header');
    const title = node('h2', t('mix.mastering'));
    title.id = 'results-polish-title';
    const close = button(t('close'), () => picker.close());
    header.append(title, close);
    const description = node('p', t('mix.masteringHelp'), 'input-note');
    const controls = node('label', t('resultsWorkspace.polishPreset'));
    const preset = node('select');
    for (const [value, label] of Object.entries(masteringPresets)) {
      if (value !== 'off') preset.add(new Option(t(label), value));
    }
    controls.append(preset);
    const status = node('p', '', 'form-status');
    status.setAttribute('role', 'status');
    status.hidden = true;
    function feedback(message, error = false) {
      status.textContent = message;
      status.classList.toggle('error', error);
      status.hidden = !message;
    }
    const actions = node('div', '', 'dialog-actions');
    const submit = button(t('resultsWorkspace.queuePolish'), async () => {
      if (polishBusy || polishPending(job, family())) return;
      polishBusy = job.id;
      submit.disabled = preset.disabled = close.disabled = true;
      feedback(t('preparingRender'));
      try {
        await queuePolish(job, preset.value, source.name, () => picker.close());
      } catch (error) {
        feedback(localizeRequestError(error), true);
      } finally {
        polishBusy = undefined;
        submit.disabled = preset.disabled = close.disabled = false;
      }
    }, 'button primary');
    if (!engine.ready) {
      controls.hidden = submit.hidden = true;
      const canSetUp = openMasteringSetup && engine.can_setup !== false;
      feedback(t(canSetUp ? 'mix.masteringNeedsSetup' : 'mix.masteringUnavailable'));
      if (canSetUp) actions.append(button(t('mix.masteringSetup'), () => {
        picker.close();
        openMasteringSetup();
      }, 'button primary'));
    } else if (polishBusy || polishPending(job, family())) {
      submit.disabled = true;
      feedback(t('resultsWorkspace.polishQueued'));
    }
    actions.append(submit);
    card.append(header, node('p', source.label, 'input-note'), description, controls, status, actions);
    picker.append(card);
    picker.addEventListener('close', () => picker.remove(), { once: true });
    picker.addEventListener('cancel', event => { if (polishBusy) event.preventDefault(); });
    document.body.append(picker);
    picker.showModal();
  }

  function paintMastering(job, jobs, tracks) {
    const state = polishStatus(job, tracks);
    const preset = job.mastering_result?.preset;
    const pending = polishPending(job, jobs);
    const ready = Boolean(getCatalog()?.engines?.[MASTERING_ENGINE]?.ready);
    const error = polishError?.jobId === job.id ? polishError.detail : '';
    const busy = polishBusy === job.id;
    polishProgress.hidden = state !== 'running';
    if (state === 'running') {
      const percent = Number.isFinite(job.stage_progress) ? clamp(job.stage_progress, 100) : null;
      paintProgress(polishMeter, polishPercent, percent, 'resultsWorkspace.polishProgress');
    }
    const next = JSON.stringify([getLanguage(), job.id, state, preset, pending, ready, busy, error]);
    if (next === polishNoticeState) return;
    polishNoticeState = next;
    polishNotice.hidden = !state;
    if (!state) return;
    polishNotice.dataset.status = state;
    polishTitle.textContent = t(state === 'failed' ? 'resultsWorkspace.polishFailed' :
      'resultsWorkspace.polishInProgress');
    polishActions.replaceChildren();
    polishMessage.textContent = error;
    polishMessage.hidden = !error;
    if (state !== 'failed' || !Object.hasOwn(masteringPresets, preset) || preset === 'off') return;
    if (!ready) {
      if (!error) polishMessage.textContent = t('mix.masteringNeedsSetup');
      polishMessage.hidden = false;
      return;
    }
    const retry = button(t(pending ? 'resultsWorkspace.polishQueued' : 'resultsWorkspace.retryPolish'), async () => {
      if (polishBusy) return;
      polishBusy = job.id;
      polishError = undefined;
      retry.disabled = true;
      polishMessage.hidden = true;
      try {
        await queuePolish(job, preset);
      } catch (error) {
        if (dialog.open && openedId === job.id) polishError = { jobId: job.id, detail: localizeRequestError(error) };
      } finally {
        polishBusy = undefined;
        if (dialog.open && openedId === job.id) paintMastering(job, family(), tracks);
      }
    });
    retry.disabled = busy || pending;
    polishActions.append(retry);
  }

  function actionCard(parent, label, description, action, primary = false) {
    const card = node('div', '', 'results-edit-card');
    const control = button(t(label), action, primary ? 'button primary' : 'button secondary');
    control.dataset.resultAction = label;
    card.append(control, node('p', t(description), 'input-note'));
    parent.append(card);
  }

  function openMusicSettings(job) {
    pause();
    dialog.close();
    reuseMusicSettings(job);
  }

  function lyricDownloads(job) {
    const files = [
      ['lyrics.lrc', 'lyricVideo.exportLrc'], ['lyric-timestamps.json', 'lyricVideo.exportJson'],
    ].filter(([name]) => job?.artifacts?.some(file => file.name === name));
    if (!files.length) return null;
    const group = node('div', '', 'lyric-button-row');
    for (const [name, label] of files) {
      const link = node('a', t(label), 'button secondary');
      link.href = `${api}/jobs/${encodeURIComponent(job.id)}/assets/${name}?download=true`;
      link.download = name;
      group.append(link);
    }
    return group;
  }

  function paintSongActions(jobs) {
    const actions = get('song-actions');
    const analysis = get('analysis-actions');
    const repair = get('repair-actions');
    const byId = new Map(jobs.map(item => [item.id, item]));
    const job = byId.get(openedId);
    const remixable = getCatalog()?.mix_remix_available && remixSources(job, jobs);
    const guidePitch = getCatalog()?.pre_swap_pitch_available ? savedGuidePitch(job, jobs) : undefined;
    const canReuseMusic = Boolean(reuseMusicSettings && musicDraftFromRender(job));
    const canReuseVocals = Boolean(reuseVocalSettings && vocalDraftFromRender(job));
    const canEditTransform = Boolean(reuseMusicSettings && canEditMusicTransform(job));
    const next = JSON.stringify([getLanguage(), openedId, job?.status, job?.retry_available, job?.mix_settings,
      remixable, guidePitch, canReuseMusic, canReuseVocals, canEditTransform, job?.lyric_export, getCatalog()?.vocal_masks,
      job?.artifacts?.map(item => item.name), jobs.filter(item => item.status === 'completed').map(item => [item.id, item.parent_job_id])]);
    if (songActionsState === next) return;
    songActionsState = next;
    const containers = [actions, analysis, repair];
    const focused = containers.some(container => container.contains(document.activeElement))
      ? document.activeElement.dataset.resultAction : null;
    for (const container of containers) container.replaceChildren();
    get('edit').hidden = analysis.hidden = true;
    if (canReuseMusic && job.status === 'completed') {
      actionCard(actions, 'music.reuseSettings', 'music.reuseHelp', () => openMusicSettings(job));
    }
    if (canReuseVocals) {
      actionCard(actions, 'split.reuseVocalSettings', 'split.reuseVocalHelp', () => {
        pause();
        dialog.close();
        reuseVocalSettings(job);
      });
    }
    if (canEditTransform && job.status === 'completed') {
      actionCard(actions, 'transform.editSettings', 'transform.editSettingsHelp', () => openMusicSettings(job));
    }
    if (openRemix && remixable) actionCard(actions, 'mix.remix', 'resultsWorkspace.remixCard', () => {
      pause();
      openRemix(job, remixable, job.kind === 'split' ? selected?.name : undefined, position);
    });
    if (openPreSwapRetake && guidePitch !== undefined) {
      actionCard(actions, 'mix.changePreSwap', 'resultsWorkspace.pitchCard', () => {
        pause();
        openPreSwapRetake(job, remixable, guidePitch);
      });
    }
    const downloads = lyricDownloads(job);
    if (downloads) actions.append(downloads);
    if (job?.lyric_export?.status === 'unavailable') {
      actions.append(node('p', t('lyricVideo.lrcUnavailable'), 'input-note'));
    }
    if (job?.lyric_export?.code === 'alignment_no_anchors') {
      actions.append(node('p', t('conditioning.lyricDraftOnly'), 'input-note'));
    }
    get('edit').hidden = !actions.children.length;
    if (focused) requestAnimationFrame(() => {
      for (const container of containers) {
        const target = [...container.querySelectorAll('button')].find(control => control.dataset.resultAction === focused);
        if (target && [dialog, document.body].includes(document.activeElement)) target.focus({ preventScroll: true });
      }
    });
    let split = job;
    const legacyReplacement = job?.kind === 'split-replace' && !job.retry_available
      && ['failed', 'cancelled'].includes(job.status);
    if (split?.status !== 'completed' && !legacyReplacement) return;
    let base = null;
    const visited = new Set();
    while (split && split.kind !== 'split' && !visited.has(split.id)) {
      visited.add(split.id);
      if (!base && split.kind === 'split-replace' && split.status === 'completed') base = split;
      split = byId.get(split.pitch_origin?.split_id || split.parent_job_id);
    }
    if (split?.kind !== 'split') return;
    const candidateTracks = split.artifacts?.filter(artifact => singer.test(artifact.name)) ?? [];
    const revision = vocalMaskRevision(split, byId.get(split.assignment?.source_job));
    if (openVocalMasks && getCatalog()?.vocal_masks && split.id === job.id && (candidateTracks.length || revision)) {
      actionCard(actions, 'mask.editMasks', 'split.maskHelp', () => {
        const loop = bounds();
        pause();
        openVocalMasks({ job: split, name: selected?.name }, loop ? { start: loop[0], end: loop[1] } : undefined,
          { revision, useSource: id => pickVersion(id, { focus: true }) });
      }, true);
    }
    if (split.id === job.id && split.assignment?.vocal_masks && !candidateTracks.length && !revision) {
      actions.append(node('p', t('split.maskNoEditableTracks'), 'input-note'));
    }
    if (assignSingers && split.artifacts?.some(artifact => singer.test(artifact.name))) {
      const adjustments = jobs.filter(item => item.kind === 'pitch' && item.status === 'completed'
        && item.pitch_origin?.split_id === split.id).reverse();
      const assign = () => {
        pause();
        const focusStem = selected?.job.pitch_origin?.stem ||
          selected?.name.replace(/^(?:replacement-|prepared-|pitched-|converted-)/, '').replace(/\.flac$/, '.wav');
        const available = selected?.job.pitch_origin?.split_id === split.id ? [...adjustments]
          .sort((a, b) => Number(b.id === selected.job.id) - Number(a.id === selected.job.id)) : adjustments;
        const preferredAdjustment = selected?.job.pitch_origin?.split_id === split.id ? selected.job.id : undefined;
        assignSingers(split, split.artifacts.filter(artifact => singer.test(artifact.name)),
          position, available, focusStem, base, job.mix_settings, family(), preferredAdjustment);
      };
      if (legacyReplacement) repair.append(button(t('results.reopenAssignment'), assign, 'button primary'));
      else actionCard(actions, base ? 'split.changeSelected' : 'split.assign', 'resultsWorkspace.singerCard',
        assign, !base && !split.assignment?.prepare_only);
    }
    if (openRerun && !legacyReplacement && !split.assignment?.prepare_only && !split.assignment?.vocal_masks) {
      const rerun = button(t('split.rerun'), () => {
        pause();
        openRerun(split);
      }, 'text-button');
      rerun.dataset.resultAction = 'split.rerun';
      analysis.append(rerun);
      analysis.hidden = false;
    }
    get('edit').hidden = !actions.children.length && analysis.hidden;
  }

  function paintRecovery(job, jobs) {
    const actions = get('recovery');
    const pending = recoveryPending(job, jobs);
    const canReuseMusic = Boolean(reuseMusicSettings && musicDraftFromRender(job) && job.status !== 'completed');
    const canReuseVocals = Boolean(reuseVocalSettings && vocalDraftFromRender(job) && job.status !== 'completed');
    const canEditTransform = Boolean(reuseMusicSettings && canEditMusicTransform(job) && job.status !== 'completed');
    const catalog = getCatalog();
    const canEditLyrics = openQuickVideo && catalog?.quick_video && catalog.lrc_available && catalog.ffmpeg_available;
    const lyricSource = canEditLyrics && lyricResultSource(job, job.version_name || sourceLabel?.(job) || jobTitle(job));
    const next = JSON.stringify([getLanguage(), job.id, job.status, job.retry_available, job.resume_stage,
      job.failed_stage, job.can_restart_stage, recoveryBusy, pending, canReuseMusic, canReuseVocals, canEditTransform, lyricSource,
      job.artifacts?.map(item => item.name)]);
    if (recoveryState === next) return;
    recoveryState = next;
    actions.replaceChildren();
    if (!['completed', 'failed', 'cancelled'].includes(job.status)) return;
    if (job.kind === 'lyric-timing' && job.status === 'completed') {
      if (lyricSource) actions.append(button(t('resultsWorkspace.editLyrics'), () => openQuickVideo(lyricSource), 'button primary'));
      const downloads = lyricDownloads(job);
      if (downloads) actions.append(downloads);
    }
    if (canReuseMusic) actions.append(button(t('music.reuseSettings'), () => openMusicSettings(job)));
    if (canReuseVocals) actions.append(button(t('split.reuseVocalSettings'), () => {
      pause();
      dialog.close();
      reuseVocalSettings(job);
    }));
    if (canEditTransform) actions.append(button(t('transform.editSettings'), () => openMusicSettings(job)));
    if (!canRecover(job)) {
      if (job.kind === 'split-replace' && job.status !== 'completed') {
        actions.append(node('p', t('results.noSavedAssignments'), 'input-note'));
      }
      return;
    }
    const modes = recoveryModes(job);
    for (const mode of modes) {
      const control = button(t(job.status === 'completed' ? 'results.runAgain' : 'results.' + mode), async () => {
        if (recoveryBusy) return;
        recoveryBusy = true;
        paintRecovery(job, jobs);
        const notice = get('recovery-message');
        notice.hidden = true;
        try {
          const queued = await queueRecovery(request, job, mode);
          await refreshJobs();
          if (dialog.open && openedId === job.id) pickVersion(queued.id);
        } catch (error) {
          if (openedId === job.id) {
            notice.textContent = localizeRequestError(error);
            notice.hidden = false;
          }
        } finally {
          recoveryBusy = false;
          if (openedId === job.id) paintRecovery(job, family());
        }
      }, mode === 'resume' || mode === modes[0] && job.status !== 'completed' ? 'button primary' :
        mode === 'retry' && modes.length > 1 ? 'text-button' : 'button secondary');
      control.disabled = recoveryBusy || pending;
      if (job.status === 'completed') actions.append(control);
      else {
        const option = node('div', '', 'result-recovery-option');
        const hint = node('p', t(recoveryHelp(mode)), 'input-note');
        hint.id = 'result-recovery-' + mode;
        control.setAttribute('aria-describedby', hint.id);
        option.append(control, hint);
        actions.append(option);
      }
    }
    if (job.resume_stage) {
      const key = 'results.checkpoint.' + job.resume_stage;
      const stage = t(key);
      if (stage !== key) actions.append(node('p', t('results.checkpoint', { stage }), 'input-note'));
    }
  }

  function paintJobState(job, jobs, tracks) {
    const inProgress = active.has(job.status);
    const guide = get('job-guide');
    const previous = get('last-playable');
    const progress = get('job-progress');
    const bar = get('progress-bar');
    const details = get('job-state');
    const phase = get('job-phase');
    const needsAttention = ['failed', 'cancelled'].includes(job.status);
    const failure = job.status === 'failed' && failureInfo?.(job);
    const label = failure?.stage || (inProgress && phaseLabel?.(job.phase));
    const polish = polishStatus(job, tracks);
    if (phase.textContent !== (label || '')) phase.textContent = label || '';
    phase.hidden = !label;
    details.hidden = !polish && !inProgress && !needsAttention && tracks.length > 0;
    details.dataset.status = polish === 'failed' ? 'failed' : job.status;
    guide.textContent = polish ? t(polish === 'failed' ? 'resultsWorkspace.polishFailed' :
      'resultsWorkspace.polishInProgress') : failure?.advice || t(inProgress ? 'resultsWorkspace.working' :
      needsAttention ? 'resultsWorkspace.stopped' : 'resultsWorkspace.noAudio');
    previous.hidden = !inProgress && !needsAttention ||
      !latestForSelection(jobs, job, true);
    get('listen-ready').hidden = !tracks.length;
    progress.hidden = !inProgress;
    const value = polish === 'running' ? job.stage_progress : job.progress;
    const percent = inProgress && Number.isFinite(value) ? clamp(value, 100) : null;
    paintProgress(bar, get('progress-number'), percent,
      polish === 'running' ? 'resultsWorkspace.polishProgress' : 'resultsWorkspace.progress');
  }

  function paintProgress(meter, label, percent, labelKey) {
    meter.setAttribute('aria-label', t(labelKey));
    if (percent === null) meter.removeAttribute('value');
    else meter.value = percent;
    label.textContent = percent === null ? '' : new Intl.NumberFormat(getLanguage(), {
      style: 'percent', maximumFractionDigits: 0,
    }).format(percent / 100);
  }

  function paintJobLog(job) {
    const next = JSON.stringify([getLanguage(), job.id, job.status, job.phase, job.stage_log,
      job.vocal_levels, job.assignment, job.failure]);
    if (jobLogState === next) return;
    jobLogState = next;
    const logList = get('logs');
    const oldLog = logList.querySelector('[data-job-log]');
    const section = node('section', '', 'results-log');
    section.dataset.job = job.id;
    renderLog(section, job);
    const details = section.querySelector('[data-job-log]');
    const scroll = oldLog?.querySelector('.job-log-list')?.scrollTop ?? 0;
    if (details) {
      if (oldLog && logList.firstElementChild.dataset.job === job.id) {
        details.open = oldLog.open;
        const assignment = details.querySelector('.job-assignment');
        if (assignment) assignment.open = Boolean(oldLog.querySelector('.job-assignment')?.open);
      } else {
        details.open = true;
      }
    }
    logList.replaceChildren(...(section.children.length ? [section] : []));
    const logBody = details?.querySelector('.job-log-list');
    if (logBody) logBody.scrollTop = scroll;
    get('no-log').hidden = Boolean(section.children.length);
  }

  function paintRecipe(job, jobs) {
    const container = get('recipe');
    const recipe = versionRecipe(job, jobs);
    container.hidden = job.kind === 'setup' || !(recipe.source || recipe.input || recipe.replacement ||
      recipe.voices?.length || Object.keys(recipe.processing || {}).length);
    if (container.hidden) return;
    const input = jobs.find(item => item.id === recipe.input?.job_id && item.id !== job.id);
    const inputDate = recipe.input && versionTime(recipe.input)?.toLocaleString(getLanguage(), {
      dateStyle: 'medium', timeStyle: 'short',
    });
    const inputName = recipe.input?.version_name || (input
      ? versionName(input, jobs.find(item => item.id === input.parent_job_id)) : inputDate);
    const next = JSON.stringify([getLanguage(), job.id, job.kind, recipe, inputName, Boolean(input), job.audio_quality]);
    if (recipeState === next) return;
    recipeState = next;
    const settings = get('recipe-settings');
    if (recipeJobId !== job.id) settings.open = false;
    recipeJobId = job.id;
    const processing = get('recipe-processing');
    renderVersionRecipe(get('recipe-summary'), processing, recipe, artifactLabel, inputName,
      input && (() => pickVersion(input.id, { track: recipe.input.stem, focus: true })), job);
    settings.hidden = !processing.childElementCount;
  }

  function update() {
    if (!dialog.open) return;
    const jobs = family();
    const job = jobs.find(item => item.id === openedId);
    if (!job) return;
    const catalog = getCatalog();
    const nextSignature = JSON.stringify([openedId, getLanguage(), jobs, catalog?.quick_video,
      catalog?.ffmpeg_available, catalog?.mix_remix_available, catalog?.pre_swap_pitch_available, catalog?.remix_available,
      catalog?.lrc_available, catalog?.conditioning_available, catalog?.linked_audio_results, catalog?.mastering_available,
      catalog?.pcm16_download,
      catalog?.quick_video_crop, catalog?.quick_video_trim, catalog?.quick_video_edit, catalog?.vocal_masks,
      Boolean(catalog?.engines?.['vocal-pitch']), Boolean(catalog?.engines?.[MASTERING_ENGINE]?.ready)]);
    if (nextSignature === signature) return;
    signature = nextSignature;
    const root = jobs.find(item => item.id === rootId) || job;
    const parent = jobs.find(item => item.id === job.parent_job_id);
    const songName = root.version_name || sourceLabel?.(root) || jobTitle(root);
    const selectedName = versionName(job, parent);
    get('title').textContent = songName;
    const status = get('status');
    status.textContent = t('queue.status.' + job.status);
    status.className = 'badge ' + job.status;
    const showHistory = job.kind !== 'setup';
    get('tab-versions').hidden = get('version-header').hidden = !showHistory;
    get('version-title').textContent = job.id === root.id && selectedName === songName
      ? t('resultsWorkspace.originalVersion') : selectedName;
    get('version-change').textContent = [
      (job.version_name || parent) && versionChange(job, parent),
      (job.version_name || !parent) && versionTime(job)?.toLocaleString(getLanguage(), {
        dateStyle: 'medium', timeStyle: 'short',
      }),
      parent && t('results.branchedFrom', {
        version: versionName(parent, jobs.find(item => item.id === parent.parent_job_id)),
      }),
    ].filter(Boolean).join(' · ');
    if (showHistory) paintHistory(jobs);
    const tracks = mediaFor(job).sort((a, b) => stageRank(a.name) - stageRank(b.name));
    get('tab-listen').hidden = get('body').hidden = !tracks.length;
    if (awaitPreview && job.status === 'completed' && tracks.length) {
      awaitPreview = false;
      if (view === 'details') chooseView('listen');
    }
    if (get('tab-' + view).hidden) view = 'details';
    chooseView(view);
    paintTrackList(tracks);
    if (!selected || !tracks.some(track => track.key === selected.key)) {
      if (tracks.length) {
        const playedDry = selected?.preview && selected.job.id === job.id;
        const original = playedDry ? tracks.find(track => track.name === 'unmastered-' + selected.name) : null;
        showTrack(original || tracks.find(track => track.name === (preferredTrack || selected?.name))
          || (job.assignment?.prepare_only && !job.assignment.vocal_masks
            && tracks.find(track => track.name === 'singer-01.wav'))
          || trackPriority.map(name => tracks.find(track => track.name === name)).find(Boolean)
          || tracks[0]);
        if (playedDry) {
          previousTrack = original && tracks.find(track => track.name === original.name.replace(/^unmastered-/, ''));
        }
      } else {
        pause();
        selected = null;
      }
    }
    preferredTrack = undefined;
    paintTracks();
    paintSongActions(jobs);
    paintMastering(job, jobs, tracks);
    paintRecovery(job, jobs);
    paintJobState(job, jobs, tracks);
    paintRecipe(job, jobs);
    paintJobLog(job);
    updateControls();
  }

  audio.addEventListener('loadedmetadata', () => {
    if (!selected || audio.currentSrc !== selected.url || !Number.isFinite(audio.duration)) return;
    duration = Math.max(duration, audio.duration);
    const previous = clamp(position, audio.duration);
    ready = true;
    audio.currentTime = previous;
    if (playing && previous < audio.duration) resume();
    else pause();
    updateClock();
  });
  audio.addEventListener('playing', () => {
    cancelAnimationFrame(animation);
    advance();
  });
  audio.addEventListener('ended', () => {
    const loop = bounds();
    if (playing && loop) {
      go(loop[0]);
      resume();
    } else {
      position = audio.duration;
      pause();
      updateClock();
    }
  });
  audio.addEventListener('error', () => {
    if (audio.getAttribute('src') && selected && !selected.name.endsWith('.mp4')) {
      pause();
      get('play-error').textContent = t('results.playError');
    }
  });
  play.addEventListener('click', () => playing ? pause() : resume());
  seek.addEventListener('input', () => go(seek.valueAsNumber));
  function updateLoop() {
    const from = startField.valueAsNumber;
    const to = endField.value ? endField.valueAsNumber : duration;
    const valid = Number.isFinite(from) && Number.isFinite(to) && from >= 0 && to <= duration && to - from >= 0.05;
    if (valid) selection(from, to);
    else {
      repeat.checked = false;
      if (to - from < 0.05) endField.setCustomValidity(t('results.loopError'));
      endField.reportValidity();
    }
  }
  for (const field of [startField, endField]) {
    field.addEventListener('input', () => endField.setCustomValidity(''));
    field.addEventListener('change', updateLoop);
  }
  repeat.addEventListener('change', () => {
    if (repeat.checked) updateLoop();
    updateControls();
  });
  get('clear-loop').addEventListener('click', () => {
    loopStart = 0;
    loopEnd = null;
    repeat.checked = false;
    startField.value = '0';
    endField.value = '';
    endField.setCustomValidity('');
    updateControls();
    draw();
  });
  const point = event => {
    const rect = canvas.getBoundingClientRect();
    return clamp((event.clientX - rect.left) / rect.width * duration, duration);
  };
  canvas.addEventListener('pointerdown', event => {
    if (event.button !== 0 || !ready) return;
    canvas.setPointerCapture(event.pointerId);
    drag = { from: point(event), x: event.clientX };
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag) return;
    drag.active ||= Math.abs(event.clientX - drag.x) >= 5;
    drag.to = point(event);
    draw();
  });
  canvas.addEventListener('pointerup', event => {
    if (!drag) return;
    const from = Math.min(drag.from, point(event));
    const to = Math.max(drag.from, point(event));
    if (drag.active && to - from >= 0.05) {
      selection(from, to);
      repeat.checked = true;
      get('loop-settings').open = true;
      go(from);
    } else go(point(event));
    drag = null;
    draw();
  });
  canvas.addEventListener('pointercancel', () => {
    drag = null;
    draw();
  });
  new ResizeObserver(draw).observe(canvas);

  dialog.addEventListener('close', () => {
    pause();
    waveformRequest?.abort();
    for (const media of [audio, video]) {
      media.removeAttribute('src');
      media.load();
    }
    selected = null;
    previousTrack = undefined;
    ready = false;
  });

  return {
    update,
    selectQueued(id) {
      if (dialog.open && family().some(job => job.id === id)) pickVersion(id);
    },
    open(id, { exact = false, initialView } = {}) {
      const job = getJobs().find(item => item.id === id);
      if (!job || dialog.open) return;
      const root = job.song_job_id || id;
      if (root !== rootId) {
        duration = position = loopStart = 0;
        loopEnd = null;
        repeat.checked = false;
        get('loop-settings').open = false;
        startField.value = '0';
        endField.value = '';
        endField.setCustomValidity('');
      }
      rootId = root;
      history = [];
      renameForm.hidden = true;
      get('history-error').hidden = true;
      get('recovery-message').hidden = true;
      // The main job opens the newest playable result. History buttons choose an exact version.
      const loaded = family();
      const selectLatest = !exact && job.status === 'completed' && (id === root || job.kind === 'video'
        && id === videoBranchRoot(job, new Map(loaded.map(item => [item.id, item]))));
      openedId = selectLatest ? latestForSelection(loaded, job)?.id || id : id;
      const initial = family().find(item => item.id === openedId) || job;
      awaitPreview = showPreviewOnCompletion(initial) && active.has(initial.status);
      const defaultView = mediaFor(initial).length ? 'listen' : 'details';
      view = viewTabs.some(tab => tab.dataset.resultsView === initialView) ? initialView : defaultView;
      selected = null;
      previousTrack = undefined;
      stageTracksOpen = false;
      historyState = trackListState = trackActionsState = songActionsState = recoveryState = jobLogState = undefined;
      polishNoticeState = polishError = undefined;
      signature = undefined;
      drag = null;
      dialog.scrollTop = 0;
      dialog.showModal();
      update();
      get('title').focus();
      if (job.kind !== 'setup') void loadHistory(selectLatest ? id : undefined);
    },
  };
}
