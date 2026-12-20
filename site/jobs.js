import { bindSplitRerun } from './split-rerun.js';
import { bindResults, preferredResult, videoDownloadName, versionTime, videoBranchRoot } from './results.js';
import { bindRemix } from './mix-controls.js';
import { bindPreSwapRetake } from './pre-swap-pitch.js';
import { bindFinishedVideoCrop, bindFinishedVideoEdit } from './video-crop.js';
import { bindFinishedVideoTrim } from './video-trim.js';
import { bindVocalMasks } from './vocal-masks.js';
import { getLanguage, t } from './locale.js';
import { canRecover, queueRecovery, recoveryHelp, recoveryModes, recoveryPending } from './recovery.js';
import { transformTools } from './music-transform.js';
import {
  ACCENT_ENGINE, DEREVERB_ENGINE, ENHANCEMENT_ENGINE, MASTERING_ENGINE, SEPARATION_ENGINE, SINGER_ENGINE,
  masteringPresets, musicTask, preferredMusicProfile, restorationAvailable, restorationOptions, supportsPolishAccent, tasks, workflowModels,
} from './workflows.js';

const api = '/api/akustia';
const byId = id => document.getElementById(id);
const descriptions = [
  ['ace-step', 'queue.tool.music', 'queue.engine.ace'],
  ['ace-step-base', 'conditioning.base', 'conditioning.baseHelp'],
  ['ace-step-xl-base', 'conditioning.xlBase', 'conditioning.xlBaseHelp'],
  ['ace-step-xl-sft', 'conditioning.xlSft', 'conditioning.xlSftHelp'],
  [MASTERING_ENGINE, 'mix.mastering', 'mix.masteringSetupHelp'],
  [SEPARATION_ENGINE, 'queue.tool.separation', 'queue.engine.bsRoformer'],
  ['vocal-pitch', 'pitch.engine', 'pitch.license'],
  [SINGER_ENGINE, 'split.engine', 'split.engineHelp'],
  [DEREVERB_ENGINE, 'vocalStages.dereverb'],
  [ENHANCEMENT_ENGINE, 'vocalStages.denoise'],
  ...Object.entries(restorationOptions).map(([id, { label, help }]) => [id, label, help]),
  ['seed-vc', 'queue.tool.conversion', 'queue.engine.seed'],
  [ACCENT_ENGINE, 'queue.tool.accent', 'queue.engine.seedAccent'],
];
const engineLabelKeys = new Map(descriptions.map(([id, label]) => [id, label]));
export const engineLabel = id => t(engineLabelKeys.get(id) || 'queue.model');
const jobKinds = new Set(['music', 'vocals', 'replace', 'split', 'split-replace', 'pitch', 'remix']);
const statuses = new Set(['queued', 'running', 'cancelling', 'completed', 'failed', 'cancelled']);
const active = new Set(['queued', 'running', 'cancelling']);
const singerArtifact = /^singer-(0[1-9]|1[0-2])\.wav$/;

export function renderGroupId(job, loadedIds, byId = new Map()) {
  if (job.kind === 'video') {
    const root = videoBranchRoot(job, byId);
    return loadedIds.has(root) ? root : job.id;
  }
  return loadedIds.has(job.song_job_id) ? job.song_job_id : job.id;
}

export function renderOrderTime(job, order) {
  const time = order.startsWith('finished') && job.finished_at && versionTime({ created_at: job.finished_at });
  return (time || versionTime(job))?.getTime() || 0;
}
const artifactKeys = {
  'dry-vocals.wav': 'mix.dryVocals',
  'mix-pitched-vocals.wav': 'pitch.output',
  'vocal-stage-auto-gain.flac': 'results.autoGain',
  'vocal-stage-gain-rider.flac': 'results.gainRider',
  'vocal-stage-dynamics.flac': 'results.dynamics',
  'vocal-stage-pre-swap-pitch.flac': 'mix.preSwapAudio',
  'vocal-stage-converted.flac': 'results.converted',
  'vocal-stage-input.wav': 'vocalStages.input',
  'vocal-stage-echo.wav': 'vocalStages.afterEcho',
  'vocal-stage-high-pass.wav': 'vocalStages.highPass',
  'vocal-stage-dereverb.wav': 'vocalStages.dereverb',
  'vocal-stage-denoise.wav': 'vocalStages.denoise',
  'vocal-stage-low-pass.wav': 'vocalStages.lowPass',
  'vocal-stage-restoration.wav': 'vocalStages.restored',
  'pitch-adjusted.wav': 'pitch.output',
  'singers-shared.wav': 'split.shared',
  'singers-original.wav': 'split.maskOriginal',
  'replacement-singers-shared.wav': 'split.sharedReplacement',
  'prepared-singers-shared.flac': 'split.sharedPrepared',
  'pitched-singers-shared.flac': 'split.sharedPitched',
  'converted-singers-shared.flac': 'split.sharedConverted',
  'quick-video.mp4': 'video.title',
  'lyrics-timing.json': 'video.timingDraft',
  'mix.wav': 'queue.artifact.mix',
  'unmastered-mix.wav': 'mix.beforeMasteringMix',
  'unmastered-backing.wav': 'mix.beforeMasteringBacking',
  'vocals.wav': 'queue.artifact.vocals',
  'backing.wav': 'queue.artifact.backing',
  'guide.wav': 'queue.artifact.guide',
  'original-vocals.wav': 'queue.artifact.original',
  'mashup-guide.wav': 'transform.mashupGuide',
  'repaint-original.wav': 'transform.original',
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
  'timing lyrics': 'video.timingJob',
  separation: 'queue.phase.separation',
  'separating vocals': 'queue.phase.separation',
  'finding singing': 'queue.phase.finding',
  'cleaning guide vocal': 'queue.phase.cleaningVocal',
  'low-pass filter': 'vocalStages.lowPass',
  'checking repeat echo': 'vocalStages.echo',
  'checking accent conversion': 'vocalStages.wordsCheck',
  'high-pass filter': 'vocalStages.highPass',
  'removing stereo reverb': 'vocalStages.dereverb',
  'reducing vocal noise': 'vocalStages.denoise',
  cleanup: 'queue.phase.cleaningVocal',
  'guide ready': 'queue.phase.conversion',
  restoration: 'queue.phase.restoration',
  'restoring guide': 'queue.phase.restoration',
  'analyzing vocal levels': 'vocalProcessing.analyzing',
  'matching guide loudness': 'queue.phase.autoGain',
  'riding guide gain': 'queue.phase.gainRider',
  'preparing guide dynamics': 'queue.phase.guideDynamics',
  'measuring separated vocal': 'queue.phase.measureVocal',
  conversion: 'queue.phase.conversion',
  'converting the vocal': 'queue.phase.conversion',
  'applying polish accent': 'queue.phase.polishAccent',
  'finishing the vocal': 'queue.phase.finishingVocal',
  exporting: 'queue.phase.export',
  'exporting stems': 'queue.phase.export',
  mixing: 'queue.phase.mix',
  'polishing the mix': 'mix.mastering',
  'downloading youtube audio': 'split.downloading',
  'matching pitch': 'pitch.progress',
  'shifting mix pitch': 'mix.pitch',
  'shifting guide pitch': 'mix.preSwapPitch',
  'finding singers': 'split.finding',
  'preparing vocal track': 'split.prepareOne',
  'applying vocal masks': 'mask.apply',
  'preparing vocal preview': 'split.maskPreview',
  'exporting singer tracks': 'split.exporting',
  'preparing video': 'video.preparing',
  'rendering video': 'video.rendering',
  'preparing audio': 'transform.phase.prepare',
  'aligning references': 'transform.phase.align',
  'stitching the edit': 'transform.phase.stitch',
  'isolating the input vocal': 'transform.phase.isolate',
  'extracting accompaniment': 'transform.phase.extract',
  'mixing the soundtrack': 'transform.phase.mix',
  'checking output levels': 'resultsWorkspace.soundStats',
};
const detailKeys = new Map([
  ['Encoding the trimmed video and soundtrack.', 'video.trimEncoding'],
  ['Open Audio setup and prepare AI mix polish before starting this render.', 'mix.masteringNeedsSetup'],
  ['Choose a full mix or backing track for AI mix polish.', 'mix.masteringRequiresMix'],
  ['Finishing the complete mix locally. Long tracks take more time.', 'mix.masteringHelp'],
  ['AI mix polish changed the song length.', 'logs.audioTiming'],
  ['Retrying the YouTube connection.', 'queue.youtubeRetry'],
  ['Restart Mymio to use the installed Akustia update before starting a job.', 'queue.restartRequired'],
  ['A clear pitch could not be measured in the source vocal.', 'pitch.unvoiced'],
  ['A clear pitch could not be measured in the reference. Choose a recording with sustained notes.', 'pitch.referenceUnvoiced'],
  ['Paste a valid YouTube video link.', 'split.needUrl'],
  ['Choose a YouTube excerpt within the video, up to 6 minutes long.', 'split.invalidRange'],
  ['Choose a YouTube range between 0.3 seconds and 6 minutes.', 'split.invalidRange'],
  ['Install the YouTube import tools in My Voices, then try again.', 'split.youtubeSetup'],
  ['YouTube took too long. Try a shorter range or upload a local file.', 'split.youtubeSlow'],
  ['YouTube audio could not be downloaded. Try another range or upload a local file.', 'split.youtubeFailed'],
  ['No distinct singers were detected. Try a clean vocal track or reduce the minimum turn length.', 'split.noSingers'],
  ['Too many singers were detected. Enter a singer count or use a shorter clip.', 'split.tooMany'],
  ['Singer analysis is unavailable on this platform.', 'queue.status.unavailable'],
  ['Waiting for the audio worker.', 'queue.phase.waiting'],
  ['Preparing the audio workspace.', 'queue.phase.starting'],
  ['The model is ready.', 'queue.phase.modelReady'],
  ['Your audio is ready.', 'queue.phase.audioReady'],
  ['Measuring loudness, true peak and stereo balance.', 'resultsWorkspace.soundStats'],
  ['Your lyric timing draft is ready.', 'video.timingReady'],
  ['The job was cancelled.', 'queue.phase.cancelled'],
  ['Mymio closed before this job finished. Submit the job again.', 'queue.phase.interrupted'],
  ['Writing lyrics and planning the song', 'queue.phase.lyrics'],
  ['Writing lyrics', 'queue.phase.lyrics'],
  ['Finishing the lyrics', 'queue.phase.lyrics'],
  ['Automatic lyrics saved.', 'results.checkpoint.lyrics'],
  ['Reusing saved lyrics.', 'queue.phase.lyricsReused'],
  ['Decoding the generated music into audio', 'queue.phase.decode'],
  ['Preparing the mix for BS-RoFormer.', 'queue.phase.separation'],
  ['Preparing the mix for vocal separation.', 'queue.phase.separation'],
  ['Separating vocals from the backing.', 'queue.phase.separation'],
  ['Separating vocals with BS-RoFormer.', 'queue.phase.separation'],
  ['Measured the vocal before cleanup and conversion.', 'queue.phase.measureVocal'],
  ['Finding the starting loudness and phrase levels before processing.', 'vocalProcessing.analyzing'],
  ['Measuring sustained loudness and applying a fixed gain.', 'queue.phase.autoGain'],
  ['Shaping phrase levels with smooth, bounded gain changes.', 'queue.phase.gainRider'],
  ['Catching peaks, levelling phrases and softening sibilance.', 'queue.phase.guideDynamics'],
  ['Loading FRCRN vocal cleanup', 'queue.phase.cleaningVocal'],
  ['Loading vocal noise reduction.', 'vocalStages.denoise'],
  ['Loading vocal restoration.', 'queue.phase.restoration'],
  ['Removing stereo reverb.', 'queue.phase.melDereverb'],
  ['Applying the 95 Hz high-pass.', 'vocalStages.highPass'],
  ['Applying the 17 kHz low-pass.', 'vocalStages.lowPass'],
  ['Reducing vocal noise.', 'vocalStages.denoise'],
  ['Your video is ready.', 'video.ready'],
  ['The vocal separation tools are unavailable on this platform.', 'queue.status.unavailable'],
  ['Shifting the prepared guide before applying the selected voice.', 'mix.preSwapProgress'],
  ['Pitch-adjusted guide saved.', 'mix.preSwapSaved'],
  ['Choose a completed voice replacement with saved inputs.', 'mix.preSwapNeedsInputs'],
  ['The prepared vocal or backing is missing. Start from the original audio.', 'mix.preSwapNeedsSource'],
  ['This render did not save its voice settings. Start from the original audio.', 'mix.preSwapNeedsSource'],
  ['The original reference recording is missing. Start a new voice replacement.', 'mix.preSwapNeedsReference'],
  ['The converted vocal is missing. Start from the original audio.', 'mix.preSwapNeedsSource'],
  ['Stereo de-reverb cannot be installed on this system.', 'queue.status.unavailable'],
  ['Measuring sustained loudness and applying a fixed gain.', 'queue.phase.autoGain'],
  ['Shaping phrase levels with smooth, bounded gain changes.', 'queue.phase.gainRider'],
  ['Catching peaks, levelling phrases and softening sibilance.', 'queue.phase.guideDynamics'],
  ['Vulkan is unavailable. Retrying BS-RoFormer on CPU.', 'queue.phase.separationCpuFallback'],
  ['The Vulkan runner could not be installed. BS-RoFormer will use CPU.', 'queue.phase.separationCpuFallback'],
  ['Cutting rumble and reducing room sound or repeat echoes before conversion.', 'queue.phase.cleaningVocal'],
  ['Loading Seed-VC V2 accent and speech models', 'queue.phase.loadingAccent'],
  ['Loading the accent conversion tools', 'queue.phase.loadingAccent'],
  ['Applying the Polish reference accent to the spoken guide.', 'queue.phase.polishAccent'],
  ['Using the Polish reference recording for pronunciation. Listen back to check cadence and word timing.', 'queue.phase.accentReference'],
  ['Checking the accent-adjusted audio and matching the clip length', 'queue.phase.checkAccent'],
  ['Checking the converted audio before export', 'queue.phase.checkAudio'],
  ['Adding gentle EQ, compression, a touch of room reverb and peak control before mixing.', 'queue.phase.finishingVocal'],
  ['Model files are missing. Open setup to download them.', 'queue.setup.weightsMissing'],
  ['Install the local ACE-Step runner and compact models.', 'queue.setup.install'],
  ['Install BS-RoFormer and the ViperX vocal separation model.', 'queue.setup.install'],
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
  ['Add words to sing, or leave lyrics empty to write them from the prompt.', 'music.noLyrics'],
  ['Add lyrics, choose instrumental, or install prompt improvement in music setup.', 'music.lyricsRequired'],
  ['Add lyrics or install the optional lyrics writer in music setup.', 'music.lyricsRequired'],
  ['The lyrics writer could not start. Repair music setup or add your own lyrics.', 'music.lyricsRequired'],
  ['Could not write lyrics. Add your own lyrics or choose instrumental and retry.', 'music.manualLyrics'],
  ['Could not plan the song. Add lyrics or choose instrumental and retry.', 'music.manualLyrics'],
  ['The music engine stopped before the requested length. Try a shorter length or a different seed.', 'music.incompleteAudio'],
  ['Choose a My Voices recording with Polish set as its language to use accent conversion.', 'accentReference'],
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
  ["The accent model changed the clip's length too much. Try a shorter spoken phrase with less silence and a clear Polish recording.", 'queue.error.accentTiming'],
  ['Akustia could not finish this job.', 'queue.error.render'],
  ['Choose a musical key such as C major, F# minor or B♭ major.', 'transform.invalidKey'],
  ['Choose a different audio file for each reference.', 'transform.duplicateReference'],
  ['Use source recordings between 0.25 seconds and 10 minutes long.', 'transform.inputLength'],
  ['The source audio is empty.', 'transform.vocalNotReadable'],
  ['No usable audio was found. Choose a clear recording or adjust the reference levels.', 'transform.vocalNotReadable'],
  ['The edit end is past the end of the source recording.', 'transform.rangeOutside'],
  ['Choose an edit between 0.25 and 180 seconds long.', 'transform.rangeLength'],
  ['Choose a vocal clip no longer than 3 minutes.', 'transform.vocalTooLong'],
  ['Choose a cover length of 3 minutes or less, or use a shorter source.', 'transform.coverTooLong'],
  ['Choose a faster tempo or a cover no longer than 3 minutes.', 'transform.coverTooLong'],
  ['Keep the cover between half and twice the original length, or use a shorter source.', 'transform.coverRatio'],
  ['Choose a cover tempo between half and twice the source tempo.', 'transform.tempoTooFar'],
  ['A reference would need to move more than twice as fast or slow. Choose closer tempos.', 'transform.tempoTooFar'],
  ['Adjust the offsets so at least two references are audible in the mashup.', 'transform.offsetsHideReferences'],
  ['Adjust the offsets so at least two references are audible before the render ends.', 'transform.offsetsHideReferences'],
  ['The rendered audio did not match the source timeline. Retry this render.', 'transform.stageAudioTiming'],
  ['The repaired section did not cover the requested range.', 'transform.stageAudioTiming'],
  ['The source duration changed while preparing the audio.', 'transform.stageAudioTiming'],
]);

function localizedNumber(value) {
  return new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 1 }).format(value);
}

export function deviceLabel(value) {
  const id = String(value).toLowerCase();
  if (id === 'metal' || id === 'mps') return t('queue.device.apple');
  return ['auto', 'cpu', 'cuda', 'vulkan'].includes(id) ? t('queue.device.' + id) : value;
}

function backendText(value) {
  if (typeof value !== 'string' || !value) return null;
  const stepLimit = /^Choose 1 to (\d+) generation steps for this music profile\.$/.exec(value);
  if (stepLimit) return t('music.stepsRange', { max: stepLimit[1] });
  const checkpoint = /^(?:(Saved) vocal section|Vocal section) (\d+)\/(\d+)(?:\.\s*$|: (.*)$)/i.exec(value);
  if (checkpoint) {
    const detail = checkpoint[4] ? backendText(checkpoint[4]) : null;
    const stage = t(checkpoint[1] ? 'queue.savedVocalSection' : 'queue.vocalSection', {
      current: localizedNumber(Number(checkpoint[2])), total: localizedNumber(Number(checkpoint[3])),
    });
    return detail ? stage + ' · ' + detail : stage;
  }
  const key = detailKeys.get(value);
  if (key) return t(key);
  if (value === 'Removing reverb with stereo Mel-Band RoFormer.') return t('queue.phase.melDereverb');
  const sectionStep = /^(MossFormer2_(?:SE|SR)_48K|Noise reduction|Restoration): section (\d+) of (\d+)\.$/.exec(value);
  if (sectionStep) return t('queue.phase.mossformerStep', {
    model: t(['MossFormer2_SE_48K', 'Noise reduction'].includes(sectionStep[1]) ? 'vocalStages.denoise' : 'queue.phase.restoration'),
    current: localizedNumber(Number(sectionStep[2])),
    total: localizedNumber(Number(sectionStep[3])),
  });
  const steps = /^(?:Converting|Converted) section (\d+) · (\d+) of (\d+) processing steps$/.exec(value);
  if (steps) return t('queue.phase.conversionStep', {
    section: localizedNumber(Number(steps[1])),
    current: localizedNumber(Number(steps[2])),
    total: localizedNumber(Number(steps[3])),
  });
  const accentSteps = /^Rendering the accent-adjusted audio \((\d+) of (\d+) steps\)$/.exec(value);
  if (accentSteps) return t('queue.phase.accentStep', {
    current: localizedNumber(Number(accentSteps[1])),
    total: localizedNumber(Number(accentSteps[2])),
  });
  const restorationStep = /^Restoring vocals(?: with (?:Apollo|StoRM))? \((\d+) of (\d+)\)$/.exec(value);
  if (restorationStep) return t('queue.phase.mossformerStep', {
    model: t('queue.phase.restoration'),
    current: localizedNumber(Number(restorationStep[1])),
    total: localizedNumber(Number(restorationStep[2])),
  });
  const cleanupSteps = /^Cleaning vocals with FRCRN \((\d+) of (\d+)\)$/.exec(value);
  if (cleanupSteps) return t('queue.phase.frcrnStep', {
    current: localizedNumber(Number(cleanupSteps[1])),
    total: localizedNumber(Number(cleanupSteps[2])),
  });
  const device = /^Ready on (CPU|CUDA|Vulkan|Metal|MPS)\.$/i.exec(value);
  if (device) return t('queue.setup.readyOn', { device: deviceLabel(device[1]) });
  const accentLimit = /^Choose a song clip no longer than (\d+) seconds for Polish accent conversion\.$/.exec(value);
  if (accentLimit) return t('accentDuration', { seconds: localizedNumber(Number(accentLimit[1])) });
  if (value.startsWith('The selected ') && value.endsWith('device is unavailable. Open setup and choose CPU.')) {
    return t('queue.setup.deviceUnavailable');
  }
  if (/^Set up .+ (?:before (?:rendering|starting this job)|in Akustia setup)/i.test(value)) return t('queue.setup.install');
  if (value.startsWith('There is not enough disk space')) return t('queue.error.diskSpace');
  if (/^Could not download .+\. Check the internet connection and free disk space\.$/.test(value)) {
    return t('queue.error.downloadFile', { component: t('queue.downloadComponent') });
  }
  return null;
}

const failureKeys = {
  memory: 'logs.memory',
  disk_space: 'queue.error.diskSpace',
  dependency: 'logs.dependency',
  device: 'queue.setup.deviceUnavailable',
  arithmetic: 'queue.error.cpuRepair',
  invalid_audio: 'queue.error.invalidAudio',
  timeout: 'queue.error.audioTimeout',
  worker_start: 'logs.workerStart',
  filter_range: 'logs.filterRange',
  audio_timing: 'logs.audioTiming',
  damaged_download: 'logs.damagedDownload',
  permissions: 'logs.permissions',
  network: 'logs.network',
  decode_audio: 'logs.decodeAudio',
};

function phaseLabel(phase) {
  const id = String(phase || '').toLowerCase();
  if (id === 'restoring guide' || id === 'restoration') return t('logs.restoration');
  if (id === 'failed') return t('queue.status.failed');
  if (id === 'complete') return t('queue.status.completed');
  return Object.hasOwn(phaseKeys, id) ? t(phaseKeys[id]) : '';
}

function failureInfo(job) {
  const message = String(job.message || '');
  const previousExit = / exited with code (-?\d+)\./.exec(message);
  const previousRestoration = /^(?:MossFormer2_SR_48K|Apollo|StoRM).*exited with code /i.test(message);
  const stage = job.failed_stage || (previousRestoration ? 'restoring guide' : '');
  const reason = job.failure?.reason;
  const known = (Object.hasOwn(failureKeys, reason) && t(failureKeys[reason])) || backendText(message);
  const code = job.failure?.exit_code ?? (previousExit ? Number(previousExit[1]) : null);
  const advice = known || (previousRestoration || /restor/i.test(stage) ? t('logs.restorationRetry') :
    code !== null ? t('logs.workerRetry') : t('queue.error.render'));
  return { stage: phaseLabel(stage).replace(/[.!?]+$/, ''), advice, code, unknown: !known };
}

const issueKeys = {
  cpu_fallback: 'logs.cpuFallback',
  restoration_preserved: 'logs.restorationPreserved',
};

function stageDuration(entry) {
  const seconds = Math.round((new Date(entry.ended_at) - new Date(entry.at)) / 1000);
  if (!Number.isFinite(seconds) || seconds < 1) return '';
  const unit = seconds < 60 ? 'second' : 'minute';
  return new Intl.NumberFormat(getLanguage(), { style: 'unit', unit, maximumFractionDigits: 1 })
    .format(unit === 'second' ? seconds : seconds / 60);
}

function describeFailure(failure) {
  return [
    failure.stage && t('logs.stopped', { stage: failure.stage }),
    failure.unknown && t('logs.unknownCause'),
    failure.advice,
    Number.isInteger(failure.code) && t('logs.workerExit', { code: String(failure.code) }),
  ].filter(Boolean);
}

const assignmentLabels = {
  source: 'split.source', voice_reference: 'voiceProfile', replacement: 'replaceVocals',
  source_job: 'logs.jobId', stem: 'results.tracks', settings: 'split.advanced',
  options: 'split.advanced', stage: 'split.rerunStep', restoration: 'restoration.label',
  vocal_restoration: 'restoration.label', vocal_stages: 'vocalStages.compare', singer_split: 'split.advanced',
  singers: 'split.count', isolated: 'split.isolated', clustering: 'split.grouping',
  step: 'split.scan', smooth: 'split.smooth', min_turn: 'split.minTurn',
  echo: 'vocalStages.echo', high_pass: 'vocalStages.highPass', low_pass: 'vocalStages.lowPass', dereverb: 'vocalStages.dereverb',
  denoise: 'vocalStages.denoise', restore: 'vocalStages.restore', auto_gain: 'results.autoGain',
  gain_rider: 'results.gainRider', dynamics: 'results.dynamics', pitch: 'pitch.title',
  pitch_job_id: 'pitch.output', semitones: 'pitch.semitones', youtube: 'split.youtube',
  start: 'split.start', end: 'split.end', rights_confirmed: 'split.rights',
  profile_name: 'voiceProfile', recording_label: 'referenceTake', device: 'queue.device',
  mix_settings: 'mix.title', vocal_gain_db: 'vocalLevel', backing_gain_db: 'backingLevel',
  vocal_eq_compression: 'mix.dynamics', vocal_reverb: 'mix.reverb', mix_pitch: 'mix.pitch', mastering: 'mix.mastering',
  pre_swap_pitch: 'mix.preSwapPitch',
};

function assignmentLabel(key) {
  if (key === 'source_job') return t('logs.sourceJob');
  const token = assignmentLabels[key] || 'assignment.' + key;
  const label = t(token);
  return label === token ? key[0].toUpperCase() + key.slice(1).replaceAll('_', ' ') : label;
}

function assignmentRows(settings, prefix = []) {
  return Object.entries(settings || {}).flatMap(([key, value]) => {
    if (key === 'vocal_mask_requests') return [];
    if (value == null || value === '') return [];
    if (key === 'mask_tracks' || key === 'pitch_only' && !value) return [];
    if (key === 'vocal_masks' && Array.isArray(value)) {
      const stem = name => settings.mask_tracks?.[name] || artifactLabel(name);
      const seconds = new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 3 });
      return value.map(mask => [
        [t('mask.title'), stem(mask.source), seconds.format(mask.start) + '–' + seconds.format(mask.end) + ' s'].join(' / '),
        mask.action === 'move' ? t('mask.movingTo', { target: stem(mask.target) }) : t('mask.' + mask.action),
      ]);
    }
    if (key === 'assignments') return value.flatMap(item =>
      assignmentRows(Object.fromEntries(Object.entries(item).filter(([name]) => name !== 'stem')),
        [...prefix, artifactLabel(item.stem)]));
    const label = [...prefix, assignmentLabel(key)];
    if (Array.isArray(value) && (key === 'kept_stems' || key === 'reused_stems')) {
      return value.length ? [[label.join(' / '), value.map(artifactLabel).join(', ')]] : [];
    }
    if (typeof value === 'object' && !Array.isArray(value)) return assignmentRows(value, label);
    if (typeof value === 'boolean') value = t(value ? 'results.enabled' : 'results.disabled');
    else if (key === 'stem') value = artifactLabel(value);
    else if (key === 'vocal_restoration' || key === 'restoration') value = engineLabel(value);
    else if (key === 'clustering') value = t('split.' + value);
    else if (key === 'step') value = t(value === 0.1 ? 'split.detailed' : value === 0.25 ? 'split.balanced' : 'split.fast');
    else if (key === 'stage') value = t(value === 'restoration' ? 'split.restoreAndAnalyze' : 'split.analysisOnly');
    else if (key === 'device') value = deviceLabel(value);
    else if (key === 'vocal_eq_compression' || key === 'vocal_reverb') value = t('mix.' + value);
    else if (key === 'mastering' && Object.hasOwn(masteringPresets, value)) value = t(masteringPresets[value]);
    else if (key === 'mode' && ['manual', 'match', 'octave'].includes(value)) value = t('pitch.' + value);
    else if (key === 'singers' && value === 0) value = t('split.auto');
    else if (typeof value === 'number') value = localizedNumber(value);
    return [[label.join(' / '), String(value)]];
  });
}

function appendJobLog(parent, job, open, failure, scrollTop) {
  const entries = Array.isArray(job.stage_log) ? job.stage_log : [];
  if (!entries.length && !failure && !job.assignment) return;
  const log = element('details', 'advanced job-log');
  log.dataset.jobLog = '';
  log.open = open;
  log.append(element('summary', '', t('logs.title')));
  const list = element('ol', 'job-log-list');
  const summary = [t('logs.jobId', { id: job.id })];
  if (failure) summary.push(...describeFailure(failure));
  const settings = assignmentRows(job.assignment);
  if (settings.length) {
    const assignment = element('details', 'job-assignment');
    assignment.append(element('summary', '', t('logs.assignment')));
    const fields = element('dl');
    summary.push('', t('logs.assignment'));
    for (const [key, value] of settings) {
      fields.append(element('dt', '', key), element('dd', '', value));
      summary.push(key + ' = ' + value);
    }
    assignment.append(fields);
    log.append(assignment);
    summary.push('');
  }
  for (const entry of entries) {
    const label = phaseLabel(entry.phase);
    const failed = entry.phase === 'Failed';
    const detail = failed ? failure?.advice : backendText(entry.detail);
    const row = element('li');
    const time = new Date(entry.at);
    const validTime = Number.isFinite(time.getTime());
    if (validTime) {
      const stamp = element('time', '', time.toLocaleTimeString(getLanguage(), {
        hour: 'numeric', minute: '2-digit', second: '2-digit',
      }));
      stamp.dateTime = time.toISOString();
      row.append(stamp);
    }
    const content = element('div');
    const headline = label || detail || t('logs.activity');
    content.append(element('strong', '', headline));
    const duration = stageDuration(entry);
    if (duration) content.append(element('span', 'job-log-duration', duration));
    const descriptions = detail && detail !== headline ? [detail] : [];
    if (Number.isFinite(entry.progress) && entry.progress > 0 && entry.progress < 100) {
      descriptions.push(t('logs.progress', { percent: localizedNumber(entry.progress) }));
    }
    for (const line of descriptions) content.append(element('p', 'input-note', line));
    const issues = (Array.isArray(entry.issues) ? entry.issues : [])
      .filter(issue => Object.hasOwn(issueKeys, issue)).map(issue => t(issueKeys[issue]));
    for (const issue of issues) content.append(element('p', 'job-log-notice', issue));
    row.append(content);
    list.append(row);
    summary.push([validTime ? time.toISOString() : '', headline, duration, ...descriptions, ...issues]
      .filter(Boolean).join(' · '));
  }
  if (entries.length) log.append(list);
  else {
    const missing = t('logs.oldRun');
    log.append(element('p', 'input-note', missing));
    summary.push(missing);
  }
  if (Number.isInteger(failure?.code)) {
    log.append(element('p', 'input-note', t('logs.workerExit', { code: String(failure.code) })));
  }
  const download = element('button', 'text-button', t('logs.download'));
  download.type = 'button';
  download.addEventListener('click', () => {
    const url = URL.createObjectURL(new Blob([summary.join('\n') + '\n'], { type: 'text/plain;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'akustia-job-' + job.id + '.txt';
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  log.append(download);
  parent.append(log);
  list.scrollTop = scrollTop;
}

function showBackend(parent, raw, fallback) {
  const message = backendText(raw) || fallback;
  if (message) parent.append(element('p', '', message));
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
  return backendText(error.detail) || t(error.key);
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function appendVocalLevels(parent, levels, open) {
  if (!levels) return;
  const measurements = [
    ['queue.levels.before', levels.separated],
    ['queue.levels.guideInput', levels.guide_input],
    ['queue.levels.autoGain', levels.auto_gain],
    ['queue.levels.gainRider', levels.gain_rider],
    ['queue.levels.preSwap', levels.pre_swap],
    ['queue.levels.after', levels.finished],
  ].filter(([, entry]) => Number.isFinite(entry?.lufs) && Number.isFinite(entry?.true_peak_dbtp));
  if (!measurements.length) return;
  const details = element('details', 'input-note');
  details.dataset.vocalLevels = '';
  details.open = open;
  const line = (key, entry) => element('p', '', t(key, {
    lufs: localizedNumber(entry.lufs), peak: localizedNumber(entry.true_peak_dbtp),
  }));
  details.append(element('summary', '', t('queue.levels.label')),
    ...measurements.map(([key, measurement]) => line(key, measurement)));
  if (Number.isFinite(levels.auto_gain?.target_lufs)) {
    const mode = levels.auto_gain.target_mode === 'automatic' ? 'automatic' : 'vocalProcessing.manual';
    details.append(element('p', '', t('vocalProcessing.autoGainTarget', {
      mode: t(mode), lufs: localizedNumber(levels.auto_gain.target_lufs),
    })));
  }
  if (Number.isFinite(levels.gain_rider?.target_dbfs)) {
    const mode = levels.gain_rider.target_mode === 'automatic' ? 'automatic' : 'vocalProcessing.manual';
    details.append(element('p', '', t('vocalProcessing.riderSettings', {
      mode: t(mode), target: localizedNumber(levels.gain_rider.target_dbfs),
      range: localizedNumber(levels.gain_rider.range_db),
    })));
  }
  const thresholds = levels.pre_swap_thresholds;
  const thresholdLabels = [
    ['queue.levels.peakCompressor', thresholds?.peak_compressor_dbfs],
    ['queue.levels.phraseCompressor', thresholds?.phrase_compressor_dbfs],
    ['queue.levels.limiter', thresholds?.limiter_dbtp],
  ].filter(([, value]) => Number.isFinite(value))
    .map(([key, value]) => t(key, { level: localizedNumber(value) }));
  if (thresholdLabels.length) {
    details.append(element('p', '', t('queue.levels.preSwapThresholds', { thresholds: thresholdLabels.join(' · ') })));
  }
  if (Number.isFinite(levels.target_lufs) && Number.isFinite(levels.peak_ceiling_dbtp)) {
    details.append(element('p', '', t('queue.levels.target', {
      lufs: localizedNumber(levels.target_lufs), peak: localizedNumber(levels.peak_ceiling_dbtp),
    })));
  }
  if (Number.isFinite(levels.echo_delay_ms)) details.append(element('p', '', t('queue.levels.echo', {
    delay: localizedNumber(levels.echo_delay_ms),
  })));
  if (Number.isFinite(levels.limiter_dbtp)) {
    details.append(element('p', '', t('queue.levels.postSwapLimiter', { level: localizedNumber(levels.limiter_dbtp) })));
  }
  parent.append(details);
}

export async function request(path, { method = 'GET', body, signal } = {}) {
  const headers = {};
  if (method !== 'GET') headers['X-Mymio-Launchpad'] = '1';
  if (body instanceof Blob) {
    headers['Content-Type'] = 'application/octet-stream';
  } else if (body !== undefined && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(api + path, {
      method, body, headers, cache: 'no-store',
      signal: signal ?? (method === 'GET' ? AbortSignal.timeout(8000) : undefined),
    });
  } catch {
    throw new RequestError('queue.error.offline');
  }
  let data;
  try { data = await response.json(); } catch { /* Report an unreadable response. */ }
  if (!response.ok) {
    const detail = typeof data?.detail === 'string' ? data.detail :
      Array.isArray(data?.detail) ? data.detail.map(issue => issue.msg).filter(Boolean).join(' ') : data?.message;
    const stale = response.headers?.get?.('X-Akustia-Error') === 'conditioning_preview_changed';
    throw new RequestError(stale ? 'conditioning.previewChanged' :
      response.status === 404 ? 'queue.error.unavailable' : 'queue.error.request',
      response.status, typeof detail === 'string' && detail ? detail : null);
  }
  if (!data || typeof data !== 'object') throw new RequestError('queue.error.unreadable');
  if (method === 'POST' && response.status === 202 && data.id && data.kind !== 'setup' && active.has(data.status)) {
    document.dispatchEvent(new CustomEvent('akustia:render-queued', { detail: data }));
  }
  return data;
}

export function artifactLabel(name) {
  const replacement = name.startsWith('replacement-');
  const singer = singerArtifact.exec(replacement ? name.slice(12) : name);
  if (singer) return t(replacement ? 'split.replacedSinger' : 'split.singer', { number: localizedNumber(Number(singer[1])) });
  const stage = /^(prepared|pitched|converted)-singer-(\d+)\.flac$/.exec(name);
  if (stage) return t('results.' + stage[1] + 'Singer', { number: localizedNumber(Number(stage[2])) });
  return t(Object.hasOwn(artifactKeys, name) ? artifactKeys[name] : 'queue.artifact.generic');
}

function jobTitle(job) {
  if (job.kind === 'mastering') return t('mix.mastering');
  if (job.recovery_action) return t('results.recovery.' + job.recovery_action,
    { action: jobTitle({ ...job, recovery_action: undefined }) });
  if (job.rerun_from === 'pre_swap_pitch') return t('mix.pitchRetake');
  if (job.rerun_from) return t(job.rerun_from === 'restoration' ? 'split.restoreAndAnalyze' : 'split.analysisRerun');
  if (job.kind === 'remix') return t('mix.remix');
  if (job.kind === 'split' && job.assignment?.vocal_masks?.length) return t('split.maskVersion');
  if (job.kind === 'split' && job.assignment?.prepare_only) return t('split.prepareOne');
  if (job.kind === 'split-replace' && job.assignment?.base_version_id) return t('split.changeSelected');
  if (job.kind === 'pitch' && job.pitch_origin) return t('split.pitchJob', { track: artifactLabel(job.pitch_origin.stem) });
  if (job.kind === 'video') {
    const options = job.assignment?.video_options;
    return t(options?.edit_only ? 'video.editedVersion' : options?.trim_only ? 'video.trimmedVersion' :
      options?.crop_only ? 'video.croppedVersion' : 'video.title');
  }
  if (job.kind === 'lyric-timing') return t('video.timingJob');
  if (job.kind === 'audio-import') return t('resultsWorkspace.youtubeImport');
  if (transformTools.includes(job.kind)) return t('transform.' + job.kind);
  if (job.kind === 'setup') return t('queue.job.setup', { model: engineLabel(job.engine) });
  return t(jobKinds.has(job.kind) ? 'queue.job.' + job.kind : 'queue.job.generic');
}

function sourceLabel(job) {
  const assignment = job.assignment;
  const source = job.render_details?.source;
  const file = source?.file_name || assignment?.source?.file_name;
  if (typeof file === 'string' && file.trim()) return file.trim();
  if (source?.tracks?.length || assignment?.sources?.length) {
    const names = (source?.tracks || assignment.sources).map(track => track.file_name || track.name)
      .filter(name => typeof name === 'string' && name.trim());
    if (names.length) return names.length === 1 ? names[0] : t('transform.sourceSummary', {
      file: names[0], count: localizedNumber(names.length - 1),
    });
  }
  const youtube = source?.youtube || assignment?.source?.youtube;
  if (typeof youtube?.title === 'string' && youtube.title.trim()) return youtube.title.trim();
  const youtubeUrl = typeof youtube === 'string' ? youtube : youtube?.url;
  if (typeof youtubeUrl === 'string') {
    try {
      const id = new URL(youtubeUrl).searchParams.get('v');
      if (id) return 'YouTube · ' + id;
    } catch { /* Older jobs may still contain an incomplete URL. */ }
    return 'YouTube';
  }
  const text = [source?.prompt, source?.lyrics, assignment?.prompt, assignment?.lyrics]
    .find(value => typeof value === 'string' && value.trim());
  if (!text) return '';
  const theme = job.kind === 'music' ? text.match(/(?:^|,\s*)lyrical theme:\s*([^\r\n]+)/i)?.[1] : undefined;
  const line = theme?.trim() || text.split(/\r?\n/).map(part => part.trim())
    .find(part => part && !/^\[[^\]]+\]$/.test(part)) || '';
  return line.length > 95 ? line.slice(0, 94).trimEnd() + '…' : line;
}

function versionChange(job, parent) {
  const parts = [];
  const before = parent?.singer_split || {};
  if (job.rerun_from === 'restoration') {
    parts.push(t(job.vocal_restoration ? 'restoration.job' : 'results.restorationOff',
      { model: engineLabel(job.vocal_restoration) }));
  }
  if (job.rerun_from && parent && job.singer_split) {
    const after = job.singer_split;
    const compare = [
      ['singers', 'split.count', value => value ? localizedNumber(value) : t('split.auto')],
      ['clustering', 'split.grouping', value => t('split.' + value)],
      ['step', 'split.scan', value => t(value === 0.1 ? 'split.detailed' : value === 0.25 ? 'split.balanced' : 'split.fast')],
      ['min_turn', 'split.minTurn', localizedNumber],
      ['smooth', 'split.smooth', value => t(value ? 'results.enabled' : 'results.disabled')],
    ];
    for (const [key, label, format] of compare) {
      if (after[key] != null && after[key] !== before[key]) parts.push(t('results.changeValue', {
        setting: t(label), value: format(after[key]),
      }));
    }
  }
  if (job.kind === 'pitch' && Number.isFinite(job.pitch_result?.semitones)) {
    parts.push(t('pitch.applied', { semitones: new Intl.NumberFormat(getLanguage(), {
      maximumFractionDigits: 1, signDisplay: 'exceptZero',
    }).format(job.pitch_result.semitones) }));
  }
  if (job.rerun_from === 'pre_swap_pitch' && Number.isFinite(job.pre_swap_pitch)) {
    parts.push(t('results.changeValue', { setting: t('mix.preSwapPitch'), value: t('pitch.applied', {
      semitones: new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 2, signDisplay: 'exceptZero' })
        .format(job.pre_swap_pitch),
    }) }));
  }
  const trim = job.assignment?.video_options?.trim;
  if (job.kind === 'video' && trim) {
    const seconds = new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 3 });
    parts.push(t('results.changeValue', { setting: t('video.trimTime'),
      value: seconds.format(trim.start) + '–' + seconds.format(trim.end) + ' ' + t('secondsShort') }));
  }
  return parts.length ? parts.join(' · ') : jobTitle(job);
}

function versionName(job, parent) {
  if (job.version_name) return job.version_name;
  const date = versionTime(job);
  if (!date || !job.parent_job_id) return jobTitle(job);
  const title = job.rerun_from === 'restoration'
    ? versionChange(job, parent).split(' · ')[0]
    : job.rerun_from === 'analysis' && parent
      ? versionChange(job, parent).split(' · ')[0]
      : jobTitle(job);
  return t('results.autoName', {
    change: title, when: date.toLocaleString(getLanguage(), { dateStyle: 'short', timeStyle: 'medium' }),
  });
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

export function renderRestorationChoice(select, hint, catalog, selected) {
  for (const option of select.options) {
    const label = t(restorationOptions[option.value].label);
    const available = restorationAvailable(catalog, option.value);
    const text = available ? label : t('restoration.unavailableOption', { model: label });
    if (option.textContent !== text) option.textContent = text;
    option.disabled = !available && option.value !== selected;
  }
  select.value = selected;
  const text = t(restorationAvailable(catalog, selected) ? restorationOptions[selected].help : 'restoration.unavailable');
  if (hint.textContent !== text) hint.textContent = text;
}

export function attachQueue(updateCatalog, getCurrentTask, getRestoration, selectRestoration, openQuickVideo, getVocalStages,
  assignSingers, openPitch, showQueue, reuseMusicSettings, openMusicTransform, openAudioWorkflow, reuseVocalSettings) {
  const cards = new Map();
  const families = new Map();
  const setupRequests = new Set();
  const cancelRequests = new Set();
  const recoveryRequests = new Set();
  const recoveryErrors = new Map();
  const renderNotices = new Map();
  let renderNoticeSignature;
  const notices = new Map();
  const noticeSignatures = new Map();
  const deviceSelections = new Map();
  const groupsByStatus = new Map();
  const olderJobs = new Map();
  let jobs = [];
  let recentJobs = [];
  let queuePositionsAvailable = false;
  let nextQueueCursor = null;
  let queuePageLoaded = false;
  let queuePagePending = false;
  let queueSearch = '';
  const searchedJobs = new Map();
  const searchMatches = new Set();
  let searchCursor = null;
  let searchTimer;
  let searchRequest;
  let searchPending = false;
  let searchLoaded = false;
  const fullHistorySearch = () => Boolean(queueSearch.trim() && catalog?.render_history_search);
  let queueOrder = 'newest';
  let pinnedJob;
  let catalog;
  let nextCatalogCheck = 0;
  let timer;
  let refreshRequest;
  let setupSignature;
  let activePage = true;
  let connected = null;
  let queueLoaded = false;
  let queueUnavailable = false;
  let queueFilter = 'all';
  const linkedJob = new URLSearchParams(location.search).get('job');
  let linkedJobOpened = false;
  let linkedJobRequested = false;
  const setupDialog = byId('setup');
  const storageDialog = byId('storage-dialog');
  const storageImports = byId('storage-clean-imports');
  const storageRender = byId('storage-render');
  const storageInputs = byId('storage-forget-inputs');
  const storageCheckpoints = byId('storage-clear-checkpoints');
  const storageSummary = byId('storage-retry-summary');
  const storageConfirm = byId('storage-confirm');
  const storageConfirmMessage = byId('storage-confirm-message');
  const storageConfirmButton = byId('storage-confirm-submit');
  let storageBusy = false;
  let storageSelection;
  let unusedImports = 0;
  let unusedBytes = 0;
  let savedStorage;
  let storageRequest = 0;

  function storageSize(bytes) {
    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    const power = Math.min(units.length - 1, bytes > 0 ? Math.floor(Math.log(bytes) / Math.log(1024)) : 0);
    return new Intl.NumberFormat(getLanguage(), { maximumFractionDigits: 1 }).format(bytes / 1024 ** power) +
      ' ' + units[power];
  }

  function renderStorageChoices() {
    const selected = storageRender.value;
    const known = new Map(jobs.map(job => [job.id, job]));
    const finished = jobs.filter(job => job.status === 'completed' && (job.retry_available || job.retry_inputs_removed) &&
      !['setup', 'audio-import', 'lyric-timing'].includes(job.kind));
    storageRender.replaceChildren(new Option(t(finished.length ? 'queueReview.chooseRender' :
      'resultsWorkspace.storageNoRenders'), ''), ...finished.map(job => {
      const parent = known.get(job.parent_job_id);
      return new Option([sourceLabel(job), versionName(job, parent)].filter(Boolean).join(' · '), job.id);
    }));
    if (finished.some(job => job.id === selected)) storageRender.value = selected;
    storageRender.disabled = storageBusy || finished.length === 0 || !catalog?.retry_storage_breakdown;
    updateStorageButtons();
  }

  function updateStorageButtons() {
    const disabled = storageRender.disabled || !storageRender.value || savedStorage?.busy;
    storageInputs.disabled = disabled || !savedStorage?.sources?.count;
    storageCheckpoints.disabled = disabled || !savedStorage?.checkpoints?.count;
  }

  function categorySummary(category) {
    const saved = savedStorage?.[category];
    return { count: localizedNumber(saved?.count || 0), size: storageSize(saved?.bytes || 0),
      free: storageSize(saved?.reclaimable_bytes || 0) };
  }

  async function loadRetryStorage() {
    const generation = ++storageRequest;
    const id = storageRender.value;
    savedStorage = undefined;
    updateStorageButtons();
    storageSummary.textContent = catalog?.retry_storage_breakdown ? '' : t('queueUx.storageUpgrade');
    if (!id || !catalog?.retry_storage_breakdown) return;
    storageSummary.textContent = t('queueUx.storageChecking');
    try {
      const response = await request(`/jobs/${encodeURIComponent(id)}/retry-storage`);
      if (generation !== storageRequest) return;
      savedStorage = response;
      storageSummary.textContent = [
        t('queueUx.sourceCopiesSize', categorySummary('sources')),
        t('queueUx.checkpointsSize', categorySummary('checkpoints')),
        savedStorage.busy ? t('queueUx.storageBusy') : '',
      ].filter(Boolean).join(' ');
      updateStorageButtons();
    } catch (error) {
      if (generation === storageRequest) storageSummary.textContent = localizeRequestError(error);
    }
  }

  async function updateStorage(selection) {
    if (storageBusy) return;
    storageBusy = true;
    storageImports.disabled = true;
    renderStorageChoices();
    showNotice('storage-status', null);
    try {
      if (selection) {
        const body = { confirm: true };
        if (selection.category) body.category = selection.category;
        const removed = await request(selection.path, { method: 'POST', body });
        await refreshAfterChange();
        showNotice('storage-status', (removed.removed ?? removed.removed_imports) > 0 ?
          'resultsWorkspace.storageSaved' : 'queueUx.storageNothingRemoved');
      }
      const result = await request('/storage');
      unusedImports = result.unused_imports || 0;
      unusedBytes = result.unused_bytes || 0;
      storageImports.textContent = t('resultsWorkspace.storageRemove', { count: localizedNumber(unusedImports) });
      byId('storage-unused-summary').textContent = t('queueUx.unusedImportSize', { size: storageSize(unusedBytes) });
    } catch (error) {
      showNotice('storage-status', error);
    } finally {
      storageBusy = false;
      storageImports.disabled = unusedImports === 0;
      renderStorageChoices();
      void loadRetryStorage();
    }
  }

  byId('open-storage').addEventListener('click', () => {
    storageDialog.showModal();
    void updateStorage();
  });
  function confirmStorageChange(path, key, replacements, returnFocus, category) {
    storageSelection = { path, returnFocus, category };
    storageConfirmMessage.textContent = t(key, replacements);
    storageConfirm.showModal();
    byId('storage-confirm-cancel').focus();
  }
  storageRender.addEventListener('change', loadRetryStorage);
  storageImports.addEventListener('click', () => confirmStorageChange('/storage/cleanup', 'queueUx.confirmImports',
    { count: localizedNumber(unusedImports), size: storageSize(unusedBytes) }, storageImports));
  for (const [button, category, key] of [[storageInputs, 'sources', 'queueUx.confirmSources'],
    [storageCheckpoints, 'checkpoints', 'queueUx.confirmCheckpoints']]) {
    button.addEventListener('click', () => {
      if (storageRender.value && savedStorage?.[category]?.count) {
        confirmStorageChange(`/jobs/${encodeURIComponent(storageRender.value)}/forget-inputs`, key,
          { ...categorySummary(category), name: storageRender.selectedOptions[0].textContent }, button, category);
      }
    });
  }
  byId('storage-confirm-cancel').addEventListener('click', () => storageConfirm.close());
  storageConfirmButton.addEventListener('click', () => {
    const selection = storageSelection;
    if (!selection || storageBusy) return;
    storageConfirm.close();
    void updateStorage(selection);
  });
  storageConfirm.addEventListener('close', () => {
    const target = storageSelection?.returnFocus;
    storageSelection = undefined;
    (target && !target.disabled ? target : byId('storage-dialog').querySelector('button'))?.focus();
  });
  const setupTask = byId('setup-task');
  const setupRestoration = byId('setup-restoration');
  let setupView = 'choose';
  let setupRequiredEngines;
  let setupFromEditor = false;
  const rerun = bindSplitRerun({
    getCatalog: () => catalog, renderRestorationChoice, request, localizeRequestError,
    openSetup: engines => openSetup(true, 'split-isolated', engines), refresh: () => refreshAfterChange(),
  });
  const remix = bindRemix({ request, localizeRequestError, artifactLabel,
    getCatalog: () => catalog, getJobs: () => jobs, setupPitch: () => openSetup(true, 'pitch'),
    setupMastering: () => openSetup(true, 'mastering'),
    async refresh(queued) {
      await refreshAfterChange();
      if (queued?.id) results.selectQueued(queued.id);
    },
  });
  const retake = bindPreSwapRetake({
    request, localizeRequestError, getCatalog: () => catalog, setupPitch: () => openSetup(true, 'pitch'),
    setupMastering: () => openSetup(true, 'mastering'),
    async refresh(queued) {
      await refreshAfterChange();
      results.selectQueued(queued.id);
    },
  });
  const openFinishedVideoCrop = bindFinishedVideoCrop({
    available: () => Boolean(catalog?.quick_video_crop), request, localizeRequestError,
    async onQueued(queued) {
      await refreshAfterChange();
      results.selectQueued(queued.id);
    },
  });
  const openFinishedVideoTrim = bindFinishedVideoTrim({
    available: () => Boolean(catalog?.quick_video_trim), request, localizeRequestError,
    async onQueued(queued) {
      await refreshAfterChange();
      results.selectQueued(queued.id);
    },
  });
  const openFinishedVideoEdit = bindFinishedVideoEdit({
    available: () => Boolean(catalog?.quick_video_edit), request, localizeRequestError,
    async onQueued(queued) {
      await refreshAfterChange();
      results.selectQueued(queued.id);
    },
  });
  const openVocalMasks = bindVocalMasks({
    available: () => catalog?.vocal_masks === true, request, localizeRequestError, artifactLabel,
    async onQueued(queued) {
      await refreshAfterChange();
      results.selectQueued(queued.id);
    },
  });
  const results = bindResults({
    getJobs: () => jobs, getCatalog: () => catalog, jobTitle, versionName, versionChange, sourceLabel, artifactLabel,
    phaseLabel, failureInfo,
    request, refreshJobs: () => refreshAfterChange(), localizeRequestError,
    openQuickVideo, openFinishedVideoCrop, openFinishedVideoTrim, openFinishedVideoEdit, openVocalMasks, openPitch,
    assignSingers, openRemix: remix.open,
    openPreSwapRetake: retake.open, openRerun: rerun.open,
    reuseMusicSettings, openMusicTransform, openAudioWorkflow, reuseVocalSettings,
    openMasteringSetup: () => openSetup(true, 'mastering'),
    renderLog(parent, job) {
      appendJobLog(parent, job, job.status === 'failed', job.status === 'failed' ? failureInfo(job) : null, 0);
      appendVocalLevels(parent, job.vocal_levels, false);
    },
  });

  function renderTaskChoice(preferred = setupTask.value) {
    const current = getCurrentTask();
    const backing = musicTask('transform-backing', preferredMusicProfile(catalog, true));
    const choices = Object.entries(tasks).filter(([id, task]) =>
      (!task.selectionOnly || id === preferred || id === current || id === backing) &&
      (id !== 'transform-backing' || backing === id || id === preferred || id === current) &&
      (id !== 'replace-accent' || supportsPolishAccent(catalog)) &&
      (!task.requiresRemix || catalog?.remix_available !== false) &&
      (id !== 'quick-video' || catalog?.quick_video) &&
      (id !== 'mastering' || catalog?.engines?.[MASTERING_ENGINE]));
    const values = new Set(choices.map(([id]) => id));
    setupTask.replaceChildren(...choices.map(([id, task]) => {
      const duplicate = choices.some(([otherId, other]) => otherId !== id && other.label === task.label);
      const label = duplicate && task.models[0]?.startsWith('ace-step')
        ? t(task.label) + ' · ' + engineLabel(task.models[0]) : t(task.label);
      return new Option(label, id);
    }));
    setupTask.value = values.has(preferred) ? preferred : values.has(current) ? current : choices[0][0];
    showTaskNote();
  }

  function showTaskNote() {
    const task = tasks[setupTask.value];
    byId('setup-task-note').textContent = t(task.note || 'guide.input.' + task.input);
  }

  function showSetupStep(view) {
    setupView = view;
    if (view === 'choose') {
      setupRequiredEngines = undefined;
      setupFromEditor = false;
      byId('setup-optional').open = false;
    }
    byId('setup-choose').hidden = view !== 'choose';
    byId('setup-models').hidden = view === 'choose';
    if (view === 'choose') {
      setupTask.focus();
    } else {
      renderSetup();
      byId('setup-model-title').focus();
    }
  }

  function openSetup(forCurrentTask = false, task = getCurrentTask(), requiredEngines) {
    if (setupDialog.open) return;
    setupRequiredEngines = requiredEngines;
    setupFromEditor = forCurrentTask;
    renderTaskChoice(task);
    // Set the initial panel before entering the native dialog tab sequence.
    byId('setup-choose').hidden = forCurrentTask;
    byId('setup-models').hidden = !forCurrentTask;
    setupDialog.showModal();
    showSetupStep(forCurrentTask ? 'task' : 'choose');
  }

  function showNotice(id, notice) {
    notices.set(id, notice);
    const node = byId(id);
    const failure = notice instanceof Error;
    const text = failure ? localizeRequestError(notice) : notice ? t(notice) : '';
    const signature = JSON.stringify([getLanguage(), text, failure]);
    if (signature === noticeSignatures.get(id)) return;
    noticeSignatures.set(id, signature);
    node.textContent = text;
    node.hidden = !text;
    node.classList.toggle('error', failure);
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
      ? t('queue.cancelSetup', { model: engineLabel(job.engine) })
      : t('queue.cancelJob', { title }));
    cancel.addEventListener('click', async () => {
      if (cancelRequests.has(job.id)) return;
      showNotice(statusId, null);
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

  function updateJob(row, job, versions, latestCompleted, position, elapsed, compact, familyTitle, videoSource) {
    const parent = versions.find(item => item.id === job.parent_job_id);
    const title = versionName(job, parent);
    const when = versionTime(job);
    const finished = job.finished_at && versionTime({ created_at: job.finished_at });
    const heading = element('div', 'job-heading');
    const identity = element('div');
    const jobHeading = element('h5', '', title);
    jobHeading.id = 'render-title-' + job.id;
    row.setAttribute('aria-labelledby', jobHeading.id);
    jobHeading.classList.toggle('visually-hidden', !compact && title === familyTitle);
    identity.append(jobHeading);
    const timestamps = element('p', 'job-time job-timestamps');
    if (when) {
      const label = when.toLocaleString(getLanguage(), { dateStyle: 'medium', timeStyle: 'short' });
      const time = element('time', 'job-time', t('queueReview.addedAt', { time: label }));
      time.dateTime = when.toISOString();
      timestamps.append(time);
    }
    if (finished) {
      const label = finished.toLocaleString(getLanguage(), { dateStyle: 'medium', timeStyle: 'short' });
      const time = element('time', 'job-time', t('queueReview.finishedAt', { time: label }));
      time.dateTime = finished.toISOString();
      timestamps.append(time);
    }
    if (timestamps.childElementCount) identity.append(timestamps);
    if (videoSource) identity.append(element('p', 'job-time', t('renderQueue.videoFrom', { source: videoSource })));
    const focusedAction = row.contains(document.activeElement) ? document.activeElement.dataset.queueAction : '';
    const jobStatus = cancelRequests.has(job.id) ? 'cancelling' : statuses.has(job.status) ? job.status : 'pending';
    heading.append(identity, element('span', 'badge ' + jobStatus, t('queue.status.' + jobStatus)));
    row.replaceChildren(heading);
    const state = element('div', 'job-state');
    const phase = String(job.phase || '').toLowerCase();
    let phaseKey = Object.hasOwn(phaseKeys, phase) ? phaseKeys[phase] : null;
    if (job.status === 'failed' && phase !== 'interrupted') phaseKey = 'queue.error.render';
    else if (job.status === 'completed') phaseKey = job.kind === 'video' ? 'video.ready' :
      job.kind === 'setup' ? 'queue.phase.modelReady' : job.kind === 'lyric-timing' ? 'video.timingReady' : 'queue.phase.audioReady';
    else if (!phaseKey && job.status === 'running') phaseKey = 'queue.phase.starting';
    const failed = job.status === 'failed' && phase !== 'interrupted' ? failureInfo(job) : null;
    if (failed && (!compact || failed.stage)) {
      if (failed.stage) state.append(element('p', 'job-phase-error', t('renderQueue.failedStep', { stage: failed.stage })));
      if (!compact) state.append(element('p', 'job-message', failed.advice));
    } else if (jobStatus === 'cancelling') {
      state.append(element('p', 'job-message', t('renderQueue.stopping')));
    } else if (jobStatus === 'running' || jobStatus === 'failed') {
      showBackend(state, job.message || job.phase, phaseKey && t(phaseKey));
    }
    if (jobStatus === 'running') {
      const progress = element('progress');
      progress.max = 100;
      const label = element('p', 'job-progress-label');
      if (Number.isFinite(job.progress)) {
        progress.value = Math.max(0, Math.min(100, job.progress));
        label.append(element('span', '', t('logs.progress', { percent: localizedNumber(Math.round(progress.value)) })));
      }
      if (elapsed) {
        const unit = elapsed < 60 ? 'second' : 'minute';
        const duration = new Intl.NumberFormat(getLanguage(), { style: 'unit', unit })
          .format(unit === 'second' ? elapsed : Math.floor(elapsed / 60));
        label.append(element('span', '', t('renderQueue.elapsed', { duration })));
      }
      if (label.childElementCount) state.append(label);
      progress.setAttribute('aria-label', t('queue.progress', { title }));
      state.append(progress);
    }
    if (jobStatus === 'queued' && position) {
      state.append(element('p', 'input-note', t('queue.position', { position: localizedNumber(position) })));
    }
    if (job.resume_stage && ['failed', 'cancelled'].includes(jobStatus)) {
      const key = 'results.checkpoint.' + job.resume_stage;
      const stage = t(key);
      if (stage !== key) state.append(element('p', 'input-note', t('renderQueue.checkpoint', { stage })));
    }
    if (state.childElementCount) row.append(state);
    const actions = element('div', 'job-actions');
    if ((job.status === 'failed' || job.status === 'cancelled') && canRecover(job)) {
      const modes = recoveryModes(job);
      const hasRecovery = modes.includes('resume') || modes.includes('stage');
      for (const mode of modes.filter(mode => !hasRecovery || mode !== 'retry')) {
        const control = element('button', !actions.childElementCount && !compact ? 'button primary' : 'button secondary', t('results.' + mode));
        control.type = 'button';
        control.dataset.queueAction = mode;
        control.title = t(recoveryHelp(mode));
        control.disabled = recoveryRequests.has(job.id) || recoveryPending(job, job.kind === 'video' ? jobs : versions);
        control.addEventListener('click', async () => {
          if (recoveryRequests.has(job.id)) return;
          recoveryErrors.delete(job.id);
          recoveryRequests.add(job.id);
          renderJobs();
          try {
            const queued = await queueRecovery(request, job, mode);
            const follow = !byId('renders-panel').hidden && document.activeElement === row;
            if (follow) queueFilter = 'all';
            await refreshAfterChange();
            if (follow && (document.activeElement === row || document.activeElement === document.body)
              && !byId('renders-panel').hidden) void focusRender(queued);
          } catch (error) {
            recoveryErrors.set(job.id, error);
          } finally {
            recoveryRequests.delete(job.id);
            renderJobs();
          }
        });
        actions.append(control);
      }
    }
    if (latestCompleted && latestCompleted.id !== job.id) {
      const review = element('button', 'button secondary', t('queue.previousResult'));
      review.type = 'button';
      review.dataset.queueAction = 'previous';
      review.addEventListener('click', () => results.open(latestCompleted.id, { exact: true }));
      actions.append(review);
    }
    const video = job.kind === 'video' && job.status === 'completed' && job.artifacts?.some(track => track.name === 'quick-video.mp4');
    const hasResults = job.dry_artifact || job.status === 'completed' && job.kind !== 'lyric-timing' && job.artifacts?.length;
    const label = video ? 'renderQueue.watchVideo' : hasResults ? 'results.open' : 'renderQueue.inspect';
    const review = element('button', hasResults && !compact ? 'button primary' : 'button secondary', t(label));
    review.type = 'button';
    review.dataset.queueAction = 'details';
    review.addEventListener('click', () => results.open(job.id, { exact: true }));
    actions.append(review);
    if (video) {
      const download = element('a', 'button secondary', t('renderQueue.downloadVideo'));
      download.href = api + '/jobs/' + encodeURIComponent(job.id) + '/assets/quick-video.mp4';
      download.download = videoDownloadName(job, sourceLabel(job), title);
      download.dataset.queueAction = 'download';
      actions.append(download);
    }
    if ((job.status === 'queued' || job.status === 'running') && job.can_cancel !== false) {
      const cancel = cancelButton(job, title, 'queue-action-status');
      cancel.dataset.queueAction = 'cancel';
      actions.append(cancel);
    }
    row.append(actions);
    if (recoveryErrors.has(job.id)) {
      const warning = element('p', 'form-status error job-recovery-error', localizeRequestError(recoveryErrors.get(job.id)));
      warning.setAttribute('role', 'alert');
      row.append(warning);
    }
    if (focusedAction) {
      const control = row.querySelector('[data-queue-action="' + focusedAction + '"]');
      (control && !control.disabled ? control : row).focus({ preventScroll: true });
    }
    if (job.kind === 'split' && job.status === 'completed' && !job.assignment?.prepare_only && !job.assignment?.vocal_masks) {
      const count = (job.artifacts || []).filter(artifact => singerArtifact.test(artifact.name)).length;
      const expected = job.singer_split?.singers;
      if (!count) state.append(element('p', 'input-note', t('split.noSolo')));
      else if (expected && count !== expected) state.append(element('p', 'input-note', t('split.countMismatch', {
        actual: localizedNumber(count), expected: localizedNumber(expected),
      })));
      if (state.childElementCount && !row.contains(state)) row.insertBefore(state, actions);
    }
  }

  function renderJobs() {
    const target = byId('jobs');
    const byJobId = new Map(jobs.map(job => [job.id, job]));
    const ids = new Set(byJobId.keys());
    const groups = new Map();
    for (const id of recoveryErrors.keys()) if (!ids.has(id)) recoveryErrors.delete(id);
    for (const job of jobs) {
      if (job.kind === 'setup') continue;
      const root = renderGroupId(job, ids, byJobId);
      if (!groups.has(root)) groups.set(root, []);
      groups.get(root).push(job);
    }
    for (const [id, family] of families) if (!groups.has(id)) {
      family.node.remove();
      families.delete(id);
    }
    const place = (parent, nodes) => {
      nodes.forEach((node, index) => {
        if (parent.children[index] !== node) parent.insertBefore(node, parent.children[index] || null);
      });
      while (parent.children.length > nodes.length) parent.lastElementChild.remove();
    };
    const counts = { all: 0, active: 0, attention: 0, finished: 0, videos: 0 };
    const normalizedSearch = value => value.toLowerCase().replaceAll('ł', 'l').normalize('NFD').replace(/\p{Diacritic}/gu, '');
    const query = normalizedSearch(queueSearch).trim().split(/\s+/).filter(Boolean);
    const queued = queuePositionsAvailable ? [] :
      jobs.filter(job => job.status === 'queued' && !cancelRequests.has(job.id)).slice().reverse();
    const fallbackPositions = new Map(queued.map((job, index) => [job.id, index + 1]));
    const positionOf = job => job.queue_position ?? fallbackPositions.get(job.id);
    const firstQueued = (first, second) => (positionOf(first) ?? Infinity) - (positionOf(second) ?? Infinity)
      || (versionTime(first)?.getTime() || 0) - (versionTime(second)?.getTime() || 0);
    const timeOf = job => versionTime(job)?.getTime() || 0;
    const shownCards = new Set();
    const visibleGroups = new Map();
    for (const [id, versions] of groups) {
      versions.sort((first, second) => timeOf(second) - timeOf(first));
      const root = versions.find(item => item.id === id) || versions[0];
      const video = root.kind === 'video';
      const input = video && byJobId.get(root.assignment?.source_job || root.parent_job_id);
      const song = video && byJobId.get(root.song_job_id);
      const videoSource = video && (sourceLabel(root) || input?.version_name || (input && sourceLabel(input))
        || song?.version_name || (song && sourceLabel(song)));
      const title = root.version_name || (video ? versionName(root, input) : sourceLabel(root) || jobTitle(root));
      const matches = query.length ? versions.filter(version => {
        const plan = version.render_details;
        const references = plan?.voices?.map(voice => voice.reference) ?? [
          version.assignment?.voice_reference, ...(version.assignment?.assignments ?? []).map(track => track.voice_reference),
        ];
        const voices = references.flatMap(voice => [voice?.profile_name, voice?.recording_label]);
        const prompt = version.kind === 'music' ? plan?.source?.prompt ?? version.assignment?.prompt : '';
        const search = normalizedSearch([title, sourceLabel(root), sourceLabel(version), prompt, version.version_name || '',
          jobTitle(version), videoSource || '', plan?.replacement?.file_name ?? version.assignment?.replacement?.file_name, ...voices].join(' '));
        return searchMatches.has(version.id) || query.every(term => search.includes(term));
      }) : versions;
      if (!matches.length) continue;
      const inProgress = versions.filter(item => active.has(item.status));
      const rendering = inProgress.find(item => item.status === 'running' || item.status === 'cancelling');
      const next = inProgress.filter(item => item.status === 'queued').sort(firstQueued)[0];
      const superseded = new Set(versions.filter(item => item.recovery_action && item.status !== 'cancelled')
        .map(item => item.parent_job_id));
      const stopped = versions.find(item => ['failed', 'cancelled'].includes(item.status) && !superseded.has(item.id));
      const complete = preferredResult(versions, root);
      const normal = rendering || next || (stopped && (!complete || timeOf(stopped) >= timeOf(complete))
        ? stopped : complete) || versions[0];
      counts.all++;
      if (inProgress.length) counts.active++;
      if (stopped) counts.attention++;
      if (complete) counts.finished++;
      if (video) counts.videos++;
      const primary = { all: normal, active: rendering || next, attention: stopped, finished: complete, videos: video && normal }[queueFilter];
      if (!primary) continue;
      const category = ['running', 'cancelling'].includes(primary.status) ? 'running' :
        primary.status === 'queued' ? 'queued' : primary.status === 'completed' ? (video ? 'finishedVideos' : 'finished') : 'attention';
      if (!visibleGroups.has(category)) visibleGroups.set(category, []);
      visibleGroups.get(category).push({ id, title, primary, matches, versions, complete, stopped, videoSource });
    }
    const renderedSections = [];
    for (const category of ['running', 'queued', 'attention', 'finishedVideos', 'finished']) {
      const visible = visibleGroups.get(category);
      if (!visible?.length) continue;
      if (category === 'queued') visible.sort((first, second) => firstQueued(first.primary, second.primary));
      else if (category !== 'running') {
        visible.sort((first, second) => (renderOrderTime(second.primary, queueOrder) - renderOrderTime(first.primary, queueOrder))
          * (queueOrder.endsWith('oldest') ? -1 : 1));
      }
      let section = groupsByStatus.get(category);
      if (!section) {
        const node = element('section', 'queue-group');
        node.dataset.queueGroup = category;
        const heading = element('h3');
        heading.id = 'queue-group-' + category;
        node.setAttribute('aria-labelledby', heading.id);
        section = { node, heading };
        groupsByStatus.set(category, section);
      }
      const groupTitle = t('renderQueue.' + category);
      if (section.heading.textContent !== groupTitle) section.heading.textContent = groupTitle;
      const wrappers = [];
      for (const { id, title, primary, matches, versions, complete, stopped, videoSource } of visible) {
        let family = families.get(id);
        if (!family) {
          const node = element('section', 'job-family');
          const heading = element('header', 'job-family-header');
          const title = element('h4');
          title.id = 'song-title-' + id;
          node.setAttribute('aria-labelledby', title.id);
          const attention = element('button', 'text-button queue-related-attention');
          attention.type = 'button';
          heading.append(title, attention);
          const related = element('details', 'queue-versions');
          const relatedTitle = element('summary');
          related.append(relatedTitle);
        related.addEventListener('toggle', renderJobs);
          const more = element('button', 'text-button queue-versions-more');
          more.type = 'button';
          family = { node, title, attention, heading, related, relatedTitle, more };
          families.set(id, family);
        }
        if (family.title.textContent !== title) family.title.textContent = title;
        family.attention.hidden = !stopped || stopped.id === primary.id;
        family.attention.textContent = t('renderQueue.reviewStopped');
        family.attention.onclick = stopped && (() => results.open(stopped.id, { exact: true }));
        const otherVersions = versions.filter(job => job.id !== primary.id);
        const searchVersions = query.length && matches.length < versions.length ? new Set(matches.map(job => job.id)) : null;
        otherVersions.sort((first, second) => Number(second.id === pinnedJob) - Number(first.id === pinnedJob)
          || Number(Boolean(searchVersions?.has(second.id))) - Number(Boolean(searchVersions?.has(first.id)))
          || Number(active.has(second.status)) - Number(active.has(first.status)));
        const relatedLabel = t('renderQueue.versions', { count: localizedNumber(otherVersions.length) });
        if (family.relatedTitle.textContent !== relatedLabel) family.relatedTitle.textContent = relatedLabel;
        if (family.lastSearch !== queueSearch) {
          if (family.searchOpened) family.related.open = false;
          family.searchOpened = !family.related.open && otherVersions.some(job => searchVersions?.has(job.id));
          if (family.searchOpened) family.related.open = true;
          family.lastSearch = queueSearch;
        }
        if (otherVersions.some(job => job.id === pinnedJob)) family.related.open = true;
        const nodes = [primary, ...(family.related.open ? otherVersions.slice(0, 6) : [])].map(job => {
          shownCards.add(job.id);
          let card = cards.get(job.id);
          if (!card) {
            const node = element('article', 'job');
            node.tabIndex = -1;
            card = { node, signature: '' };
            cards.set(job.id, card);
          }
          const compact = job.id !== primary.id;
          const existingResult = compact ? undefined : complete;
          const position = positionOf(job);
          const started = versionTime({ created_at: job.started_at ||
            job.stage_log?.find(stage => String(stage.phase).toLowerCase() === 'starting')?.at });
          const elapsed = job.status === 'running' && started
            ? Math.max(0, Math.floor((Date.now() - started.getTime()) / 5000) * 5) : 0;
          const signature = JSON.stringify([getLanguage(), job, cancelRequests.has(job.id), recoveryRequests.has(job.id),
            recoveryPending(job, job.kind === 'video' ? jobs : versions), existingResult?.id, position, elapsed, compact, title, videoSource]);
          if (card.signature !== signature) {
            updateJob(card.node, job, versions, existingResult, position, elapsed, compact, title, videoSource);
            card.signature = signature;
          }
          return card.node;
        });
        family.more.textContent = t('results.history');
        family.more.onclick = () => results.open(primary.id, { exact: true });
        if (otherVersions.length) place(family.related, [
          family.relatedTitle, ...nodes.slice(1), ...(otherVersions.length > 6 ? [family.more] : []),
        ]);
        place(family.node, otherVersions.length ? [family.heading, nodes[0], family.related] : [family.heading, nodes[0]]);
        wrappers.push(family.node);
      }
      place(section.node, [section.heading, ...wrappers]);
      renderedSections.push(section.node);
    }
    place(target, renderedSections);
    for (const [id, card] of cards) if (!shownCards.has(id)) {
      card.node.remove();
      cards.delete(id);
    }
    const filters = byId('render-filters');
    byId('render-toolbar').hidden = !groups.size;
    byId('render-sort-field').hidden = queueFilter === 'active';
    for (const filter of filters.querySelectorAll('button')) {
      const category = filter.dataset.renderFilter;
      filter.setAttribute('aria-pressed', String(queueFilter === category));
      const count = filter.querySelector('.render-count');
      const label = localizedNumber(counts[category]);
      if (count.textContent !== label) count.textContent = label;
    }
    const activeCount = byId('renders-count');
    const loadingCount = jobs.filter(job => job.kind !== 'setup' && active.has(job.status)).length;
    activeCount.hidden = !loadingCount;
    activeCount.textContent = localizedNumber(loadingCount);
    const shown = [...visibleGroups.values()].reduce((count, entries) => count + entries.length, 0);
    const number = query.length ? t('renderQueue.searchCount', { count: localizedNumber(shown) }) : '';
    if (byId('render-search-status').textContent !== number) byId('render-search-status').textContent = number;
    const emptyMessage = !queueLoaded ? 'queue.loadingRenders' : query.length ?
      searchPending ? 'queueReview.searching' : searchLoaded && !searchCursor ? 'queueReview.noMatches' : 'renderQueue.noMatch'
      : groups.size ? 'queue.emptyFilter' : 'queue.emptyRenders';
    byId('empty-jobs-message').textContent = t(emptyMessage);
    byId('empty-jobs-create').hidden = !queueLoaded || !!groups.size;
    byId('render-clear-view').hidden = !queueLoaded || (queueFilter === 'all' && !query.length);
    byId('empty-jobs').hidden = !!shown || !queueLoaded && queueUnavailable;
    const searching = fullHistorySearch();
    byId('queue-page-actions').hidden = !(searching ? searchCursor : nextQueueCursor) || queueFilter === 'active';
    const older = byId('queue-load-older');
    const olderLabel = t(queuePagePending || searchPending ? 'renderQueue.loadingOlder' :
      query.length ? 'queueReview.searchOlder' : 'renderQueue.loadOlder');
    if (older.textContent !== olderLabel) older.textContent = olderLabel;
    older.disabled = queuePagePending || searchPending;
    if (!linkedJobOpened && linkedJob && ids.has(linkedJob)) {
      linkedJobOpened = true;
      showQueue();
      results.open(linkedJob, { exact: true });
    }
    results.update();
    rerun.update();
  }

  async function focusRender(job) {
    queueFilter = job.kind === 'video' ? 'videos' : 'all';
    byId('render-search').value = '';
    setQueueSearch('');
    pinnedJob = job.id;
    showQueue();
    renderJobs();
    if (!jobs.some(item => item.id === job.id)) await refreshAfterChange();
    const byId = new Map(jobs.map(item => [item.id, item]));
    const family = families.get(renderGroupId(job, new Set(byId.keys()), byId));
    (cards.get(job.id)?.node || family?.node.querySelector('.job') || byId('tab-renders')).focus();
    pinnedJob = undefined;
  }

  function combineQueuePages() {
    const combined = new Map([...olderJobs, ...searchedJobs]);
    for (const job of recentJobs) combined.set(job.id, job);
    jobs = [...combined.values()];
  }

  function setQueueSearch(value) {
    clearTimeout(searchTimer);
    searchRequest?.abort();
    searchRequest = undefined;
    searchLoaded = false;
    searchCursor = null;
    searchedJobs.clear();
    searchMatches.clear();
    queueSearch = value;
    searchPending = fullHistorySearch();
    combineQueuePages();
    renderJobs();
    if (searchPending) searchTimer = setTimeout(() => void searchRenders(), 240);
  }

  async function searchRenders(before = null) {
    if (!fullHistorySearch() || searchRequest) return;
    const controller = new AbortController();
    searchRequest = controller;
    searchPending = true;
    renderJobs();
    showNotice('queue-action-status', null);
    const params = new URLSearchParams({ q: queueSearch.trim() });
    if (before) params.set('before', before);
    try {
      const page = await request('/jobs?' + params, { signal: controller.signal });
      if (controller.signal.aborted) return;
      for (const job of page.jobs || []) searchedJobs.set(job.id, job);
      for (const id of page.match_ids || []) searchMatches.add(id);
      searchCursor = page.next_cursor || null;
      searchLoaded = true;
      combineQueuePages();
    } catch (error) {
      if (!controller.signal.aborted) showNotice('queue-action-status', error);
    } finally {
      if (searchRequest === controller) {
        searchRequest = undefined;
        searchPending = false;
        renderJobs();
      }
    }
  }

  async function loadOlderRenders() {
    if (!nextQueueCursor || queuePagePending) return;
    queuePagePending = true;
    renderJobs();
    showNotice('queue-action-status', null);
    try {
      const page = await request('/jobs?before=' + encodeURIComponent(nextQueueCursor));
      for (const job of page.jobs || []) olderJobs.set(job.id, job);
      nextQueueCursor = page.next_cursor || null;
      queuePageLoaded = true;
      combineQueuePages();
    } catch (error) {
      showNotice('queue-action-status', error);
    } finally {
      queuePagePending = false;
      renderJobs();
    }
  }

  async function loadLinkedRender() {
    if (!linkedJob || linkedJobOpened || linkedJobRequested || !/^[a-zA-Z0-9_-]{1,80}$/.test(linkedJob)) return;
    linkedJobRequested = true;
    showQueue();
    try {
      const page = await request('/jobs/' + encodeURIComponent(linkedJob) + '/versions');
      if (!page.jobs?.some(job => job.id === linkedJob)) {
        showNotice('queue-action-status', 'renderQueue.missingLink');
        return;
      }
      for (const job of page.jobs) olderJobs.set(job.id, job);
      combineQueuePages();
      renderJobs();
    } catch {
      showNotice('queue-action-status', 'renderQueue.missingLink');
    }
  }

  function paintRenderNotices() {
    const region = byId('render-notices');
    const signature = JSON.stringify([getLanguage(), ...[...renderNotices.values()].map(job => [
      job.id, job.status, job.phase, job.progress == null ? null : Math.round(job.progress),
      job.version_name, sourceLabel(job),
    ])]);
    if (signature === renderNoticeSignature) return;
    renderNoticeSignature = signature;
    const focused = region.contains(document.activeElement) && document.activeElement.dataset.renderNotice;
    region.hidden = !renderNotices.size;
    region.replaceChildren(...[...renderNotices].reverse().map(([id, job]) => {
      const label = sourceLabel(job) || sourceLabel(jobs.find(item => item.id === job.song_job_id) || {});
      const completed = job.status === 'completed';
      const stopped = ['failed', 'cancelled'].includes(job.status);
      const headline = completed ? t('queueUx.renderReady') : stopped ? t('queueUx.renderStopped') :
        job.status === 'running' || job.status === 'cancelling' ? t('queue.status.' + job.status) : t('queuedRender');
      const card = element('div', 'render-notice');
      const dismiss = element('button', 'text-button notice-close', '×');
      dismiss.type = 'button';
      dismiss.dataset.renderNotice = id + '-dismiss';
      dismiss.setAttribute('aria-label', t('close'));
      dismiss.addEventListener('click', () => {
        renderNotices.delete(id);
        paintRenderNotices();
        document.querySelector('.tabs [aria-selected="true"]').focus({ preventScroll: true });
      });
      const open = element('button', 'text-button', t(completed ? 'results.open' :
        stopped ? 'queueUx.reviewRender' : 'queue.viewInQueue'));
      open.type = 'button';
      open.dataset.renderNotice = id + '-open';
      open.addEventListener('click', () => {
        renderNotices.delete(id);
        paintRenderNotices();
        if (completed || stopped) results.open(id, { exact: true });
        else void focusRender(job);
      });
      card.append(element('strong', '', headline), dismiss,
        element('p', '', label ? t('queue.noticeBody', { action: jobTitle(job), source: label }) : jobTitle(job)));
      if (job.status === 'running') {
        const progress = Number.isFinite(job.progress) ? localizedNumber(Math.round(job.progress)) + '%' : '';
        card.append(element('p', '', [phaseLabel(job.phase), progress].filter(Boolean).join(' · ')));
      }
      card.append(open);
      return card;
    }));
    if (focused) [...region.querySelectorAll('[data-render-notice]')]
      .find(control => control.dataset.renderNotice === focused)?.focus({ preventScroll: true });
  }

  function updateRenderNotices() {
    if (!renderNotices.size) return;
    const loaded = new Map(jobs.map(job => [job.id, job]));
    const announcements = [];
    for (const [id, before] of renderNotices) {
      const job = loaded.get(id);
      if (!job) continue;
      renderNotices.set(id, job);
      if (job.status !== before.status && ['completed', 'failed', 'cancelled'].includes(job.status)) {
        announcements.push(jobTitle(job) + ' · ' + t(job.status === 'completed' ? 'queueUx.renderReady' : 'queueUx.renderStopped'));
      }
    }
    paintRenderNotices();
    if (announcements.length) byId('render-notice-announcement').textContent = announcements.join('. ');
  }

  function renderSetup() {
    if (setupView === 'choose') return;
    const target = byId('setup-engines');
    const optional = byId('setup-optional-engines');
    const optionalPanel = byId('setup-optional');
    const taskId = setupTask.value;
    const task = tasks[taskId];
    const selected = getRestoration();
    const stages = setupFromEditor && taskId === getCurrentTask() ? getVocalStages?.() : undefined;
    const models = workflowModels(taskId, selected, stages);
    const selectedModels = setupView === 'task' ?
      setupRequiredEngines ?? (setupFromEditor ? models : task.models) : null;
    const optionalModels = selectedModels && !setupFromEditor ? models.filter(id => !selectedModels.includes(id)) : [];
    const hasRestoration = optionalModels.length && task.restoresVocal;
    optionalPanel.hidden = !optionalModels.length;
    byId('setup-required-heading').hidden = !selectedModels;
    byId('setup-restoration-field').hidden = !hasRestoration;
    if (hasRestoration) {
      renderRestorationChoice(setupRestoration, byId('setup-restoration-help'), catalog, selected);
    }
    const heading = byId('setup-model-title');
    const title = t(selectedModels ? task.label : 'setup.all');
    if (heading.textContent !== title) heading.textContent = title;
    byId('setup-ready').hidden = taskId === 'quick-video' || !connected || catalog?.ffmpeg_available === false ||
      !selectedModels?.every(id => catalog?.engines?.[id]?.ready);
    if (!catalog) {
      const message = t(connected === false ? 'queue.error.offline' : 'queue.waitingCatalog');
      if (target.textContent !== message) target.replaceChildren(element('p', 'input-note', message));
      return;
    }
    const latestSetup = new Map();
    for (const job of jobs) {
      if (job.kind === 'setup' && !latestSetup.has(job.engine)) latestSetup.set(job.engine, job);
    }
    const signature = JSON.stringify([getLanguage(), taskId, selectedModels, optionalModels, connected, catalog.engines, catalog.ffmpeg_available,
      catalog.song_prompt_refinement?.ready,
      [...latestSetup], [...setupRequests], [...cancelRequests]]);
    if (signature === setupSignature) return;
    setupSignature = signature;
    const focused = (target.contains(document.activeElement) || optional.contains(document.activeElement)) ?
      document.activeElement.dataset.setupControl : '';
    target.replaceChildren();
    optional.replaceChildren();
    if (!connected) {
      target.append(element('p', 'queue-status error', t('queue.error.offline')));
    }
    if (catalog.ffmpeg_available === false) {
      target.append(element('p', 'queue-status error', t('queue.repairAudio')));
    } else if (taskId === 'quick-video' && selectedModels) {
      target.append(element('p', 'input-note', t('queueUx.quickVideoTools')));
    }
    for (const [id, label, description] of descriptions) {
      const name = t(label);
      if (id === ACCENT_ENGINE && !supportsPolishAccent(catalog)) continue;
      if (selectedModels && !selectedModels.includes(id) && !optionalModels.includes(id)) continue;
      const engine = catalog.engines?.[id];
      if ((id === MASTERING_ENGINE || id === 'ace-step-base') && !engine) continue;
      const masteringUnavailable = id === MASTERING_ENGINE && !engine.ready && engine.can_setup === false;
      const unavailable = masteringUnavailable || (Object.hasOwn(restorationOptions, id) && !restorationAvailable(catalog, id));
      const setupJob = latestSetup.get(id);
      const running = setupJob && active.has(setupJob.status);
      const cancelling = running && (cancelRequests.has(setupJob.id) || setupJob.status === 'cancelling');
      const settingUp = running || setupRequests.has(id);
      const section = element('section', 'engine');
      const heading = element('div', 'engine-head');
      const readiness = cancelling ? 'cancelling' : running ? setupJob.status :
        settingUp ? 'preparing' : engine?.ready ? 'completed' : unavailable ? 'unavailable' : 'setupNeeded';
      heading.append(element('h3', '', name + (engine?.ace_version ? ' · v' + engine.ace_version : '')),
        element('span', engine?.ready && !settingUp ? 'badge ready' : 'badge', t('queue.status.' + readiness)));
      section.append(heading);
      if (description) section.append(element('p', '', t(description)));
      if (engine?.ready && engine.profile && !settingUp) {
        const checked = Array.isArray(engine.workflow_checks) ? engine.workflow_checks : [];
        const names = { music: 'createMusic', vocals: 'createVocals', cover: 'transform.cover', mashup: 'transform.mashup',
          repaint: 'transform.repaint', vocal2bgm: 'transform.vocal2bgm', complete: 'transform.completeMode' };
        const workflows = checked.filter(task => names[task]).map(task => t(names[task]));
        section.append(element('p', 'input-note', t('transform.runtimeVerification', {
          check: t(engine.validation === 'verified' ? 'transform.synthesisChecked' : 'transform.filesInstalled'),
        })));
        if (workflows.length) section.append(element('p', 'input-note', t('transform.workflowChecks', {
          workflows: new Intl.ListFormat(getLanguage()).format(workflows),
        })));
      }
      const message = running ? setupJob.message : engine?.message;
      const phase = String(setupJob?.phase || '').toLowerCase();
      const setupStage = Object.hasOwn(phaseKeys, phase) ? phaseKeys[phase] : 'queue.phase.setup';
      if (message || running || unavailable) {
        showBackend(section, message, t(running ? setupStage : masteringUnavailable ? 'mix.masteringUnavailable' :
          unavailable ? 'restoration.unavailable' : 'queue.setup.install'));
      }
      if (masteringUnavailable) {
        const decoder = element('a', 'input-note', t('mix.masteringDecoderFiles'));
        decoder.href = 'https://huggingface.co/stabilityai/stable-audio-open-1.0/tree/f21265c1e2710b3bd2386596943f0007f55f802e/vae';
        decoder.target = '_blank';
        decoder.rel = 'noopener noreferrer';
        section.append(decoder);
      }
      if (!settingUp && (setupJob?.status === 'failed' || setupJob?.status === 'cancelled')) {
        const failed = setupJob.status === 'failed';
        section.append(element('p', failed ? 'form-status error' : 'input-note',
          t(failed ? 'queue.lastSetupFailed' : 'queue.lastSetupCancelled')));
        if (failed) {
          const failure = failureInfo(setupJob);
          for (const line of describeFailure(failure)) section.append(element('p', 'input-note', line));
          appendJobLog(section, setupJob, false, failure, 0);
        } else {
          showBackend(section, setupJob.message, '');
        }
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
      const needsFormatter = engine?.ready && engine.profile && (catalog.song_prompt_refinement?.ready === false ||
        (engine.capabilities?.auto_lyrics === false && engine.capabilities.auto_lyrics_setup));
      if (needsFormatter && !settingUp) section.append(element('p', 'input-note', t('songPrompt.refineSetup')));
      if (engine && engine.can_setup !== false && (!engine.ready || devices.length > 1 || needsFormatter)) {
        const controls = element('div', 'engine-controls');
        const label = element('label', '', t('queue.device'));
        const select = element('select');
        select.dataset.setupControl = id + '-device';
        devices.forEach(([value, title]) => select.add(new Option(title, value)));
        const preferred = deviceSelections.get(id);
        const selected = devices.some(([value]) => value === preferred) ? preferred : engine.device;
        if (devices.some(([value]) => value === selected)) select.value = selected;
        const install = element('button', 'button secondary',
          t(settingUp ? 'queue.preparingAction' : engine.ready ? 'queue.changeDevice' : 'queue.setUpModel'));
        install.type = 'button';
        install.dataset.setupControl = id + '-install';
        select.disabled = settingUp || !connected;
        const updateButton = () => {
          const sameDevice = engine.ready && select.value === engine.device;
          const formatter = sameDevice && needsFormatter;
          install.disabled = !connected || settingUp || (sameDevice && !formatter);
          install.textContent = t(settingUp ? 'queue.preparingAction' : formatter ? 'songPrompt.installModel'
            : engine.ready ? 'queue.changeDevice' : 'queue.setUpModel');
          const action = engine.ready ? 'queue.changeDeviceFor' : 'queue.job.setup';
          install.setAttribute('aria-label', formatter ? install.textContent + ' · ' + name : t(action, { model: name }));
        };
        select.addEventListener('change', () => {
          deviceSelections.set(id, select.value);
          updateButton();
        });
        updateButton();
        install.addEventListener('click', () => void installEngine(id, select.value));
        label.append(select);
        controls.append(label, install);
        section.append(controls);
      }
      (optionalModels.includes(id) ? optional : target).append(section);
    }
    if (focused) {
      const control = [...byId('setup-models').querySelectorAll('[data-setup-control]')]
        .find(item => item.dataset.setupControl === focused && !item.disabled);
      (control || byId('setup-model-title')).focus({ preventScroll: true });
    }
  }

  async function installEngine(id, device) {
    if (!connected || setupRequests.has(id)) return;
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

  function refresh(forceCatalog = false) {
    clearTimeout(timer);
    if (refreshRequest) return refreshRequest;
    const checkCatalog = forceCatalog === true || !catalog || Date.now() >= nextCatalogCheck;
    refreshRequest = Promise.allSettled([checkCatalog ? request('/catalog') : null, request('/jobs')]).then(([info, queue]) => {
      if (checkCatalog) {
        connected = info.status === 'fulfilled';
        nextCatalogCheck = Date.now() + (connected ? 30000 : 6000);
      }
      if (info.status === 'fulfilled' && info.value) {
        const data = info.value;
        const engines = Array.isArray(data.engines)
          ? Object.fromEntries(data.engines.filter(engine => engine?.id).map(engine => [engine.id, engine]))
          : data.engines;
        const accentSupported = supportsPolishAccent(catalog);
        const masteringSupported = Boolean(catalog?.engines?.[MASTERING_ENGINE]);
        catalog = { ...data, engines };
        remix.update();
        retake.update();
        if (setupDialog.open && (accentSupported !== supportsPolishAccent(catalog) ||
          masteringSupported !== Boolean(engines?.[MASTERING_ENGINE]))) renderTaskChoice();
      }
      renderConnection();
      if (queue.status === 'fulfilled') {
        queueLoaded = true;
        queueUnavailable = false;
        const incoming = Array.isArray(queue.value.jobs) ? queue.value.jobs : [];
        if (recentJobs.some(job => job.kind === 'setup' && active.has(job.status)) &&
            !incoming.some(job => job.kind === 'setup' && active.has(job.status))) nextCatalogCheck = 0;
        const incomingIds = new Set(incoming.map(job => job.id));
        if (queuePageLoaded || queuePagePending) {
          for (const job of recentJobs) {
            if (!incomingIds.has(job.id) && !active.has(job.status)) olderJobs.set(job.id, job);
          }
        } else {
          nextQueueCursor = queue.value.next_cursor || null;
        }
        for (const job of incoming) {
          if (olderJobs.has(job.id)) olderJobs.set(job.id, job);
        }
        recentJobs = incoming;
        queuePositionsAvailable = queue.value.queue_positions_available === true;
        combineQueuePages();
        updateRenderNotices();
        for (const id of cancelRequests) {
          if (!jobs.some(job => job.id === id && active.has(job.status))) cancelRequests.delete(id);
        }
      } else {
        queueUnavailable = true;
      }
      renderJobs();
      if (queue.status === 'fulfilled' && !linkedJobOpened) void loadLinkedRender();
      const error = !connected ? info.reason : queue.status === 'rejected' ? queue.reason : null;
      showNotice('queue-status', error);
      renderSetup();
      if (checkCatalog) {
        byId('open-storage').hidden = !catalog?.storage_maintenance || !connected;
        updateCatalog(catalog, connected);
      }
    }).finally(() => {
      refreshRequest = undefined;
      if (activePage) timer = setTimeout(refresh, recentJobs.some(job => active.has(job.status)) ? 1400 : 6000);
    });
    return refreshRequest;
  }

  async function refreshAfterChange() {
    if (refreshRequest) await refreshRequest;
    return refresh(true);
  }

  byId('refresh').addEventListener('click', () => void refresh(true));
  byId('queue-load-older').addEventListener('click', () => {
    if (fullHistorySearch()) void searchRenders(searchCursor);
    else void loadOlderRenders();
  });
  byId('render-search').addEventListener('input', event => {
    setQueueSearch(event.target.value);
  });
  byId('render-sort').addEventListener('change', event => {
    queueOrder = event.target.value;
    renderJobs();
  });
  byId('render-clear-view').addEventListener('click', () => {
    queueFilter = 'all';
    byId('render-search').value = '';
    setQueueSearch('');
    byId('render-filters').querySelector('[data-render-filter="all"]').focus();
  });
  byId('render-filters').addEventListener('click', event => {
    const filter = event.target.closest('[data-render-filter]');
    if (!filter) return;
    queueFilter = filter.dataset.renderFilter;
    renderJobs();
  });
  document.addEventListener('akustia:render-queued', event => {
    const job = event.detail;
    renderNotices.set(job.id, job);
    if (renderNotices.size > 3) renderNotices.delete(renderNotices.keys().next().value);
    paintRenderNotices();
    byId('render-notice-announcement').textContent = '';
    requestAnimationFrame(() => {
      byId('render-notice-announcement').textContent = t('queuedRender') + ' ' + jobTitle(job);
    });
  });
  setupTask.addEventListener('change', showTaskNote);
  setupRestoration.addEventListener('change', () => {
    selectRestoration(setupRestoration.value);
    renderSetup();
  });
  byId('setup-next').addEventListener('click', () => showSetupStep('task'));
  byId('setup-all').addEventListener('click', () => showSetupStep('all'));
  byId('setup-back').addEventListener('click', () => showSetupStep('choose'));
  for (const button of document.querySelectorAll('.setup-link')) {
    button.addEventListener('click', () => openSetup(button.hasAttribute('data-setup-current')));
  }
  window.addEventListener('pagehide', () => { activePage = false; clearTimeout(timer); });
  window.addEventListener('pageshow', event => {
    if (!event.persisted) return;
    activePage = true;
    void refresh();
  });
  return { refresh: refreshAfterChange, openSetup, async followRender(job) {
    if (!job?.id) return;
    const dialog = byId('results-dialog');
    if (dialog.open) dialog.close();
    await focusRender(job);
  }, localize() {
    renderConnection();
    renderJobs();
    remix.update();
    retake.update();
    paintRenderNotices();
    renderTaskChoice();
    renderSetup();
    for (const [id, notice] of notices) showNotice(id, notice);
  } };
}
