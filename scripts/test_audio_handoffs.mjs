import assert from 'node:assert/strict';
import { test } from 'node:test';
import { audioHandoffActions, latestForSelection, latestVersion, lyricResultSource, preferredResult,
  resultAudioSource, resultBranch, videoDownloadName } from '../site/results.js';
import { recoveryModes } from '../site/recovery.js';

const capabilities = {
  quick_video: true, ffmpeg_available: true, lrc_available: true, remix_available: true,
  conditioning_available: true, linked_audio_results: true, engines: { 'vocal-pitch': { ready: true } },
};
const track = (name, job = {}, fields = {}) => ({
  name, duration: 42, job: { id: 'selected-render', kind: 'music', status: 'completed', artifacts: [{ name }], ...job },
  ...fields,
});

test('choosing the latest version stays in the current video export branch', () => {
  const video = (id, parent_job_id, date) => ({
    id, parent_job_id, kind: 'video', status: 'completed', song_job_id: 'song',
    created_at: date, artifacts: [{ name: 'quick-video.mp4' }],
  });
  const song = { id: 'song', kind: 'music', status: 'completed' };
  const first = video('first', 'song', 100);
  const trim = video('trim', 'first', 200);
  const croppedTrim = video('crop', 'trim', 250);
  const second = video('second', 'song', 300);
  const jobs = [song, first, trim, croppedTrim, second];
  assert.equal(latestVersion(resultBranch(jobs, trim), 'video').id, 'crop');
  assert.equal(latestVersion(resultBranch(jobs, second), 'video').id, 'second');
  assert.deepEqual(resultBranch(jobs, song).map(job => job.id), ['song']);
});

test('latest versions stay with the finished mix or the exact pitch preview being compared', () => {
  const job = (id, kind, created_at, name, assignment) => ({
    id, kind, created_at, status: 'completed', artifacts: [{ name }], assignment,
  });
  const root = job('root', 'music', 1, 'mix.wav');
  const mix = { ...job('mix', 'remix', 2, 'mix.wav'), parent_job_id: root.id };
  const backing = { ...job('backing', 'vocal2bgm', 3, 'backing.wav'), parent_job_id: root.id };
  const alternate = { ...job('alternate', 'cover', 7, 'mix.wav'), parent_job_id: root.id };
  const lead = job('lead', 'pitch', 4, 'pitch-adjusted.wav', { source_job: 'root', stem: 'vocals.wav' });
  const leadRetake = { ...lead, id: 'lead-retake', created_at: 5, parent_job_id: lead.id,
    assignment: { source_job: lead.id, stem: 'pitch-adjusted.wav' } };
  const harmony = job('harmony', 'pitch', 6, 'pitch-adjusted.wav', { source_job: 'root', stem: 'singer-02.wav' });
  const jobs = [alternate, harmony, backing, leadRetake, mix, lead, root];
  assert.equal(preferredResult(jobs, root)?.id, mix.id);
  assert.equal(latestForSelection(jobs, root)?.id, mix.id);
  assert.equal(latestForSelection(jobs, lead)?.id, leadRetake.id);
  assert.equal(latestForSelection(jobs, harmony, true), undefined);
});

test('latest audio stays on the selected fork and failed work can return to its own playable parent', () => {
  const version = (id, parent_job_id, created_at, extra = {}) => ({
    id, parent_job_id, created_at, kind: 'remix', status: 'completed', artifacts: [{ name: 'mix.wav' }], ...extra,
  });
  const root = version('root', undefined, 1);
  const take = version('take', root.id, 2);
  const retake = version('retake', take.id, 3);
  const other = version('other', root.id, 4);
  const cover = version('cover', take.id, 5, { kind: 'cover' });
  const coverRetry = version('cover-retry', cover.id, 6, { kind: 'cover', recovery_action: 'retry' });
  const failure = version('failure', retake.id, 7, { status: 'failed', artifacts: [] });
  const jobs = [root, take, retake, other, cover, coverRetry, failure];
  assert.equal(latestForSelection(jobs, root)?.id, other.id);
  assert.equal(latestForSelection(jobs, take)?.id, retake.id);
  assert.equal(latestForSelection(jobs, cover)?.id, coverRetry.id);
  assert.equal(latestForSelection(jobs, failure, true)?.id, retake.id);
});

test('restart is offered only when a failed stage has saved work to reuse', () => {
  const failed = { status: 'failed', failed_stage: 'Rendering video' };
  assert.deepEqual(recoveryModes({ ...failed, kind: 'video' }), ['retry']);
  assert.deepEqual(recoveryModes({ ...failed, kind: 'replace', resume_stage: 'separated',
    can_restart_stage: true }), ['resume', 'stage', 'retry']);
  assert.deepEqual(recoveryModes({ ...failed, kind: 'replace', resume_stage: 'downloaded',
    can_restart_stage: false }), ['resume', 'retry']);
});

test('unnamed video versions download with unique labels from the same soundtrack', () => {
  const first = { id: 'de651396de9e483fa3998b91d848844a' };
  const second = { id: '1427cdc98ffa44d585ffb326078c87a8' };
  assert.equal(videoDownloadName(first, 'Guide.wav', 'Edited video'),
    'Guide - Edited video - d848844a.mp4');
  assert.equal(videoDownloadName(second, 'Guide.wav', 'Edited video'),
    'Guide - Edited video - 078c87a8.mp4');
  assert.equal(videoDownloadName({ ...first, version_name: 'Final cut.mp4' }, 'Guide.wav', 'Edited video'),
    'Final cut.mp4');
});

test('finished mix retains the selected asset identity, resolved lyrics, and timing target', () => {
  const job = {
    id: 'older-version',
    artifacts: [{ name: 'mix.wav' }, { name: 'vocals.wav' }, { name: 'lyrics-timing.json' }],
    assignment: { lyrics: 'Draft words', language: 'en', conditioning_receipt: {
      lyrics: 'Ostateczne słowa', metadata: { language: 'pl' },
    } },
    lyric_export: { target: 'mix.wav' },
  };
  const mix = resultAudioSource(track('mix.wav', job), 'Named mix');
  assert.deepEqual(mix, {
    jobId: 'older-version', name: 'mix.wav', label: 'Named mix', duration: 42, jobKind: 'music',
    role: 'mix', hasVocals: true, hasTiming: true, hasReusableStems: false, lyrics: 'Ostateczne słowa', language: 'pl',
  });
  assert.deepEqual(audioHandoffActions(mix, capabilities), [
    'quick-video', 'edit-lyrics', 'repaint', 'cover', 'mashup', 'vocal2bgm', 'style-reference', 'split', 'replace',
  ]);
  const vocal = resultAudioSource(track('vocals.wav', job));
  assert.equal(vocal.hasTiming, false);
  assert.deepEqual(audioHandoffActions(vocal, capabilities), [
    'quick-video', 'vocal2bgm', 'style-reference', 'guide', 'replacement', 'split', 'pitch',
  ]);
  const aligned = { ...job, artifacts: [...job.artifacts, { name: 'backing.wav' }] };
  assert.equal(resultAudioSource(track('mix.wav', aligned)).hasReusableStems, true);
  assert.equal(resultAudioSource(track('mix.wav', { ...aligned, mastering_result: { status: 'completed' } })).hasReusableStems, false);
});

test('instrumentals, processed vocals, and unsaved previews receive only supported actions', () => {
  const instrumental = resultAudioSource(track('mix.wav', { assignment: { instrumental: true, lyrics: 'Unused' } }));
  assert.equal(instrumental.role, 'backing');
  assert.equal(instrumental.lyrics, '');
  assert.deepEqual(audioHandoffActions(instrumental, capabilities), [
    'quick-video', 'repaint', 'cover', 'mashup', 'style-reference',
  ]);
  const preview = resultAudioSource(track('converted-singer-01.flac'));
  assert.equal(preview.role, 'vocal');
  assert.deepEqual(audioHandoffActions(preview, { ...capabilities, linked_audio_results: false }), [
    'quick-video', 'vocal2bgm', 'style-reference', 'pitch',
  ]);
  assert.equal(resultAudioSource(track('mix.wav', { status: 'running' }, { preview: true })), null);
  assert.equal(resultAudioSource(track('mix.wav', { artifacts: [{ name: 'vocals.wav' }] })), null);
  assert.equal(resultAudioSource(track('quick-video.mp4')), null);
});

test('lyric result reopening identifies the exact render or upload and the selected draft version', () => {
  const job = { id: 'timed-lyrics', kind: 'lyric-timing', status: 'completed', artifacts: [{ name: 'lyrics-timing.json' }] };
  assert.deepEqual(lyricResultSource({ ...job, assignment: {
    source_job: 'vocal-render', target: 'vocals.wav', lyrics: 'Hej', language: 'pl',
  } }, 'Vocal'), {
    jobId: 'vocal-render', name: 'vocals.wav', hasVocals: true, timingJobId: 'timed-lyrics',
    hasTiming: true, lyricFocus: true, label: 'Vocal', lyrics: 'Hej', language: 'pl',
  });
  assert.equal(lyricResultSource({ ...job, assignment: { upload_id: 'my-upload' } }).uploadId, 'my-upload');
  assert.equal(lyricResultSource({ ...job, assignment: { source_job: 'draft-1' } }), null);
  assert.equal(lyricResultSource({ ...job, status: 'failed', assignment: { upload_id: 'my-upload' } }), null);
});

test('mix polish is offered on finished full mix and backing files, including originals', () => {
  const ready = { ...capabilities, mastering_available: true,
    engines: { ...capabilities.engines, sonicmaster: { ready: false, can_setup: true } } };
  for (const name of ['mix.wav', 'backing.wav', 'unmastered-mix.wav', 'unmastered-backing.wav']) {
    assert.equal(audioHandoffActions(resultAudioSource(track(name)), ready).includes('polish'), true, name);
  }
  for (const name of ['vocals.wav', 'singer-01.wav', 'repaint-original.wav', 'guide.wav']) {
    assert.equal(audioHandoffActions(resultAudioSource(track(name)), ready).includes('polish'), false, name);
  }
  assert.equal(audioHandoffActions(resultAudioSource(track('mix.wav')), { ...ready, ffmpeg_available: false }).includes('polish'), false);
});
