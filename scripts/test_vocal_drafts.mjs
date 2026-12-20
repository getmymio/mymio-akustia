import test from 'node:test';
import assert from 'node:assert/strict';
import { vocalDraftFromRender } from '../site/vocal-drafts.js';

test('a failed vocal generation restores the original lyric sheet, language and seed', () => {
  const job = {
    id: 'failed', kind: 'vocals', status: 'failed',
    assignment: { voice: 'profile', voice_reference: { profile_id: 'voice', recording_id: 'take' }, pre_swap_pitch: -2 },
    render_details: { source: { type: 'generated', prompt: 'Polish female chorus', lyrics: '[Chorus]\nOdpływam', duration: 35, seed: 0, language: 'pl' } },
  };
  const result = vocalDraftFromRender(job);
  assert.equal(result.fields.prompt, job.render_details.source.prompt);
  assert.equal(result.fields.lyrics, job.render_details.source.lyrics);
  assert.equal(result.fields.seed, '0');
  assert.equal(result.fields['pre-swap-pitch'], '-2');
  assert.equal(result.language, 'pl');
  assert.equal(result.useProfile, true);
  assert.equal(result.profile, 'voice');
  assert.equal(result.take, 'take');
});

test('an editable recorded guide excludes the finished replacement and asks for an unavailable upload', () => {
  const job = {
    id: 'finished', kind: 'vocals', status: 'completed',
    assignment: { voice: 'profile', source: { file_name: 'Guide.wav' } },
  };
  const result = vocalDraftFromRender({
    ...job, artifacts: [
      { name: 'vocals.wav' },
      { name: 'vocal-stage-input.wav', audio_format: { frames: 480000, sample_rate: 48000 } },
    ],
  });
  assert.deepEqual(result.guide, { jobId: job.id, name: 'vocal-stage-input.wav', label: 'Guide.wav', duration: 10 });
  assert.equal(result.hadLocalGuide, false);
  const unresolved = vocalDraftFromRender({ ...job, status: 'failed' });
  assert.equal(unresolved.guide, null);
  assert.equal(unresolved.hadLocalGuide, true);
  assert.equal(unresolved.useProfile, true);
  assert.equal(vocalDraftFromRender({ ...job, status: 'running' }), null);
});
