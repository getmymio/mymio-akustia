import assert from 'node:assert/strict';
import { test } from 'node:test';
import { editableVocalStems, maskDraft, vocalMaskRevision } from '../site/vocal-masks.js';

const source = 'singer-01.wav';
const second = 'singer-02.wav';
const shared = 'singers-shared.wav';
const keep = { source, action: 'keep', start: 1, end: 5 };

test('masked results can revise their plan against the exact source', () => {
  const parent = { id: 'source', kind: 'split', status: 'completed', artifacts: [{ name: source }] };
  const move = { ...keep, action: 'move', target: second };
  const child = { assignment: { source_job: 'source', vocal_masks: [move], mask_tracks: { [second]: 'Lead' } } };
  assert.deepEqual(vocalMaskRevision(child, parent), { job: parent, masks: [{ ...move, target: 'new:Lead' }] });
  assert.equal(vocalMaskRevision(child, { ...parent, id: 'other' }), null);
  child.assignment.vocal_mask_requests = [{ ...move, target: 'new:Alternate lead' }];
  assert.deepEqual(vocalMaskRevision(child, parent), { job: parent, masks: child.assignment.vocal_mask_requests });
});

test('only completed prepared vocal stems can be opened for editing', () => {
  const artifacts = [source, second, shared, 'singers-original.wav', 'processed-vocals.wav', 'singer-13.wav']
    .map(name => ({ name }));
  const tracks = { kind: 'split', status: 'completed', artifacts };
  assert.deepEqual(editableVocalStems(tracks), artifacts.slice(0, 3));
  assert.deepEqual(editableVocalStems({ ...tracks, artifacts: artifacts.slice(0, 1) }), artifacts.slice(0, 1));
  assert.deepEqual(editableVocalStems({ ...tracks, status: 'running' }), []);
  assert.deepEqual(editableVocalStems({ ...tracks, kind: 'cleanup' }), []);
});

test('a plan can keep, mute and move multiple nonoverlapping regions for each stem', () => {
  assert.deepEqual(maskDraft(keep, 10, []), { mask: keep });
  const mute = { source, action: 'mute', start: 5, end: 8 };
  assert.deepEqual(maskDraft(mute, 10, [keep]), { mask: mute });
  const move = { source: second, action: 'move', start: 2, end: 4, target: source };
  assert.deepEqual(maskDraft(move, 10, [keep, mute]), { mask: move });
  assert.equal(maskDraft({ ...mute, start: 4.9 }, 10, [keep]).error, 'mask.overlap');
  assert.deepEqual(maskDraft({ ...keep, end: 4 }, 10, [keep], 0), { mask: { ...keep, end: 4 } });
  assert.equal(maskDraft({ ...move, target: second }, 10, []).error, 'mask.chooseTarget');
});

test('new destination names receive a stable request value and share the same stem', () => {
  const move = { source, action: 'move', start: 1, end: 3 };
  const first = maskDraft({ ...move, target: 'new', name: '   Chorus   głos  ' }, 10, []);
  assert.deepEqual(first.mask, { ...move, target: 'new:Chorus głos' });
  const another = maskDraft({ ...move, source: second, target: 'new', name: 'chorus głos' }, 10, [first.mask]);
  assert.equal(another.mask.target, 'new:Chorus głos');
  assert.equal(maskDraft({ ...move, target: 'new' }, 10, []).error, 'mask.chooseName');
  assert.equal(maskDraft({ ...move, target: 'new', name: 'x'.repeat(49) }, 10, []).error, 'mask.chooseName');
});

test('ranges must be finite and positive, and full-stem selections survive display rounding', () => {
  for (const invalid of [{ start: -1 }, { start: NaN }, { end: 2, start: 2 }, { end: 11 }, { end: Infinity }]) {
    assert.equal(maskDraft({ ...keep, ...invalid }, 10, []).error, 'mask.invalidRange');
  }
  const duration = 7.0123458;
  assert.deepEqual(maskDraft({ ...keep, start: 0, end: 7.012346 }, duration, []), {
    mask: { ...keep, start: 0, end: 7.012346 },
  });
  assert.equal(maskDraft({ ...keep, source: 'singers-original.wav' }, 10, []).error, 'mask.chooseStem');
  assert.equal(maskDraft(keep, 10, Array.from({ length: 100 }, () => ({ ...keep, source: second }))).error, 'mask.limit');
});
