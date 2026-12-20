import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readVideoTrim } from '../site/video-trim.js';

test('time trim retains both exact offsets in the original soundtrack', () => {
  assert.deepEqual(readVideoTrim(1.125, 2.182, 15), { value: { start: 1.125, end: 2.182 }, invalid: false });
  assert.deepEqual(readVideoTrim(0, 2.182, 15), { value: { start: 0, end: 2.182 }, invalid: false });
  assert.deepEqual(readVideoTrim(1.125, 15, 15), { value: { start: 1.125, end: 15 }, invalid: false });
});

test('time trim skips an intact source despite display rounding', () => {
  for (const [end, duration] of [[2, 2], [2.001, 2.0005], [2, 2.0004], [0.022, 0.022]]) {
    assert.deepEqual(readVideoTrim(0, end, duration), { value: null, invalid: false });
  }
  assert.deepEqual(readVideoTrim(0.5, 2.001, 2.0005), { value: { start: 0.5, end: 2.0005 }, invalid: false });
  assert.deepEqual(readVideoTrim(0, NaN, NaN), { value: null, invalid: false });
});

test('time trim requires valid increasing bounds and at least one frame', () => {
  const invalid = { value: null, invalid: true };
  for (const [start, end] of [[-1, 2], [3, 2], [1, 1], [1, 1.04], [0, 11.5], [NaN, 2], [1, Infinity], [1, NaN]]) {
    assert.deepEqual(readVideoTrim(start, end, 10), invalid);
  }
  assert.deepEqual(readVideoTrim(1, 1.042, 10), { value: { start: 1, end: 1.042 }, invalid: false });
});
