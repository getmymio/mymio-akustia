import assert from 'node:assert/strict';
import test from 'node:test';

import { importedYoutubeSource, youtubeAudioSelection } from '../site/youtube-audio.js';

const shortLink = 'https://youtu.be/3gqKmH05Exc?t=31';

test('YouTube source keeps link timestamps and accepts a custom excerpt', () => {
  assert.deepEqual(youtubeAudioSelection(shortLink), { body: { url: shortLink } });
  assert.deepEqual(youtubeAudioSelection(shortLink, '0', '44.5'), { body: { url: shortLink, start: 0, end: 44.5 } });
  assert.deepEqual(youtubeAudioSelection(shortLink, '', '44.5'), { body: { url: shortLink, end: 44.5 } });
  assert.deepEqual(youtubeAudioSelection('https://www.youtube.com/shorts/3gqKmH05Exc', '60', '60.3'), {
    body: { url: 'https://www.youtube.com/shorts/3gqKmH05Exc', start: 60, end: 60.3 },
  });
});

test('YouTube source rejects links without an individual video and invalid excerpts', () => {
  const invalidLink = { error: 'split.needUrl', field: 'url' };
  const invalidEnd = { error: 'split.invalidRange', field: 'end' };
  assert.deepEqual(youtubeAudioSelection('https://www.youtube.com/playlist?list=123'), invalidLink);
  assert.deepEqual(youtubeAudioSelection('https://youtube.com.other.example/watch?v=3gqKmH05Exc'), invalidLink);
  assert.deepEqual(youtubeAudioSelection('https://user:password@youtu.be/3gqKmH05Exc'), invalidLink);
  assert.deepEqual(youtubeAudioSelection(shortLink, '5', '2'), invalidEnd);
  assert.deepEqual(youtubeAudioSelection(shortLink, '2', '363'), invalidEnd);
  assert.deepEqual(youtubeAudioSelection(shortLink, '-1'), { error: 'split.invalidRange', field: 'start' });
});

test('Imported audio uses an owned local preview and restores source metadata', () => {
  const id = 'a'.repeat(32);
  const origin = { kind: 'youtube', url: shortLink, start: 31, end: 46 };
  const result = importedYoutubeSource({ id, name: 'Song reference', duration: 15, origin,
    url: 'https://not-the-local-preview.example/audio' });
  assert.deepEqual(result, { upload_id: id, file_name: 'Song reference', duration: 15, origin,
    url: '/api/akustia/uploads/' + id + '/audio' });
  assert.deepEqual(importedYoutubeSource(result), result);
  assert.equal(importedYoutubeSource({ id: '../invalid', duration: 15, name: 'Song reference' }), null);
  assert.equal(importedYoutubeSource({ id, duration: 0, name: 'Song reference' }), null);
});
