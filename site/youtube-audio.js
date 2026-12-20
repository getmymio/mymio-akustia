const videoHosts = ['youtube.com', 'www.youtube.com', 'm.youtube.com', 'music.youtube.com'];
const videoId = /^[A-Za-z0-9_-]{11}$/;

export function youtubeAudioSelection(url, start = '', end = '') {
  let parsed;
  try {
    parsed = new URL(url.trim());
  } catch {
    return { error: 'split.needUrl', field: 'url' };
  }
  const parts = parsed.pathname.replace(/^\/+|\/+$/g, '').split('/');
  let id;
  if (parsed.protocol === 'https:' && !parsed.username && !parsed.password && !parsed.port) {
    if (parsed.hostname === 'youtu.be' && parts.length === 1) id = parts[0];
    if (videoHosts.includes(parsed.hostname)) {
      if (parsed.pathname === '/watch') id = parsed.searchParams.get('v');
      else if (parts.length === 2 && ['shorts', 'embed', 'live'].includes(parts[0])) id = parts[1];
    }
  }
  if (url.length > 2048 || !id || !videoId.test(id)) return { error: 'split.needUrl', field: 'url' };
  const body = { url: url.trim() };
  for (const [field, value] of [['start', start], ['end', end]]) {
    if (value === '' || value == null) continue;
    const time = Number(value);
    if (!Number.isFinite(time) || time < (field === 'start' ? 0 : .3)) {
      return { error: 'split.invalidRange', field };
    }
    body[field] = time;
  }
  if (body.start !== undefined && body.end !== undefined &&
      (body.end - body.start < .3 - 1e-9 || body.end - body.start > 360 + 1e-9)) {
    return { error: 'split.invalidRange', field: 'end' };
  }
  return { body };
}

export function importedYoutubeSource(data) {
  const id = data?.id ?? data?.upload_id;
  if (typeof id !== 'string' || !/^[a-f0-9]{32}$/.test(id) ||
      !Number.isFinite(data.duration) || data.duration <= 0 || data.duration > 600) return null;
  const name = data.name || data.file_name;
  if (typeof name !== 'string' || !name.trim()) return null;
  return { upload_id: id, file_name: name, duration: data.duration, origin: data.origin,
    url: '/api/akustia/uploads/' + id + '/audio' };
}

export async function importYoutubeAudio(request, body, signal) {
  const first = await request('/uploads/youtube?queued=true', { method: 'POST', body, signal });
  if (first.kind !== 'audio-import') return first;
  const id = encodeURIComponent(first.id);
  const statusUrl = '/uploads/youtube/status/' + id;
  try {
    for (;;) {
      signal?.throwIfAborted();
      const status = await request(statusUrl, { signal });
      if (status.status === 'completed') return status.imported_audio;
      if (['failed', 'cancelled'].includes(status.status)) {
        throw new Error(status.message || 'Akustia could not import the YouTube excerpt.');
      }
      await new Promise(resolve => setTimeout(resolve, 1300));
    }
  } finally {
    if (signal?.aborted) void request('/jobs/' + id + '/cancel', { method: 'POST' }).catch(() => {});
  }
}
