const frameSizes = {
  landscape: [1920, 1080],
  portrait: [1080, 1920],
  square: [1080, 1080],
};
const speedFactors = { slow: .6, normal: 1, fast: 1.55 };
const clip = (value, low, high) => Math.min(high, Math.max(low, value));
const fps = 24;
const fftSize = 2048;
const samplesPerWave = 85;
const bandCount = 40;
const paletteStops = {
  ice: ['#24496f', '#478ede', '#6ee7ff', '#dff9ff'],
  sunset: ['#713761', '#fb749e', '#ffba6b', '#fff1ce'],
  mint: ['#20665d', '#53dccb', '#86f7be', '#e1ffe9'],
  white: ['#576779', '#b9c7e1', '#ffffff'],
  spectrum: ['#5445af', '#377ced', '#47dfc3', '#ffd46e', '#ff795e'],
  aurora: ['#3b4384', '#5778e8', '#49dace', '#b8f584', '#fff6b5'],
  ember: ['#74294f', '#cc4269', '#ff794f', '#ffcd6c', '#fff4d3'],
};
const amplitudeSteps = 12;
const visualizerColors = Object.fromEntries(Object.entries(paletteStops).map(([name, stops]) => {
  const rgb = stops.map(hex => hex.slice(1).match(/../g).map(pair => parseInt(pair, 16)));
  const colors = Array.from({ length: amplitudeSteps }, (_unused, index) => {
    const level = index / (amplitudeSteps - 1);
    const position = level * (stops.length - 1);
    const lower = Math.min(stops.length - 2, Math.floor(position));
    const amount = position - lower;
    const mixed = rgb[lower].map((channel, component) =>
      Math.round(channel + (rgb[lower + 1][component] - channel) * amount));
    return { fill: 'rgb(' + mixed.join(', ') + ')', opacity: .36 + .64 * level };
  });
  return [name, colors];
}));
const centerY = { lower: .76, middle: .5, upper: .25 };

export function visualizerPaletteGradient(name) {
  const stops = Object.hasOwn(paletteStops, name) ? paletteStops[name] : paletteStops.ice;
  return 'linear-gradient(90deg, ' + stops.join(', ') + ')';
}

function reflect(position, limit) {
  if (limit <= 0) return 0;
  const wrapped = ((position % (limit * 2)) + limit * 2) % (limit * 2);
  return limit - Math.abs(limit - wrapped);
}

export function videoFrameSize(aspect) {
  return frameSizes[aspect] || frameSizes.landscape;
}

export function artworkRect(width, height, imageWidth, imageHeight, time, { motion, speed, size, audioMotionStrength = 45 }, power = 0) {
  const short = Math.min(width, height);
  const movingCard = motion === 'bounce' || motion === 'float';
  const box = short * size / 100;
  const timeAtSpeed = time * (speedFactors[speed] || 1);
  let scale = Math.min((movingCard ? box : width) / imageWidth, (movingCard ? box : height) / imageHeight);
  let offsetX = 0;
  let offsetY = 0;
  if (motion === 'audio-reactive') {
    const envelope = Math.round(power * clip(audioMotionStrength, 10, 100) * 10) / 1000;
    scale *= .90 * (1 + .022 * envelope);
    offsetY = -.04 * short * envelope;
  } else if (motion === 'float') {
    offsetX = width * .04 * Math.sin(2 * Math.PI * timeAtSpeed / 7);
    offsetY = -height * .05 * Math.sin(2 * Math.PI * timeAtSpeed / 4.8);
  } else if (motion === 'ken-burns') {
    scale *= 1 + .08 * (1 - Math.cos(2 * Math.PI * timeAtSpeed / 20));
  } else if (motion === 'pan') {
    scale *= 1.14;
    offsetX = .07 * width * Math.cos(2 * Math.PI * timeAtSpeed / 18);
  }
  const w = imageWidth * scale;
  const h = imageHeight * scale;
  if (motion === 'bounce') {
    return {
      x: reflect((width - w) * .17 + short * .31 * timeAtSpeed, width - w),
      y: reflect((height - h) * .22 + short * .255 * timeAtSpeed, height - h),
      w, h,
    };
  }
  return { x: (width - w) / 2 + offsetX, y: (height - h) / 2 + offsetY, w, h };
}

function paintArtwork(context, image, time, settings, power) {
  const { width, height } = context.canvas;
  context.fillStyle = settings.background;
  context.fillRect(0, 0, width, height);
  if (settings.backgroundOnly || !image?.naturalWidth) return;
  const rect = artworkRect(width, height, image.naturalWidth, image.naturalHeight, time, settings, power);
  context.drawImage(image, rect.x, rect.y, rect.w, rect.h);
}

function soundtrackSignal(player) {
  const signal = { power: 0, wave: new Float32Array(samplesPerWave), bands: new Float32Array(bandCount) };
  let context;
  let analysers;
  let samples;
  let frequencies;
  let edges;
  let unavailable = false;
  let previousFrame = -1;
  let previousStyle;

  const reset = () => {
    signal.power = 0;
    signal.wave.fill(0);
    signal.bands.fill(0);
    previousFrame = -1;
  };
  const resume = () => { void context?.resume().catch(() => {}); };
  const suspend = () => { void context?.suspend().catch(() => {}); };
  for (const event of ['emptied', 'seeking']) player?.addEventListener(event, reset);
  for (const event of ['pause', 'ended']) player?.addEventListener(event, suspend);
  player?.addEventListener('play', resume);

  function connect() {
    const Audio = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!Audio) {
      unavailable = true;
      return;
    }
    try {
      context = new Audio();
      const input = context.createMediaElementSource(player);
      const splitter = context.createChannelSplitter(2);
      input.connect(context.destination);
      input.connect(splitter);
      analysers = [0, 1].map(channel => {
        const analyser = context.createAnalyser();
        analyser.fftSize = fftSize;
        analyser.smoothingTimeConstant = 0;
        splitter.connect(analyser, channel);
        return analyser;
      });
      samples = analysers.map(() => new Float32Array(fftSize));
      frequencies = analysers.map(analyser => new Float32Array(analyser.frequencyBinCount));
      edges = Uint16Array.from({ length: bandCount + 1 }, (_unused, index) =>
        Math.min(frequencies[0].length - 1, Math.floor(45 * (12000 / 45) ** (index / bandCount) * fftSize / context.sampleRate)));
      resume();
    } catch {
      void context?.close().catch(() => {});
      context = undefined;
      unavailable = true;
    }
  }

  return function sample(style, reactive) {
    if (!player || unavailable || player.paused || player.ended || player.readyState < 2) return signal;
    if (!context) connect();
    if (context?.state !== 'running') return signal;
    const frame = Math.floor(player.currentTime * fps);
    if (frame === previousFrame && style === previousStyle) return signal;
    const elapsed = previousFrame < 0 ? 1 : clip(frame - previousFrame, 0, 6);
    previousFrame = frame;
    previousStyle = style;
    if (reactive || style === 'waveform') {
      const energies = analysers.map((analyser, index) => {
        const channel = samples[index];
        analyser.getFloatTimeDomainData(channel);
        let squares = 0;
        for (const sampleValue of channel) squares += sampleValue ** 2;
        return squares / channel.length;
      });
      const loudest = energies[1] > energies[0] ? 1 : 0;
      if (reactive) {
        const power = Math.min(1, Math.sqrt(energies[loudest]) * 4);
        const rate = power > signal.power ? .54 : .2;
        signal.power += (power - signal.power) * (1 - (1 - rate) ** elapsed);
      }
      if (style === 'waveform') {
        for (let index = 0; index < samplesPerWave; index += 1) {
          const sampleValue = samples[loudest][Math.round(index * (fftSize - 1) / (samplesPerWave - 1))];
          signal.wave[index] = clip(sampleValue * 2.8, -1, 1);
        }
      }
    }
    if (style === 'bars' || style === 'circle') {
      analysers.forEach((analyser, channel) => analyser.getFloatFrequencyData(frequencies[channel]));
      for (let index = 0; index < bandCount; index += 1) {
        const start = edges[index];
        const end = Math.max(start + 1, edges[index + 1]);
        let peak = -Infinity;
        for (let bin = start; bin < end; bin += 1) peak = Math.max(peak, frequencies[0][bin], frequencies[1][bin]);
        signal.bands[index] = clip((peak + 74) / 54, 0, 1);
      }
    }
    return signal;
  };
}

function paintVisualizer(context, settings, signal) {
  const { width, height } = context.canvas;
  const short = Math.min(width, height);
  const cx = width / 2;
  const cy = height * (centerY[settings.visualizerPosition] ?? centerY.lower);
  const left = width * .16;
  const span = width * .68;
  const palette = settings.visualizerPalette;
  const colors = Object.hasOwn(visualizerColors, palette) ? visualizerColors[palette] : visualizerColors.ice;
  const paths = Array(amplitudeSteps).fill(null);
  const pathFor = amplitude => {
    const index = Math.min(amplitudeSteps - 1, Math.floor(clip(amplitude, 0, 1) * amplitudeSteps));
    paths[index] ??= new Path2D();
    return paths[index];
  };
  context.save();
  const style = settings.visualizer;
  const radius = short * .107;
  if (style === 'waveform' || style === 'circle') {
    context.beginPath();
    if (style === 'circle') context.arc(cx, cy, radius, 0, 2 * Math.PI);
    else {
      context.moveTo(left, cy);
      context.lineTo(left + span, cy);
    }
    context.lineWidth = Math.max(.33, short * .0015);
    context.strokeStyle = colors[0].fill;
    context.globalAlpha = .42;
    context.stroke();
  }
  const strokeWidth = Math.max(.67, short * .0036);
  if (style === 'waveform') {
    let previousX = left;
    let previousY = cy - short * .05 * signal.wave[0];
    for (let index = 1; index < samplesPerWave; index += 1) {
      const x = left + span * index / (samplesPerWave - 1);
      const y = cy - short * .05 * signal.wave[index];
      const path = pathFor(Math.max(Math.abs(signal.wave[index - 1]), Math.abs(signal.wave[index])));
      path.moveTo(previousX, previousY);
      path.lineTo(x, y);
      previousX = x;
      previousY = y;
    }
    context.lineCap = 'round';
  } else if (style === 'bars') {
    const step = span / bandCount;
    const cellWidth = step * .52;
    for (let index = 0; index < bandCount; index += 1) {
      const value = signal.bands[index];
      const half = Math.max(.33, value * short * .06);
      const x = left + step * (index + .24);
      pathFor(value).rect(x, cy - half, cellWidth, 2 * half);
    }
  } else if (style === 'circle') {
    for (let index = 0; index < bandCount; index += 1) {
      const angle = 2 * Math.PI * index / bandCount - Math.PI / 2;
      const x = Math.cos(angle);
      const y = Math.sin(angle);
      const value = signal.bands[index];
      const edge = radius + short * (.003 + value * .052);
      const path = pathFor(value);
      path.moveTo(cx + x * radius, cy + y * radius);
      path.lineTo(cx + x * edge, cy + y * edge);
    }
  }
  paths.forEach((path, index) => {
    if (!path) return;
    const { fill, opacity } = colors[index];
    // Keep bright colors readable over artwork and light solid backgrounds.
    context.globalAlpha = .45;
    context.strokeStyle = '#0a111b';
    context.lineWidth = style === 'bars' ? .67 : strokeWidth + .67;
    context.stroke(path);
    context.globalAlpha = opacity;
    if (style === 'bars') {
      context.fillStyle = fill;
      context.fill(path);
    } else {
      context.lineWidth = strokeWidth;
      context.strokeStyle = fill;
      context.stroke(path);
    }
  });
  context.restore();
}

export function createVideoPreview(canvas, player) {
  const context = canvas.getContext('2d', { alpha: false });
  const sampleSignal = soundtrackSignal(player);
  const layer = document.createElement('canvas');
  const layerContext = layer.getContext('2d', { alpha: false });
  const pixels = document.createElement('canvas');
  const pixelContext = pixels.getContext('2d', { alpha: false });

  return function paint(current, previous, time, settings, amount = 1, previousTime = time) {
    const [outputWidth, outputHeight] = videoFrameSize(settings.aspect);
    const width = outputWidth / 3;
    const height = outputHeight / 3;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const reactive = settings.motion === 'audio-reactive';
    const visualizer = settings.visualizer && settings.visualizer !== 'none';
    const signal = reactive || visualizer ? sampleSignal(settings.visualizer, reactive) : null;
    const power = signal?.power ?? 0;
    if (settings.backgroundOnly || !previous || amount >= 1 || settings.transition === 'cut') {
      paintArtwork(context, current, time, settings, power);
      if (visualizer) paintVisualizer(context, settings, signal);
      return;
    }
    if (layer.width !== width || layer.height !== height) {
      layer.width = width;
      layer.height = height;
    }
    paintArtwork(context, previous, previousTime, settings, power);
    paintArtwork(layerContext, current, time, settings, power);
    const progress = clip(amount, 0, 1);
    context.save();
    if (settings.transition === 'dip-black') {
      if (progress > .5) context.drawImage(layer, 0, 0);
      context.fillStyle = 'black';
      context.globalAlpha = 1 - Math.abs(2 * progress - 1);
      context.fillRect(0, 0, width, height);
    } else if (settings.transition === 'iris' || settings.transition === 'wipe') {
      context.beginPath();
      if (settings.transition === 'iris') {
        context.arc(width / 2, height / 2, Math.hypot(width, height) * progress / 2, 0, 2 * Math.PI);
      } else {
        context.rect(width * (1 - progress), 0, width * progress, height);
      }
      context.clip();
      context.drawImage(layer, 0, 0);
    } else if (settings.transition === 'slide' || settings.transition === 'push') {
      const smooth = settings.transition === 'push' ? progress ** 2 * (3 - 2 * progress) : progress;
      const edge = Math.round((1 - smooth) * width);
      if (edge !== width) {
        context.drawImage(context.canvas, width - edge, 0, edge, height, 0, 0, edge, height);
        context.drawImage(layer, 0, 0, width - edge, height, edge, 0, width - edge, height);
      }
    } else {
      context.globalAlpha = progress;
      context.drawImage(layer, 0, 0);
      if (settings.transition === 'pixelate') {
        const block = 1 + 27 * Math.sin(progress * Math.PI);
        pixels.width = Math.ceil(width / block);
        pixels.height = Math.ceil(height / block);
        pixelContext.drawImage(canvas, 0, 0, pixels.width, pixels.height);
        context.globalAlpha = 1;
        context.imageSmoothingEnabled = false;
        context.drawImage(pixels, 0, 0, width, height);
      }
    }
    context.restore();
    if (visualizer) paintVisualizer(context, settings, signal);
  };
}
