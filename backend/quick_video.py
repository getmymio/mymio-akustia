"""Export a song and locally selected artwork as an MP4."""

from math import ceil, floor, isfinite
from pathlib import Path
import re

from . import quick_video_reactive


FPS = 24
MAX_IMAGES = 12
IMAGE_LIMIT = 2 * 1024 * 1024
TRANSITIONS = {
    "cut": None, "dissolve": "fade", "wipe": "wipeleft",
    "slide": "slideleft", "iris": "circleopen",
    "dip-black": "fadeblack", "push": "smoothleft", "pixelate": "pixelize",
}
POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right")
MOTIONS = ("none", "ken-burns", "pan", "float", "bounce", "audio-reactive")
SPEEDS = {"slow": .60, "normal": 1, "fast": 1.55}
ASPECTS = {"landscape": (1920, 1080), "portrait": (1080, 1920), "square": (1080, 1080)}
DEFAULTS = {"motion": "none", "motion_speed": "normal", "bounce_size": 20,
            "background": "#161616", "aspect": "landscape", "audio_motion_strength": 45,
            "visualizer": "none", "visualizer_palette": "ice", "visualizer_position": "lower",
            "background_only": False}
PNG = b"\x89PNG\r\n\x1a\n"
JPEG = b"\xff\xd8\xff"
ASSETS = Path(__file__).resolve().parent.parent / "site" / "quick-video"
CARDS = ("01-created.png", "02-what-is-mymio.png", "03-addons.png", "04-support.png")
CROP_MIN_SIZE = .05
CROP_FIELDS = ("x", "y", "width", "height")
# FFmpeg reports an inspected MP4's duration to the nearest centisecond.
TRIM_END_TOLERANCE = .005001
MIN_TRIM_DURATION = 1 / FPS


def normalize_trim(trim, duration):
    """Validate the range on the source clock, returning None for a full-length export."""
    if trim is None:
        return None
    if (not isinstance(trim, dict) or set(trim) != {"start", "end"}
            or any(type(value) not in (int, float) or not isfinite(value) for value in trim.values())):
        raise ValueError("Enter a start and end time in seconds.")
    if type(duration) not in (int, float) or not isfinite(duration) or duration <= 0:
        raise ValueError("Akustia could not determine the video length.")
    start, end = float(trim["start"]), float(trim["end"])
    if start < 0 or start >= end or end > duration + TRIM_END_TOLERANCE:
        raise ValueError("Choose a start before the end, within the video.")
    end = min(end, duration)
    if start == 0 and end == duration:
        return None
    if end - start < MIN_TRIM_DURATION - 1e-8:
        raise ValueError("Keep at least one video frame in the trim.")
    return {"start": start, "end": end}


def _trim_filters(trim, total_frames):
    duration = trim["end"] - trim["start"]
    first = floor(trim["start"] * FPS + 1e-8)
    length = ceil(duration * FPS - 1e-8)
    last = min(total_frames, first + length)
    return (
        f"trim=start_frame={first}:end_frame={last},setpts=PTS-STARTPTS",
        f"atrim=start={trim['start']:.9f}:end={trim['end']:.9f},asetpts=PTS-STARTPTS",
        last - first,
    )


def normalize_crop(crop):
    """Validate the normalized crop rectangle used by the preview and encoder."""
    if crop is None:
        return None
    if (not isinstance(crop, dict) or set(crop) != set(CROP_FIELDS) or
            any(type(value) not in (int, float) or not 0 <= value <= 1 for value in crop.values())):
        raise ValueError("Choose a crop inside the video frame.")
    x, y, width, height = (float(crop[field]) for field in CROP_FIELDS)
    if (width < CROP_MIN_SIZE or height < CROP_MIN_SIZE or
            x + width > 1 + 1e-8 or y + height > 1 + 1e-8):
        raise ValueError("Keep the crop inside the frame and at least 5% wide and tall.")
    if x == y == 0 and width == height == 1:
        return None
    return {"x": min(x, 1 - width), "y": min(y, 1 - height), "width": width, "height": height}


def crop_pixels(crop, width, height):
    """Map normalized edges onto the H.264 chroma sample grid."""
    crop = normalize_crop(crop)
    if crop is None:
        return 0, 0, width, height

    def span(start, size, resolution):
        limit = resolution - resolution % 2
        first = min(limit - 2, floor(start * resolution / 2 + .5) * 2)
        end = min(limit, max(first + 2, floor((start + size) * resolution / 2 + .5) * 2))
        return first, end - first

    x, cropped_width = span(crop["x"], crop["width"], width)
    y, cropped_height = span(crop["y"], crop["height"], height)
    return x, y, cropped_width, cropped_height


def validate(mode, position, transition, images, *, motion="none", motion_speed="normal",
             bounce_size=20, background="#161616", aspect="landscape", audio_motion_strength=45,
             visualizer="none", visualizer_palette="ice", visualizer_position="lower",
             background_only=False, crop=None):
    if (mode not in ("cards", "artwork") or position not in POSITIONS
            or not isinstance(transition, str) or transition not in TRANSITIONS):
        raise ValueError("Choose a supported video layout, label position and transition.")
    if (motion not in MOTIONS or not isinstance(motion_speed, str) or motion_speed not in SPEEDS
            or not isinstance(aspect, str) or aspect not in ASPECTS):
        raise ValueError("Choose supported video animation, speed and framing options.")
    if type(bounce_size) is not int or not 10 <= bounce_size <= 40:
        raise ValueError("Choose an animation size from 10% to 40%.")
    if not isinstance(background, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", background):
        raise ValueError("Choose a valid video background color.")
    if type(audio_motion_strength) is not int or not 10 <= audio_motion_strength <= 100:
        raise ValueError("Choose an audio motion strength from 10% to 100%.")
    if (visualizer not in quick_video_reactive.VISUALIZERS or not isinstance(visualizer_palette, str)
            or visualizer_palette not in quick_video_reactive.PALETTES
            or not isinstance(visualizer_position, str) or visualizer_position not in quick_video_reactive.POSITIONS):
        raise ValueError("Choose a supported visualizer, color scheme and position.")
    if type(background_only) is not bool:
        raise ValueError("Choose artwork or a solid color as the video background.")
    if background_only:
        if images or motion != "none" or visualizer == "none":
            raise ValueError("Choose a visualizer with a solid color or attach artwork to use image effects.")
    elif not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError(f"Choose between 1 and {MAX_IMAGES} images.")
    if any(len(image) > IMAGE_LIMIT or not image.startswith((JPEG, PNG)) for image in images):
        raise ValueError("An image could not be prepared. Choose a valid PNG, JPEG or WebP image.")
    normalize_crop(crop)


def label_filter(position, width, height):
    margin_x, margin_y = round(width * 72 / 1920), round(min(width, height) * 60 / 1080)
    x = f"W-w-{margin_x}" if position.endswith("right") else str(margin_x)
    y = str(margin_y) if position.startswith("top") else f"H-h-{margin_y}"
    return f"overlay=x={x}:y={y}"


def _bounce(span, start, velocity, clock):
    # Unfold the path into a straight line, reflecting every time it reaches an edge.
    return f"{span}-abs(mod({span}*{start}+{velocity}*{clock},2*{span})-{span})"


def _motion_position(motion, short, speed, start):
    clock = f"(t+{_seconds(start)})"
    if motion == "bounce":
        return (_bounce("(W-w)", .17, short * .31 * speed, clock),
                _bounce("(H-h)", .22, short * .255 * speed, clock))
    return (f"(W-w)/2+W*0.04*sin(2*PI*{speed}*{clock}/7)",
            f"(H-h)/2-H*0.05*sin(2*PI*{speed}*{clock}/4.8)")


def _camera_filter(motion, width, height, speed, frames):
    center = "(iw-iw/zoom)/2"
    if motion == "ken-burns":
        zoom = f"1+0.08*(1-cos(2*PI*on*{speed}/{20 * FPS}))"
        x = center
    else:
        zoom = "1.14"
        x = f"(iw-iw/zoom)*(1-cos(2*PI*on*{speed}/{18 * FPS}))/2"
    return (f"zoompan=z='{zoom}':x='{x}':y='(ih-ih/zoom)/2':d={frames}:s={width}x{height}:fps={FPS}")


def _seconds(frames):
    return f"{frames / FPS:.8f}"


def timeline(duration, image_count, mode, transition):
    """Compile one frame plan for the editor and the MP4 renderer."""
    if (type(duration) not in (int, float) or not isfinite(duration) or not 0 < duration <= 600
            or type(image_count) is not int or not 0 <= image_count <= MAX_IMAGES
            or mode not in ("cards", "artwork") or transition not in TRANSITIONS):
        raise ValueError("Choose a supported video timeline and soundtrack up to ten minutes.")
    total = max(1, ceil(duration * FPS - 1e-8))
    card_frames = min(5 * FPS, total // 10) if mode == "cards" else 0
    start, end = len(CARDS) * card_frames, total - card_frames
    content = end - start
    image_count = max(1, image_count)
    if content < image_count:
        raise ValueError("The audio is too short for that many images.")
    overlap = min(round(.65 * FPS), content // image_count // 3) if TRANSITIONS[transition] and image_count > 1 else 0
    edges = [round(index * content / image_count) for index in range(image_count + 1)]
    return {"fps": FPS, "total_frames": total, "content_start": start, "content_end": end,
            "card_frames": card_frames, "cards": list(CARDS) if card_frames else [],
            "edges": edges, "overlap_frames": overlap}


def _media_duration(details):
    duration_info = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", details)
    if duration_info is None:
        return -1
    hours, minutes, seconds = map(float, duration_info.groups())
    return hours * 3600 + minutes * 60 + seconds


def _verify_video(media, target, duration, width, height, stop):
    if not target.is_file() or target.stat().st_size < 1024:
        raise ValueError("The video encoder produced an empty file. Try different images.")
    # The bundled audio tools include FFmpeg. Check both mapped streams and sample
    # the final video without adding a second full-length transcode or requiring FFprobe.
    diagnostic = media(["-xerror", "-threads", "1", "-ss", f"{max(0, duration - .24):.6f}",
                        "-i", target, "-map", "0:v:0", "-map", "0:a:0", "-t", "0.16",
                        "-f", "null", "-"], stop,
                       "The finished MP4 could not be decoded. Try rendering the video again.",
                       capture=True, timeout=30)
    details = diagnostic.split("Stream mapping:", 1)[0]
    if (not re.search(rf"Video: h264[^\n]*\b{width}x{height}\b", details)
            or not re.search(r"Audio: aac\b", details)
            or abs(_media_duration(details) - duration) > 1 / FPS + .025
            or not any(int(frame) for frame in re.findall(r"frame=\s*(\d+)", diagnostic))):
        raise ValueError("The finished MP4 does not match the soundtrack or video settings.")


def inspect_video(media, source, stop):
    error = "Akustia could not read the finished video and soundtrack."
    diagnostic = media(["-protocol_whitelist", "file", "-threads", "1", "-i", source,
                        "-map", "0:v:0", "-map", "0:a:0", "-t", "0.12", "-f", "null", "-"],
                       stop, error, capture=True, timeout=30)
    details = diagnostic.split("Stream mapping:", 1)[0]
    size = re.search(r"Video: h264[^\n]*?, (\d+)x(\d+)(?=[,\s])", details)
    duration = _media_duration(details)
    if size is None or not 0 < duration <= 601 or not re.search(r"Audio: aac\b", details):
        raise ValueError(error)
    width, height = map(int, size.groups())
    if min(width, height) < 2 or width * height > 8294400:
        raise ValueError(error)
    return {"width": width, "height": height, "duration": duration}


def render_crop(media, source, crop, work, stop, *, report=None):
    crop = normalize_crop(crop)
    if crop is None:
        raise ValueError("Select a smaller region before saving a cropped version.")
    if report:
        report("Preparing video", 6, "Checking the original video and soundtrack.")
    info = inspect_video(media, source, stop)
    x, y, width, height = crop_pixels(crop, info["width"], info["height"])
    if x == y == 0 and (width, height) == (info["width"], info["height"]):
        raise ValueError("Select a smaller region before saving a cropped version.")
    duration = info["duration"]
    target = work / "out" / "quick-video.mp4"
    options = {}
    if report:
        report("Rendering video", 14, "Encoding the cropped video.")
        options["progress"] = lambda frames: report("Rendering video", min(98, 14 + round(84 * frames / (duration * FPS))),
                                                     "Encoding the cropped video.")
    media(["-protocol_whitelist", "file", "-i", source, "-map", "0:v:0", "-map", "0:a:0",
           "-vf", f"crop={width}:{height}:{x}:{y},setsar=1,format=yuv420p", "-fps_mode", "passthrough",
           "-c:v", "libx264", "-threads:v", "4", "-preset", "veryfast", "-crf", "20",
           "-c:a", "copy", "-movflags", "+faststart", target],
          stop, "The cropped video could not be saved. Try rendering it again.",
          timeout=max(180, 90 + duration * 8), **options)
    if report:
        report("Rendering video", 99, "Checking that the video and soundtrack play correctly.")
    _verify_video(media, target, duration, width, height, stop)
    return [target.name]


def render_trim(media, source, trim, work, stop, *, report=None, crop=None):
    if report:
        report("Preparing video", 6, "Checking the original video and soundtrack.")
    info = inspect_video(media, source, stop)
    trim = normalize_trim(trim, info["duration"])
    if trim is None:
        raise ValueError("Choose a shorter time range before saving a trimmed version.")
    total = ceil(info["duration"] * FPS - 1e-8)
    video_filter, audio_filter, frames = _trim_filters(trim, total)
    x, y, width, height = crop_pixels(crop, info["width"], info["height"])
    if crop is not None:
        video_filter += f",crop={width}:{height}:{x}:{y},setsar=1,format=yuv420p"
    duration = trim["end"] - trim["start"]
    target = work / "out" / "quick-video.mp4"
    options = {}
    if report:
        report("Rendering video", 14, "Encoding the trimmed video and soundtrack.")
        options["progress"] = lambda count: report("Rendering video", min(98, 14 + round(84 * count / frames)),
                                                   "Encoding the trimmed video and soundtrack.")
    media(["-protocol_whitelist", "file", "-i", source, "-map", "0:v:0", "-map", "0:a:0",
           "-vf", video_filter, "-af", audio_filter, "-fps_mode", "passthrough",
           "-c:v", "libx264", "-threads:v", "4", "-preset", "veryfast", "-crf", "20",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", target],
          stop, "The trimmed video could not be saved. Try rendering it again.",
          timeout=max(180, 90 + info["duration"] * 8), **options)
    if report:
        report("Rendering video", 99, "Checking that the video and soundtrack play correctly.")
    _verify_video(media, target, duration, width, height, stop)
    return [target.name]


def render_edit(media, source, adjustments, work, stop, *, report=None):
    crop = adjustments.get("crop")
    if trim := adjustments.get("trim"):
        return render_trim(media, source, trim, work, stop, report=report, crop=crop)
    return render_crop(media, source, crop, work, stop, report=report)


def render(media, source, duration, images, mode, position, transition, work, stop, *,
           motion="none", motion_speed="normal", bounce_size=20, background="#161616", aspect="landscape",
           lyrics=None, lyric_marker=None, audio_motion_strength=45,
           visualizer="none", visualizer_palette="ice", visualizer_position="lower", background_only=False,
           report=None, verify=None, crop=None, trim=None):
    plan = timeline(duration, len(images), mode, transition)
    trim = normalize_trim(trim, duration)
    total = plan["total_frames"]
    card_frames = plan["card_frames"]
    content_start, content_end = plan["content_start"], plan["content_end"]
    content = content_end - content_start
    effect = TRANSITIONS[transition]
    overlap = plan["overlap_frames"]
    edges = plan["edges"]
    args, filters = ["-filter_complex_threads", "2"], []
    picture_count = 0
    width, height = ASPECTS[aspect]
    x, y, output_width, output_height = crop_pixels(crop, width, height)
    format_video = "format=yuv420p"
    if (x, y, output_width, output_height) != (0, 0, width, height):
        format_video = f"crop={output_width}:{output_height}:{x}:{y},setsar=1,{format_video}"
    render_duration = duration
    output_frames = total
    audio_options = []
    if trim:
        # Slice after compositing so text, image movement and visualizers still share the source clock.
        video_filter, audio_filter, output_frames = _trim_filters(trim, total)
        format_video = f"{video_filter},{format_video}"
        audio_options = ["-af", audio_filter]
        render_duration = trim["end"] - trim["start"]
    short = min(width, height)
    speed = SPEEDS[motion_speed]
    color = "0x" + background[1:]
    canvas = f"color=c={color}:s={width}x{height}:r={FPS}"
    has_visualizer = visualizer != "none"
    has_audio_motion = motion == "audio-reactive"
    if report and (has_visualizer or has_audio_motion):
        report("Preparing video", 9, "Analyzing the soundtrack for audio effects.")
    signal = quick_video_reactive.analyze(source, total, FPS, visualizer, stop) if has_visualizer or has_audio_motion else None

    def picture(path, frames, *, source_format=None, start=0):
        nonlocal picture_count
        index = picture_count
        picture_count += 1
        if source_format:
            args.extend(["-protocol_whitelist", "file", "-f", source_format, "-max_pixels", "8294400"])
        args.extend(["-threads", "1", "-framerate", str(FPS), "-i", path])
        animation = motion if source_format else "none"
        floating = animation in ("float", "bounce")
        reactive = animation == "audio-reactive"
        edge = round(short * bounce_size / 200) * 2
        scale = f"{edge}:{edge}" if floating else f"{width}:{height}"
        if reactive:
            fitted_width, fitted_height = quick_video_reactive.fit(width, height)
            scale = f"{fitted_width}:{fitted_height}"
        fit = f"scale={scale}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"
        if floating:
            x, y = _motion_position(animation, short, speed, start)
            filters.append(f"{canvas},trim=end_frame={frames}[bg{index}]")
            filters.append(f"[{index}:v]{fit},format=yuva444p[logo{index}]")
            filters.append(f"[bg{index}][logo{index}]overlay=x='{x}':y='{y}':format=yuv444[p{index}]")
        elif reactive:
            command_path = work / f"audio-motion-{index}.cmd"
            zoom, lift = quick_video_reactive.image_motion(command_path, signal, index, content_start + start,
                                                           frames, short, audio_motion_strength, FPS)
            filters.append(f"{canvas},trim=end_frame={frames}[bg{index}]")
            filters.append(f"[{index}:v]{fit},format=yuva444p,tpad=stop_mode=clone:stop={frames},"
                           f"trim=end_frame={frames},sendcmd=f={command_path.name},{zoom}=w=iw:h=-2[logo{index}]")
            filters.append(f"[bg{index}][logo{index}]{lift}=x=(W-w)/2:y=(H-h)/2:format=yuv444[p{index}]")
        else:
            frame = f"[{index}:v]{fit},pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={color}"
            if source_format == "png_pipe":
                filters.append(f"{canvas},trim=end_frame=1[bg{index}]")
                filters.append(f"[{index}:v]{fit},format=yuva444p[art{index}]")
                frame = f"[bg{index}][art{index}]overlay=x=(W-w)/2:y=(H-h)/2:format=yuv444:shortest=1"
            animate = (_camera_filter(animation, width, height, speed, frames) if animation in ("ken-burns", "pan")
                       else f"tpad=stop_mode=clone:stop={frames}")
            filters.append(f"{frame},{animate},format=yuv444p,trim=end_frame={frames}[p{index}]")
        return f"[p{index}]"

    stills = []
    for index, image in enumerate(images):
        png = image.startswith(PNG)
        file = work / f"image-{index}{'.png' if png else '.jpg'}"
        file.write_bytes(image)
        length = edges[index + 1] - edges[index]
        stills.append(picture(file, length + (overlap if index + 1 < len(images) else 0),
                              source_format="png_pipe" if png else "jpeg_pipe", start=edges[index]))

    if background_only:
        filters.append(f"{canvas},trim=end_frame={content},format=yuv444p[artwork]")
        artwork = "[artwork]"
    else:
        artwork = stills[0]
    if overlap and len(stills) > 1:
        for index, still in enumerate(stills[1:], 1):
            joined = f"[x{index}]"
            filters.append(f"{artwork}{still}xfade=transition={effect}:duration={_seconds(overlap)}:"
                           f"offset={_seconds(edges[index])}{joined}")
            artwork = joined
    elif len(stills) > 1:
        filters.append(f"{''.join(stills)}concat=n={len(stills)}:v=1:a=0[artwork]")
        artwork = "[artwork]"

    if card_frames:
        intro = [picture(ASSETS / card, card_frames) for card in plan["cards"]]
        filters.append(f"{intro[-1]}split[early][late]")
        sequence = "".join(intro[:-1]) + "[early]" + artwork + "[late]"
        filters.append(f"{sequence}concat=n={len(CARDS) + 2}:v=1:a=0[composed]")
    elif mode == "artwork":
        args.extend(["-i", ASSETS / "brand-label.png"])
        label_width = round(368 * width / 3840) * 2
        filters.append(f"[{picture_count}:v]scale={label_width}:-2[label]")
        filters.append(f"{artwork}[label]{label_filter(position, width, height)}[composed]")
        picture_count += 1
    else:
        filters.append(f"{artwork}null[composed]")

    target = work / "out" / "quick-video.mp4"
    clock = f"[composed]settb=1/{FPS},setpts=N,trim=end_frame={total}"
    has_lyrics = lyrics is not None or lyric_marker is not None
    uses_script = has_lyrics or has_visualizer or has_audio_motion
    if not uses_script:
        filters.append(f"{clock},{format_video}[video]")
        graph = ["-filter_complex", ";".join(filters)]
    else:
        if has_visualizer:
            visualizer_path = work / "soundtrack-visualizer.ass"
            quick_video_reactive.write_visualizer(visualizer_path, signal, visualizer, visualizer_palette,
                                                  visualizer_position, width, height, content_start, content_end,
                                                  FPS, stop)
            clock += f",ass={visualizer_path.name}"
        if has_lyrics:
            from . import lyric_overlay
            plan = lyric_overlay.validate(lyrics, lyric_marker, duration=duration)
            filters.append(f"{clock}[lyric-clock]")
            layer, picture_count = lyric_overlay.add(filters, args, picture_count, work, width, height,
                                                     duration, plan, lyric_marker)
        else:
            layer = f"{clock},"
        filters.append(f"{layer}{format_video}[video]")
        script = work / "video.ffgraph"
        script.write_text(";".join(filters), encoding="utf-8")
        graph = ["-/filter_complex", script]
    args.extend(["-i", source, *graph, "-map", "[video]",
                 "-map", f"{picture_count}:a:0", *audio_options, "-r", str(FPS), "-c:v", "libx264",
                 "-threads:v", "4", "-preset", "veryfast", "-tune", "stillimage", "-crf", "20",
                 "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", target])
    options = {"cwd": work} if uses_script else {}
    if report:
        report("Rendering video", 14, "Encoding the MP4.")
        options["progress"] = lambda frames: report("Rendering video", min(98, 14 + round(84 * frames / output_frames)),
                                                     "Encoding the MP4.")
    media(args, stop, "The video could not be rendered. Check the images and try again.",
          timeout=max(180, 90 + duration * 8), **options)
    if verify:
        if report:
            report("Rendering video", 99, "Checking that the video and soundtrack play correctly.")
        verify(media, target, render_duration, output_width, output_height, stop)
    elif not target.is_file() or target.stat().st_size < 1024:
        raise ValueError("The video encoder produced an empty file. Try different images.")
    return [target.name]
