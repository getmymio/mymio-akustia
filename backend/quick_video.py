"""Export a song and locally selected artwork as an MP4."""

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


def validate(mode, position, transition, images, *, motion="none", motion_speed="normal",
             bounce_size=20, background="#161616", aspect="landscape", audio_motion_strength=45,
             visualizer="none", visualizer_palette="ice", visualizer_position="lower",
             background_only=False):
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


def render(media, source, duration, images, mode, position, transition, work, stop, *,
           motion="none", motion_speed="normal", bounce_size=20, background="#161616", aspect="landscape",
           lyrics=None, lyric_marker=None, audio_motion_strength=45,
           visualizer="none", visualizer_palette="ice", visualizer_position="lower", background_only=False):
    total = max(1, round(duration * FPS))
    card_frames = min(5 * FPS, total // 10) if mode == "cards" else 0
    content_start, content_end = len(CARDS) * card_frames, total - card_frames
    content = content_end - content_start
    image_count = max(1, len(images))
    if content < image_count:
        raise ValueError("The audio is too short for that many images.")
    effect = TRANSITIONS[transition]
    overlap = min(round(.65 * FPS), content // image_count // 3) if effect else 0
    edges = [round(index * content / image_count) for index in range(image_count + 1)]
    args, filters = ["-filter_complex_threads", "2"], []
    picture_count = 0
    width, height = ASPECTS[aspect]
    short = min(width, height)
    speed = SPEEDS[motion_speed]
    color = "0x" + background[1:]
    canvas = f"color=c={color}:s={width}x{height}:r={FPS}"
    has_visualizer = visualizer != "none"
    has_audio_motion = motion == "audio-reactive"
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
        intro = [picture(ASSETS / card, card_frames) for card in CARDS]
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
        filters.append(f"{clock},format=yuv420p[video]")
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
        filters.append(f"{layer}format=yuv420p[video]")
        script = work / "video.ffgraph"
        script.write_text(";".join(filters), encoding="utf-8")
        graph = ["-/filter_complex", script]
    args.extend(["-i", source, *graph, "-map", "[video]",
                 "-map", f"{picture_count}:a:0", "-r", str(FPS), "-c:v", "libx264",
                 "-threads:v", "4", "-preset", "veryfast", "-tune", "stillimage", "-crf", "20",
                 "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", target])
    media(args, stop, "The video could not be rendered. Check the images and try again.",
          timeout=900, **({"cwd": work} if uses_script else {}))
    if not target.is_file() or target.stat().st_size < 1024:
        raise ValueError("The video encoder produced an empty file. Try different images.")
    return [target.name]
