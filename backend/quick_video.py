"""Export a song and locally selected stills as an MP4."""

from pathlib import Path


FPS = 24
MAX_IMAGES = 12
IMAGE_LIMIT = 2 * 1024 * 1024
TRANSITIONS = {
    "cut": None, "dissolve": "fade", "wipe": "wipeleft",
    "slide": "slideleft", "iris": "circleopen",
}
POSITIONS = ("top-left", "top-right", "bottom-left", "bottom-right")
ASSETS = Path(__file__).resolve().parent.parent / "site" / "quick-video"
CARDS = ("01-created.png", "02-what-is-mymio.png", "03-addons.png", "04-support.png")
FIT = ("scale=1920:1080:force_original_aspect_ratio=decrease:force_divisible_by=2,"
       "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x161616,setsar=1")


def validate(mode, position, transition, images):
    if (mode not in ("cards", "artwork") or position not in POSITIONS
            or not isinstance(transition, str) or transition not in TRANSITIONS):
        raise ValueError("Choose a supported video layout, label position and transition.")
    if not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError(f"Choose between 1 and {MAX_IMAGES} images.")
    if any(len(image) > IMAGE_LIMIT or not image.startswith(b"\xff\xd8\xff") for image in images):
        raise ValueError("An image could not be prepared. Choose a valid PNG, JPEG or WebP image.")


def label_filter(position):
    x = "W-w-72" if position.endswith("right") else "72"
    y = "60" if position.startswith("top") else "H-h-60"
    return f"overlay=x={x}:y={y}"


def _seconds(frames):
    return f"{frames / FPS:.8f}"


def render(media, source, duration, images, mode, position, transition, work, stop):
    total = max(1, round(duration * FPS))
    card_frames = min(5 * FPS, total // 10) if mode == "cards" else 0
    content = total - (len(CARDS) + 1) * card_frames
    if content < len(images):
        raise ValueError("The audio is too short for that many images.")
    effect = TRANSITIONS[transition]
    overlap = min(round(.65 * FPS), content // len(images) // 3) if effect else 0
    edges = [round(index * content / len(images)) for index in range(len(images) + 1)]
    args, filters = ["-filter_complex_threads", "2"], []
    picture_count = 0

    def picture(path, frames, *, jpeg=False):
        nonlocal picture_count
        index = picture_count
        picture_count += 1
        if jpeg:
            args.extend(["-protocol_whitelist", "file", "-f", "jpeg_pipe", "-max_pixels", "8294400"])
        args.extend(["-threads", "1", "-framerate", str(FPS), "-i", path])
        filters.append(
            f"[{index}:v]{FIT},format=yuv444p,"
            f"tpad=stop_mode=clone:stop={frames},trim=end_frame={frames}[p{index}]"
        )
        return f"[p{index}]"

    stills = []
    for index, image in enumerate(images):
        file = work / f"image-{index}.jpg"
        file.write_bytes(image)
        length = edges[index + 1] - edges[index]
        stills.append(picture(file, length + (overlap if index + 1 < len(images) else 0), jpeg=True))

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
        filters.append(f"{artwork}[{picture_count}:v]{label_filter(position)}[composed]")
        picture_count += 1
    else:
        filters.append(f"{artwork}null[composed]")

    target = work / "out" / "quick-video.mp4"
    filters.append(f"[composed]settb=1/{FPS},setpts=N,trim=end_frame={total},format=yuv420p[video]")
    args.extend(["-i", source, "-filter_complex", ";".join(filters), "-map", "[video]",
                 "-map", f"{picture_count}:a:0", "-r", str(FPS), "-c:v", "libx264",
                 "-threads:v", "4", "-preset", "veryfast", "-tune", "stillimage", "-crf", "20",
                 "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", target])
    media(args, stop, "The video could not be rendered. Check the images and try again.", timeout=900)
    if not target.is_file() or target.stat().st_size < 1024:
        raise ValueError("The video encoder produced an empty file. Try different images.")
    return [target.name]
