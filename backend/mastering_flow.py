"""Options shared by music generation, accompaniment, and the final mix."""

ENGINE = "sonicmaster"
PROMPTS = {
    "balanced": "Balance the mix and improve its clarity. Keep the existing dynamics, vocal and room ambience.",
    "clarity": "Improve definition in the midrange and reduce muddiness. Preserve the performance and ambience.",
    "warmth": "Soften harsh treble and gently balance the low midrange. Preserve the performance and ambience.",
}


def mastering_preset(value):
    if not isinstance(value, str) or (value != "off" and value not in PROMPTS):
        raise ValueError("Choose a supported mix polish setting.")
    return value
