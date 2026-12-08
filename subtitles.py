"""Group word timestamps into SRT subtitles."""

SENTENCE_ENDS = (".", "?", "!", "。", "？", "！")


def format_time(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def to_srt(
    words: list[dict],
    sep: str = " ",
    max_chars: int = 84,
    max_seconds: float = 6.0,
    max_pause: float = 0.8,
) -> str:
    """Build SRT text from `[{"text": str, "timestamp": (start, end)}]`.

    A new subtitle starts after a sentence end, a pause over `max_pause`, or before one
    would exceed `max_chars` or `max_seconds`. `sep` is "" for Chinese and Japanese.
    """
    cues = []  # [start, end, text]
    for word in words:
        text, (start, end) = word["text"].strip(), word["timestamp"]
        if cues:
            first, last, line = cues[-1]
            if not (
                line.endswith(SENTENCE_ENDS)
                or start - last > max_pause
                or end - first > max_seconds
                or len(line + sep + text) > max_chars
            ):
                cues[-1] = [first, end, line + sep + text]
                continue
        cues.append([start, end, text])
    return "".join(
        f"{i}\n{format_time(start)} --> {format_time(end)}\n{text}\n\n"
        for i, (start, end, text) in enumerate(cues, 1)
    )
