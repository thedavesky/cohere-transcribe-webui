from subtitles import format_time, to_srt


def words(*items):
    return [{"text": text, "timestamp": (start, end)} for text, start, end in items]


def test_format_time():
    assert format_time(3661.5) == "01:01:01,500"
    assert format_time(0) == "00:00:00,000"


def test_splits_on_sentence_end_and_pause():
    srt = to_srt(words(("Hi.", 0, 0.5), ("a", 0.6, 1), ("b", 1, 1.2), ("c", 3661.5, 3662)))
    assert srt == (
        "1\n00:00:00,000 --> 00:00:00,500\nHi.\n\n"
        "2\n00:00:00,600 --> 00:00:01,200\na b\n\n"
        "3\n01:01:01,500 --> 01:01:02,000\nc\n\n"
    )


def test_limits():
    assert to_srt(words(("aaaa", 0, 1), ("bbbb", 1, 2)), max_chars=8).count(" --> ") == 2
    assert to_srt(words(("a", 0, 1), ("b", 1, 2.5)), max_seconds=2).count(" --> ") == 2


def test_no_space_and_empty():
    assert "東京" in to_srt(words(("東", 0, 0.2), ("京", 0.2, 0.4)), sep="")
    assert to_srt([]) == ""
