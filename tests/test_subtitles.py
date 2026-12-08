from subtitles import format_time, to_srt


def words(*items):
    return [{"text": text, "timestamp": (start, end)} for text, start, end in items]


def cue_texts(srt):
    return [block.split("\n")[2] for block in srt.strip().split("\n\n")]


def test_format_time():
    assert format_time(0) == "00:00:00,000"
    assert format_time(3661.5) == "01:01:01,500"
    assert format_time(59.9996) == "00:01:00,000"


def test_srt_format():
    assert to_srt(words(("Hi", 0, 0.5), ("there", 0.6, 1.2))) == "1\n00:00:00,000 --> 00:00:01,200\nHi there\n\n"
    assert to_srt([]) == ""


def test_new_cue_after_sentence_end_pause_and_limits():
    assert cue_texts(to_srt(words(("Hi.", 0, 1), ("Yes", 1, 2)))) == ["Hi.", "Yes"]
    assert cue_texts(to_srt(words(("a", 0, 1), ("b", 2, 3)), max_pause=0.8)) == ["a", "b"]
    assert cue_texts(to_srt(words(("aaaa", 0, 1), ("bbbb", 1, 2)), max_chars=8)) == ["aaaa", "bbbb"]
    assert cue_texts(to_srt(words(("a", 0, 1), ("b", 1, 2.5)), max_seconds=2)) == ["a", "b"]


def test_no_space_languages():
    assert cue_texts(to_srt(words(("東", 0, 0.2), ("京", 0.2, 0.4)), sep="")) == ["東京"]
