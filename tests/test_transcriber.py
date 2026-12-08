import os
from types import SimpleNamespace

import pytest

import transcriber
from transcriber import Options, Result, Transcriber, generation_kwargs


def fake_tokenizer(text, add_special_tokens=False):
    return SimpleNamespace(input_ids=[ord(c) for c in text])


def ids(text):
    return [ord(c) for c in text]


def test_defaults_pass_only_max_new_tokens():
    assert generation_kwargs(Options(), fake_tokenizer) == {"max_new_tokens": 512}


def test_sampling_always_passes_top_k():
    kwargs = generation_kwargs(Options(do_sample=True, top_k=0), fake_tokenizer)
    assert kwargs["top_k"] == 0 and "min_p" not in kwargs


def test_word_lists_cover_spellings():
    kwargs = generation_kwargs(Options(banned_words=["foo"], word_bias={"Bar": 2.0}), fake_tokenizer)
    assert ids("foo") in kwargs["bad_words_ids"] and ids("Foo") in kwargs["bad_words_ids"]
    assert kwargs["sequence_bias"][tuple(ids("bar"))] == kwargs["sequence_bias"][tuple(ids("Bar"))] == 2.0


# Fake workers live at module level: the spawned child re-imports them by name.
def ok_worker(model_id, audio, options, messages):
    messages.put(("progress", 0.5, "half"))
    messages.put(("done", Result(text=audio, words=[], no_space=False, warnings=[])))


def failing_worker(model_id, audio, options, messages):
    messages.put(("error", "bad audio"))


def dying_worker(model_id, audio, options, messages):
    os._exit(3)


def test_worker_result_and_progress(monkeypatch):
    monkeypatch.setattr(transcriber, "_worker", ok_worker)
    seen = []
    result = Transcriber().transcribe("clip.wav", Options(), lambda fraction, desc: seen.append((fraction, desc)))
    assert result.text == "clip.wav" and seen == [(0.5, "half")]


@pytest.mark.parametrize(("worker", "message"), [(failing_worker, "bad audio"), (dying_worker, "exit code 3")])
def test_worker_failures_raise(monkeypatch, worker, message):
    monkeypatch.setattr(transcriber, "_worker", worker)
    with pytest.raises(RuntimeError, match=message):
        Transcriber().transcribe("clip.wav", Options())
