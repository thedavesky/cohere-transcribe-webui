from types import SimpleNamespace

from transcriber import Options, generation_kwargs


def fake_tokenizer(text, add_special_tokens=False):
    return SimpleNamespace(input_ids=[ord(c) for c in text])


def test_defaults_pass_only_max_new_tokens():
    assert generation_kwargs(Options(), fake_tokenizer) == {"max_new_tokens": 512}


def test_beams_and_sampling():
    kwargs = generation_kwargs(Options(num_beams=4, length_penalty=0.5, do_sample=True, temperature=0.7), fake_tokenizer)
    assert kwargs["num_beams"] == 4 and kwargs["length_penalty"] == 0.5
    assert kwargs["do_sample"] and kwargs["temperature"] == 0.7 and kwargs["top_k"] == 0
    assert "min_p" not in kwargs


def test_words_cover_spellings():
    kwargs = generation_kwargs(Options(banned_words=["foo"], word_bias={"Bar": 2.0}), fake_tokenizer)
    assert [ord(c) for c in "foo"] in kwargs["bad_words_ids"] and [ord(c) for c in "Foo"] in kwargs["bad_words_ids"]
    assert kwargs["sequence_bias"][tuple(ord(c) for c in "bar")] == 2.0
