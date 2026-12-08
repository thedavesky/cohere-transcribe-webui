"""Cohere Transcribe 2: load the model and turn one audio file into text and word timings.

Free of UI code, so it can be used from Gradio, a script or tests alike.
"""

import multiprocessing
import queue
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
# 35 s chunks per generate call: keeps GPU memory flat on long recordings
CHUNK_BATCH_SIZE = 8
_CJK = re.compile(r"[぀-ヿ一-鿿]")


@dataclass
class Options:
    """Everything a user can change about one transcription (see docs/USER_SETTINGS.md)."""

    language: str | None = None  # None = auto-detect
    transcript_mode: str = "verbatim"  # or "clean"
    device: str = "cuda:0"
    dtype: str = "bfloat16"  # what the checkpoint's "auto" picks
    num_beams: int = 1
    length_penalty: float = 1.0
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    max_new_tokens: int = 512
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    banned_words: list[str] = field(default_factory=list)
    word_bias: dict[str, float] = field(default_factory=dict)
    timestamps: str = "10ms"  # or "80ms"
    word_boundary_window_frames: int = 48
    word_boundary_penalty: float = 0.05
    word_boundary_min_duration_frames: int = 6


@dataclass
class Result:
    text: str
    words: list[dict]  # [{"text": str, "timestamp": (start, end)}]; empty with beam search
    no_space: bool  # Chinese / Japanese: words are joined without spaces
    warnings: list[str]


def available_devices() -> list[tuple[str, str]]:
    """(label, device_map value) for each usable device, GPUs first."""
    gpus = [(f"GPU {i}: {torch.cuda.get_device_name(i)}", f"cuda:{i}") for i in range(torch.cuda.device_count())]
    return gpus + [("CPU", "cpu")]


def _word_variants(tokenizer, word: str) -> list[list[int]]:
    """Token ids of a word as typed, lowercased and capitalised (each spelling tokenizes differently)."""
    spellings = dict.fromkeys([word, word.lower(), word[:1].upper() + word[1:]])
    return [tokenizer(spelling, add_special_tokens=False).input_ids for spelling in spellings]


def generation_kwargs(options: Options, tokenizer) -> dict:
    """The `generate` arguments for `options`, leaving out those at their no-op value."""
    o = options
    kwargs = {"max_new_tokens": o.max_new_tokens}
    if o.num_beams > 1:
        kwargs |= {"num_beams": o.num_beams, "length_penalty": o.length_penalty}
    if o.do_sample:
        # top_k is always passed: the library would otherwise default it to 50
        kwargs |= {"do_sample": True, "temperature": o.temperature, "top_p": o.top_p, "top_k": o.top_k}
        if o.min_p > 0:
            kwargs["min_p"] = o.min_p
    if o.repetition_penalty != 1.0:
        kwargs["repetition_penalty"] = o.repetition_penalty
    if o.no_repeat_ngram_size > 0:
        kwargs["no_repeat_ngram_size"] = o.no_repeat_ngram_size
    if o.banned_words:
        kwargs["bad_words_ids"] = [ids for word in o.banned_words for ids in _word_variants(tokenizer, word)]
    if o.word_bias:
        kwargs["sequence_bias"] = {
            tuple(ids): bias for word, bias in o.word_bias.items() for ids in _word_variants(tokenizer, word)
        }
    return kwargs


class Transcriber:
    """Runs each transcription in a fresh process, so the model and the CUDA context are gone when it ends."""

    def __init__(self, model_id: str = MODEL_ID):
        self.model_id = model_id
        # one transcription at a time: two models at once could run out of GPU memory
        self._lock = threading.Lock()

    def load(self, device: str, dtype: str = "bfloat16"):
        model = AutoModelForSpeechSeq2Seq.from_pretrained(self.model_id, device_map=device, dtype=DTYPES[dtype])
        # Options.max_new_tokens replaces the config's max_length, which would otherwise warn on every call
        model.generation_config.max_length = None
        return model

    def transcribe(
        self, audio: str, options: Options, progress: Callable[[float, str], None] = lambda fraction, desc: None
    ) -> Result:
        """Transcribe one audio file (path or URL). Audio over 35 s is split and done in batches of chunks."""
        with self._lock:
            ctx = multiprocessing.get_context("spawn")  # fork would copy this process's CUDA state
            messages = ctx.Queue()
            worker = ctx.Process(target=_worker, args=(self.model_id, audio, options, messages), daemon=True)
            worker.start()
            try:
                while True:
                    try:
                        kind, *payload = messages.get(timeout=1)
                    except queue.Empty:
                        if worker.is_alive():
                            continue
                        try:  # it may have sent its last message just before exiting
                            kind, *payload = messages.get(timeout=5)
                        except queue.Empty:
                            raise RuntimeError(f"Transcription process died (exit code {worker.exitcode})") from None
                    if kind == "progress":
                        progress(*payload)
                    elif kind == "error":
                        raise RuntimeError(payload[0])
                    else:
                        return payload[0]
            finally:
                worker.join(timeout=10)
                if worker.is_alive():
                    worker.kill()

    def _transcribe(self, audio, o: Options, progress) -> Result:
        progress(0.0, "Loading model")
        model = self.load(o.device, o.dtype)
        p = AutoProcessor.from_pretrained(self.model_id)
        p.word_boundary_window_frames = o.word_boundary_window_frames
        p.word_boundary_penalty = o.word_boundary_penalty
        p.word_boundary_min_duration_frames = o.word_boundary_min_duration_frames

        progress(0.0, "Reading audio")
        inputs = p.apply_transcription_request(audio, language=o.language, transcript_mode=o.transcript_mode)
        mask = inputs["attention_mask"]
        rows = len(mask)
        fe = p.feature_extractor
        chunk_seconds = (mask.sum(-1) * fe.hop_length / fe.sampling_rate).tolist()

        warnings = []
        timed = o.num_beams == 1  # word timestamps need one greedy or sampled sequence per chunk
        kwargs = generation_kwargs(o, p.tokenizer)
        if timed:
            kwargs["return_alignment_logits" if o.timestamps == "10ms" else "return_word_timestamp_logits"] = True
        else:
            warnings.append("Beam search gives no word timestamps, so there are no subtitles.")

        texts, words, offset = [], [], 0.0
        for start in range(0, rows, CHUNK_BATCH_SIZE):
            end = min(start + CHUNK_BATCH_SIZE, rows)
            progress(start / rows, f"Transcribing chunks {start + 1}–{end} of {rows}")
            frames = int(mask[start:end].sum(-1).max())  # drop padding the whole batch shares
            batch_mask = mask[start:end, :frames].to(model.device)
            outputs = model.generate(
                input_features=inputs["input_features"][start:end, :frames].to(model.device, model.dtype),
                attention_mask=batch_mask,
                decoder_input_ids=inputs["decoder_input_ids"][start:end].to(model.device),
                **kwargs,
            )
            sequences = outputs.sequences if timed else outputs
            for i, text in enumerate(p.decode(sequences, skip_special_tokens=True)):
                texts.append(text)
                tokens = [token for token in sequences[i].tolist() if token != p.tokenizer.pad_token_id]
                if tokens[-1] != p.tokenizer.eos_token_id:
                    warnings.append(
                        f"Chunk {start + i + 1} hit the max new tokens limit: its text is cut off "
                        "and its last subtitle timing is wrong."
                    )
                if timed and text.strip():
                    logits = type(outputs.alignment_logits)(
                        **{name: value[i : i + 1] for name, value in outputs.alignment_logits.items()}
                    )
                    aligned = p.align_word_timestamps(text, logits, batch_mask[i : i + 1], language=o.language)
                    words += [
                        {"text": w["text"], "timestamp": (round(offset + w["timestamp"][0], 2), round(offset + w["timestamp"][1], 2))}
                        for w in aligned["chunks"]
                    ]
                    if aligned["unaligned_words"]:
                        missing = " ".join(w["text"] for w in aligned["unaligned_words"])
                        warnings.append(f"Not in subtitles (no timing): {missing}")
                    if aligned["alignment_error"]:
                        warnings.append(f"Timing problem: {aligned['alignment_error']}")
                offset += chunk_seconds[start + i]

        texts = [text.strip() for text in texts if text.strip()]
        no_space = o.language in ("zh", "ja") or (o.language is None and bool(_CJK.search("".join(texts))))
        progress(1.0, "Done")
        return Result(text=("" if no_space else " ").join(texts), words=words, no_space=no_space, warnings=warnings)


def _worker(model_id: str, audio: str, options: Options, messages) -> None:
    """Child process: transcribe and send progress, then the Result or the error text, back to the parent."""
    try:
        result = Transcriber(model_id)._transcribe(audio, options, lambda fraction, desc: messages.put(("progress", fraction, desc)))
        messages.put(("done", result))
    except Exception as e:  # sent as text: not every exception survives pickling
        messages.put(("error", str(e) or type(e).__name__))
