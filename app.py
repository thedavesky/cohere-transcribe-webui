"""Gradio web UI: settings on the left, transcript and SRT on the right."""

import tempfile
import time
from pathlib import Path

import gradio as gr

from subtitles import to_srt
from transcriber import Options, Transcriber, available_devices

LANGUAGE_NAMES = {
    "ar": "Arabic", "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "fr": "French",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese",
    "vi": "Vietnamese", "zh": "Chinese",
}
LANGUAGE_CHOICES = [("Auto-detect", None)] + sorted((name, code) for code, name in LANGUAGE_NAMES.items())
MODES = [("Verbatim (keeps uh, repeats)", "verbatim"), ("Clean", "clean")]
DTYPES = [("auto (bfloat16)", "auto"), ("bfloat16", "bfloat16"), ("float16", "float16"), ("float32", "float32")]
PRECISIONS = [("10 ms (precise)", "10ms"), ("80 ms (faster)", "80ms")]
SUBTITLE_DEFAULTS = {"max_chars": 84, "max_seconds": 6.0, "max_pause": 0.8}


def build_ui(transcriber: Transcriber, devices: list[tuple[str, str]]) -> gr.Blocks:
    d = Options(device=devices[0][1])
    fields = {}  # setting name -> component; names match Options fields or SUBTITLE_DEFAULTS keys

    with gr.Blocks(title="Cohere Transcribe", delete_cache=(3600, 86400)) as demo:
        gr.Markdown("# Cohere Transcribe")
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio")
                fields["language"] = gr.Dropdown(
                    LANGUAGE_CHOICES, value=d.language, label="Language",
                    info="Pick the language for clips under 4 s; auto-detect is less reliable there",
                )
                fields["transcript_mode"] = gr.Radio(MODES, value=d.transcript_mode, label="Transcript mode")

                with gr.Accordion("Hardware", open=False):
                    fields["device"] = gr.Dropdown(devices, value=d.device, label="Device", info="Changing it reloads the model")
                    fields["dtype"] = gr.Dropdown(DTYPES, value=d.dtype, label="Precision (dtype)", info="Changing it reloads the model")

                with gr.Accordion("Decoding", open=False):
                    fields["num_beams"] = gr.Slider(1, 8, value=d.num_beams, step=1, label="Beams", info="Above 1 disables timestamps / SRT")
                    fields["length_penalty"] = gr.Slider(0.0, 2.0, value=d.length_penalty, step=0.1, label="Length penalty", info="Beams only")
                    fields["do_sample"] = gr.Checkbox(value=d.do_sample, label="Sampling (random, results vary)")
                    with gr.Row():
                        fields["temperature"] = gr.Slider(0.1, 2.0, value=d.temperature, step=0.05, label="Temperature")
                        fields["top_p"] = gr.Slider(0.0, 1.0, value=d.top_p, step=0.05, label="Top-p")
                    with gr.Row():
                        fields["top_k"] = gr.Number(value=d.top_k, precision=0, minimum=0, label="Top-k (0 = off)")
                        fields["min_p"] = gr.Slider(0.0, 1.0, value=d.min_p, step=0.01, label="Min-p")
                    fields["max_new_tokens"] = gr.Number(value=d.max_new_tokens, precision=0, minimum=1, label="Max new tokens (per 35 s chunk)")

                with gr.Accordion("Vocabulary & repetition", open=False):
                    fields["repetition_penalty"] = gr.Slider(1.0, 2.0, value=d.repetition_penalty, step=0.05, label="Repetition penalty", info="Can remove real repeats in verbatim")
                    fields["no_repeat_ngram_size"] = gr.Number(value=d.no_repeat_ngram_size, precision=0, minimum=0, label="No-repeat n-gram size (0 = off)")
                    fields["banned_words"] = gr.Textbox(label="Banned words", placeholder="comma separated")
                    fields["word_bias"] = gr.Dataframe(
                        headers=["Word", "Bias"], datatype=["str", "number"], value=[["", 0.0]], type="array",
                        label="Boost (+) / suppress (−) words", interactive=True,
                    )

                with gr.Accordion("Timestamps", open=False):
                    fields["timestamps"] = gr.Radio(PRECISIONS, value=d.timestamps, label="Timestamp precision")
                    fields["word_boundary_window_frames"] = gr.Slider(0, 100, value=d.word_boundary_window_frames, step=1, label="Boundary window (frames, 10 ms each)")
                    fields["word_boundary_penalty"] = gr.Slider(0.0, 0.5, value=d.word_boundary_penalty, step=0.01, label="Boundary penalty")
                    fields["word_boundary_min_duration_frames"] = gr.Slider(1, 30, value=d.word_boundary_min_duration_frames, step=1, label="Min word duration (frames)")

                with gr.Accordion("Subtitles", open=False):
                    fields["max_chars"] = gr.Slider(20, 160, value=SUBTITLE_DEFAULTS["max_chars"], step=1, label="Max characters per subtitle")
                    fields["max_seconds"] = gr.Slider(1.0, 15.0, value=SUBTITLE_DEFAULTS["max_seconds"], step=0.5, label="Max seconds per subtitle")
                    fields["max_pause"] = gr.Slider(0.1, 3.0, value=SUBTITLE_DEFAULTS["max_pause"], step=0.1, label="Pause that starts a new subtitle (s)")

                button = gr.Button("Transcribe", variant="primary")

            with gr.Column():
                transcript = gr.Textbox(label="Transcript", lines=6, buttons=["copy"])
                # Code's own download icon can only save .txt for SRT, so only copy is kept
                srt_preview = gr.Code(label="SRT preview", language=None, lines=10, buttons=["copy"])
                download = gr.DownloadButton("Download .srt", variant="secondary", interactive=False)
                # last, so it doesn't push the results below the audio box on the left
                status = gr.Markdown()

        def run(audio_path, *values, progress=gr.Progress()):
            if not audio_path:
                raise gr.Error("Add an audio file or record one first.")
            settings = dict(zip(fields, values))
            subtitle_settings = {name: settings.pop(name) for name in SUBTITLE_DEFAULTS}
            settings["banned_words"] = [w.strip() for w in (settings["banned_words"] or "").split(",") if w.strip()]
            settings["word_bias"] = {
                str(word).strip(): float(bias) for word, bias in settings["word_bias"] or [] if str(word).strip() and bias
            }
            options = Options(**settings)

            started = time.perf_counter()
            try:
                result = transcriber.transcribe(audio_path, options, lambda fraction, desc: progress(fraction, desc=desc))
            except (RuntimeError, ValueError, OSError) as e:  # unreadable audio, bad settings, out of memory
                raise gr.Error(str(e)) from e

            srt = to_srt(result.words, sep="" if result.no_space else " ", **subtitle_settings) if result.words else ""
            srt_file = None
            if srt:
                # shortcut: these temp folders are never cleaned up, fine for a local tool; clean them if it runs long-term
                srt_file = Path(tempfile.mkdtemp()) / f"{Path(audio_path).stem}.srt"
                srt_file.write_text(srt, encoding="utf-8")
            lines = [f"Done in {time.perf_counter() - started:.1f} s · {srt.count(' --> ')} subtitles"]
            lines += [f"⚠️ {warning}" for warning in result.warnings]
            return (
                "  \n".join(lines),
                result.text,
                srt,
                gr.DownloadButton(value=srt_file, interactive=srt_file is not None),
            )

        button.click(run, inputs=[audio, *fields.values()], outputs=[status, transcript, srt_preview, download])

    return demo


def main():
    devices = available_devices()
    transcriber = Transcriber()
    transcriber.load(devices[0][1])  # load now so the first click doesn't wait for it
    build_ui(transcriber, devices).launch()


if __name__ == "__main__":
    main()
