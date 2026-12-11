# Cohere Transcribe Web UI

A local web UI for [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0): transcribe audio on GPU or CPU and download SRT subtitles.

## Install

FFmpeg is needed to read M4A/AAC, MP4, WebM and similar formats (WAV, FLAC, MP3 and OGG work without it). On Debian/Ubuntu:

```bash
sudo apt-get install -y ffmpeg
```

Then:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

```bash
.venv/bin/python app.py
```

Open http://localhost:7860. The first start downloads the model (about 4.3 GB).

## Docker

```bash
docker build -t cohere-transcribe .
docker run --gpus all -p 7860:7860 -v hf-cache:/root/.cache/huggingface cohere-transcribe
```

Leave out `--gpus all` to run on CPU; with it, the host needs the NVIDIA Container Toolkit. The `hf-cache` volume keeps the model between runs.

## Test

```bash
.venv/bin/pytest
```

## Layout

- `transcriber.py`: loads the model and transcribes, no UI code
- `subtitles.py`: groups word timestamps into SRT
- `app.py`: the Gradio UI
