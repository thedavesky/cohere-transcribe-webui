import gradio as gr

with gr.Blocks(title="Cohere Transcribe") as demo:
    gr.Markdown("# Hello world")

if __name__ == "__main__":
    demo.launch()
