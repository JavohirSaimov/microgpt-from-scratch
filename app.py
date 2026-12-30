"""Local text generation playground."""
import argparse
import time
from pathlib import Path
import gradio as gr
import torch
from microgpt.generation import generate
from microgpt.tokenizer import BPETokenizer
from microgpt.trainer import load_model, select_device


def build_demo(checkpoint, device="auto"):
    device = select_device(device)
    model, _ = load_model(checkpoint, device)
    tokenizer = BPETokenizer.load(Path(checkpoint).parent / "tokenizer.json")

    def predict(prompt, count, temperature, top_k, top_p):
        inputs = torch.tensor([tokenizer.encode(prompt, bos=True)], device=device)
        start = time.perf_counter()
        result = generate(model, inputs, int(count), temperature, int(top_k), top_p, tokenizer.EOS)
        elapsed = time.perf_counter() - start
        generated = result.size(1) - inputs.size(1)
        return tokenizer.decode(result[0].tolist()), f"{generated} tokens · {generated / max(elapsed, 1e-9):.1f} tokens/s"

    with gr.Blocks(title="MicroGPT Playground") as demo:
        gr.Markdown("# MicroGPT Playground\nExplore the output of your trained decoder-only Transformer.")
        prompt = gr.Textbox(label="Prompt", lines=4)
        with gr.Row():
            count = gr.Slider(1, 512, value=100, step=1, label="New tokens")
            temp = gr.Slider(0, 2, value=0.8, step=0.05, label="Temperature")
        with gr.Row():
            top_k = gr.Slider(0, 100, value=40, step=1, label="Top-k")
            top_p = gr.Slider(0.05, 1, value=0.95, step=0.05, label="Top-p")
        button = gr.Button("Generate", variant="primary")
        output = gr.Textbox(label="Generated text", lines=10)
        stats = gr.Textbox(label="Performance")
        button.click(predict, [prompt, count, temp, top_k, top_p], [output, stats], concurrency_limit=1)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    build_demo(args.checkpoint, args.device).launch(server_name="127.0.0.1")
