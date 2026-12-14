# Notebooks

## `teapot1beta_vl_sft_colab.ipynb`

Starter Google Colab recipe for **native-pixel** vision SFT on [`teapotai/teapot1beta`](https://huggingface.co/teapotai/teapot1beta) (`TeapotForCausalLM` + bundled text RAG embedder).

- Freezes `embedder.*` (text packing/ranking unchanged)
- Trains SigLIP→LM projector (+ optional LoRA on the LM)
- Replays teapot-chat / SynthQA / UltraChat while adding TextVQA + captions

Upload the notebook to Colab (or open from this repo) and use a GPU runtime.
