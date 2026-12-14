# Notebooks

## Vision-language SFT (teapot1beta)

Prefer the library recipe over one-off Colab cells:

```bash
pip install -e ".[vision]"
python train_vl_sft.py
```

Or in Colab / a notebook:

```python
from train_vl_sft import build_config
from teapottrainer import TeapotTrainer

trainer = TeapotTrainer(build_config())
trainer.qualitative = True  # print sample user/gold/pred at each eval
trainer.train(fresh=True)
```

That run grafts SigLIP onto `TeapotVLForCausalLM` (RAG embedder kept), mixes text/assistant/tools primary + ChartQA/TextVQA/COCO, and uses the normal teapottrainer checkpoint + eval suite (~40M tokens, aimed at ~12h on a strong single GPU).

Inference uses the standard HF multimodal chat schema:

```python
messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": "pic.jpg"},
        {"type": "text", "text": "Explain this"},
    ],
}]
model.generate(messages=messages, tokenizer=tok, max_new_tokens=64)
```

`teapot1beta_vl_sft_colab.ipynb` is an older standalone sketch; use `train_vl_sft.py` instead.
