# Notebooks

## Vision-language SFT (teapot1beta)

Prefer the library recipe over one-off Colab cells:

```bash
pip install -e ".[vision]"
python train_vl_sft.py
```

Or in Colab / a notebook (install the branch first — stale wheels still hit the 384/768 embedder graft bug):

```python
# !pip uninstall -y teapottrainer
# !pip cache purge
# !pip install -U "teapottrainer[vision] @ git+https://github.com/zakerytclarke/teapot_trainer.git@cursor/teapot1alpha-vl-colab-14de"
# import teapottrainer; assert teapottrainer.__version__ >= "0.1.16"

from train_vl_sft import build_config
from teapottrainer import TeapotTrainer

trainer = TeapotTrainer(build_config())
trainer.qualitative = True  # print sample user/gold/pred at each eval
trainer.train(fresh=True)
```

On a good graft you should see `teapottrainer 0.1.16` and either a 384-d seeded embedder or
`Replacing embedder … with checkpoint embedder (30522, 384)`.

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
