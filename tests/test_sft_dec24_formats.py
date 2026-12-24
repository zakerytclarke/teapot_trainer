from teapottrainer.chat_formats import use_chat_format
from teapottrainer.formatting import render_prompt


def test_render_prompt_keeps_tool_context():
    messages = [
        {"role": "system", "content": "Answer from context."},
        {"role": "tool", "content": "Paris is the capital of France."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    with use_chat_format("smollm"):
        prompt = render_prompt(messages)
    assert "<|im_start|>tool" in prompt
    assert "Paris is the capital of France." in prompt
    assert prompt.endswith("<|im_start|>assistant\n")
