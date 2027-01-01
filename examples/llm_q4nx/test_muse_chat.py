# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Muse Glimmer's chat format (`muse_superkernel.chat`): conversations rendered with the model's chat template,
and generated turns read back into text, reasoning and tool calls. No NPU, no iGPU, no weights: the tokenizer
and the template come from the model's repository.

    pytest test_muse_chat.py
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from muse_superkernel import chat as C  # noqa: E402

READ = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"},
                "flags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["path"],
        },
    },
}


@pytest.fixture(scope="module")
def fmt():
    return C.ChatFormat()


def ids(fmt, text):
    return fmt.tok.encode(text, add_special_tokens=False).ids


def run(fmt, text, tools=None):
    """The events of a generated turn `text` (what follows the prompt's `<|start|>assistant`)."""
    turn, ev = C.Turn(fmt, tools), []
    for t in ids(fmt, text):
        ev += turn.feed(t)
    return turn, ev


def joined(ev, kind):
    return "".join(e[1] for e in ev if e[0] == kind)


def test_render_tools(fmt):
    text = fmt.text(
        [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "What is in a.txt?"},
        ],
        [READ],
        "low",
    )
    assert text.startswith(fmt.bos + "<|start|>system<|message|>")
    assert "You are a coding agent." in text
    assert '{"name": "read", "description": "Read a file", "parameters": ' in text
    assert "Reasoning strength: 8." in text
    assert text.endswith(
        "<|start|>user<|message|>What is in a.txt?<|eot|><|start|>assistant"
    )


def test_render_tool_round(fmt):
    """An assistant's tool call (arguments as OpenAI sends them, a JSON string) and the tool's result."""
    text = fmt.text(
        [
            {"role": "user", "content": "Read a.txt"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": '{"path": "a.txt", "limit": 10}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "hello"},
        ],
        [READ],
    )
    assert (
        '<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name="read">\n'
        '<atem:parameter name="path">a.txt</atem:parameter>\n'
        '<atem:parameter name="limit">10</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>'
    ) in text
    assert (
        '<|start|>tool read<|message|><tool_output name="read">\nhello\n</tool_output><|eot|>'
        in text
    )


def test_tool_call_round_trip(fmt):
    """A tool call as the template renders it into history reads back as the same call."""
    args = {"path": "dir/a b.txt", "limit": 3, "flags": ["x", "y"]}
    text = fmt.text(
        [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c", "function": {"name": "read", "arguments": args}}
                ],
            },
        ],
        [READ],
    )
    gen = text[text.index("<|start|>assistant to=read") + len("<|start|>assistant") :]
    gen = gen[: gen.index("<|eot|>") + len("<|eot|>")]
    turn, ev = run(fmt, gen, [READ])
    assert turn.done
    assert [e for e in ev if e[0] == "tool_call"] == [("tool_call", "read", args)]


def test_turn_reasoning_then_answer(fmt):
    turn, ev = run(
        fmt,
        " to=self<|message|>The user wants the capital.<|eom|>"
        "<|start|>assistant to=user<|message|>Paris — café ✓<|eot|>",
    )
    assert turn.done
    assert joined(ev, "reasoning") == "The user wants the capital."
    assert joined(ev, "content") == "Paris — café ✓"


def test_turn_commentary_and_two_calls(fmt):
    call = (
        "<|start|>assistant to=read<|message|><atem:function_calls>\n"
        '<atem:invoke name="read">\n<atem:parameter name="path">{}</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    turn, ev = run(
        fmt,
        " to=commentary<|message|>Reading both.<|eom|>"
        + call.format("a.txt")
        + "<|eom|>"
        + call.format("b.txt")
        + "<|eot|>",
        [READ],
    )
    assert turn.done
    assert joined(ev, "content") == "Reading both."
    assert [e[2]["path"] for e in ev if e[0] == "tool_call"] == ["a.txt", "b.txt"]


def test_turn_two_texts(fmt):
    """Text for the user in two messages is joined by a blank line; nothing goes before the first."""
    turn, ev = run(
        fmt,
        " to=commentary<|message|>Checking.<|eom|>"
        "<|start|>assistant to=user<|message|>Done.<|eot|>",
    )
    assert joined(ev, "content") == "Checking.\n\nDone."


def test_turn_goes_on_after_eom(fmt):
    turn, ev = run(fmt, " to=self<|message|>thinking<|eom|>")
    assert not turn.done
    assert joined(ev, "reasoning") == "thinking"


def test_parse_calls_types():
    body = (
        '<atem:function_calls>\n<atem:invoke name="read">\n'
        '<atem:parameter name="path">123</atem:parameter>\n'
        '<atem:parameter name="limit">7</atem:parameter>\n'
        '<atem:parameter name="flags">["a"]</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls>"
    )
    # a string parameter stays a string even when it reads as JSON
    assert C.parse_calls(body, [READ]) == [
        ("read", {"path": "123", "limit": 7, "flags": ["a"]})
    ]


def test_sample():
    z = torch.tensor([0.0, 3.0, 1.0, 2.0])
    assert C.sample(z, 0, 0.95, 64) == 1
    assert C.sample(z, 1.0, 0.95, 1) == 1
    g = torch.Generator().manual_seed(0)
    # top_p keeps only the likeliest when it alone passes the cut
    assert {C.sample(z * 10, 1.0, 0.5, 0, g) for _ in range(20)} == {1}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def _engine(main, side, npu=True):
    """An Engine with only its slots (no weights): `main` and `side` the tokens their caches hold."""
    e = object.__new__(C.Engine)
    e.npu = object() if npu else None
    e.slots = [C._Slot(None, 32768, True), C._Slot(None, C.Engine.SIDE_LEN, False)]
    e.slots[0].cached, e.slots[1].cached = list(main), list(side)
    return e


def test_slot_choice():
    conv = list(range(6000))
    e = _engine(conv, [])
    # a short side request that shares only the first tokens: the side slot, the conversation kept
    assert e._choose(conv[:40] + [-1] * 600) is e.slots[1]
    # the conversation continued: the main slot, which holds it
    assert e._choose(conv + [-2] * 300) is e.slots[0]
    # a new long prompt: the main slot, whose prefill runs on the NPU
    assert e._choose([-3] * 5000) is e.slots[0]
    # the side request again, once the side slot holds it: there again
    e.slots[1].cached = conv[:40] + [-1] * 600
    assert e._choose(conv[:40] + [-1] * 620) is e.slots[1]
    # a prompt longer than the side slot holds: the main one
    e = _engine(conv, [])
    assert e._choose([-5] * (C.Engine.SIDE_LEN + 100)) is e.slots[0]
