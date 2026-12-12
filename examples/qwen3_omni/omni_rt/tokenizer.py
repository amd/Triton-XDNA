"""Qwen chat formatting over the checkpoint's tokenizer.json (HF tokenizers)."""

import json
import os

from tokenizers import Tokenizer as _Tok


class Tokenizer:
    def __init__(self, path):
        self.tok = _Tok.from_file(os.path.join(path, "tokenizer.json"))
        cfg = json.load(open(os.path.join(path, "config.json")))
        self.im_start = cfg["im_start_token_id"]
        self.im_end = cfg["im_end_token_id"]
        self.stop_ids = {self.im_end, self.tok.token_to_id("<|endoftext|>")}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def chat(self, user, system=None):
        s = ""
        if system is not None:
            s += f"<|im_start|>system\n{system}<|im_end|>\n"
        s += f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        return self.encode(s)
