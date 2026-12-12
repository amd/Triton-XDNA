"""The Qwen3-Omni Thinker: the W4A16 Qwen3-MoE text decoder (see decoder.py)."""

from .decoder import BLOCK_SIZE, Batch, Decoder, KVCache  # noqa: F401


def Thinker(ckpt, max_tokens=2048, max_seqs=8, max_seq_len=65536, device="cuda"):
    return Decoder(
        ckpt,
        ckpt.config["thinker_config"]["text_config"],
        "thinker.",
        "thinker",
        max_tokens,
        max_seqs,
        max_seq_len,
        device,
    )
