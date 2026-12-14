"""Three small random models for the CPU selector regression test."""

import sys
from pathlib import Path

import gguf
import numpy as np


def fixture(directory, name, rows):
    out = directory / f"tiny-{name}.gguf"
    w = gguf.GGUFWriter(out, "dflash")
    d, v, r, g, k = 64, 128, 16, 8, 2
    w.add_name("DFlash2 CPU graph test")
    w.add_context_length(512)
    w.add_embedding_length(d)
    w.add_feed_forward_length(128)
    w.add_block_count(1)
    w.add_head_count(2)
    w.add_head_count_kv(2)
    w.add_rope_dimension_count(32)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_target_layers([0])
    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(3, v)])
    w.add_token_scores([-float(i) for i in range(v)])
    w.add_token_types([2, 3, 3] + [1] * (v - 3))
    for key, value in dict(
        block_size=8, conv_kernel_size=k, conv_group_size=g, selector_rank=r, selector_top_k=4
    ).items():
        w.add_uint32("dflash." + key, value)
    rng = np.random.default_rng(42)

    def tensor(name, *shape):
        x = rng.standard_normal(shape, dtype=np.float32) * 0.1
        if "norm" in name:
            x += 1
        w.add_tensor(name, x)

    tensor("token_embd.weight", v, d)
    tensor("fc.weight", d, d)
    tensor("enc.output_norm.weight", d)
    tensor("output_norm.weight", d)
    tensor("selector_predecessor.weight", v, r)
    tensor("selector_successor.weight", v, r)
    tensor("selector_hidden.weight", r, d)
    for h in ("attn", "ffn"):
        tensor(f"blk.0.{h}_norm.weight", d)
        tensor(f"blk.0.{h}_conv_base", 2, k, d)
        tensor(f"blk.0.{h}_conv_proj.weight", 2 * k * (d // g), d)
    for h in ("q", "k", "v", "output"):
        tensor(f"blk.0.attn_{h}.weight", d, d)
    for h in ("gate", "up"):
        tensor(f"blk.0.ffn_{h}.weight", 128, d)
    tensor("blk.0.ffn_down.weight", d, 128)
    if rows < v:
        w.add_tensor("d2t", rng.choice(v, rows, replace=False).astype(np.int64))
    tensor("output.weight", rows, d)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    for name, size in (("full", 128), ("mapped", 64), ("limited", 32)):
        fixture(target, name, size)
