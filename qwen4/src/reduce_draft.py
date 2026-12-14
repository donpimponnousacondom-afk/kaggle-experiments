"""Build a DFlash2 GGUF with a smaller proposal head, preserving the target vocabulary."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np


def read_ids(path: Path, limit: int | None, include_first: int = 0) -> list[int]:
    ids = []
    for line in path.read_text().splitlines():
        ids.extend(int(token) for token in line.partition("#")[0].split())
    if limit is not None:
        if not 0 < limit <= len(ids):
            raise ValueError(f"Expected a limit between 1 and {len(ids)}")
        ids = ids[:limit]
    if include_first < 0:
        raise ValueError("The token ID cutoff must be nonnegative")
    if include_first:
        original = set(ids)
        ids.extend(i for i in range(include_first) if i not in original)
    return ids


def reduce_draft(
    draft_path: Path, target_path: Path | None, output: Path, ids: list[int]
) -> None:
    if output.exists():
        raise FileExistsError(output)
    draft = gguf.GGUFReader(draft_path)
    arch = draft.get_field(gguf.Keys.General.ARCHITECTURE)
    n_parts = draft.get_field(gguf.Keys.Split.LLM_KV_SPLIT_COUNT)
    if n_parts is not None and n_parts.contents() != 1:
        raise ValueError("The draft must be a single GGUF")
    top_k = draft.get_field("dflash.selector_top_k")
    if arch is None or arch.contents() != "dflash" or top_k is None:
        raise ValueError("Expected a DFlash2 draft")
    tensors = {t.name: t for t in draft.tensors}
    if "d2t" in tensors:
        raise ValueError("Draft already contains a reduced vocabulary")
    vocab = int(tensors["selector_successor.weight"].shape[1])
    hidden = int(tensors["output_norm.weight"].shape[0])
    if not int(top_k.contents()) <= len(ids) < vocab:
        raise ValueError(f"Choose between {top_k.contents()} and {vocab - 1} draft IDs")
    if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= vocab:
        raise ValueError("Draft IDs must be unique and within the target vocabulary")
    head = tensors.get("output.weight")
    if head is None:
        if target_path is None:
            raise ValueError("Supply the target GGUF shard containing output.weight")
        target = gguf.GGUFReader(target_path)
        if target.endianess != draft.endianess:
            raise ValueError("Draft and target have different byte orders")
        head = next((t for t in target.tensors if t.name == "output.weight"), None)
    elif target_path is not None:
        raise ValueError("Draft already has its own output.weight, omit --target")
    if head is None or tuple(head.shape) != (hidden, vocab) or head.data.ndim != 2:
        raise ValueError(f"Expected output.weight with width {hidden} and {vocab} rows")

    # Keep target ID order for ties. Copy complete rows including block scales.
    mapping = np.array(sorted(ids), dtype=np.int64)
    compact = np.ascontiguousarray(head.data[mapping])
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "draft.gguf"
        writer = gguf.GGUFWriter(path, "dflash", endianess=draft.endianess)
        try:
            for field in draft.fields.values():
                if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith(
                    "GGUF."
                ):
                    continue
                if field.name == gguf.Keys.General.ALIGNMENT:
                    writer.add_custom_alignment(int(field.contents()))
                    continue
                kind = field.types[0]
                sub = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
                writer.add_key_value(field.name, field.contents(), kind, sub_type=sub)
            for t in draft.tensors:
                if t.name != "output.weight":
                    writer.add_tensor(
                        t.name,
                        t.data,
                        raw_dtype=t.tensor_type,
                        tensor_endianess=draft.endianess,
                    )
            writer.add_tensor("d2t", mapping, raw_dtype=gguf.GGMLQuantizationType.I64)
            writer.add_tensor(
                "output.weight",
                compact,
                raw_dtype=head.tensor_type,
                tensor_endianess=draft.endianess,
            )
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        finally:
            writer.close()
        # Publish only a completed file and never replace an existing model.
        os.link(path, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument(
        "ids", type=Path, help="Whitespace-separated target token IDs, # for comments"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--target",
        type=Path,
        help="Matching target shard when the draft shares its head",
    )
    parser.add_argument("--limit", type=int, help="Take the first N IDs before sorting")
    parser.add_argument(
        "--include-first",
        type=int,
        default=0,
        help="After --limit, also keep every target token ID from 0 through N-1",
    )
    args = parser.parse_args()
    ids = read_ids(args.ids, args.limit, args.include_first)
    reduce_draft(args.draft, args.target, args.output, ids)
    print(f"Saved {len(ids)} draft rows to {args.output}")


if __name__ == "__main__":
    main()
