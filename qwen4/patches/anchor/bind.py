import sys
from pathlib import Path

import gguf

draft, target, file = map(Path, sys.argv[1:])
assert not file.exists()
model = gguf.GGUFReader(target)
src = gguf.GGUFReader(draft)
writer = gguf.GGUFWriter(file, "dflash", endianess=src.endianess)
for field in src.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    vt = field.types[0]
    sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, field.contents(), vt, sub_type=sub)
for t in src.tensors:
    writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
for t in model.tensors:
    if t.name in ("token_embd.weight", "output.weight"):
        print("Binding", t.name, t.tensor_type.name, t.data.shape, flush=True)
        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
print("Bound drafter", file.stat().st_size, flush=True)
