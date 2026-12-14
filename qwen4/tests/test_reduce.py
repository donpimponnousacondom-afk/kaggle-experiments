import tempfile
import unittest
from pathlib import Path

try:
    import gguf
    import numpy as np
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("The GGUF fixture tests require gguf and NumPy") from exc

from qwen4.src.reduce_draft import read_ids, reduce_draft


class TestDraftVocab(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.draft = self.root / "draft.gguf"
        self.target = self.root / "target.gguf"
        self.out = self.root / "out.gguf"
        self.raw = np.arange(32 * 210, dtype=np.uint8).reshape((32, 210))
        self.ids = [16, 9, 24, 3, 7, 31]
        self.write(self.draft, True, False)
        self.write(self.target, False, True)

    def write(self, path, is_draft, head):
        w = gguf.GGUFWriter(path, "dflash" if is_draft else "qwen4exp")
        w.add_custom_alignment(64)
        if is_draft:
            w.add_uint32("dflash.selector_top_k", 4)
            w.add_tensor("selector_successor.weight", np.zeros((32, 16), dtype=np.float32))
            w.add_tensor("selector_predecessor.weight", np.ones((32, 16), dtype=np.float32))
            w.add_tensor("output_norm.weight", np.ones(256, dtype=np.float32))
        if head:
            w.add_tensor("output.weight", self.raw, raw_dtype=gguf.GGMLQuantizationType.Q6_K)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    def check_output(self):
        output = gguf.GGUFReader(self.out)
        tensors = {t.name: t for t in output.tensors}
        self.assertEqual(tensors["output.weight"].tensor_type, gguf.GGMLQuantizationType.Q6_K)
        self.assertEqual(tensors["d2t"].tensor_type, gguf.GGMLQuantizationType.I64)
        self.assertEqual(output.alignment, 64)
        np.testing.assert_array_equal(tensors["d2t"].data, sorted(self.ids))
        np.testing.assert_array_equal(
            tensors["output.weight"].data, self.raw[sorted(self.ids)]
        )
        self.assertEqual(tensors["selector_predecessor.weight"].data.shape, (32, 16))

    def test_external(self):
        reduce_draft(self.draft, self.target, self.out, self.ids)
        self.check_output()
        with self.assertRaises(FileExistsError):
            reduce_draft(self.draft, self.target, self.out, self.ids)
        with self.assertRaises(ValueError):
            reduce_draft(self.out, None, self.root / "again.gguf", self.ids)

    def test_own(self):
        self.write(self.draft, True, True)
        reduce_draft(self.draft, None, self.out, self.ids)
        self.check_output()

    def test_invalid(self):
        for ids in [
            [],
            [1, 2],
            [-1, 0, 1, 2],
            [0, 1, 2, 2],
            [0, 1, 2, 32],
            list(range(32)),
        ]:
            with self.assertRaises(ValueError):
                reduce_draft(self.draft, self.target, self.out, ids)
            self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            reduce_draft(self.draft, None, self.out, self.ids)
        with self.assertRaises(ValueError):
            reduce_draft(self.target, None, self.out, self.ids)
        self.write(self.draft, True, True)
        with self.assertRaises(ValueError):
            reduce_draft(self.draft, self.target, self.out, self.ids)

    def test_prefix(self):
        vocab = self.root / "vocab.txt"
        vocab.write_text("# example\n7 6 9   # last\n   3  2 4\n")
        self.assertEqual(read_ids(vocab, 4), [7, 6, 9, 3])
        self.assertEqual(read_ids(vocab, None), [7, 6, 9, 3, 2, 4])
        self.assertEqual(read_ids(vocab, 4, 5), [7, 6, 9, 3, 0, 1, 2, 4])
        with self.assertRaises(ValueError):
            read_ids(vocab, 4, -1)
        for n in [-1, 0, 7]:
            with self.assertRaises(ValueError):
                read_ids(vocab, n)


if __name__ == "__main__":
    unittest.main()
