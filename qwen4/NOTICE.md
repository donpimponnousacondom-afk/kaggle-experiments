# Third-party notices

## Rhyolite draft vocabulary

[Qwen4 token IDs](https://github.com/Nesbesss/rhyolite/blob/33ab33d520c2c3728ef29a911a8374d6ca89655b/data/draft-vocab/qwen4-mtp.txt) used to construct the reduced draft heads on Kaggle.

MIT License

Copyright (c) 2026 Jesús Gulfo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## llama.cpp

[Source](https://github.com/ggml-org/llama.cpp/tree/b13171) for the runtime and the DFlash2 patch. The [Qwen4 speed fork](https://github.com/potto007/llama.cpp/tree/8e0ada4d3a1fd96d24d327634b6e03d0172760a8) is the base of the host-to-device copy fix.

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Additional upstream work

- [Qwen4 feature capture and DFlash2 support by n-belokopytov](https://github.com/ggml-org/llama.cpp/pull/33695). The notebook uses a [frozen revision](https://github.com/ggml-org/llama.cpp/compare/78ab1ed222410777bc1431254de47f2fae04428f...a659fb2e6456dc0390f723425e8516f10fdd5a1f) and resolves one hunk against b13171.
- [Hyper-connection placement by am17an](https://github.com/ggml-org/llama.cpp/pull/34461) and [hot PLE row cache by ZYismydog](https://github.com/ggml-org/llama.cpp/pull/33976). The research archive adapts the latter at `fe7cd6eeee2f010f68f041c103013a698a82ea44` to avoid a duplicate include.
- [Rhyolite sampler notes](https://github.com/Nesbesss/rhyolite/blob/33ab33d520c2c3728ef29a911a8374d6ca89655b/docs/precision/rhyolite-samplers.md) informed the relaxed acceptance research. Those experiments are disabled in the notebook.

## Weights, libraries and evaluations

The [Qwen4 base model](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Unsloth GGUF and draft](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad) and [ISTA-DASLab GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed) repositories mark their releases [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The notebook fetches weights directly on Kaggle. CUDA libraries come from the [llama.cpp release assets](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) and retain their [NVIDIA terms](https://docs.nvidia.com/cuda/eula/index.html). Keep personal build outputs private.

The experiments reference [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench), [EvalPlus](https://github.com/evalplus/evalplus/tree/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e) and the [Basalt quality reference](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/e14d1967ab5158458babf2b79c894667b6df20f5/qwen4-35b-a3b). These projects retain their own licenses. The public data contains measurements and identifiers only.

The [repository license](../LICENSE) applies to original work here. We distribute no model weights, CUDA binaries or benchmark problem sets.

## LiveCodeBench prompt formatting

[The replay script](replay.py) uses the [prompt format](https://github.com/LiveCodeBench/LiveCodeBench/blob/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24/lcb_runner/prompts/code_generation.py) for the original benchmark inputs.

MIT License

Copyright (c) 2024 LiveCodeBench

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
