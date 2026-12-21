# Offline photo search on Adreno 830

[Example](../../examples/embeddinggemma.py) · [Packed projections](../../slopkernels/src/adreno.py) · [Attention and GEMM templates](../../slopkernels/src/gemma.py) · [Optimized adapter](dp4.py) · [Model](model.py)

Search a folder of photos with a short phrase. Text and images map to 768-dimensional unit vectors and ranking uses a dot product. The index stays in RAM with no network I/O.

This copy is ported to latest upstream tinygrad master and uses `tinygrad.llm.ops`. New on-device A830 benchmarks on this master port have not been run yet. Adreno A7xx QCOMCL has host checks only and generation 7 IR3 is unsupported.

## Quickstart (Android / Termux on Adreno 830)

On Android/Termux, `examples/embeddinggemma.py` auto-installs missing `numpy`/`pillow`/`tokenizers`, downloads and installs the `tinymesa 26.2.5` Android arm64 wheel from `tinygrad/tinymesa` CI (unless `MESA_PATH` is already set), defaults to `DEV='QCOM:IR3;CPU:CLANG' IMAGE=1 PARALLEL=0`, and generates the compact `.uir` slopkernels (< 1 MB) on first run. Pass `SKIP_BOOTSTRAP=1` to disable auto-setup.

```sh
git clone -b qcom-a830-ir3-cl https://github.com/rishavsanjay/tinygrad && cd tinygrad
python3 examples/embeddinggemma.py ./weights ./photos "a mountain in Japan" --bench
```

To compare against `QCOM:CL` on A830, set `DEV='QCOM:CL;CPU:CLANG'`, `LLVM_QCOM_PATH=/path/to/libllvm-qcom.so`, and `LD_LIBRARY_PATH="$(dirname "$LLVM_QCOM_PATH"):$PREFIX/lib:/vendor/lib64"`.

*Note: Tested on Adreno 830 only (`chip_id=0x44050001`). A840 chip_id/caps are not enabled yet; A7xx QCOMCL has host checks only; Gen7 IR3 is unsupported.*

## Weights & Manual Setup

Put these files in a weights folder. Model weights, tokenizer, compiler libraries, and photos are not included.

* Rename the [LiteRT-LM 740M package](https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/tree/8e39b14c46793eb93dbcda2aa21c6c7bf9779689) to `emb.litertlm`. Its SHA-256 is `e7a8a2204b91e0f96e92960e84a09a89212e1633dcb7575a9bf3378b4df77f4c`. The loader verifies this digest before reading offsets and scales.
* Save [tokenizer.json](https://huggingface.co/google/embeddinggemma-2/blob/f9972ac22e696a105c482202646979e33e4b5a1e/tokenizer.json). Its SHA-256 is `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`.

Generate the static templated `.uir` files once using compact assignments. Total output stays under 1 MB.

```sh
DEV=NULL PYTHONPATH="$PWD" python -m slopkernels
```

## Run

### Adreno IR3 (`DEV='QCOM:IR3;CPU:CLANG'`)

```sh
unset LD_PRELOAD
export PYTHONPATH="$PWD" DEV='QCOM:IR3;CPU:CLANG' IMAGE=1 PARALLEL=0
export LIBC_PATH=/apex/com.android.runtime/lib64/bionic/libc.so
export MESA_PATH=/path/to/libtinymesa.so MESA_VERSION=26.2.5
python -u examples/embeddinggemma.py ./weights ./photos "a mountain in Japan" --bench --interactive
```

### Adreno QCOMCL (`DEV='QCOM:CL;CPU:CLANG'`)

```sh
unset LD_PRELOAD
export PYTHONPATH="$PWD" DEV='QCOM:CL;CPU:CLANG' IMAGE=1 PARALLEL=0
export LIBC_PATH=/apex/com.android.runtime/lib64/bionic/libc.so
export MESA_PATH=/path/to/libtinymesa.so MESA_VERSION=26.2.5
export LLVM_QCOM_PATH=/path/to/libllvm-qcom.so
export LD_LIBRARY_PATH="$(dirname "$LLVM_QCOM_PATH"):$PREFIX/lib:/vendor/lib64"
python -u examples/embeddinggemma.py ./weights ./photos "a mountain in Japan" --bench --interactive
```

On upstream master, `host_of()` replaces `HCQ_RUNTIME_DEV=CPU:CLANG` and selects the host device from `DEV`; adding `;CPU:CLANG` explicitly pins the host HCQ runtime to Clang on Termux.

### Pure tinygrad fallback (`SLOP=0`)

`extra/gemma/model.py` uses plain tinygrad tensor math (`clip(-128.0, 127.0).round().int()`, a single exact `int32` sum `(quant.unsqueeze(1) * weights).sum(-1, dtype=dtypes.int32).float()` for both INT4 and INT8, normal casts, and `softmax(axis=1)` attention) with no software RTE or bit-truncation hacks.

```sh
DEV=CPU SLOP=0 PYTHONPATH="$PWD" python -u examples/embeddinggemma.py ./weights ./photos "a mountain in Japan"
```

## Implementation and tests

All `SLOP=1` tile selection, renderer routing, and static `.uir` kernel dispatch live in `extra/gemma/dp4.py`. Kernel behavior and tiles match the prior verified A830 run (`(8, 8, 2, 16, 4)` INT8 on QCOMCL, tuned `12x8` / `8x12` / `8x8` tiles on IR3).

```sh
DEV=CPU SLOP=0 GEMMA_WEIGHTS=./weights PYTHONPATH=. python -m pytest -q extra/gemma/
DEV=CPU SLOP=0 PYTHONPATH=. python -m pytest -q slopkernels/test/test_slopkernels.py -k 'narrow_api_and_purity_boundary or generate_all_and_get_disk_roundtrip or compact_uir_roundtrip'
```
