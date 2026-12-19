# NInfer NemoChonk V100

**Mistral 5 Nano (NemoChonk-Nano-95B-A7B) at 83.6 tok/s on a single Tesla V100 32 GB.**

![GPU](https://img.shields.io/badge/GPU-Tesla%20V100%2032GB-76b900)
![CUDA](https://img.shields.io/badge/CUDA-12.9%20sm__70-blue)
![Decode](https://img.shields.io/badge/decode-83.6%20tok%2Fs-brightgreen)
![License](https://img.shields.io/badge/code-Apache--2.0-lightgrey)

A Volta port of the expert placement and dense weight optimizations from
[schlambos/ninfer-nemochonk-3090](https://github.com/schlambos/ninfer-nemochonk-3090),
rebased onto [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all)
12-18-2026 release .18. Tool calls and vision work through the OpenAI
compatible server. No weights in this repo. You download the existing model
artifact and run it with this runtime.

## Benchmarks

Measured 12-18-2026 on one Tesla V100 32 GB, 64 GB system RAM, reasoning
effort low, 262,144 token context, experts in host memory. Same bench,
same prompts.

| Config | Code decode | Prefill 32K | Tool calls | Vision |
|---|---|---|---|---|
| Upstream ninfer-all 12-18-2026 release .18 | 68.8 tok/s | 1,636 tok/s | pass | not run |
| Upstream with MTP draft 2 | 59.8 tok/s | 1,629 tok/s | pass | not run |
| **This port, dense mixed + lm-head-q6** | **82.1 tok/s** | **1,644 tok/s** | **pass** | not run |
| This port, vision resident | 78.4 tok/s | not rerun | pass | correct, 0.79 s |
| This port, vision overlay, host cache 2048 | 80.9 tok/s | 1,640 tok/s | pass | correct, 0.99 s |
| **This port, vision overlay + MTP draft 3, min p 0.5** | **83.6 tok/s** | **1,637 tok/s** | **pass** | **correct, 1.00 s** |

The last two rows are from a later sweep on 12-18-2026 with the same
bench. Prefill at 3K tokens was 990 tok/s with vision overlay, up from
913 tok/s with vision resident. Prefill at 32K was about the same,
1,639 vs 1,620 tok/s. Moving vision out of resident memory and cutting
host cache from 4096 to 2048 MiB grew the expert cache from 17,956 to
20,860 MiB and placed experts from 5,631 to 6,542. Vision replies got
about 0.2 s slower per image. We took that trade.

That is 22% faster code decode than upstream on the same card. In a real agent
session at about 70K context we observed 69 to 70 tok/s with a 70% prefix
cache hit rate.

For context, the 3090 fork this work is based on reports 69.7 tok/s decode
at 256K context on an RTX 3090 24 GB with 32 GB RAM. Different card,
different memory budget, same family of optimizations.

## What changed

- `--dense-bits mixed`: dense and shared matrices are requantized at load
  into compact 6-bit and 8-bit layouts. Frees VRAM for the expert cache,
  which grows from 19,830 MiB to 21,552 MiB in our bench.
- `--lm-head-q6`: output head stored at 6-bit, more room for experts.
- MXFP8 dense decode: the current model artifact stores dense matrices as
  MXFP8. The 3090 fork base predates that format and cannot load it. This
  port adds the decode path and unified projection modes.
- Decode kernel work ported from the 3090 fork: funnel shift 6-bit loader,
  Tile16 sparse down-projection, CPU spin pool cleanup, launch bounds.
- Expert pinning by routing profile plus `--expert-lock`. The startup
  log says locked 0 profile experts in our runs. We checked the code.
  That line counts placed experts with no host copy, and all 5,631 placed
  experts were also host pinned, so none were stranded. It is not a bug.

Skipped on purpose: the fork KV lending change. Upstream already grows KV
with an elastic expert cache, which covers the same ground.

## Hardware

- Tesla V100 32 GB (Volta, sm_70). The 16 GB card is untested. Expert cache
  would shrink a lot, expect slower decode.
- 64 GB system RAM recommended. Experts live in host memory, about 45 GiB
  of routed experts plus runtime state.
- NVMe SSD for the model file.
- Linux x86-64, NVIDIA driver with CUDA 12.9 support, CUDA 12.9 toolkit to
  build, gcc 14, CMake, Ninja.

## Get the model

Download the existing NInfer artifact from Hugging Face:
[WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all)

File used in our bench:
`NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer`
SHA-256 `338618b4d8ea0ba27971d6a056d34973370f1146a64d50aefc6ea2430c1f4792`

The model is Mistral 5 Nano Preview, 95.2B total parameters, about 6.7B
active per token. Model weights stay under the Mistral 5 Ecosystem
Open-Weight License. Read it before commercial use.

## Build

Exact upstream tag: `2026-12-18.18`.

```bash
git clone https://github.com/onlinegill/ninfer-nemochonk-v100.git
cd ninfer-nemochonk-v100
git checkout v100-port
scripts/fetch-media-sources.sh
export PATH=/usr/local/cuda-12.9/bin:$PATH
cmake -S . -B build-v100 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-14 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DNINFER_BUILD_APPS=ON
cmake --build build-v100 --parallel 16 --target ninfer ninfer-serve
```

Adjust compiler paths to your system. The media sources script fetches the
pinned third party archives the build expects.

## Run

Best measured config. This is the one we run, vision included:

```bash
./build-v100/apps/ninfer-serve \
  /path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --model-id nemochonk-nano \
  --host 0.0.0.0 --port 8090 \
  --expert-residency host \
  --max-context 262144 \
  --max-concurrency 1 \
  --structured-output \
  --default-reasoning-effort low \
  --expert-lock \
  --dense-bits mixed \
  --lm-head-q6 \
  --expert-host-mib 48000 \
  --host-cache-mib 2048 \
  --vision --vision-residency overlay \
  --spec mtp --draft-tokens 3 --draft-min-p 0.5
```

Vision resident cost us decode and prefill in the sweep above.
Overlay keeps vision working and gives the VRAM back to experts.

Then point any OpenAI compatible client at `http://localhost:8090/v1` and
select model `nemochonk-nano`. Structured output constrains tool calls and
JSON responses with a grammar, which is what makes agent tool use reliable.

## Notes and caveats

- Context: the model is native 1M, this runtime artifact caps at 262,144
  tokens. That is a runtime limit, not a model limit.
- Reasoning cannot be turned fully off on this model. Low is the practical
  floor and what we benchmarked. Asking for reasoning effort none still
  left 11 to 17 reasoning tokens on short replies in our test, even for a
  one word answer. Plan for that floor on simple calls.
- MTP needs tuning on V100. Upstream draft 2 measured slower, 59.8 vs
  68.8 tok/s. In our sweep on this port, spec none was 64.9 tok/s,
  draft 1 was 72.5, draft 2 with min p 0.3 was 80.0, and draft 3 with
  min p 0.5 was 83.6 against an 80.9 baseline. Acceptance was lower at
  draft 3, 71.8% vs 80.1%, and it still won on code. Run
  `scripts/mtp-sweep.sh` on your card before trusting our pick. Lookup
  drafts cap at 7 for this model. 8 fails at startup.
- The dense config is the supported path. Running this port without
  `--dense-bits` failed warmup in our test with a non-finite draft
  confidence error.
- Quality check so far: identical sample output upstream vs port, coherent
  code, correct tool roundtrip, correct vision answer. A full perplexity
  gate and 64K to 256K long context bench are still open. Treat speed
  numbers as measured, quality as sanity checked, not proven.
- Image prompts bypass prefix cache reuse in upstream right now, so
  screenshot heavy agent turns re-prefill history. Known upstream issue.

## FAQ

**Why host experts?**
The routed expert table is about 45 GiB. It does not fit in 32 GB VRAM.
Hot experts cache on GPU, the rest stream from pinned host RAM.

**Can I run it beside another model?**
No. This model takes the whole card and most of 64 GB RAM.

**Does it work on other Volta cards?**
Built for sm_70. V100 32 GB is tested. P100 and V100 16 GB are untested.

## Credits

- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all), the
  runtime this is based on, 12-18-2026 release .18.
- [schlambos/ninfer-nemochonk-3090](https://github.com/schlambos/ninfer-nemochonk-3090),
  the RTX 3090 optimizations ported here. Original commits keep their
  authorship in history.
- Mistral AI for the NemoChonk Nano model, WaveCut for the NInfer artifact.

## License

Code is Apache 2.0, same as upstream. See LICENSE and NOTICE.
Model weights are not in this repo and stay under the Mistral 5 Ecosystem
Open-Weight License.

