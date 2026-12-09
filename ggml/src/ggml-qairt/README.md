# QAIRT backend

The registered backend supports native llama.cpp library, CLI and server execution for the Qwen3-0.6B checkpoint on Windows ARM64 with QAIRT 2.52.0.261104. HTP is enabled; CPU/GPU QNN target adapters remain disabled. CPU execution remains available through the ordinary GGML scheduler and singleton fallback.

Persistent caching is enabled by default in readwrite mode. Setting `GGML_QAIRT_CACHE_MODE=off` prepares the same fixed profiles during initialization and reuses them locally, without hashing source weight contents or exporting/importing context binaries. Stage 1 caching exports one complete selected context after preparation and restores it in a later process. Preparation and loading precede inference timing. HTP weight sharing remains disabled.

## M3 Stage 1 persistent model cache

Supported configuration: one shared HTP context, `GGML_QAIRT_SINGLE_GRAPH=1`, `GGML_QAIRT_RESIDUAL_SUM=1`, and a single causal text sequence. The fixed profile has prefill capacity 64, decode capacity 1 and KV attention extent 512. Use `-c 512` and `-ub >= 64`; longer prompts split into chunks of at most 64 real tokens. The qualified model is `C:\Models\Qwen3-0.6B-Q4_0.gguf`. The FP16 LM head is enabled by default and included in the context.

`llama_init_from_model` prepares or restores the complete fixed family before returning, including when CLI warmup is disabled. `llama_prepare_qairt(ctx, n_tokens, n_outputs, n_decode)` checks readiness without running inference or changing KV contents. All supported prompt lengths resolve the same family. Disk-cache hits restore graphs before execution; cache-off prepares them without disk activity. Application startup latency includes this setup, while prompt/decode timing excludes it. Metadata-only `no_alloc` models used by automatic memory fitting skip QAIRT preparation and disk-cache work; their weight tensors have no backing storage. The real allocated model still prepares/restores its family during initialization.

Computational batches with 2..64 real tokens pad to 64. A one-token batch uses the decode graph. Memory allocation and sequence bookkeeping retain only real tokens. Padded ScatterNd updates use 64 private scratch rows outside the 512 logical KV cells. Physical K/V tensors contain 576 rows; attention sees only 512. Masks exclude empty cells, and padding repeats the last real position. Scratch rows never become sequence entries or enter saved state. KV shifts rotate logical rows on CPU and preserve the three-graph family.

Generation currently supports one requested output row per logical batch. Intermediate chunks select one real row internally and discard it when the application requested none. Multiple requested logits rows, embeddings, recurrent/SWA models, multiple sequences and partial layer offload are outside this fixed-profile qualification. CPU-only contexts keep ordinary batching and KV behavior. `llama_qairt_prefill_capacity(ctx)` returns 64 for an active fixed profile and zero otherwise.

For the qualified 21-frame workload, one context contains a 28-block 64-token prefill graph, a 28-block one-token decode graph, and one reusable FP16 LM-head graph. Each inference call executes the relevant decoder graph followed by the head graph. These are three stored profiles and two executions per call.

Source hashes identify actual immutable weight bytes, memoized by upload generation. Structural identity includes operation parameters, tensor types/layouts, quantization, profiles and the QNN provider/build/platform contract. This distinguishes different models and tuned checkpoints. Stage 1 STATIC binaries cannot run revised weights. W4 repacking and FP16 head conversion are deferred on cache-enabled uploads and skipped for restored STATIC weights; original GGUF source buffers remain available.

Storage uses SHA-256-verified manifest schema 2, bounded little-endian host recipes, immutable generations, a writer lock and atomic publication of the family index. Binary bytes remain alive through graph execution and context cleanup. Imported graphs cannot be extended. A new selected family is prepared before execution using context replacement; changed weights with live KV require clearing memory first. Missing/corrupt/incompatible entries are cold misses. QNN import/transport failures propagate instead of replaying partially executed graphs.

`readonly` reads existing artifacts and prepares misses without writing. `readwrite` additionally publishes complete cold families. An optional publication failure records an error and leaves the prepared context usable; ordinary decode does not retry the write. A separate explicit flush API remains deferred. Disk eviction removes whole generations and does not free graphs from a live QNN context.

Setup statistics separate context/graph creation and finalization, binary export, binary save/publication, and the exact `contextCreateFromBinary` API span. File verification, System inspection, retrieval and host restoration are outside the API import timer. Persistent counters and optional diagnostics report hits/misses/writes/errors, hashed source bytes, imports and graph retrievals. The prepared replay checks that inference adds no compilation, hashing, export or import work.

The CLI displays concise `qairt cache:` setup messages at its default verbosity, without enabling diagnostics or QNN profiling. They report persistent hit/miss, newly created/finalized graph times, context preparation, binary export/save, and binary loading. Load output separates the complete disk verification/host restoration path from the exact `QnnContext_createFromBinary` API time. Reused graph executions do not print messages per token. The standard `--log-disable` option suppresses these messages as well. Other applications receive these messages through their ordinary INFO log callback.

Example, with SDK environment configured:

```powershell
. C:\Users\oferr\qairt-env.ps1
& C:\Github\qairt-native-arm64\bin\Release\llama-cli.exe -m C:\Models\Qwen3-0.6B-Q4_0.gguf --device QAIRT0 -ngl all --single-turn --no-warmup --flash-attn off -ctk f16 -ctv f16 -t 8 -tb 8 -b 128 -ub 128 -c 512 -n 20 --temp 0 --no-repack --reasoning-budget 0 -p 'Why is the sky blue? Answer in one short sentence.'
```

Run the same command in a new process with `GGML_QAIRT_CACHE_MODE=readonly` to test restoration. Changing prompt length within the 512-cell context reuses this same family. The initial implementation exposes only prefill 64 and KV 512, without new environment options. No diagnostics or profiling are required. Cache setup improves preparation latency; it does not remove QNN execution work.

Host and separate-process HTP fixtures: `qairt-cache-store-host`, `qairt-cache-host`, `qairt-cache-produce` and `qairt-cache-consume`. The full-model `test-qairt-graph-size` harness prepares before timing, records/compares 21 frames and checks cache counters. Fixed-profile tests are `test-qairt-profile` and `test-qairt-profile-model MODEL`. They cover computational padding, chunk and KV boundaries through 512 tokens, causal padding equivalence, state restoration and KV shifting. Detailed results are in `QAIRT_fixed_prefill_KV_profiles.md` in the project report directory.

## Decoder graph policy

`GGML_QAIRT_SINGLE_GRAPH=1` follows the connected decoder topology supplied by the GGML scheduler. It uses no model name, layer count, factor multiplier, or model-size node/tensor/staging cutoff. Existing operation admission, tensor-size checks, QNN integer limits and allocation failures still apply. A supported decoder sequence becomes one graph for prefill and one for decode. The LM head remains separate; scheduler CPU boundaries and host-produced RoPE frequency inputs remain necessary boundaries. Selecting single mode cannot make unsupported operations run on HTP.

Set `GGML_QAIRT_SINGLE_GRAPH=0` to use bounded partitions. `GGML_QAIRT_GRAPH_SIZE_FACTOR` then scales the existing node, tensor, I/O and staging limits. Any positive uint32 value is accepted, and multiplication saturates at host/QNN limits. The factor controls resource budgets, not an exact number of decoder blocks. It defaults to 16. In single mode it is ignored entirely, including malformed values.

Persistent caching currently requires single mode. Partitioned mode retains runtime preparation and in-process graph reuse. Preparation, tensor registration, execution bindings and cache restoration use the same limits. Cache identity encodes the effective graph policy and ignores inactive factor settings. The identity revision intentionally cold-misses binaries generated with the previous factor-only policy. Cache recipe inventories are bounded by graph contracts and remaining serialized bytes, rather than fixed model-size counts.

## Standard CPU behavior

ARM64 NEON conversion, direct FP16 output copies, and persistent four-participant copying are standard. The caller plus three lazy workers copy large disjoint buffers; small and overlapping copies remain serial. Thread creation failure falls back to serial execution. Backend ownership ensures workers are joined before DLL teardown. Activation packing/conversion remains serial NEON: eight participants and parallel packing did not show a repeatable decode gain.

F32 export storage is reused across synchronous calls. Contiguous retained FP16 views use one copy/conversion. Cache-key storage is reserved once per tensor inventory. Bounds, aliasing, weight-generation and retained-output lifetime checks remain active.

## Environment options

Set options before backend discovery/model loading. Configuration is captured once per process. Boolean runtime options accept only 0 or 1. Cache-directory resolution occurs only when caching is enabled. Set `GGML_QAIRT_CACHE_DIR` explicitly if `LOCALAPPDATA` is unavailable.

| Variable | Default | Purpose |
| --- | --- | --- |
| GGML_QAIRT_DEVICE | HTP | Select target policy; HTP currently enabled |
| GGML_QAIRT_LIBRARY_DIR | Unset; required | Absolute SDK DLL directory |
| GGML_QAIRT_W4FP16 | 1 | Repack eligible Q4_0/Q4_1 projection weights once; FP16 activations/outputs |
| GGML_QAIRT_SHARED_CONTEXT | 1 | Share QNN context across cached graphs; 0 isolates contexts |
| GGML_QAIRT_CACHE_MODE | readwrite | Persistent context cache: off, readonly or readwrite |
| GGML_QAIRT_CACHE_DIR | `%LOCALAPPDATA%\ggml-qairt\model-cache` | Absolute directory containing cache families |
| GGML_QAIRT_CACHE_DISK_BUDGET_MB | 8192 | Whole-generation disk budget, 1..65536 MiB |
| GGML_QAIRT_SINGLE_GRAPH | 1 | Merge each supported decoder sequence into one graph, independent of block count; LM head stays separate |
| GGML_QAIRT_GRAPH_SIZE_FACTOR | 16 | Positive integer scaling partition limits; parsed and applied only when SINGLE_GRAPH=0 |
| GGML_QAIRT_LM_HEAD_FP16 | 1 | Optional FP16 STATIC LM-head sidecar and HTP projection |
| GGML_QAIRT_RESIDUAL_SUM | 1 | Optional residual Add decomposition; changes compiled topology |
| GGML_QAIRT_VALIDATE | 0 | Additional finite-value and numerical checks |
| GGML_QAIRT_DIAGNOSTICS | 0 | Initialization/partition metadata and QNN DEBUG logging |
| GGML_QAIRT_PROFILE | 0 | Basic QNN profile handle/event count |
| GGML_QAIRT_PROFILE_DETAILED | 0 | Detailed QNN execution events and graph/node metadata |
| GGML_QAIRT_PROFILE_OPTRACE | 0 | Optrace capture; also enables detailed profiling |
| GGML_QAIRT_OPTRACE_GRAPHS | Unset; all | Comma-separated exact graph names for Optrace |
| GGML_QAIRT_OPTRACE_DIR | Unset; required for Optrace | Absolute serialized-profile output directory |
| GGML_QAIRT_PROFILE_CAPTURE_TRIGGER | Unset; capture enabled | Capture detailed execution only while this file exists |
| GGML_QAIRT_TENSOR_AUDIT | 0 | Tensor roles/origins and host-read/export metadata |

Detailed-profile, Optrace and tensor-audit switches enable only when their value is exactly 1. Graph metadata/tensor audit can run at preparation independently of the execution trigger. Inference timestamp tracing is removed. Without profiling/audit/diagnostics, no diagnostic dumps, comparison reports or profiling timestamps are emitted. QNN logs WARN by default; real errors and cleanup failures remain visible.

Removed experiment options: GGML_QAIRT_HOST_THREADS, GGML_QAIRT_HOST_PARALLEL_PACKING, GGML_QAIRT_APP_WRITE_WEIGHTS and GGML_QAIRT_SHARE_WEIGHT_GRAPHS. They are no longer parsed. GGML_QAIRT_MEMORY_PROBE has no source consumer in this branch.

## Feature and qualification notes

HTP recipes cover projections, normalization/scales, residuals, SiLU/SwiGLU, RoPE, masked Softmax, grouped-attention decomposition, Gather and KV ScatterNd. Numerical activations/intermediates are FP16; index/control tensors use SDK-required integer types. Eligible W4 weights use native block-quantized STATIC QNN tensors. Other weights use FP16 conversion. The optional LM head keeps a separate FP16 sidecar.

Graph sizing and residual/LM-head options remain configurable because gains depend on shape, memory and numerical behavior. The cache budget is 4 GiB of logical retained STATIC/RoPE payload and 512 entries; it is not a measurement of HTP/PD allocation. Shared-context graph allocations live until contextFree and cannot be reclaimed by individual eviction.

Current performance and replay checks are documented in QAIRT_CPU_cleanup.md in the project report directory. The 1e-5 teacher-forced replay budget is a change-specific qualifier, not proof of CPU FP32 equivalence. Historical validation below describes earlier milestones and must not be treated as a current all-tests-pass claim.

## Historical M0 runtime-core record

The following sections preserve the initial M0 implementation and its validation. Their future-tense M1 references describe that earlier checkpoint.

This directory implements the first QAIRT integration milestone: constructing, finalizing and executing a direct FP16 MatMul graph through the released QNN API. It is an internal static library, not a registered GGML backend. GGUF loading, GGML buffers, scheduler offload, model lowering and KV cache integration start in M1.

Target configuration supports `HTP`, `GPU` and `CPU`. HTP is the default and the only enabled execution policy in M0. GPU/CPU selections fail before QNN initialization. No target fallback is performed by this core. QNN itself may select an HTP transport or driver path appropriate to the machine.

## Build on Windows ARM64

Use the native ARM64 MSVC toolchain and an installed QAIRT SDK. No generated model library, Python converter or QNN import library is required. SDK headers remain private; the HTP provider is loaded at runtime.

```powershell
cmake -S C:\Github\llama.cpp -B C:\Github\qairt-m0-arm64 -G "Visual Studio 17 2022" -A ARM64 -DGGML_QAIRT=ON -DGGML_QAIRT_TESTS=ON -DLLAMA_BUILD_TESTS=ON -DQAIRT_SDK_ROOT=C:\Qualcomm\AIStack\QAIRT\2.52.0.261104 -DGGML_OPENMP=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build C:\Github\qairt-m0-arm64 --config Release --parallel 10
ctest --test-dir C:\Github\qairt-m0-arm64 -C Release -R qairt --output-on-failure
```

`GGML_QAIRT` defaults OFF. `GGML_QAIRT_TESTS` builds one smoke executable and registers host/fresh-process configuration tests. Host cases use a fake QNN interface table and need no SDK runtime DLLs. `GGML_QAIRT_HW_TESTS` defaults OFF; enable it explicitly to register the HTP CTest case. Test options require `LLAMA_BUILD_COMMON=ON` and `LLAMA_BUILD_TESTS=ON`.

The internal `ggml-qairt-core` target remains STATIC with `GGML_BACKEND_DL=ON`. M1 will add the actual registered backend through the ordinary GGML helper. The M0 Windows loader is the only implemented platform loader.

## Hardware smoke test

```powershell
$env:GGML_QAIRT_DEVICE = 'HTP'
$env:GGML_QAIRT_LIBRARY_DIR = 'C:\Qualcomm\AIStack\QAIRT\2.52.0.261104\lib\aarch64-windows-msvc'
& C:\Github\qairt-m0-arm64\bin\Release\test-qairt-smoke.exe --hardware-test --iterations 3
```

The target/directory are captured once per process, including a failed capture. `--profile` enables a basic profile handle and reports the returned event count. `--verbose` enables debug logging. `--iterations` accepts 1 through 100. The optional binary round-trip experiment is deferred; requesting it returns a distinct nonzero result. Full event extraction and timing analysis are also deferred.

Each lifecycle builds A `[2,4]`, STATIC W `[3,4]`, and Y `[2,3]`, then computes `Y = A * W^T`. One finalized graph executes at input scales 1, 2 and 1. The fixed reference is `[[5,5,-2],[1,1,-2]]` at scale 1; FP16 output must be finite and within 0.001 of the scaled reference. Cleanup checks successful handle acquisition/free counts; these counts do not prove reclamation of all driver memory.

## Implementation boundaries

| File | Responsibility |
| --- | --- |
| `qairt-status.h` | Stage-specific errors and bounded backend-private result types |
| `qairt-target.*` | Strict configuration, process capture, target policy, HTP precision settings and copied platform metadata |
| `qairt-runtime.*` | Windows provider loading, API negotiation, serialized calls and resource ownership |
| `qairt-tensor.*` | Stable FP16 descriptor storage, checked sizes and RAW buffer validation |
| `qairt-graph.*` | Context/graph ownership, MatMul packets, finalization and synchronous execution |
| `tests/test-qairt-smoke.cpp` | Numerical fixture, hardware runner, fake-table failures and configuration subprocess cases |

All owner creation, close, binding mutation and execution must be sequenced by the caller. The QNN call mutex does not make owner lifecycle or graph metadata thread-safe. Child counters guard explicit close; retained parent references protect ordinary destruction. Runtime/context owners cannot be copied or moved.

SDK cleanup failure has uncertain post-failure handle state. A handle is never freed twice after such a failure. The custom runtime/context deleter retains the already allocated owner and its remaining ancestors until process exit, avoiding allocation during failure cleanup. The smoke test reports failure rather than claiming successful teardown. This deliberate retention also applies in the host failure-injection case.

Private inheritance, overloads and templates follow the approved object-oriented design. They are limited to target policy, typed resource ownership and views/results; no C++ API is exported from GGML. CPU/GPU policy implementations, asynchronous calls, concurrent lifecycle support, registered memory and persistent caching are deferred.

## Local validation: November 14, 2026

Validated against local llama.cpp commit `d90cfd4a9`, QAIRT SDK `2.52.0.261104`, QNN core API `2.41.0`, and native ARM64 MSVC `19.41.34123.0`.

| Configuration or check | Result |
| --- | --- |
| `C:\Github\qairt-m0-arm64`, QAIRT enabled, `GGML_BACKEND_DL=OFF` | Complete configured Release build succeeded, including llama CLI/server, examples, tests and M0 core |
| Same configuration, QAIRT CTest group with hardware enabled | 4/4 tests passed: host, capture success, capture failure and HTP |
| Host cases | 160 checks passed; parser, provider negotiation, ownership, failure injection, IDs, descriptors, overflow, overlap and changed inputs |
| HTP required fixture | Three complete lifecycles, nine FP16 executions, four owned handles acquired/released per lifecycle |
| HTP optional basic profiling | Three FP16 executions; four profile events returned; five handles acquired/released |
| `C:\Github\qairt-m0-arm64-dl`, `GGML_BACKEND_DL=ON` | M0 core/smoke target built and all three host/configuration CTest entries passed |
| `C:\Github\qairt-m0-arm64-off`, QAIRT disabled and no SDK configured | GGML/CPU Release build succeeded |
| Existing `test-backend-tensor` | Passed |
| `llama-cli --version` | Ran successfully and reported ARM64/MSVC |
| Changed-source whitespace, ASCII and newline checks; `git diff --check` | Passed; the external EditorConfig checker was not installed |

The provider reported HTP architecture 73 and an unspecified SoC. SDK diagnostics reported failure of its traditional transport and some unsupported driver options/events, then selected the HTP user-driver path. Required MatMul and basic profile checks still passed. These results establish the tiny M0 fixture only; transformer graphs, GGUF quantization, KV state and complete profiling compatibility require later milestones.

The complete build emitted existing compiler/build warnings and built without embedded Web UI assets. UI downloads were disabled for subsequent builds. No QAIRT source compilation error remains. M0 is recorded in local commit `05e54784b`. M1 adds the registered backend; see [current setup and support](../../../docs/backend/QAIRT.md).
