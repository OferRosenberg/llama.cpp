# QAIRT backend

The registered backend supports native llama.cpp library, CLI and server execution for the Qwen3-0.6B checkpoint on Windows ARM64 with QAIRT 2.52.0.261104. HTP is enabled; CPU/GPU QNN target adapters remain disabled. CPU execution remains available through the ordinary GGML scheduler and singleton fallback.

QNN graphs are prepared/finalized at first use of each structural/shape/weight-generation cache key, then reused. Representative llama.cpp warmup can prepare common prefill/decode shapes. This branch uses runtime preparation, not context binaries. STATIC weight identity and generation remain part of cache keys; compatible graphs do not share weights across model blocks.

## Standard CPU behavior

ARM64 NEON conversion, direct FP16 output copies, and persistent four-participant copying are standard. The caller plus three lazy workers copy large disjoint buffers; small and overlapping copies remain serial. Thread creation failure falls back to serial execution. Backend ownership ensures workers are joined before DLL teardown. Activation packing/conversion remains serial NEON: eight participants and parallel packing did not show a repeatable decode gain.

F32 export storage is reused across synchronous calls. Contiguous retained FP16 views use one copy/conversion. Cache-key storage is reserved once per tensor inventory. Bounds, aliasing, weight-generation and retained-output lifetime checks remain active.

## Environment options

Set options before backend discovery/model loading. Configuration is captured once per process. Boolean runtime options accept only 0 or 1.

| Variable | Default | Purpose |
| --- | --- | --- |
| GGML_QAIRT_DEVICE | HTP | Select target policy; HTP currently enabled |
| GGML_QAIRT_LIBRARY_DIR | Unset; required | Absolute SDK DLL directory |
| GGML_QAIRT_W4FP16 | 1 | Repack eligible Q4_0/Q4_1 projection weights once; FP16 activations/outputs |
| GGML_QAIRT_SHARED_CONTEXT | 1 | Share QNN context across cached graphs; 0 isolates contexts |
| GGML_QAIRT_GRAPH_SIZE_FACTOR | 1 | Partition limits scaled by 1, 2, 4, 8 or 16 |
| GGML_QAIRT_LM_HEAD_FP16 | 0 | Optional FP16 STATIC LM-head sidecar and HTP projection |
| GGML_QAIRT_RESIDUAL_SUM | 0 | Optional residual Add decomposition; changes compiled topology |
| GGML_QAIRT_VALIDATE | 0 | Additional finite-value and numerical checks |
| GGML_QAIRT_DIAGNOSTICS | 0 | Initialization/partition metadata and QNN DEBUG logging |
| GGML_QAIRT_PROFILE | 0 | Basic QNN profile handle/event count |
| GGML_QAIRT_TIMING | 0 | Timestamp trace and derived CPU/QNN phase totals |
| GGML_QAIRT_PROFILE_DETAILED | 0 | Detailed QNN execution events and graph/node metadata |
| GGML_QAIRT_PROFILE_OPTRACE | 0 | Optrace capture; also enables detailed profiling |
| GGML_QAIRT_OPTRACE_GRAPHS | Unset; all | Comma-separated exact graph names for Optrace |
| GGML_QAIRT_OPTRACE_DIR | Unset; required for Optrace | Absolute serialized-profile output directory |
| GGML_QAIRT_PROFILE_CAPTURE_TRIGGER | Unset; capture enabled | Capture detailed execution only while this file exists |
| GGML_QAIRT_TENSOR_AUDIT | 0 | Tensor roles/origins and host-read/export metadata |

Detailed-profile, Optrace and tensor-audit switches enable only when their value is exactly 1. Graph metadata/tensor audit can run at preparation independently of the execution trigger. Without tracing/profiling/audit/diagnostics, no diagnostic dumps, comparison reports or execution timestamps are emitted. QNN logs WARN by default; real errors and cleanup failures remain visible.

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
