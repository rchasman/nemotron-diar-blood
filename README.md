# nemotron-diar-blood

Streaming and offline speaker diarization for [NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) in pure Blood. It reads the same `NEMOINT1` W8 and W4-g32 checkpoints as [nemotron-diar-rs](https://github.com/rchasman/nemotron-diar-rs). No conversion, external inference runtime, FFI, or accelerator framework is needed.

The CPU engine matched all **55,200** reference PyTorch speaker decisions across three fixtures. These are threshold decisions, not bit-identical PyTorch probabilities or a measure of accuracy on new recordings. Batch and streaming probabilities from the same Blood model are bit-identical.

## Quick start

Use **Blood 0.0.28**. Both `--opt` and `--lto` require values in this release.

```sh
blood --version
mkdir -p target
blood build --opt 3 --lto thin -o target/nemotron-diar-blood

# Download a checkpoint listed below, then run:
target/nemotron-diar-blood --model nemotron-3-diarization-w4g32.bin input.wav --file-id sample

# Alternatively, download W8 and request JSON.
target/nemotron-diar-blood --model nemotron-3-diarization-w8.bin input.wav --format json --file-id sample
```

Input must be a 16 kHz mono RIFF/WAVE file, PCM16 or IEEE float32, up to 30 minutes. The model can assign multiple speakers to the same 10 ms frame. Speaker numbers are local to each recording, not identities across files.

```text
nemotron-diar-blood --model <path.bin> <input.wav> [--format rttm|json] [--file-id <id>]
                    [--threshold 0.5] [--bridge-gap-ms 500] [--min-turn-ms 60] [--raw]
```

The default is RTTM with file ID `audio`. Supply a single token for `--file-id`. Each slot is active when its probability is **greater than** the threshold. The smoother bridges same-slot gaps of at most 500 ms before discarding turns shorter than 60 ms. `--raw` sets both durations to zero, preserving contiguous runs. JSON uses integer milliseconds and exclusive end times:

```json
{"file_id":"sample","turns":[{"speaker":0,"start_ms":360,"end_ms":1920}]}
```

## Checkpoints

Download the separate checkpoints from [the NEMOINT1 model listing](https://huggingface.co/models?search=Nemotron-3-Diarization-NEMOINT1). Use `shasum -a 256` to compare the whole file with these values.

| File | Bytes | SHA-256 |
|---|---:|---|
| `nemotron-3-diarization-w8.bin` | 104,968,800 | `4d42ffd501bda4d1b159b086fa46c0501373958f2d182fe4a036002dc4d0b087` |
| `nemotron-3-diarization-w4g32.bin` | 67,828,832 | `b719719176b074e80ccb3c3f0d21568a7f83288f7263af0344694d9e6359b77f` |

The loader also verifies the embedded SHA-256 over the body. It checks the magic, directory size (1 MiB maximum), tensor types and shapes, 64-byte offsets, bounds and overlap. The trailer detects corruption, not the origin of a file.

## Streaming API

Load the model once. `streaming_new` borrows it, so keep the model alive until all its streams have finished. Use a new stream for each recording. This example runs inside a Blood function with `std.sys.Fs` and `std.tasks.Tasks` and propagates `std.sys.IoError` and `diar.Invalid`.

```blood
let model = diar.load("nemotron-3-diarization-w4g32.bin")?
let stream = diar.streaming_new(model)
for block in blocks {
    let ready = diar.push_pcm(mut stream, block)?
    consume(ready)
}
let tail = diar.finish(mut stream)?
consume(tail)
```

`blocks` supplies mono 16 kHz `f32` PCM, not WAV bytes. `consume` is your callback. Concatenate returned vectors in order, including the final one. Each 10 ms frame has eight speaker probabilities. A push can return zero, one or multiple chunks. The first 340 stacked frames become available at **486,440 samples** (30.4025 s), then every **435,200 samples** (27.2 s). The 40-frame lookahead is not emitted twice.

The stream keeps the last 201 samples needed for pre-emphasis and the centered window, plus pending audio and projected right context. Each assembled chunk starts its rotary positions at zero. `finish` zero-pads the last window and adds one zero mel row even at an eight-frame boundary. The total probability count is `floor(samples / 160) * 8`. Non-finite samples or a push beyond 30 minutes reject the entire push without changing the stream. A model error or `finish` closes the stream.

## Inference

- A symmetric 400-sample Hann window and 0.97 preemphasis feed a centered radix-2 512-point FFT every 160 samples. The 128 area-normalized Slaney filters use natural log with a `2^-24` energy floor added before the log. Eight frames form a 1024-value input.
- Each of 31 transformer blocks uses eight 64-wide bidirectional attention heads, half-split RoPE, population LayerNorm and SIMD erf GELU. The six quantized matrices share one 4 MiB FP32 scratch buffer. W8 scales each output row. W4 decodes the low nibble first, subtracts eight and scales groups of 32.
- SIMD kernels accumulate four FP32 lanes per output for tiles one to four rows high. Blood pool tasks divide LayerNorm and dequantization by rows and attention by head and 64-query blocks. The feed-forward buffer holds Q, K and V until the attention stage finishes. A single 1,536-column projection computes Q, K and V. Set `BLOOD_THREADS` to limit the thread pool.
- Each step scores 340 stacked frames with up to 40 frames of right context. The next step reuses a 40-frame FIFO and up to 264 compressed input embeddings, including learned silence sentinels. A padded three-tap convolution and 8× pixel shuffle restore 10 ms resolution. Non-finite values are rejected before either ReLU.

## Verification

```sh
blood check
blood lint
blood test --release
# Also exercise the full 65 s waveform and real checkpoint:
NEMOTRON_TEST_DATA=/path/to/fixtures BLOOD_NO_VERDICT_CACHE=1 blood test --release
stat -f %z target/nemotron-diar-blood
otool -L target/nemotron-diar-blood
```

Without model files the tests check PCM buffering, mel boundaries, readiness, and numerical kernels. Set `NEMOTRON_TEST_DATA` to a directory containing `nemotron-w4g32.bin` and `golden-multistep-w4g32.bin` for probability checks. The release test compares all 52,000 probability bit patterns after pushes of 1, 159, 160, 161, 2,560, 16,000 and 160,000 samples. It also checks short and exact stack boundaries.

No Blood source uses `std.Unsafe` or declares foreign functions. `otool -L` showed only the system library:

```text
target/nemotron-diar-blood:
    /usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1359.40.3)
```

The optional `--parity` mode takes a separate NEMOINT1 PyTorch reference fixture with waveform and expected probabilities. Fixtures are not bundled. With the three reference files in the current directory:

```sh
exe=target/nemotron-diar-blood
/usr/bin/time -l "$exe" --model nemotron-3-diarization-w8.bin --parity golden-w8.bin
/usr/bin/time -l "$exe" --model nemotron-3-diarization-w4g32.bin --parity golden-w4g32.bin
/usr/bin/time -l "$exe" --model nemotron-3-diarization-w4g32.bin --parity golden-multistep-w4g32.bin
```

### CPU measurements

Apple M5 Max, 18 cores, macOS 27.3, Blood 0.0.28, default task pool, `--opt 3 --lto thin`. The release executable changed from **715,888** to **715,920 bytes**. The table gives medians of ten interleaved runs per binary and checkpoint. Wall time includes process launch, file reads, SHA-256, inference and comparison. RSS is the maximum resident set size from `/usr/bin/time -l`. Other work ran on the machine, so small timing differences may be noise.

| 65 s waveform | Wall before | Wall after | Speed before | Speed after | Peak RSS before | Peak RSS after |
|---|---:|---:|---:|---:|---:|---:|
| W4-g32 | 1.751540 s | 1.243180 s | 37.11× | 52.29× | 132,136,960 B | 132,571,136 B |
| W8 | 1.661985 s | 1.254945 s | 39.11× | 51.80× | 170,467,328 B | 169,787,392 B |

The 65 s fixture contains W4 reference probabilities. Its waveform also drives the W8 timing runs, but those cross-format comparisons do not count toward parity. Both the baseline and optimized W8 binary disagree with 26 of the 52,000 W4 decisions. W8 correctness uses its own 2 s fixture.

A separate instrumented baseline measured model read and verification apart from inference. Times below are milliseconds for one warm run. GEMM counts projections only. Attention includes its own matrix products. The remaining inference time includes projections' bias additions, cache updates and other work.

| Model | Read + verify | Inference | Mel | GEMM | Attention | LayerNorm | GELU | Dequantization |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W4-g32 | 36.13 | 1,343.38 | 33.36 | 691.79 | 326.43 | 78.24 | 75.63 | 84.37 |
| W8 | 45.33 | 1,323.84 | 28.86 | 687.97 | 323.99 | 78.58 | 77.61 | 48.26 |

### Optimization trials

The following release trials used ten interleaved runs per variant and format on the same 65 s waveform. Each row gives the median process time in seconds after adding one change to the preceding row. The paired change is the median of the ten individual percentage changes, not the ratio of medians. The two statistics can differ when the machine is busy.

| CPU variant | W4-g32 | W8 | Paired W4 change | Paired W8 change |
|---|---:|---:|---:|---:|
| Original | 1.709425 | 1.649535 | | |
| SIMD row tails | 1.681365 | 1.692660 | -1.92% | -1.47% |
| Parallel LayerNorm | 1.591555 | 1.610845 | -1.63% | -5.36% |
| SIMD exponential only | 1.860990 | 1.608445 | +3.28% | -0.49% |
| SIMD GELU | 1.522880 | 1.594325 | -3.48% | -5.85% |
| Reusable buffers | 1.507735 | 1.473965 | -2.62% | -4.33% |
| Parallel dequantization | 1.394120 | 1.361535 | -5.04% | -2.01% |
| Fused QKV | 1.376220 | 1.349825 | -1.63% | +0.74% |
| 64-query attention blocks | 1.292160 | 1.256080 | -6.81% | -4.88% |

Buffer reuse cut median peak RSS from 131,940,352 to 126,894,080 bytes for W4 and from 169,631,744 to 163,766,272 bytes for W8 in this trial. Query blocking traded some memory back for speed. The final W4 process did not reduce peak RSS overall.

Separate trials compared 16-row tasks with 16- and 32-column strips against the SIMD tail kernel. The 16-column variant slowed paired W4 and W8 runs by 6.35% and 9.02%. The 32-column variant slowed W4 by 9.51% and sped up W8 by 7.22%. Neither is enabled.

The final streaming comparison replaced the exponential-only variant with SIMD peak, exponential, sum and division. Compared with scalar softmax (1.314530 s W4, 1.323655 s W8), the paired reductions were 4.82% and 4.99%. With this softmax, fused QKV reduced paired time by 1.93% and 0.65% versus three separate projections (1.331470 s W4, 1.260590 s W8). The small W8 difference is within run-to-run variation.

### PyTorch parity

Each row below is one separate invocation of the final executable.

| Fixture | Audio | Mismatches | Max abs probability error | Wall | Peak RSS |
|---|---:|---:|---:|---:|---:|
| `golden-w8.bin` | 2 s | 0 / 1,600 | 5.4240227e-6 | 0.50 s | 121,077,760 B |
| `golden-w4g32.bin` | 2 s | 0 / 1,600 | 2.4437904e-6 | 0.10 s | 83,902,464 B |
| `golden-multistep-w4g32.bin` | 65 s | 0 / 52,000 | 3.1590462e-6 | 1.30 s | 136,462,336 B |

Parity fails on any decision mismatch at 0.5 or a maximum absolute probability error of 0.0001 or more. The short fixtures also check mel features and layers 0, 15 and 30. The 65-second fixture exercises cache rollover.

## License

Code: [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE), at your option. The reference implementation and exporter are in [rchasman/nemotron-diar-rs](https://github.com/rchasman/nemotron-diar-rs).

The model and quantized weights are separate from this code. They derive from [NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) and retain NVIDIA's [Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) (`OpenMDW-1.1`).
