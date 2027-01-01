# nemotron-diar-blood

Offline speaker diarization for [NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) in pure Blood. It reads the same `NEMOINT1` W8 and W4-g32 checkpoints as [nemotron-diar-rs](https://github.com/rchasman/nemotron-diar-rs). No conversion, external inference runtime, FFI, or accelerator framework is needed.

On an Apple M5 Max the W4-g32 binary processed 65 seconds in **1.04 seconds**. It matched all **55,200** PyTorch speaker decisions across three fixtures. These are threshold decisions, not bit-identical probabilities or a measure of accuracy on new recordings.

## Quick start

Use **Blood 0.0.28**. Both `--opt` and `--lto` require values in this release.

```sh
blood --version
mkdir -p target
blood build --opt 3 --lto thin -o target/nemotron-diar-blood

base=https://huggingface.co/rchasman-leap/Nemotron-3-Diarization-NEMOINT1/resolve/main
curl -fL -O "$base/nemotron-3-diarization-w4g32.bin"
target/nemotron-diar-blood --model nemotron-3-diarization-w4g32.bin input.wav --file-id sample

# Alternatively, download W8 and request JSON.
curl -fL -O "$base/nemotron-3-diarization-w8.bin"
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

The [weight repository](https://huggingface.co/rchasman-leap/Nemotron-3-Diarization-NEMOINT1) distributes the checkpoints separately. Use `shasum -a 256` to compare the whole file with these values.

| File | Bytes | SHA-256 |
|---|---:|---|
| `nemotron-3-diarization-w8.bin` | 104,968,800 | `4d42ffd501bda4d1b159b086fa46c0501373958f2d182fe4a036002dc4d0b087` |
| `nemotron-3-diarization-w4g32.bin` | 67,828,832 | `b719719176b074e80ccb3c3f0d21568a7f83288f7263af0344694d9e6359b77f` |

The loader also verifies the embedded SHA-256 over the body. It checks the magic, directory size (1 MiB maximum), tensor types and shapes, 64-byte offsets, bounds and overlap. The trailer detects corruption, not the origin of a file.

## Inference

- A symmetric 400-sample Hann window and 0.97 preemphasis feed a centered radix-2 512-point FFT every 160 samples. The 128 area-normalized Slaney filters use natural log with a `2^-24` energy floor added before the log. Eight frames form a 1024-value input.
- Each of 31 transformer blocks uses eight 64-wide bidirectional attention heads, half-split RoPE, population LayerNorm and Cephes erf GELU. The six quantized matrices share one 4 MiB FP32 scratch buffer. W8 scales each output row. W4 decodes the low nibble first, subtracts eight and scales groups of 32.
- The 4×4 SIMD kernel accumulates four FP32 lanes per output. Blood pool tasks split projections across row tiles and attention across heads. Set `BLOOD_THREADS` to limit the thread pool.
- Each step scores 340 stacked frames with up to 40 frames of right context. The next step reuses a 40-frame FIFO and up to 264 compressed input embeddings, including learned silence sentinels. A padded three-tap convolution and 8× pixel shuffle restore 10 ms resolution. Non-finite values are rejected before either ReLU.

## Verification

```sh
blood check
blood lint
blood test --release
stat -f %z target/nemotron-diar-blood
otool -L target/nemotron-diar-blood
```

The 13 unit tests need no model or fixture downloads. The measured macOS arm64 executable was **715,888 bytes (699.1 KiB)**. No Blood source uses `std.Unsafe` or declares foreign functions. `otool -L` showed only the system library:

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

Measured on an 18-core Apple M5 Max, macOS 27.3, default pool width. Each row is one process including startup, loading, digest verification, inference and comparison. Speed is audio duration divided by wall time. RSS is the maximum resident set size reported by `/usr/bin/time -l`.

| Fixture | Audio | Mismatches | Max abs probability error | Wall | Speed | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `golden-w8.bin` | 2 s | 0 / 1,600 | 2.8014183e-6 | 0.15 s | 13.3× | 120,307,712 B |
| `golden-w4g32.bin` | 2 s | 0 / 1,600 | 1.0728836e-6 | 0.15 s | 13.3× | 83,361,792 B |
| `golden-multistep-w4g32.bin` | 65 s | 0 / 52,000 | 2.6226044e-6 | 1.04 s | 62.5× | 122,585,088 B |

Parity fails on any decision mismatch at 0.5 or a maximum absolute probability error of 0.0001 or more. The short fixtures also check mel features and layers 0, 15 and 30. The 65-second fixture exercises cache rollover.

## License

Code: [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE), at your option. The reference implementation and exporter are in [rchasman/nemotron-diar-rs](https://github.com/rchasman/nemotron-diar-rs).

The model and quantized weights are separate from this code. They derive from [NVIDIA Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) and retain NVIDIA's [Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) (`OpenMDW-1.1`).
