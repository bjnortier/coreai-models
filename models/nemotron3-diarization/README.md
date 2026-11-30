# Nemotron 3 Diarization

Streaming speaker diarization from NVIDIA: "who spoke when", for up to eight speakers, ordered by first arrival.
A 99M-parameter, 31-layer RoPE Transformer encoder (width 512) over 80 ms frames, with a Sortformer head that
gives each speaker's activity every 10 ms. Streaming keeps an Arrival-Order Speaker Cache (AOSC) and a FIFO of
recent frames, and re-encodes `[speaker cache | FIFO | chunk | look-ahead]` from scratch at every step.[^1]

## Setup

If you haven't installed `uv`, install it by

```bash
brew install uv
```

## Export

```sh
uv run export.py
```

Saves a bundle at `<repo-root>/exports/nemotron-3-diarization_float16/`:

| File | What it is |
| --- | --- |
| `diarization_step.aimodel` | One encoder step per latency mode, as functions sharing one copy of the weights (191 MB at float16) |
| `metadata.json` | Window geometry of every mode, its asset, the feature settings, and the speaker-cache policy |
| `silence_embeds.f32` | The learned embedding the cache policy writes into a compressed cache's silence slots (512 × float32) |

The same bundle serves macOS and iOS.

| Flag | Description | Default |
| --- | --- | --- |
| `--model` | Model | `nvidia/Nemotron-3-Diarization` |
| `--dtype` | `float16`, `float32` | `float16` |
| `--modes` | Modes to export | all four |
| `--attention` | `sdpa` (fused) or `eager` (HF's matmul + float32 softmax) | `sdpa` |
| `--output-dir` | Output directory for the bundle | `<repo-root>/exports/` |
| `--overwrite` | Overwrite an existing bundle | — |

### Modes

Every mode is the same weights at a different static window. Latency is the audio a step waits for, its chunk
plus look-ahead, excluding compute. All frame counts are 80 ms encoder frames.

| Function | Latency | Chunk | Look-ahead | Cache window | Static window |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ultra_low_latency` | 0.32 s | 3 | 1 | 528 | 532 |
| `very_low_latency` | 0.64 s | 6 | 2 | 528 | 536 |
| `low_latency` | 1.04 s | 9 | 4 | 528 | 541 |
| `offline` | 30.4 s | 340 | 40 | 304 | 684 |

The cache window is the speaker cache (264) plus the FIFO: 264 in the streaming modes, 40 offline.

### What a step computes

```text
cached_embeds  [1, C, 512]      speaker cache + FIFO frames, LEFT-padded with zeros to C
chunk_features [1, K*8, 128]    log-mel frames of the chunk and its look-ahead, right-padded to K*8
key_mask       [1, C+K]         1 for a valid frame, 0 for padding
 -> logits       [1, (C+K)*8, 8]  speaker logits every 10 ms, over the whole window
    chunk_embeds [1, K, 512]      the chunk's encoder inputs, to push into the FIFO
```

The streaming loop and the speaker-cache policy stay on the host. torch.export cannot capture the loop. The
policy scores frames, takes a top-k and gathers them, which is a few hundred scalar operations on at most ~500
frames.

**Why left padding.** The HF step numbers its valid frames 0..n-1 for RoPE. Padding the cache on the left shifts
every valid frame by the same offset, and RoPE attention scores depend only on position differences, so one
static shape reproduces every step exactly. Padding between the cache and the chunk would not.

**Why SDPA.** HF's eager attention computes the scores, adds the mask and takes a float32 softmax as separate
ops. Exported that way, an iPhone 15 Pro allocated 600-900 MB of intermediates per step and the app was killed
within three steps. With `scaled_dot_product_attention`, the compiled graph has 1 softmax instead of 31 and 7 casts
instead of 68, and a step's memory stays flat (~10 MB).

**Why the padding is zeroed before the upsampler.** The head's kernel-3 Conv1d reads one frame either side. In
HF that neighbour is the conv's own zero padding, so the step zeroes padding frames rather than let the conv read
a padding frame's transformer output.

## Verify

```sh
uv run verify.py                                  # HF's 97.6 s, 7-speaker example, every mode
uv run verify.py --audio meeting.wav --modes low_latency
```

Runs a whole session twice per mode: once with the HF model in float32, and once with each encoder step replaced
by the exported function, driven by HF's own `Nemotron3DiarizationSpeakerCache`. Precision error compounds across
a session. The policy thresholds each step's probabilities and keeps the top-scoring frames, so a small difference
can keep a different frame and steer every later step. A single-step PSNR cannot show that.

Results on HF's `diarization_example.mp3` (97.6 s, 7 speakers), Apple M5 Pro, default specialization, SDPA export:

| Mode | Steps | float16 logits PSNR | float16: frames where any speaker decision differs | Speakers found (HF / Core AI) | Step median |
| --- | ---: | ---: | ---: | --- | ---: |
| `low_latency` | 136 | 54.7 dB | 0.09% | 7 / 7 | 8.8 ms |
| `very_low_latency` | 203 | 44.9 dB | 0.91% | 7 / 7 | 8.7 ms |
| `ultra_low_latency` | 407 | 48.9 dB | 0.45% | 7 / 7 | 8.8 ms |
| `offline` | 4 | 45.5 dB | 0.03% | 6 / 6 | 10.6 ms |

A float32 export (eager attention) matches HF to 129.7 dB (`very_low_latency`) and 136.0 dB (`offline`) with no
differing decisions, so the host loop is exact and the float16 gap is precision alone. It shows up as occasional
divergent cache selections, which is why the PSNR for a whole session varies more between modes than a single
step's would.

`offline` finds 6 speakers here only because of how the mp3 decodes: from a WAV of the same clip, HF also finds 7
(see [Swift runtime](#swift-runtime)).

`offline` leaves the last two encoder frames of the recording out of the comparison. When the processor masks
the final mel frame (all padding), HF still feeds that frame's hidden state to the upsampler conv; the step zeroes
it instead. It changes the last ~90 ms of a recording and nothing else.

`--fixture-dir DIR` also writes a few steps' padded inputs and float32 PyTorch outputs, plus a `manifest.json`
naming them, so a device can check its step against PyTorch without Python.

## iOS

The bundle above runs on iPhone as it is: the four-function `diarization_step.aimodel` loads and is specialized
on the device the first time each mode runs, then comes from Core AI's cache. No per-mode assets and no
ahead-of-time compilation.

## Swift runtime

`CoreAIDiarization` (in this repo's Swift package) runs the exported bundle:

```swift
import CoreAIDiarization
import CoreAISpeech

let diarizer = try await Diarizer(bundleAt: diarizationBundleURL, mode: "low_latency")
let pcm = try MelSpectrogram.loadAndResample(audioURL, targetSampleRate: 16_000)
let (activity, timing) = try await diarizer.diarize(pcm: pcm)   // 8 speakers every 10 ms
for turn in activity.segments() {                               // thresholded, short pauses bridged
    print(turn.speaker, turn.start, turn.end)
}
```

- `Diarizer` is a line-by-line port of HF's `Nemotron3DiarizationSpeakerCache` plus `verify.py`'s step loop.
  `runStep` and `repeatStep` run a single padded step, for checking it against the `--fixture-dir` fixtures and
  timing it.
- `MelConfig.nemotronDiarization` is Parakeet's front end with the new `.none` normalization.

On the Mac it matches the Python driver when both read the same audio. On HF's 97.6 s example decoded once to a
16 kHz WAV (`afconvert -f WAVE -d LEI16@16000 -c 1`), `offline` finds the same 7 speakers as HF and the Python
Core AI driver, with at most 0.1% of 10 ms frames differing in any chunk. In `low_latency` it also finds 7, and
every 10 ms frame has the same speaker decisions as the HF float32 reference (largest probability difference
0.009). The Python Core AI driver, running the same float16 step, differs from HF on 51 frames (0.52%, between
28.3 s and 80.6 s), so Swift and the Python driver agree on 99.48% of frames. The whole gap traces to one frame at
the first speaker-cache compression (after step 54): HF's frame score saturates for a speaker at probability ~1, so
about 100 speaker-0 frames tie to within 1e-3. Feature differences of ~1e-4 between the drivers decide the tie, and
HF's own `_compress` makes the same choice as each driver when given that driver's logits.

**Compare from a WAV, not the mp3.** The two sides decode the mp3 differently: transformers' `load_audio` gives
97.6 s (9761 frames), AVFoundation in the Swift tool 97.7 s (9771). That shift alone changes 2.4% of `offline`'s
decisions in the first chunk, before any speaker cache exists. In the second chunk it decides whether the voice at
36.4-45.4 s is the speaker first heard at 27.8 s (Python: 6 speakers) or a new one (Swift: 7). The turns are the
same; only the labels differ, and that chunk then disagrees on 35% of frames. From the WAV, HF itself finds 7. On
borderline audio like this, expect speaker counts to differ between decoders even when both implementations are
correct.

`diarization` prints `[start - end] Speaker n` per turn and can write RTTM (`--rttm`) or the turns plus
frame-level activity as JSON (`--json`):

```sh
swift run -c release diarization --diarization exports/nemotron-3-diarization_float16 \
    --audio meeting.wav --mode low_latency --rttm meeting.rttm
```

Unit tests: `swift build --target DiarizationTests && xcrun xctest .build/out/Products/Debug/DiarizationTests.xctest`.

## Not covered yet

- **Compression.** Palettization or 8-bit weights are untested; check them with `verify.py`, not a single-step
  PSNR. An app shipping one or two modes can export only those (`--modes`).
- **Energy.** Unmeasured. Measure power with Instruments before relying on a mode for battery life.
- **Accuracy on real benchmarks.** `verify.py` measures agreement with HF, not DER against ground truth.

[^1]: https://huggingface.co/nvidia/Nemotron-3-Diarization, OpenMDW License 1.1.
