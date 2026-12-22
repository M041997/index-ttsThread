# IndexTTS2 with low VRAM

`lean_tts.py` runs IndexTTS2 in about 1.3 GB of VRAM instead of about 14 GB, with matching
quality in the tests below. It uses the original weights (no retraining) and doesn't modify
any upstream code. It is for the IndexTTS-2 model, not 2.5, and needs an NVIDIA GPU.

## Install

    uv sync
    uv tool install "huggingface-hub[cli]"
    hf download IndexTeam/IndexTTS-2 --local-dir=checkpoints

The first run downloads a few more models (about 3 GB) into `checkpoints/hf_cache`.

## Use

    ./tts voice.wav "Text to say." -o out.wav
    ./tts voice.wav "Text." --emo happy=0.6,surprised=0.2
    ./tts voice.wav "Text." --emo-text "playful and teasing"
    ./tts voice.wav "Text." --emo-audio angry_clip.wav --emo-alpha 0.7

`./tts` is a bash launcher; `uv run lean_tts.py` takes the same arguments. From Python:

    from lean_tts import LeanIndexTTS2
    tts = LeanIndexTTS2()
    tts.infer("voice.wav", "Text to say.", "out.wav")

`infer()` takes the same arguments as upstream `IndexTTS2.infer()`, except streaming.
English contractions are spoken as written. Upstream expands some of them ("I'm" to "I am").
Only clone voices you have permission to use.

## Results

RTX 4090, peak VRAM reported by nvidia-smi over 24 short lines and a passage of about 65 s:

| | peak VRAM |
|---|---|
| upstream, fp32 | 14,102 MiB |
| lean, fp16 GPT (`--precision fp16`) | 1,686 MiB |
| lean, int8 GPT (default) | 1,282 MiB, of which about 386 is the CUDA context |

Upstream's own fp16 mode uses less than its fp32 mode, but was not measured here.

| 24 short lines, 3 voices | upstream fp32 | lean int8 |
|---|---|---|
| word error rate (Whisper large-v3-turbo) | 1.54% | 1.54% |
| speaker similarity (CAMPPlus cosine) | 0.849 | 0.848 |

GPT precision against fp32 on the same tokens (steps with the same top choice): fp16 99.6%,
int8 98.8%, bf16 96.7%. 4-bit gave 85.3% and was dropped.

Speed was 0.4 to 1.1 times the audio length once loaded, on a GPU that was also doing other
work. Loading takes about 30 s, and a new voice adds about 10 s of CPU analysis the first time.

## How it works

- **CPU for one-time work.** w2v-bert, the semantic codec, CAMPPlus, the GPT's speaker and
  emotion encoders and the Qwen emotion model run on the CPU in fp32. Results are cached per
  voice in `voice_cache/`. That folder holds data derived from your voice clips, so keep it private.
- **One stage on the GPU at a time.** GPT, then diffusion, then BigVGAN. Weights wait in pinned RAM.
- **int8 GPT.** Weights only, with one scale per output and 64 inputs. Diffusion and vocoder stay fp32.
- **Shared beam history.** Beam search normally keeps a full KV cache per beam. `BeamCache` stores
  the part all beams share once. Output tokens were identical in every test.
- **Smaller peaks.** The two guidance passes run in turn instead of as a batch, and the vocoder
  decodes in overlapping chunks.
