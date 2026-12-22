"""IndexTTS2 with a minimal VRAM footprint.

Same models and same math as indextts/infer_v2.py, arranged so that only one small
stage is ever on the GPU:

  CPU, fp32, once per voice (cached on disk): w2v-bert, semantic codec, CAMPPlus,
      the GPT's speaker/emotion encoders, and the Qwen text-to-emotion model.
  GPU, one at a time: GPT core -> diffusion (fp32) -> BigVGAN (fp32, chunked).

LeanIndexTTS2.infer() takes the same arguments as IndexTTS2.infer().
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import hashlib
import random
import re
import sys
import time

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from omegaconf import OmegaConf
from torch.nn.utils.weight_norm import WeightNorm
from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertModel
from transformers.cache_utils import DynamicCache
from transformers.pytorch_utils import Conv1D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from indextts.codec.maskgct_codec import build_semantic_codec
from indextts.gpt.model_v2 import UnifiedVoice
import indextts.infer_v2 as upstream
from indextts.infer_v2 import IndexTTS2, QwenEmotion, find_most_similar_cosine
from indextts.s2mel.modules.audio import mel_spectrogram
from indextts.s2mel.modules.bigvgan import bigvgan
from indextts.s2mel.modules.campplus.DTDNN import CAMPPlus
from indextts.s2mel.modules.commons import MyModel, load_checkpoint2
from indextts.utils.checkpoint import load_checkpoint
from indextts.utils.common import fade_out_tail, save_pcm_wav
from indextts.utils.front import TextNormalizer, TextTokenizer
from indextts.utils.model_download import ensure_models_available

SR = 22050
W2V_LAYER = 17  # the only hidden state IndexTTS2 reads


class ContractionNormalizer(TextNormalizer):
    """Keeps English contractions. Upstream turns "I'm" into "I am" and "it's" into "it is".

    Its rules only match a straight apostrophe, and it straightens curly ones at the end,
    so a curly apostrophe carries the contraction through unchanged.
    """

    def normalize(self, text):
        if not self.use_chinese(text):
            text = re.sub(r"(?<=[A-Za-z])'(?=(?:m|re|s)\b)", "\u2019", text, flags=re.IGNORECASE)
        return super().normalize(text)


class QuantConv1D(nn.Module):
    """GPT-2 Conv1D with int8 weights (one scale per output and 64 inputs), expanded per call."""

    GROUP = 64

    def __init__(self, src: Conv1D, dtype: torch.dtype):
        super().__init__()
        w = src.weight.data.float()  # (n_in, n_out)
        self.shape, self.dtype = tuple(w.shape), dtype
        g = w.view(-1, self.GROUP, w.shape[1])
        scale = g.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
        self.register_buffer("q", (g / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer("scale", scale.to(dtype))
        self.register_buffer("bias", src.bias.data.to(dtype))

    def forward(self, x):
        w = self.q.to(self.dtype).mul_(self.scale).view(self.shape)
        return F.linear(x, w.t(), self.bias)


class BeamCache(DynamicCache):
    """KV cache that stores the history all beams share once instead of once per beam.

    Beams fork from a common ancestor and usually differ only in their last tokens. Each
    layer keeps that shared part as a batch-of-1 "trunk" plus a short per-beam "tail";
    the full tensor exists only for the layer that is currently running.
    """

    FLUSH = 32  # move shared tokens to the trunk in blocks of at least this many

    def __init__(self):
        super().__init__()
        self.trunk, self.tail, self.used = [], [], []  # per layer: [k, v], [k, v], tail tokens
        self.origin = None  # (beam, tail position) -> id of the beam row that produced it

    def __len__(self):
        return len(self.trunk)

    def get_seq_length(self, layer_idx=0):
        if len(self.trunk) <= layer_idx:
            return 0
        return self.trunk[layer_idx][0].shape[2] + self.used[layer_idx]

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx == len(self.trunk):  # prompt: identical for every beam
            self.trunk.append([key[:1].clone(), value[:1].clone()])
            self.tail.append([key[:, :, :0].clone(), value[:, :, :0].clone()])
            self.used.append(0)
            self.origin = [[] for _ in range(key.shape[0])]
            return key, value
        start, tail = self.used[layer_idx], self.tail[layer_idx]
        end = self.used[layer_idx] = start + key.shape[2]
        if layer_idx == 0:
            for beam, row in enumerate(self.origin):
                row.extend([beam] * key.shape[2])
        out = []
        for i, new in enumerate((key, value)):
            if tail[i].shape[2] < end:
                b, h, _, d = new.shape
                grown = new.new_empty(b, h, end + 2 * self.FLUSH, d)
                grown[:, :, :start] = tail[i][:, :, :start]
                tail[i] = grown
            tail[i][:, :, start:end] = new
            trunk = self.trunk[layer_idx][i].expand(new.shape[0], -1, -1, -1)
            out.append(torch.cat((trunk, tail[i][:, :, :end]), 2))
        return tuple(out)

    def reorder_cache(self, beam_idx):
        idx = beam_idx.tolist()
        if idx != list(range(len(idx))):
            self.origin = [list(self.origin[i]) for i in idx]
            for tail, used in zip(self.tail, self.used):
                for t in tail:
                    t[:, :, :used] = t[:, :, :used].index_select(0, beam_idx)
        shared = 0
        for column in zip(*self.origin):
            if len(set(column)) > 1:
                break
            shared += 1
        if shared < self.FLUSH:
            return
        self.origin = [row[shared:] for row in self.origin]
        for n, (trunk, tail) in enumerate(zip(self.trunk, self.tail)):
            used, self.used[n] = self.used[n], self.used[n] - shared
            for i in (0, 1):
                trunk[i] = torch.cat((trunk[i], tail[i][:1, :, :shared]), 2)
                tail[i][:, :, :used - shared] = tail[i][:, :, shared:used].clone()


class Stage:
    """Modules whose weights live in pinned RAM and visit the GPU only when used."""

    def __init__(self, device, *modules):
        self.device = device
        self.tensors = []
        seen = set()
        for m in modules:
            m.eval().requires_grad_(False)
            for t in list(m.parameters()) + list(m.buffers()):
                if id(t) not in seen:
                    seen.add(id(t))
                    host = t.data.contiguous().pin_memory()
                    t.data = host
                    self.tensors.append((t, host))

    def __enter__(self):
        for t, host in self.tensors:
            t.data = host.to(self.device, non_blocking=True)
        torch.cuda.synchronize(self.device)

    def __exit__(self, *exc):
        for t, host in self.tensors:
            t.data = host
        torch.cuda.empty_cache()


class LeanIndexTTS2:
    def __init__(self, model_dir=os.path.join(HERE, "checkpoints"), device="cuda:0",
                 gpt_precision="int8", voice_cache=os.path.join(HERE, "voice_cache")):
        assert gpt_precision in ("fp32", "fp16", "bf16", "int8")
        self.device, self.model_dir, self.voice_cache = device, model_dir, voice_cache
        self.precision = gpt_precision
        self.cfg = OmegaConf.load(os.path.join(model_dir, "config.yaml"))
        self.stop_mel_token = self.cfg.gpt.stop_mel_token
        self.aux = ensure_models_available(model_dir)
        self._encoders = self._qwen = self._codec = None
        self._mem_cache = {}
        self.stats = {}

        self._load_gpt()
        self._load_s2mel()
        self._load_vocoder()

        self.normalizer = ContractionNormalizer(enable_glossary=True)
        self.normalizer.load()
        self.tokenizer = TextTokenizer(os.path.join(model_dir, self.cfg.dataset["bpe_model"]), self.normalizer)
        glossary = os.path.join(model_dir, "glossary.yaml")
        if os.path.exists(glossary):
            self.normalizer.load_glossary_from_yaml(glossary)

        self.emo_num = list(self.cfg.emo_num)
        load = lambda p: torch.load(os.path.join(model_dir, p.strip()), map_location="cpu")
        self.emo_matrix = torch.split(load(self.cfg.emo_matrix), self.emo_num)
        self.spk_matrix = torch.split(load(self.cfg.spk_matrix), self.emo_num)

    # ---- loading -------------------------------------------------------------------

    def _load_gpt(self):
        gpt = UnifiedVoice(**self.cfg.gpt)
        load_checkpoint(gpt, os.path.join(self.model_dir, self.cfg.gpt_checkpoint))
        gpt.eval().requires_grad_(False)
        gpt.post_init_gpt2_config(kv_cache=True)
        gpt.inference_model._supports_cache_class = True  # lets generate() accept BeamCache
        core = gpt.gpt
        for block in core.h:
            # n_positions^2 causal mask per layer, unused by the SDPA path
            block.attn.bias = torch.ones(1, 1, 1, 1, dtype=torch.bool)
        self.gpt_dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}.get(self.precision, torch.float16)
        if self.precision == "int8":
            for block in core.h:
                for parent, name in ((block.attn, "c_attn"), (block.attn, "c_proj"),
                                     (block.mlp, "c_fc"), (block.mlp, "c_proj")):
                    setattr(parent, name, QuantConv1D(getattr(parent, name), self.gpt_dtype))
        zero = torch.zeros((), dtype=self.gpt_dtype)
        core.wpe = lambda position_ids: zero  # upstream adds fp32 zeros here, which would upcast everything
        gpu_parts = [core, gpt.mel_embedding, gpt.mel_pos_embedding, gpt.final_norm, gpt.mel_head]
        for m in gpu_parts:
            for t in list(m.parameters()) + list(m.buffers()):
                if t.is_floating_point():
                    t.data = t.data.to(self.gpt_dtype)
        self.gpt = gpt
        self.gpt_stage = Stage(self.device, *gpu_parts)

    def _load_s2mel(self):
        s2mel = MyModel(self.cfg.s2mel, use_gpt_latent=True)
        s2mel, *_ = load_checkpoint2(s2mel, None, os.path.join(self.model_dir, self.cfg.s2mel_checkpoint))
        dit = s2mel.models["cfm"].estimator
        dit.setup_caches(max_batch_size=1, max_seq_length=8)  # rope table; causal mask is unused here
        for layer in dit.transformer.layers:
            # inference is one unpadded sequence, so the all-True mask is the same as no mask
            attn, fwd = layer.attention, layer.attention.forward
            attn.forward = lambda x, freqs, mask, *a, _f=fwd, **k: _f(x, freqs, None, *a, **k)
        dit.transformer.freqs_cis = nn.Parameter(dit.transformer.freqs_cis, requires_grad=False)
        for m in s2mel.modules():
            # bake weight norm in: its hooks rebuild the weights on every call and leave them on the GPU
            for hook in list(m._forward_pre_hooks.values()):
                if isinstance(hook, WeightNorm):
                    nn.utils.remove_weight_norm(m, hook.name)
        self.s2mel = s2mel.eval()
        self.s2mel_stage = Stage(self.device, self.s2mel)

    def _load_vocoder(self):
        self.vocoder = bigvgan.BigVGAN.from_pretrained(self.aux["bigvgan"], use_cuda_kernel=False)
        self.vocoder.remove_weight_norm()
        self.vocoder_stage = Stage(self.device, self.vocoder)

    @property
    def encoders(self):
        if self._encoders is None:
            d = self.aux["w2v_bert"]
            w2v = Wav2Vec2BertModel.from_pretrained(d, local_files_only=True).eval()
            w2v.encoder.layers = w2v.encoder.layers[:W2V_LAYER]
            stat = torch.load(os.path.join(self.model_dir, self.cfg.w2v_stat), map_location="cpu")
            camp = CAMPPlus(feat_dim=80, embedding_size=192)
            camp.load_state_dict(torch.load(self.aux["campplus"], map_location="cpu"))
            self._encoders = dict(
                fe=SeamlessM4TFeatureExtractor.from_pretrained(d, local_files_only=True),
                w2v=w2v, mean=stat["mean"], std=torch.sqrt(stat["var"]), camp=camp.eval())
        return self._encoders

    @property
    def codec(self):
        if self._codec is None:
            self._codec = build_semantic_codec(self.cfg.semantic_codec)
            safetensors.torch.load_model(self._codec, self.aux["semantic_codec"])
        return self._codec

    # ---- voice analysis (CPU, fp32) --------------------------------------------------

    def _embed(self, audio_16k):
        e = self.encoders
        x = e["fe"](audio_16k, sampling_rate=16000, return_tensors="pt")
        out = e["w2v"](input_features=x["input_features"], attention_mask=x["attention_mask"],
                       output_hidden_states=True)
        return (out.hidden_states[W2V_LAYER] - e["mean"]) / e["std"]

    def _emovec(self, emb):
        return self.gpt.get_emovec(emb, torch.tensor([emb.shape[-1]]))

    def _cached(self, kind, path, compute):
        with open(path, "rb") as f:
            key = f"{kind}_{hashlib.sha256(f.read()).hexdigest()[:24]}"
        if key not in self._mem_cache:
            file = os.path.join(self.voice_cache, key + ".pt")
            if os.path.exists(file):
                self._mem_cache[key] = torch.load(file, map_location="cpu", weights_only=True)
            else:
                self._mem_cache[key] = compute()
                os.makedirs(self.voice_cache, exist_ok=True)
                torch.save(self._mem_cache[key], file)
        return self._mem_cache[key]

    def voice(self, path):
        def compute():
            audio, sr = IndexTTS2._load_and_cut_audio(self, path, 15)
            a22 = torchaudio.transforms.Resample(sr, 22050)(audio)
            a16 = torchaudio.transforms.Resample(sr, 16000)(audio)
            emb = self._embed(a16)
            _, s_ref = self.codec.quantize(emb)
            p = self.cfg.s2mel["preprocess_params"]
            sp = p["spect_params"]
            mel = mel_spectrogram(
                a22.float(), n_fft=sp["n_fft"], win_size=sp["win_length"], hop_size=sp["hop_length"],
                num_mels=sp["n_mels"], sampling_rate=p["sr"], fmin=sp.get("fmin", 0),
                fmax=None if sp.get("fmax", "None") == "None" else 8000, center=False)
            feat = torchaudio.compliance.kaldi.fbank(a16, num_mel_bins=80, dither=0, sample_frequency=16000)
            style = self.encoders["camp"]((feat - feat.mean(0, keepdim=True)).unsqueeze(0))
            prompt = self.s2mel.models["length_regulator"](
                s_ref, ylens=torch.LongTensor([mel.size(2)]), n_quantizers=3, f0=None)[0]
            n = torch.tensor([emb.shape[-1]])
            return dict(mel=mel, style=style, prompt=prompt, base_emo=self._emovec(emb),
                        cond=self.gpt.get_conditioning(emb.transpose(1, 2), n))
        return self._cached("voice", path, compute)

    def emotion(self, path):
        def compute():
            audio, _ = IndexTTS2._load_and_cut_audio(self, path, 15, sr=16000)
            return dict(emo=self._emovec(self._embed(audio)))
        return self._cached("emo", path, compute)["emo"]

    def text_to_emotion(self, text):
        if self._qwen is None:
            auto = upstream.AutoModelForCausalLM

            class OnCPU:  # upstream hardcodes device_map="auto", which would pick the GPU
                @staticmethod
                def from_pretrained(path, **_):
                    return auto.from_pretrained(path, torch_dtype=torch.float32, device_map="cpu")

            upstream.AutoModelForCausalLM = OnCPU
            try:
                self._qwen = QwenEmotion(os.path.join(self.model_dir, self.cfg.qwen_emo_path))
            finally:
                upstream.AutoModelForCausalLM = auto
        return list(self._qwen.inference(text).values())

    normalize_emo_vec = IndexTTS2.normalize_emo_vec

    # ---- GPU stages ------------------------------------------------------------------

    def _gpt_inputs(self, cond, emovec, text_ids):
        """Conditioning + text embeddings, built on the CPU in fp32."""
        g = self.gpt
        speed = g.speed_emb(torch.tensor([1, 0])).unsqueeze(0)
        ids = F.pad(F.pad(text_ids, (1, 0), value=g.start_text_token), (0, 1), value=g.stop_text_token)
        text = g.text_embedding(ids) + g.text_pos_embedding(ids)
        return torch.cat((cond + emovec.unsqueeze(1), speed, text), 1).to(self.device, self.gpt_dtype)

    def _generate_codes(self, prefix, max_mel_tokens, **kw):
        g = self.gpt
        n = prefix.shape[1] + 1
        ids = torch.ones(1, n, dtype=torch.long, device=self.device)
        ids[:, -1] = g.start_mel_token
        g.inference_model.store_mel_emb(prefix)
        out = g.inference_model.generate(
            ids, bos_token_id=g.start_mel_token, pad_token_id=g.stop_mel_token, eos_token_id=g.stop_mel_token,
            attention_mask=torch.ones_like(ids), max_length=n + max_mel_tokens,
            past_key_values=BeamCache(), **kw)[:, n:]
        g.inference_model.cached_mel_emb = None
        stop = (out[0] == self.stop_mel_token).nonzero()
        if not len(stop):
            print(f">> WARNING: hit max_mel_tokens ({max_mel_tokens}); the segment may be cut off")
        return out[:, :stop[0].item()] if len(stop) else out

    def _gpt_hidden(self, prefix, codes):
        """Teacher-forced pass; positions line up with start_mel + codes + stop."""
        g = self.gpt
        mel = F.pad(F.pad(codes, (1, 0), value=g.start_mel_token), (0, 1), value=g.stop_mel_token)
        emb = torch.cat((prefix, g.mel_embedding(mel) + g.mel_pos_embedding(mel)), 1)
        h = g.gpt(inputs_embeds=emb, return_dict=True, use_cache=False).last_hidden_state
        return g.final_norm(h[:, prefix.shape[1]:])

    def _diffuse(self, voice, codes, latent, steps=25, cfg_rate=0.7):
        d, m = self.device, self.s2mel.models
        s = self.codec.quantizer.vq2emb(codes.cpu().unsqueeze(1)).transpose(1, 2).to(d) + m["gpt_layer"](latent.to(d).float())
        target = (torch.LongTensor([codes.shape[1]]) * 1.72).long().to(d)
        cond = m["length_regulator"](s, ylens=target, n_quantizers=3, f0=None)[0]
        mu = torch.cat((voice["prompt"].to(d), cond), 1)
        prompt, style = voice["mel"].to(d), voice["style"].to(d)
        lens, plen = torch.LongTensor([mu.size(1)]).to(d), prompt.size(-1)
        x = torch.randn([1, 80, mu.size(1)], device=d)
        prompt_x = torch.zeros_like(x)
        prompt_x[..., :plen] = prompt
        x[..., :plen] = 0
        zero_p, zero_s, zero_mu = map(torch.zeros_like, (prompt_x, style, mu))
        est, dt, t = m["cfm"].estimator, 1.0 / steps, torch.zeros(1, device=d)
        for _ in range(steps):
            # upstream runs these two as one batch of 2
            v = est(x, prompt_x, lens, t, style, mu)
            u = est(x, zero_p, lens, t, zero_s, zero_mu)
            x = x + dt * ((1.0 + cfg_rate) * v - cfg_rate * u)
            x[..., :plen] = 0
            t = t + dt
        return x[..., plen:]

    def _vocode(self, mel, chunk=64, overlap=48, hop=256):
        out, n = [], mel.shape[-1]
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            lo, hi = max(0, a - overlap), min(n, b + overlap)
            wav = self.vocoder(mel[..., lo:hi].float())
            out.append(wav[..., (a - lo) * hop:(b - lo) * hop].cpu())
        return torch.cat(out, -1).view(1, -1)

    # ---- public API ------------------------------------------------------------------

    @torch.inference_mode()
    def infer(self, spk_audio_prompt, text, output_path=None, emo_audio_prompt=None, emo_alpha=1.0,
              emo_vector=None, use_emo_text=False, emo_text=None, use_random=False, interval_silence=200,
              verbose=False, max_text_tokens_per_segment=120, seed=None, **gen):
        t0 = time.perf_counter()
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        if use_emo_text:
            emo_vector = self.text_to_emotion(emo_text or text)
            print(f">> emotion from text: {[round(v, 3) for v in emo_vector]}")
        if emo_vector is not None:
            emo_audio_prompt = None
            a = max(0.0, min(1.0, emo_alpha))
            if a != 1.0:
                emo_vector = [int(x * a * 10000) / 10000 for x in emo_vector]
        if emo_audio_prompt is None:
            emo_audio_prompt, emo_alpha = spk_audio_prompt, 1.0

        voice = self.voice(spk_audio_prompt)
        emovec = voice["base_emo"] + emo_alpha * (self.emotion(emo_audio_prompt) - voice["base_emo"])
        if emo_vector is not None:
            w = torch.tensor(emo_vector, dtype=torch.float32)
            idx = [random.randint(0, n - 1) for n in self.emo_num] if use_random else \
                  [find_most_similar_cosine(voice["style"], m) for m in self.spk_matrix]
            mat = torch.stack([m[i] for i, m in zip(idx, self.emo_matrix)])
            emovec = (w.unsqueeze(1) * mat).sum(0, keepdim=True) + (1 - w.sum()) * emovec

        opts = dict(do_sample=True, top_p=0.8, top_k=30, temperature=0.8, length_penalty=0.0,
                    num_beams=3, repetition_penalty=10.0)
        max_mel = gen.pop("max_mel_tokens", 1500)
        opts.update(gen)
        segments = self.tokenizer.split_segments(self.tokenizer.tokenize(text), max_text_tokens_per_segment)
        ids = [torch.tensor([self.tokenizer.convert_tokens_to_ids(s)]) for s in segments]
        t1 = time.perf_counter()

        done = []
        with self.gpt_stage:
            for i in ids:
                prefix = self._gpt_inputs(voice["cond"], emovec, i)
                codes = self._generate_codes(prefix, max_mel, **opts)
                torch.cuda.empty_cache()
                done.append((codes.cpu(), self._gpt_hidden(prefix, codes)[:, :-2].float().cpu()))
                del prefix, codes
        t2 = time.perf_counter()
        with self.s2mel_stage:
            mels = [self._diffuse(voice, c, h) for c, h in done]
        t3 = time.perf_counter()
        with self.vocoder_stage:
            wavs = [torch.clamp(32767 * self._vocode(m), -32767.0, 32767.0) for m in mels]
        del mels
        torch.cuda.empty_cache()
        t4 = time.perf_counter()

        gap = torch.zeros(1, int(SR * interval_silence / 1000))
        wav = torch.cat([x for w in wavs for x in (w, gap)][:-1], 1)
        wav = fade_out_tail(wav, SR)
        secs = wav.shape[-1] / SR
        self.stats = dict(voice=t1 - t0, gpt=t2 - t1, s2mel=t3 - t2, vocoder=t4 - t3, total=t4 - t0,
                          audio=secs, rtf=(t4 - t0) / secs, tokens=sum(c.shape[1] for c, _ in done))
        if verbose:
            print(">>", {k: round(v, 3) for k, v in self.stats.items()})
        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            save_pcm_wav(output_path, wav, SR)
            return output_path
        return SR, wav.type(torch.int16).numpy().T


EMOTIONS = ["happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm"]


def main():
    p = argparse.ArgumentParser(description="IndexTTS2 voice cloning, low VRAM")
    p.add_argument("voice", help="reference clip of the voice (first 15 s are used)")
    p.add_argument("text")
    p.add_argument("-o", "--out", default="outputs/lean.wav")
    p.add_argument("--emo-audio", help="clip whose emotion to copy")
    p.add_argument("--emo-text", help="describe the emotion in words")
    p.add_argument("--emo", help="e.g. happy=0.6,surprised=0.2 (" + ", ".join(EMOTIONS) + ")")
    p.add_argument("--emo-alpha", type=float, default=1.0)
    p.add_argument("--precision", default="int8", choices=["fp32", "fp16", "bf16", "int8"])
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    vec = None
    if a.emo:
        picked = dict(kv.split("=") for kv in a.emo.split(","))
        if set(picked) - set(EMOTIONS):
            p.error(f"unknown emotion: {', '.join(set(picked) - set(EMOTIONS))}")
        vec = [float(picked.get(e, 0)) for e in EMOTIONS]
    tts = LeanIndexTTS2(gpt_precision=a.precision)
    if vec:
        vec = tts.normalize_emo_vec(vec)
    print(tts.infer(a.voice, a.text, a.out, emo_audio_prompt=a.emo_audio, emo_alpha=a.emo_alpha, emo_vector=vec,
                    use_emo_text=bool(a.emo_text), emo_text=a.emo_text, seed=a.seed, verbose=True))
    print(f">> peak VRAM allocated by the model: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
