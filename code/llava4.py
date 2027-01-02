"""llava4.py - public LLaVA-family weights whose own repositories need old library versions, first-pass check (S-infer).

    python p4/llava4.py --model lisa
    # questions: geochat llava3d longva videollama2 videochatgpt spatialrgpt pointllm     locating: lisa glamm shikra robopoint llara
The authors' weights are loaded into the Transformers language model (Llama / Mistral / Qwen2) and CLIP / SigLIP; the projector, prompt format and
special modules follow the authors' repositories (cloned by p4/setup_llava.sh into ext/, fixed commits). Greedy decoding, bfloat16.
Questions: 100 synthetic Sort-of-CLEVR scenes, 200 answers, pass > 0.35 (test of vlminfer4.py). pointllm: 100 coloured solids as point clouds (shape 1 of 3,
colour 1 of 6; chance 0.25). Locating: 100 scenes, "find the <colour> object"; share of answers whose location (box centre, mean point, or mask with
IoU > 0.5) is on the object; reference = the same answers scored against another object of the scene; pass: reference + 0.2.
Pass needs also equal replies for the first 5 questions asked twice.
"""
import argparse
import glob
import importlib
import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from p4common import ROOT, clean_hf, finish, gpu_note, guarded, make_run
from vlminfer import COLORS
from vlminfer4 import evaluate

V1 = "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions. "
H1 = V1.replace("curious user", "curious human").replace("the user's", "the human's")
CL, C3 = "openai/clip-vit-large-patch14", "openai/clip-vit-large-patch14-336"
L2 = ("<<SYS>>\nYou are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any "
      "harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n"
      "If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to "
      "a question, please don't share false information.\n<</SYS>>")
L3 = ("<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful language and vision assistant. You are able to understand the visual content that the user "
      "provides, and assist the user with a variety of tasks using natural language.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n<image>\n{q}<|eot_id|>"
      "<|start_header_id|>assistant<|end_header_id|>\n\n")
USER = V1 + "USER: <image>\n{q} ASSISTANT:"
TP = ("TokenPacker 7B, 144 image tokens (Li et al. 2024): coarse tokens as queries, 2 x 2 regions of four CLIP layers as keys")
LM = ("LLaVA-Mini 8B (Zhang et al. 2025): one image token, image and question mixed in 4 extra layers before the language model")
MODELS = {   # hub id, vision tower, image side, prompt, note
    "geochat": ("MBZUAI/geochat-7B", C3, 504, USER, "GeoChat 7B (Kuckreja et al. 2024), remote-sensing LLaVA-1.5 at 504 pixels"),
    "llava3d": ("ChaimZhu/LLaVA-3D-7B", C3, 336, USER, "LLaVA-3D 7B (Zhu et al. 2024), 2D mode: one image, no depth or camera poses"),
    "longva": ("lmms-lab/LongVA-7B", C3, 336, "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<image>\n{q}<|im_end|>\n"
               "<|im_start|>assistant\n", "LongVA 7B (Zhang et al. 2024), one image as 2 x 2 tiles with 2 x 2 pooling (UniRes)"),
    "videollama2": ("DAMO-NLP-SG/VideoLLaMA2-7B", C3, 336, "[INST] " + L2 + "\n\n<image>\n{q} [/INST]",
                    "VideoLLaMA 2 7B (Cheng et al. 2024), still image repeated over 8 frames, STC connector"),
    "videochatgpt": ("mmaaz60/LLaVA-7B-Lightening-v1-1", CL, 224, "You are Video-ChatGPT, a large vision-language assistant. You are able to understand the video "
                     "content that the user provides, and assist the user with a variety of tasks using natural language.Follow the instructions carefully and explain "
                     "your answers in detail based on the provided video. USER: {q}\n<vid_start><image><vid_end> ASSISTANT:",
                     "Video-ChatGPT 7B (Maaz et al. 2024), still image as a video of 100 equal frames"),
    "spatialrgpt": ("a8cheng/SpatialRGPT-VILA1.5-8B", "vision_tower", 384, L3, "SpatialRGPT-VILA1.5 8B (Cheng et al. 2024), image questions without region or "
                    "depth input"),
    "pointllm": ("RunsenXu/PointLLM_7B_v1.2", None, 0, V1 + "USER: <point_start><image><point_end>\n{q} ASSISTANT:", "PointLLM 7B v1.2 (Xu et al. 2024)"),
    "tokenpacker": ("sunshine-lwt/TokenPacker-7b-144token", C3, 336, USER, TP),
    "llavamini": ("ICTNLP/llava-mini-llama-3.1-8b", C3, 336, None, LM),
    "lisa": ("xinlai/LISA-7B-v1", CL, 224, H1 + "USER: <im_start><image><im_end>\n{q} ASSISTANT:", "LISA 7B v1 (Lai et al. 2024), reasoning segmentation"),
    "glamm": ("MBZUAI/GLaMM-FullScope", C3, 336, H1 + "USER: The <im_start><image><im_end> provides an overview of the picture.\n{q} ASSISTANT:",
              "GLaMM FullScope 7B (Rasheed et al. 2024), pixel grounding"),
    "shikra": ("shikras/shikra-7b-delta-v1", CL, 224, V1 + "USER: Where is {q} in the image <im_start><image><im_end>? answer in [x0,y0,x1,y1] format. ASSISTANT:",
               "Shikra 7B v1 (Chen et al. 2023), published difference weights added to LLaMA 7B"),
    "robopoint": ("wentao-yuan/robopoint-v1-vicuna-v1.5-13b", C3, 336, USER, "RoboPoint 13B (Yuan et al. 2024), last layers kept in main memory"),
    "llara": ("variante/llava-1.5-7b-llara-D-inBC-Aux-B-VIMA-80k", C3, 336, USER, "LLaRA 7B, D-inBC + Aux B (Li et al. 2024), localisation task of its auxiliary data"),
}
ASK = {
    "lisa": "Please segment the {c} object in this image.", "glamm": "Can you please segment the {c} object in this image?", "shikra": "the {c} object",
    "robopoint": "Locate several points on the {c} object. Your answer should be formatted as a list of tuples, i.e. [(x1, y1), (x2, y2), ...], where each tuple "
                 "contains the x and y coordinates of a point satisfying the conditions above. The coordinates should be between 0 and 1, indicating the normalized pixel "
                 "locations of the points in the image.",
    "llara": "Where is <p>{c} object</p> located in the image? Please use the format <b>(x, y), {{w, h}}</b> where x and y represent the center coordinates of the "
             "bounding box, and w and h are the width and height. The coordinates start from the top left corner and are normalized to a scale of 0 to 1.",
}


class AD(dict):
    __getattr__ = dict.__getitem__


def snap(mid):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(mid, ignore_patterns=["*.msgpack", "*.h5", "trainer_state*", "optimizer*", "global_step*", "*.jpg", "*.png", "*.mp4"]))


def tensors(d):
    """all weights of a folder, name -> tensor (memory-mapped)"""
    from safetensors.torch import load_file
    sd = {}
    st = sorted(glob.glob(str(d / "*.safetensors")))
    for f in st or sorted(glob.glob(str(d / "pytorch_model*.bin"))) or sorted(glob.glob(str(d / "*.bin"))):
        sd.update(load_file(f) if st else torch.load(f, map_location="cpu", weights_only=True, mmap=True))
    if not sd:
        raise RuntimeError(f"no weights in {d.name}")
    return sd


def sub(sd, *pre):
    """entries below the first matching prefix, prefix removed"""
    for p in pre:
        o = {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
        if o:
            return o
    return {}


def fill(net, sd, what, optional=()):
    miss, extra = net.load_state_dict(sd, strict=False)
    miss = [k for k in miss if not any(s in k for s in ("rotary_emb", "position_ids", *optional))]
    if miss:
        raise RuntimeError(f"{what}: {len(miss)} weights missing, e.g. {miss[:3]}; not used {extra[:3]}")
    return net.eval()


def language_model(d, sd, dt, dev, offload=False):
    import transformers as T
    c = json.loads((d / "config.json").read_text())
    kind = "mistral" if "istral" in str(c["architectures"]) else "qwen2" if "wen" in str(c["architectures"]) else "llama"
    keep = {k: v for k, v in c.items() if k in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                                                "hidden_act", "max_position_embeddings", "rms_norm_eps", "rope_theta", "rope_scaling", "tie_word_embeddings",
                                                "bos_token_id", "eos_token_id", "sliding_window", "use_sliding_window", "max_window_layers", "attention_bias")}
    keep["vocab_size"] = sd["model.embed_tokens.weight"].shape[0]
    C, M = {"llama": (T.LlamaConfig, T.LlamaForCausalLM), "mistral": (T.MistralConfig, T.MistralForCausalLM), "qwen2": (T.Qwen2Config, T.Qwen2ForCausalLM)}[kind]
    old = torch.get_default_dtype()
    torch.set_default_dtype(dt)
    try:
        from transformers.modeling_utils import no_init_weights
        with no_init_weights():                                                                               # every weight is loaded below: random values are not needed
            m = M(C(**keep, attn_implementation="sdpa"))
    finally:
        torch.set_default_dtype(old)
    if "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    fill(m, {k: v for k, v in sd.items() if k.startswith(("model.layers.", "model.embed_tokens.", "model.norm.", "lm_head."))}, "language model")
    for x in m.modules():                                                                                    # position tables stay in full precision
        if hasattr(x, "original_inv_freq"):
            f, _ = x.rope_init_fn(m.config, "cpu")
            x.inv_freq, x.original_inv_freq = f.float(), f.float()
    m.generation_config.pad_token_id = 0
    if offload:
        from accelerate import dispatch_model, infer_auto_device_map
        return dispatch_model(m, infer_auto_device_map(m, {0: "20GiB", "cpu": "40GiB"}, no_split_module_classes=["LlamaDecoderLayer"]))
    return m.to(dev)


def mlp(sd, act=nn.GELU):
    """projector from its weights: a linear layer or linear layers with activations between them"""
    if "weight" in sd:
        n = nn.Linear(sd["weight"].shape[1], sd["weight"].shape[0])
        return fill(n, sd, "projector")
    ids = sorted({int(k.split(".")[0]) for k in sd})
    ly = []
    for i in range(max(ids) + 1):
        ly.append(nn.Linear(sd[f"{i}.weight"].shape[1], sd[f"{i}.weight"].shape[0]) if i in ids else act())
    return fill(nn.Sequential(*ly), sd, "projector")


class LayerNorm2d(nn.Module):
    """channel normalisation of the SpatialRGPT region extractor"""
    def __init__(self, c):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))

    def forward(self, x):
        x = x - x.mean(1, keepdim=True)
        return self.weight[:, None, None] * x / torch.sqrt(x.pow(2).mean(1, keepdim=True) + 1e-6) + self.bias[:, None, None]


class Packer(nn.Module):
    """TokenPacker: every token of the halved feature map attends to its own 2 x 2 region of the features of four layers"""
    def __init__(self, d=1024, out=4096):
        super().__init__()
        two = lambda: nn.Sequential(nn.Linear(4 * d, d), nn.GELU(), nn.Linear(d, d))                            # noqa: E731
        self.q_proj_1, self.k_proj_1, self.v_proj_1 = nn.Linear(d, d, bias=False), two(), two()
        self.ln_q_1, self.ln_k_1, self.ln_v_1 = (nn.LayerNorm(d, eps=1e-6) for _ in range(3))
        self.clip_attn, self.mlp = nn.MultiheadAttention(d, d // 128, batch_first=True), nn.Sequential(nn.Linear(d, out), nn.GELU(), nn.Linear(out, out))

    def forward(self, x, m):
        """x [1 576 C] second last layer, m [1 576 4C] layers 12, 16, 22, 23"""
        q = F.interpolate(x.float().transpose(1, 2).reshape(1, -1, 24, 24), size=(12, 12), mode="bilinear").flatten(2)[0].T.to(x.dtype)
        cut = lambda v: v.view(12, 2, 12, 2, -1).transpose(1, 2).reshape(144, 4, -1)                            # noqa: E731
        k, v = cut(self.ln_k_1(self.k_proj_1(m))[0]), cut(self.ln_v_1(self.v_proj_1(m))[0])
        return self.mlp(self.clip_attn(self.ln_q_1(self.q_proj_1(q))[:, None], k, v, need_weights=False)[0][:, 0])


class Compressor(nn.Module):
    """LLaVA-Mini: learned queries with cross-attention to the image tokens"""
    def __init__(self, n, d=1024):
        super().__init__()
        self.query, self.pos_embed = nn.Parameter(torch.zeros(n, d)), nn.Parameter(torch.zeros(n, d))
        self.attn, self.ln_q, self.ln_kv = nn.MultiheadAttention(d, 8, batch_first=True), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x):
        n, g = int(len(self.query) ** 0.5), int(x.shape[1] ** 0.5)
        p = F.interpolate(self.pos_embed.float().T.reshape(1, -1, n, n), size=(g, g), mode="bicubic", align_corners=False).flatten(2).transpose(1, 2).to(x.dtype)
        x = self.ln_kv(x)
        return self.attn((self.ln_q(self.query) + self.pos_embed)[None], x + p, x, need_weights=False)[0]


class Model:
    def __init__(self, name, dev):
        import transformers as T
        self.name, self.dev, self.dt = name, dev, torch.bfloat16
        mid, tower, self.side, self.fmt, _ = MODELS[name]
        d = snap(mid)
        ld = d / "llm" if name == "spatialrgpt" else d
        sd = tensors(ld)
        self.tok = T.AutoTokenizer.from_pretrained(ld, use_fast=name in ("longva", "spatialrgpt", "llavamini"))
        if name == "shikra":                                                                                   # target = difference + LLaMA 7B
            base = tensors(snap("huggyllama/llama-7b"))
            for k, v in sd.items():
                if k in base and "inv_freq" not in k:
                    b, v = base[k].float(), v.float().clone()
                    v[tuple(slice(0, n) for n in b.shape)] += b
                    sd[k] = v
        if name == "videochatgpt":
            from huggingface_hub import hf_hub_download
            sd.update(torch.load(hf_hub_download("MBZUAI/Video-ChatGPT-7B", "video_chatgpt-7B.bin"), map_location="cpu", weights_only=True))
            self.tok.add_tokens(["<vid_patch>"], special_tokens=True)
            self.tok.add_tokens(["<vid_start>", "<vid_end>"], special_tokens=True)
            h, n = sd["lm_head.weight"], sd["model.embed_tokens.weight"].shape[0]
            if h.shape[0] < n:                                                                                # output rows of the added tokens: mean, as in the authors' code
                sd["lm_head.weight"] = torch.cat([h, h.float().mean(0, keepdim=True).expand(n - h.shape[0], -1).to(h.dtype)])
        if name == "pointllm":
            self.tok.add_tokens(["<point_patch>"], special_tokens=True)
            self.tok.add_tokens(["<point_start>", "<point_end>"], special_tokens=True)
        self.lm = language_model(ld, sd, self.dt, dev, name == "robopoint")
        n = self.lm.config.vocab_size
        if len(self.tok) > n:
            raise RuntimeError(f"tokenizer has {len(self.tok)} entries, the embedding {n}")
        for t in re.findall(r"<(?:im|vid|point)_\w+>", self.fmt or ""):
            if self.tok.convert_tokens_to_ids(t) in (None, self.tok.unk_token_id):
                raise RuntimeError(f"the tokenizer does not know {t}")
        if name == "pointllm":
            self.points(sd)
            return
        V = T.SiglipVisionModel if name == "spatialrgpt" else T.CLIPVisionModel
        self.vis = V.from_pretrained(d / tower if name == "spatialrgpt" else tower, torch_dtype=self.dt)
        own = sub(sd, "model.vision_tower.vision_tower.")
        self.own = bool(own)
        if own:                                                                                               # tower tuned with the model
            fill(self.vis, own, "vision tower")
        if name == "geochat":
            e = self.vis.vision_model.embeddings
            w = e.position_embedding.weight.data.float()
            g = F.interpolate(w[1:].T.view(1, -1, 24, 24), size=(36, 36), mode="bicubic", align_corners=True).flatten(2)[0].T
            if "vision_model.embeddings.position_embedding.weight" in own and own["vision_model.embeddings.position_embedding.weight"].shape[0] == 1297:
                w = own["vision_model.embeddings.position_embedding.weight"].float()
            else:
                w = torch.cat([w[:1], g])
            e.position_embedding = nn.Embedding(*w.shape).to(self.dt)
            e.position_embedding.weight.data.copy_(w)
            e.image_size, e.num_patches, e.num_positions = 504, 1296, 1297
            e.register_buffer("position_ids", torch.arange(1297)[None], persistent=False)
        self.vis = self.vis.to(dev).eval()
        if name == "videollama2":
            sys.path.insert(0, str(ROOT / "ext/VideoLLaMA2/videollama2/model"))
            import transformers
            if not hasattr(transformers, "TRANSFORMERS_CACHE"):                                                  # only named by the import of the file
                transformers.TRANSFORMERS_CACHE = ""
            P = importlib.import_module("projector")
            self.proj = P.STCConnector(AD(mm_hidden_size=1024, hidden_size=4096))
            fill(self.proj, sub(sd, "model.mm_projector."), "connector")
        elif name == "spatialrgpt":
            w = sub(tensors(d / "mm_projector"), "layers.")
            self.proj = nn.Sequential(nn.LayerNorm(w["1.weight"].shape[0]), nn.Linear(w["2.weight"].shape[1], w["2.weight"].shape[0]), nn.GELU(),
                                      nn.Linear(w["4.weight"].shape[1], w["4.weight"].shape[0]))
            fill(self.proj, {f"{int(k[0]) - 1}{k[1:]}": v for k, v in w.items()}, "projector")
            w = sub(tensors(d / "region_extractor"), "feature_refinement_module.")                              # refines the features of the whole image, too
            c = w["0.weight"].shape[0]
            self.ref = nn.Sequential(nn.ConvTranspose2d(c, c, 2, 2), LayerNorm2d(c), nn.GELU(), nn.ConvTranspose2d(c, c, 2, 2), nn.GELU(), nn.AdaptiveAvgPool2d(27))
            fill(self.ref, w, "feature refinement")
            self.ref = self.ref.to(dev, self.dt)
        elif name == "tokenpacker":
            self.proj = fill(Packer(), sub(sd, "model.mm_projector."), "TokenPacker")
        else:
            self.proj = mlp(sub(sd, "model.mm_projector."))
        if name == "llavamini":
            self.mini(sd)
        self.proj = self.proj.to(dev, self.dt)
        if name in ("lisa", "glamm"):
            sys.path.insert(0, str(ROOT / "ext/LISA/model"))
            sam = importlib.import_module("segment_anything").build_sam_vit_h(None)
            self.sam = fill(sam, sub(sd, "model.visual_model.", "model.grounding_encoder."), "mask model", ("pixel_mean", "pixel_std")).to(dev).float()
            self.fc = mlp(sub(sd, "model.text_hidden_fcs.0."), nn.ReLU).to(dev, self.dt)
            self.seg = self.tok("[SEG]", add_special_tokens=False).input_ids[-1]
        m, s = ((0.5,) * 3, (0.5,) * 3) if name == "spatialrgpt" else ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        self.mean, self.std = (torch.tensor(v).view(1, 3, 1, 1) for v in (m, s))

    def mini(self, sd):
        """compressor and pre-fusion layers of LLaVA-Mini; prompt from the chat template of the checkpoint"""
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer
        w = sub(sd, "model.compressor.")
        self.comp = fill(Compressor(w["query"].shape[0]), w, "compressor").to(self.dev, self.dt)
        n = len({k.split(".")[2] for k in sd if k.startswith("model.prefusion_layers.")})
        self.pre = fill(nn.ModuleList([LlamaDecoderLayer(self.lm.config, i) for i in range(n)]).to(self.dt), sub(sd, "model.prefusion_layers."), "pre-fusion layers").to(self.dev)
        self.fmt = self.tok.apply_chat_template([
            {"role": "system", "content": "You are a helpful language and vision assistant. You are able to understand the visual content that the user provides, and assist the "
             "user with a variety of tasks using natural language."}, {"role": "user", "content": "<image>\n{q}"}], tokenize=False, add_generation_prompt=False)

    def embed_mini(self, im, q):
        """image tokens + compressed token + question through the pre-fusion layers; the language model gets the compressed token and the mixed question"""
        e = self.lm.get_input_embeddings()
        a, b = (self.tok(s).input_ids for s in self.fmt.replace("{q}", q).split("<image>"))
        b = b[1:] if b[0] == self.tok.bos_token_id else b
        h = self.vis(self.pixels(im, 336), output_hidden_states=True).hidden_states[-2][:, 1:]
        g, c = self.proj(h), self.proj(self.comp(h))
        x = torch.cat([g, c, e(torch.tensor(a + b, device=self.dev))[None].to(self.dt)], 1)
        n, k = x.shape[1], g.shape[1]
        pos = torch.arange(n, device=self.dev)[None]
        mask = torch.full((n, n), torch.finfo(self.dt).min, dtype=self.dt, device=self.dev).triu(1)[None, None]
        rope = self.lm.model.rotary_emb(x, pos)
        for y in self.pre:
            x = y(x, attention_mask=mask, position_ids=pos, position_embeddings=rope)[0]
        c, t = x[:, k:k + c.shape[1]], x[:, k + c.shape[1]:]
        head = self.tok("<|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False).input_ids     # the authors let the model write this header
        return torch.cat([t[:, :len(a)], c, t[:, len(a):], e(torch.tensor(head, device=self.dev))[None].to(self.dt)], 1)

    def points(self, sd):
        """PointBERT encoder of the authors' repository, imported without the rest of their package"""
        import yaml
        r = ROOT / "ext/PointLLM/pointllm"
        for n, p in (("pointllm", r), ("pointllm.model", r / "model"), ("pointllm.model.pointbert", r / "model/pointbert")):
            sys.modules[n] = types.ModuleType(n)
            sys.modules[n].__path__ = [str(p)]
        E = importlib.import_module("pointllm.model.pointbert.point_encoder")
        c = AD(yaml.safe_load((r / "model/pointbert/PointTransformer_8192point_2layer.yaml").read_text())["model"])
        c["point_dims"] = 6
        self.vis = fill(E.PointTransformer(c, use_max_pool=False), sub(sd, "model.point_backbone."), "point encoder").to(self.dev).float()
        self.proj = mlp(sub(sd, "model.point_proj.")).to(self.dev, self.dt)

    # ------------------------------------------------------------------------------------ image tokens
    def pixels(self, im, side):
        from PIL import Image
        a = np.asarray(im.convert("RGB").resize((side, side), Image.BICUBIC)).copy()
        return ((torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255 - self.mean) / self.std).to(self.dev, self.dt)

    def visual(self, im):
        n = self.name
        if n == "pointllm":
            return self.proj(self.vis(torch.from_numpy(im)[None].float().to(self.dev)).to(self.dt))[0]
        if n == "longva":
            x = self.pixels(im, 672)
            x = torch.cat([x[:, :, i:i + 336, j:j + 336] for i in (0, 336) for j in (0, 336)])
        else:
            x = self.pixels(im, self.side)
        h = self.vis(x, output_hidden_states=True).hidden_states
        if n == "tokenpacker":
            return self.proj(h[-2][:, 1:], torch.cat([h[i][:, 1:] for i in (12, 16, 22, 23)], -1))
        h = h[-2]
        h = h if n == "spatialrgpt" else h[:, 1:]
        if n == "longva":
            h = self.proj(h)
            return F.avg_pool2d(h.transpose(1, 2).reshape(4, -1, 24, 24).float(), 2).flatten(2).transpose(1, 2).flatten(0, 1).to(self.dt)
        if n == "videollama2":
            return self.proj(h[None].expand(-1, 8, -1, -1).float().to(self.dt))[0]
        if n == "videochatgpt":                                                                                # 100 temporal + 256 spatial tokens
            return self.proj(torch.cat([h.mean(1).expand(100, -1), h[0]]))
        if n == "spatialrgpt":                                                                                 # 27 x 27 -> 28 x 28 -> 14 x 14 with 4 x channels
            k = self.ref(h.transpose(1, 2).reshape(1, -1, 27, 27)).permute(0, 2, 3, 1)
            k = F.pad(k, (0, 0, 0, 1, 0, 1))
            c = k.shape[-1]
            k = k.view(1, 28, 14, c * 2).permute(0, 2, 1, 3).reshape(1, 14, 14, c * 4)
            return self.proj(k.reshape(1, 196, -1))[0]
        return self.proj(h)[0]

    # ------------------------------------------------------------------------------------ generation
    def embed(self, im, q):
        if self.name == "llavamini":
            return self.embed_mini(im, q)
        e, out = self.lm.get_input_embeddings(), []
        for i, s in enumerate(self.fmt.replace("{q}", q).split("<image>")):
            ids = self.tok(s).input_ids if s else []
            if i:
                out.append(self.visual(im))
                if ids and ids[0] == self.tok.bos_token_id:
                    ids = ids[1:]
            if ids:
                w = e.weight.device
                out.append(e(torch.tensor(ids, device=w if w.type != "meta" else self.dev)).to(self.dev, self.dt))
        return torch.cat(out)[None]

    @torch.no_grad()
    def reply(self, im, q, n=16, raw=False):
        x = self.embed(im, q)
        stop = [self.tok.eos_token_id] + [t for t in (self.tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|eot_id|>")) if isinstance(t, int) and
                                          t not in (None, self.tok.unk_token_id)]
        o = self.lm.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=self.dev), max_new_tokens=n, do_sample=False,
                             eos_token_id=stop, pad_token_id=0)[0]
        s = self.tok.decode(o, skip_special_tokens=True).strip()
        return (s, x, o) if raw else s

    @torch.no_grad()
    def mask(self, im, q):
        """reply and mask logits on the image grid (None without a [SEG] token)"""
        s, x, o = self.reply(im, q, 64, True)
        k = torch.where(o == self.seg)[0]
        if not len(k):
            return s, None
        h = torch.cat([x, self.lm.get_input_embeddings()(o[None, :k[0] + 1]).to(self.dt)], 1)
        h = self.lm.model(inputs_embeds=h).last_hidden_state[:, -2]                                             # state that predicts the [SEG] token
        t = self.fc(h).float()
        from PIL import Image
        a = torch.from_numpy(np.asarray(im.convert("RGB").resize((1024, 1024), Image.BILINEAR)).copy()).permute(2, 0, 1)[None].float().to(self.dev)
        a = (a - torch.tensor([123.675, 116.28, 103.53], device=self.dev).view(1, 3, 1, 1)) / torch.tensor([58.395, 57.12, 57.375], device=self.dev).view(1, 3, 1, 1)
        with torch.autocast("cuda", torch.bfloat16):
            f = self.sam.image_encoder(a)
        sp, de = self.sam.prompt_encoder(points=None, boxes=None, masks=None, text_embeds=t[:, None])
        lo, _ = self.sam.mask_decoder(image_embeddings=f.float(), image_pe=self.sam.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp.float(),
                                      dense_prompt_embeddings=de.float(), multimask_output=False)
        return s, F.interpolate(lo.float(), size=im.size[::-1], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()


# ---------------------------------------------------------------------------------------- tests
def objects(n=100, size=336, seed=777):
    """scenes with known geometry: image, colours, centres, shapes, half size"""
    from PIL import Image, ImageDraw
    g, out = np.random.default_rng(seed), []
    r = 28
    for _ in range(n):
        im = Image.new("RGB", (size, size), (255, 255, 255))
        dr, pos = ImageDraw.Draw(im), []
        while len(pos) < 4:
            p = g.uniform(r + 8, size - r - 8, 2)
            if all(np.hypot(*(p - q)) > 2.6 * r for q in pos):
                pos.append(p)
        cs, sh = list(g.permutation(list(COLORS))[:4]), g.choice(["circle", "square"], 4)
        for c, p, s in zip(cs, pos, sh):
            (dr.ellipse if s == "circle" else dr.rectangle)([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=COLORS[c])
        out.append((im, [str(c) for c in cs], pos, sh, r))
    return out


def solids(n=100, seed=777):
    """coloured point clouds (8192 x 6, unit sphere, colours 0..1) with a shape and a colour question"""
    g, out, sh = np.random.default_rng(seed), [], ["sphere", "cube", "cylinder"]
    for _ in range(n):
        s, c = sh[int(g.integers(3))], str(g.choice(list(COLORS)))
        u = g.normal(size=(8192, 3))
        if s == "sphere":
            p = u / np.linalg.norm(u, axis=1, keepdims=True)
        elif s == "cube":
            p = g.uniform(-1, 1, (8192, 3))
            k = g.integers(3, size=8192)
            p[np.arange(8192), k] = np.sign(p[np.arange(8192), k])
        else:
            a, z = g.uniform(0, 2 * np.pi, 8192), g.uniform(-1.4, 1.4, 8192)
            rr = np.ones(8192)
            cap = g.random(8192) < 0.26
            rr[cap], z[cap] = np.sqrt(g.random(cap.sum())), np.sign(z[cap]) * 1.4
            p = np.stack([rr * np.cos(a) * 0.7, z * 0.9, rr * np.sin(a) * 0.7], 1)
        p = p - p.mean(0)
        p /= np.linalg.norm(p, axis=1).max()
        rgb = np.array(COLORS[c]) / 255 if not isinstance(COLORS[c], str) else None
        if rgb is None:
            from PIL import ImageColor
            rgb = np.array(ImageColor.getrgb(COLORS[c])) / 255
        o = [str(k) for k in COLORS]
        out.append((np.concatenate([p, np.tile(rgb, (8192, 1))], 1).astype(np.float32),
                    [("What is the shape of this object? Answer with one word: sphere, cube or cylinder.", sh, s),
                     ("What is the color of this object? Answer with one word from: " + ", ".join(o) + ".", o, c)]))
    return out


def locate(run, m, name, n):
    """share of answers on the asked object / on another object"""
    hit, other, no, iou, last = [], [], 0, [], {}
    first = []
    with open(run.dir / "replies.jsonl", "w") as f:
        for k, (im, cs, pos, sh, r) in enumerate(objects(n)):
            W = im.size[0]
            i, j = k % 4, (k + 1) % 4
            q = ASK[name].format(c=cs[i])
            if name in ("lisa", "glamm"):
                s, a = m.mask(im, q)
                yy, xx = np.mgrid[:W, :W]
                gt = [((xx - p[0]) ** 2 + (yy - p[1]) ** 2 <= r * r) if t == "circle" else (np.abs(xx - p[0]) <= r) & (np.abs(yy - p[1]) <= r) for p, t in zip(pos, sh)]
                v = [0.0, 0.0] if a is None else [float(((a > 0) & gt[t]).sum() / max(1, ((a > 0) | gt[t]).sum())) for t in (i, j)]
                iou.append(v[0])
                ok, no = [x > 0.5 for x in v], no + (a is None)
            else:
                s = m.reply(im, q, 160 if name == "robopoint" else 48)
                c = None
                if name == "shikra":
                    b = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)", s)
                    c = [((float(b[1]) + float(b[3])) / 2, (float(b[2]) + float(b[4])) / 2)] if b else None
                else:
                    c = [(float(x), float(y)) for x, y in re.findall(r"\(\s*([01]?\.\d+|[01])\s*,\s*([01]?\.\d+|[01])\s*\)", s)] or None
                    c = c[:1] if c and name == "llara" else c
                ok = [False, False] if c is None else [float(np.mean([max(abs(x * W - pos[t][0]), abs(y * W - pos[t][1])) <= r for x, y in c])) > 0.5 for t in (i, j)]
                no += c is None
            hit.append(ok[0])
            other.append(ok[1])
            last[k] = s
            f.write(json.dumps({"q": q, "reply": s, "on_object": bool(ok[0]), "on_other": bool(ok[1])}) + "\n")
            if k < 5:
                first.append((im, q, s))
            if k % 10 == 0:
                run.log(k, acc=float(np.mean(hit)))
            if run.out_of_time():
                break
    st = all((m.mask(a, q)[0] if name in ("lisa", "glamm") else m.reply(a, q, 160 if name == "robopoint" else 48)) == s for a, q, s in first)
    ex = f"mean mask IoU {np.mean(iou):.3f}; " if iou else ""
    return st, float(np.mean(hit)), float(np.mean(other)), f"{ex}{len(hit)} scenes, {no} replies without a location"


def check(run, name):
    """share of replies that change with another / a white image, colour-presence questions (chance 0.5), three free descriptions"""
    from PIL import Image

    from vlminfer import scenes
    from vlmtok import presence
    try:
        m = Model(name, torch.device("cuda"))
        sc = scenes(21)
        white = Image.new("RGB", sc[0][0].size, (255, 255, 255))
        rows = [(m.reply(sc[k][0], q[0]), m.reply(sc[k + 1][0], q[0]), m.reply(white, q[0])) for k in range(10) for q in sc[k][1]]
        other, blank = (float(np.mean([r[0] != r[j] for r in rows])) for j in (1, 2))
        free = [m.reply(im, "Describe the image.", 60) for im in (sc[0][0], sc[1][0], white)]
        _, acc, info = evaluate(run, m.reply, data=presence(), names=("present", "absent"))
    finally:
        clean_hf(MODELS[name][0])
    out = {"changed_other_image": other, "changed_white_image": blank, "presence_accuracy": acc, "presence": info, "descriptions": free, "examples": rows[:6]}
    (run.dir / "check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("CHECK", name, json.dumps(out)[:1500], flush=True)
    used = max(other, blank) > 0 or acc > 0.6
    return finish(run, "pass" if used else "fail", "the input reaches the model" if used else "no sign that the input is used", "colour presence accuracy",
                  round(acc, 4), 0.5, json.dumps(out)[:900])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-min", type=float, default=100)
    ap.add_argument("--second", action="store_true", help="corrected loader: own run name <job>2")
    ap.add_argument("--check", action="store_true", help="is the image used? run chk4_<model>, no verdict on the model")
    a = ap.parse_args()
    if a.check:
        run = make_run(f"chk4_{a.model}", "P4_CHECK", "check", 60)
        return guarded(run, "input check", lambda: check(run, a.model))
    run, name = make_run(f"vlm4_{a.model}{'2' if a.second else ''}", "P4_VLM", "S-infer", a.max_min), a.model

    def go():
        try:
            m = Model(name, torch.device("cuda"))
            if name in ASK:
                st, acc, ref, info = locate(run, m, name, a.n)
                need, metric = ref + 0.2, "answers that locate the asked object (synthetic scenes)"
            else:
                ns = ("shape", "colour") if name == "pointllm" else ("shape", "relation")
                st, acc, info = evaluate(run, m.reply, a.n, solids(a.n) if name == "pointllm" else None, ns)
                ref, need = (0.25, 0.35) if name == "pointllm" else (0.35, 0.35)
                metric = "accuracy (200 questions on coloured point clouds)" if name == "pointllm" else "accuracy (synthetic Sort-of-CLEVR, 200 questions)"
        finally:
            for x in (MODELS[name][0], "huggyllama/llama-7b" if name == "shikra" else MODELS[name][0]):
                clean_hf(x)
        ok = st and acc > need
        return finish(run, "pass" if ok else "fail", "repeated replies equal, above the reference" if ok else
                      ("repeated replies differ" if not st else f"not above {need:.2f}"), metric, round(acc, 4), round(ref, 4),
                      f"{MODELS[name][4]}; weights {MODELS[name][0]}; {info}{gpu_note()}" + ("; second run: the first one (0.29) left out the feature refinement "
                      "of the authors' region extractor, an error of this test, not of the model" if a.second and name == "spatialrgpt" else ""))
    guarded(run, MODELS[name][4], go)


if __name__ == "__main__":
    main()
