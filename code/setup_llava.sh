#!/usr/bin/env bash
# setup_llava.sh - CPU only: environment p4_llava (copy of p3_vlm + a few packages), code of three public repositories at fixed commits, packages for the
# Bridge replay in the two Phase 4 environments; then adds the VLM / VLA jobs to the running light queue. Nothing existing is changed or deleted.
set -u
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
E=<data_root>/envs; export PIP_CACHE_DIR=<data_root>/cache/pip
[ -x $E/p4_llava/bin/python ] || conda create -y -q -p $E/p4_llava --clone $E/p3_vlm 2>&1 | tail -n 1
$E/p4_llava/bin/python -m pip install -q timm==1.0.12 einops matplotlib sentencepiece accelerate pyyaml termcolor 2>&1 | tail -n 2
for e in p4_vlm48 p4_openvla; do $E/$e/bin/python -m pip install -q av pyarrow sentencepiece 2>&1 | tail -n 2; done
mkdir -p ext
get() { [ -d "ext/$2/.git" ] || git clone -q "https://github.com/$1" "ext/$2"; git -C "ext/$2" checkout -q "$3" && echo "code $2 ok"; }
get dvlab-research/LISA LISA 3cb2d4301f1af4691bd4f3938335ef06e76f155a
get OpenRobotLab/PointLLM PointLLM cb72f4e6ab625ddab92f84931127e12bc326b4be
get DAMO-NLP-SG/VideoLLaMA2 VideoLLaMA2 c0bb03abf6b8a6b9a8dccac006fb4db5d4d9e414
$E/p4_llava/bin/python - <<'PY' || { echo "SETUP_LLAVA: FAILED (send the lines above)"; exit 1; }
import importlib, sys, types
import timm, torch, transformers
sys.path.insert(0, "ext/LISA/model"); importlib.import_module("segment_anything")
transformers.TRANSFORMERS_CACHE = getattr(transformers, "TRANSFORMERS_CACHE", ""); sys.path.insert(0, "ext/VideoLLaMA2/videollama2/model"); importlib.import_module("projector")
for n, p in (("pointllm", ""), ("pointllm.model", "/model"), ("pointllm.model.pointbert", "/model/pointbert")):
    sys.modules[n] = types.ModuleType(n); sys.modules[n].__path__ = ["ext/PointLLM/pointllm" + p]
importlib.import_module("pointllm.model.pointbert.point_encoder")
print("torch", torch.__version__, "transformers", transformers.__version__, "timm", timm.__version__)
PY
for e in p4_vlm48 p4_openvla; do $E/$e/bin/python -c "import av, pyarrow, transformers; print('$e', transformers.__version__)" || { echo "SETUP_LLAVA: FAILED"; exit 1; }; done
cp jobs/wait_light6.txt jobs/p4_light6_vlm.txt
echo "SETUP_LLAVA: OK, $(grep -vc '^#' jobs/p4_light6_vlm.txt) jobs added"
