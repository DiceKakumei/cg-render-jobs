"""Kimodoの動きをKaggleの無料GPU(非公開ジョブ)で作る。python scripts/kimodo_kaggle.py <一覧.json> <空の保存先>
一覧: [{"id":"km_walk","prompt":"A person ...","sec":5,"seed":42}]。改行で区切ると続きの動作(4つまで)。
文章を読む部品は有志の4ビット版(Llama 3ライセンス)。文に個人情報や未公開の内容を書かない。"""
import importlib.util, json, pathlib, sys, tempfile, time

WORKER = r'''
import json, os, subprocess, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # 2枚見えると、LLM2Vecが別プロセスに分けて4ビット版を渡せない
JOBS = json.loads(r"""__JOBS__"""); OUT = "/kaggle/working"; W = "/kaggle/tmp"; os.makedirs(W, exist_ok=True)
sh = lambda *a: subprocess.run(a, check=True)
sh(sys.executable, "-m", "pip", "install", "-q", "cmake>=3.26,<4", "pybind11>=2.13,<3")
os.environ["PATH"] = subprocess.check_output([sys.executable, "-c", "import cmake; print(cmake.CMAKE_BIN_DIR)"], text=True).strip() + ":" + os.environ["PATH"]   # pipのcmakeの入口は、分離された組み立て環境では動かない
os.environ["pybind11_DIR"] = subprocess.check_output([sys.executable, "-m", "pybind11", "--cmakedir"], text=True).strip()   # 付属の2.11.1はPython 3.13とcmake 4より前の版
sh("cmake", "--version"); sh(sys.executable, "-m", "pip", "install", "-v", "--progress-bar", "off", "kimodo @ git+https://github.com/nv-tlabs/kimodo.git@e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954", "transformers==5.1.0", "peft>=0.18", "accelerate", "safetensors", "bitsandbytes>=0.46")
import time, numpy as np, torch
from huggingface_hub import snapshot_download
import transformers.modeling_utils as mu
mu.caching_allocator_warmup = lambda *a, **k: None   # 4ビット版の読み込みで落ちるため(配布元の注意書き)
from kimodo import load_model
from kimodo.exports.motion_io import save_kimodo_npz
from kimodo.model.llm2vec.llm2vec import LLM2Vec
from kimodo.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder
from kimodo.tools import seed_everything
d = snapshot_download("matbee/kimodo-llm2vec-nf4", revision="268b2f7bbbb8361bce76cc3f34d61b5467643a59", local_dir=W + "/enc", allow_patterns=["*.json", "*.safetensors", "*.jinja"])
enc = LLM2VecEncoder.__new__(LLM2VecEncoder); enc.llm_dim = 4096; enc._device = "cuda:0"
enc.model = LLM2Vec.from_pretrained(base_model_name_or_path=d, peft_model_name_or_path=d + "/supervised_adapter", torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
model = load_model("Kimodo-SOMA-RP-v1.2", device="cuda:0", default_family="Kimodo", text_encoder=enc); fps = int(model.fps)
print("GPU", torch.cuda.get_device_name(0), "name", enc.model.model.config._name_or_path, flush=True)
LLAMA = "meta-llama/Meta-Llama-3-8B-Instruct"; log = []
for j in JOBS:
    enc.model.model.config._name_or_path = LLAMA if j.get("header", __HEADER__) else d   # 文の前後に会話の印を付けるかどうか
    t = time.time(); texts = [x.strip() for x in j["prompt"].splitlines() if x.strip()]; seed_everything(int(j.get("seed", 42)))
    o = model(texts, [int(round(float(j["sec"]) * fps))] * len(texts), constraint_lst=[], num_denoising_steps=100, num_samples=1, multi_prompt=True, num_transition_frames=5,
              post_processing=True, return_numpy=True, cfg_type="separated", cfg_weight=[2.0, 2.0])
    save_kimodo_npz(f"{OUT}/{j['id']}.npz", {k: (v[0] if getattr(v, "shape", ()) and v.shape[0] == 1 else v) for k, v in o.items()})
    log.append({**j, "calc": round(time.time() - t, 1)}); print(log[-1], flush=True)
json.dump(log, open(OUT + "/log.json", "w"), indent=1); print("PEAK_GB", torch.cuda.max_memory_allocated() / 1e9)
'''


def main(src, out, header=True):
    s = importlib.util.spec_from_file_location("gen", pathlib.Path.home() / ".claude/skills/動画編集w/画像生成/gen.py"); gen = importlib.util.module_from_spec(s); s.loader.exec_module(gen)
    jobs = json.loads(pathlib.Path(src).read_text("utf-8")); out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    assert not any(out.iterdir()), f"保存先が空でない: {out}"
    assert len({j["id"] for j in jobs}) == len(jobs) and all(j["prompt"].isascii() and 1 <= j["sec"] <= 10 for j in jobs)
    code = WORKER.replace("__JOBS__", json.dumps(jobs)).replace("__HEADER__", str(header)); compile(code, "worker.py", "exec")
    user = next(l.split(": ", 1)[1].strip() for l in gen.kaggle("config", "view").splitlines() if "username: " in l); slug = "km-" + time.strftime("%m%d%H%M%S")
    with tempfile.TemporaryDirectory() as t:
        t = pathlib.Path(t); (t / "worker.py").write_text(code, encoding="utf-8")
        (t / "kernel-metadata.json").write_text(json.dumps(dict(id=f"{user}/{slug}", title=slug, code_file="worker.py", language="python", kernel_type="script", is_private="true", enable_gpu="true",
            enable_internet="true", dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])), encoding="utf-8")
        msg = gen.kaggle("kernels", "push", "-p", str(t), "--accelerator", "NvidiaTeslaT4", "--timeout", "3600")
    if "push error" in msg.lower(): raise SystemExit(msg)
    ref, end = f"{user}/{slug}", time.time() + 5400; print("送信", slug, flush=True)
    while time.time() < end:
        time.sleep(30); st = gen.kaggle("kernels", "status", ref).lower()
        if "complete" in st: break
        if "error" in st or "cancel" in st: raise SystemExit(st + gen.kaggle("kernels", "logs", ref)[-6000:])
    else: raise SystemExit("90分たっても終わらない")
    gen.kaggle("kernels", "output", ref, "-p", str(out)); print(*sorted(p.name for p in out.iterdir()), sep="\n")


if __name__ == "__main__": main(*sys.argv[1:3])
