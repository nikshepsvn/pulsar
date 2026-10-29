"""The LGM tests that need a GPU, on Modal. Each job gets the cheapest GPU that does it well.

  opinions   Qwen3.5-4B / 9B, prompt vs LoRA fine-tune on real country answers, then int8   H100
  pickapic   SigLIP 2 (so400m) embeddings of Pick-a-Pic image pairs, one shard per container  L4
  prism      Qwen3-Embedding-4B embeddings of PRISM replies (1024-d, MRL-truncated)         L40S
  int8       Pulsar's noise-masked int8 GEMM overhead at Qwen3.5-9B layer shapes             H100

Run: modal run modal_app.py::<job>   (results land in results/ and in $LGM_DATA)
"""
import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).parent
app = modal.App("lgm-tests")
cache = modal.Volume.from_name("lgm-hf-cache", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "transformers==5.21.0", "peft", "accelerate", "sentence-transformers",
                 "pandas", "pyarrow", "numpy", "scikit-learn", "pillow", "huggingface_hub", "flash-linear-attention")
    .pip_install("unsloth")
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("common", "t6_global_opinions", "t10_general", "t12_frontier", "t15_scale", "t22_opinionqa", "t29_probe")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "rows.jsonl"),
                    "/root/general_rows.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "rows_v2.jsonl"),
                    "/root/general_rows_v2.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "norms990_locale.jsonl"),
                    "/root/norms990_locale.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "rows_v3.jsonl"),
                    "/root/general_rows_v3.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "opinionqa" / "rooms.jsonl"),
                    "/root/opinionqa_rooms.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "people_train.jsonl"),
                    "/root/people_train.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "people_sim.jsonl"),
                    "/root/people_sim.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "people_hist_train.jsonl"),
                    "/root/people_hist_train.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "people_hist_sim.jsonl"),
                    "/root/people_hist_sim.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "rows_v4.jsonl"),
                    "/root/general_rows_v4.jsonl")
    .add_local_file(str(Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data")) / "general" / "rows_v4_test.jsonl"),
                    "/root/general_rows_v4_test.jsonl")
)
LOCAL_DATA = Path(os.environ.get("LGM_DATA", "/private/tmp/claude-501/-Users-nikshepsvn/15c34de1-8f6e-4c5c-92d1-bb7b06a5a370/scratchpad/data"))


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=3 * 3600)
def opinions(model: str, train_n: int, test_n: int) -> dict:
    import urllib.request
    os.environ.update({"LGM_DATA": "/tmp/data", "LGM_MODEL": model, "LGM_BF16": "1", "LGM_TRAIN_N": str(train_n),
                       "LGM_TEST_N": str(test_n), "LGM_BATCH": "8"})
    Path("/tmp/data/goqa").mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://huggingface.co/datasets/Anthropic/llm_global_opinions/resolve/main/data/global_opinions.csv",
                               "/tmp/data/goqa/global_opinions.csv")
    import importlib
    import common
    import t6_global_opinions
    importlib.reload(common)
    t6 = importlib.reload(t6_global_opinions)
    result = t6.run()
    cache.commit()
    return result


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=2 * 3600)
def general_job(mode: str) -> dict:
    """Test 10: one run of prompted / specialist / transfer / general on Qwen3.5-4B."""
    os.environ.update({"LGM_MODEL": "Qwen/Qwen3.5-4B", "LGM_BF16": "1", "LGM_TRAIN_N": "8000", "LGM_BATCH": "8"})
    import importlib
    import t6_global_opinions
    import t10_general
    importlib.reload(t6_global_opinions)
    result = {"mode": mode, "scores": importlib.reload(t10_general).run(mode, "/root/general_rows.jsonl")}
    cache.commit()
    return result


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=2 * 3600)
def frontier_job(model_name: str) -> dict:
    """Test 12: a 27B model, prompted only, on test 10's held-out questions."""
    os.environ.update({"LGM_BF16": "1"})
    import importlib
    import t6_global_opinions
    import t10_general
    import t12_frontier
    for m in (t6_global_opinions, t10_general):
        importlib.reload(m)
    result = {"model": model_name, "scores": importlib.reload(t12_frontier).run(model_name, "/root/general_rows.jsonl")}
    cache.commit()
    return result


def _scale(model_name: str, batch: int, smoke: bool = False, tag: str = "v2", env: dict | None = None) -> dict:
    os.environ.update({"LGM_MODEL": model_name, "LGM_BF16": "1", "LGM_BATCH": str(batch), **(env or {})})
    if smoke:
        os.environ["LGM_SMOKE"] = "1"
    import importlib
    import t6_global_opinions
    import t10_general
    import t15_scale
    for m in (t6_global_opinions, t10_general):
        importlib.reload(m)
    save_dir = f"/cache/adapters/{model_name.split('/')[-1].lower()}-{tag}{'-smoke' if smoke else ''}"
    os.makedirs(save_dir, exist_ok=True)
    v3 = "/root/general_rows_v3.jsonl" if os.environ.get("LGM_SCORE_V3") else None
    result = importlib.reload(t15_scale).run("/root/general_rows.jsonl", "/root/general_rows_v2.jsonl", save_dir, cache.commit,
                                             "/root/norms990_locale.jsonl", v3)
    cache.commit()
    return result


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=4 * 3600)
def scale_small(model_name: str, smoke: bool = False) -> dict:
    """Test 15 on a small model (fits an H100)."""
    return _scale(model_name, 8, smoke)


@app.function(image=image, gpu="H200", volumes={"/cache": cache}, timeout=6 * 3600)
def scale_large(model_name: str, smoke: bool = False) -> dict:
    """Test 15 on a 27B model: an H200 for its 141 GB."""
    return _scale(model_name, 4, smoke)


@app.function(image=image, gpu="L4", volumes={"/cache": cache}, timeout=3600, max_containers=40)
def pickapic_shard(name: str) -> dict:
    import io
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    path = hf_hub_download("pickapic-anonymous/pickapic_v1", f"data/{name}", repo_type="dataset", cache_dir="/tmp/hf")
    t = pq.read_table(path, columns=["user_id", "jpg_0", "jpg_1", "label_0", "label_1", "has_label"]).to_pandas()
    t = t[t.has_label & (t.label_0 != t.label_1)]
    model = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384", dtype=torch.float16).cuda().eval()
    proc = AutoProcessor.from_pretrained("google/siglip2-so400m-patch14-384")

    def embed(col) -> np.ndarray:
        out = []
        for i in range(0, len(t), 64):
            imgs = [Image.open(io.BytesIO(b["bytes"] if isinstance(b, dict) else b)).convert("RGB") for b in t[col].iloc[i:i + 64]]
            with torch.no_grad():
                f = model.get_image_features(**proc(images=imgs, return_tensors="pt").to("cuda"))
            f = getattr(f, "pooler_output", f)
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float16))
        return np.concatenate(out)

    return {"name": name, "user": t.user_id.to_numpy(), "y": (t.label_0 > t.label_1).to_numpy(),
            "e0": embed("jpg_0"), "e1": embed("jpg_1")}


@app.function(image=image, gpu="L40S", volumes={"/cache": cache}, timeout=3600)
def prism_embed() -> bytes:
    import io
    import numpy as np
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer
    path = hf_hub_download("HannahRoseKirk/prism-alignment", "utterances.jsonl", repo_type="dataset", cache_dir="/tmp/hf")
    utt = pd.read_json(path, lines=True)
    model = SentenceTransformer("Qwen/Qwen3-Embedding-4B", device="cuda", truncate_dim=1024,
                                model_kwargs={"dtype": "bfloat16"})
    texts = (utt.user_prompt.str[:300] + "\n\n" + utt.model_response.str[:1200]).tolist()
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float16)
    buf = io.BytesIO()
    np.save(buf, emb)
    cache.commit()
    return buf.getvalue()


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=1800)
def int8_overhead() -> dict:
    """Time a plain int8 GEMM against Pulsar-style low-rank noise masking at real LGM shapes.

    Miner computes (A + Ea)(B + Eb) with rank-r noise Ea = Ua Va, Eb = Ub Vb, then removes it:
    C = (A+Ea)(B+Eb) - Ea(B+Eb) - A Eb, using the low-rank factors. Proxy only: it leaves out
    tile hashing, tickets and Construction T's extra layers.
    """
    import torch
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained("Qwen/Qwen3.5-9B")
    text = getattr(cfg, "text_config", cfg)
    h, inter = text.hidden_size, text.intermediate_size

    def bench(fn, reps=50) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / reps

    rint = lambda *s: torch.randint(-64, 64, s, dtype=torch.int8, device="cuda")
    out = {"hidden": h, "intermediate": inter, "gpu": torch.cuda.get_device_name(), "shapes": {}}
    for tokens in (512, 4096):
        for name, (k, n) in {"attn_q (h x h)": (h, h), "mlp_up (h x i)": (h, inter), "mlp_down (i x h)": (inter, h)}.items():
            a, b = rint(tokens, k), rint(k, n)
            base = bench(lambda: torch._int_mm(a, b))
            row = {"plain_ms": round(base, 4)}
            for r in (32, 64, 128, 288):
                ua, va, ub, vb = rint(tokens, r), rint(r, k), rint(k, r), rint(r, n)

                def masked():
                    an = a + torch._int_mm(ua, va).clamp(-64, 63).to(torch.int8)
                    bn = b + torch._int_mm(ub, vb).clamp(-64, 63).to(torch.int8)
                    c = torch._int_mm(an, bn)
                    c -= torch._int_mm(ua, torch._int_mm(va, bn).clamp(-127, 127).to(torch.int8))
                    c -= torch._int_mm(torch._int_mm(a, ub).clamp(-127, 127).to(torch.int8), vb)
                    return c
                row[f"r={r}_overhead_pct"] = round(100 * (bench(masked) / base - 1), 1)
            out["shapes"][f"{tokens} tokens · {name}"] = row
    return out


def save_result(name: str, payload: dict) -> None:
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{name}.json").write_text(json.dumps(payload, indent=2, default=float))
    print("saved", name)


@app.local_entrypoint()
def smoke() -> None:
    """Cheap first check: the 4B model loads, prompts and trains on a few rows."""
    print(opinions.remote("Qwen/Qwen3.5-4B", 64, 64))


@app.local_entrypoint()
def run_opinions(model: str = "Qwen/Qwen3.5-9B") -> None:
    save_result(f"t6_global_opinions_{model.split('-')[-1].lower()}", opinions.remote(model, 6000, 2000))


@app.local_entrypoint()
def run_general() -> None:
    modes = ["prompted"] + [f"{k}:{s}" for k in ("specialist", "transfer") for s in ("opinions", "norms", "taste")] + ["general"]
    done = {}
    for r in general_job.map(modes, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("run failed:", r)
            continue
        done[r["mode"]] = r["scores"]
        save_result("t10_general", done)
        print(r["mode"], r["scores"], flush=True)


@app.local_entrypoint()
def run_frontier(models: str = "Qwen/Qwen3.6-27B,Qwen/Qwen3.8-27B", out: str = "t12_frontier") -> None:
    done = {}
    for r in frontier_job.map(models.split(","), order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print("run failed:", r)
            continue
        done[r["model"]] = r["scores"]
        save_result(out, done)
        print(r["model"], r["scores"], flush=True)


# Test 16: base (not chat-tuned) models, lower learning rate, bigger batch, Unsloth where supported.
BASE_ENV = {"LGM_LR": "1e-4", "LGM_EVERY": "500", "LGM_UNSLOTH": "1"}


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=4 * 3600)
def base_job(model_name: str, smoke: bool = False) -> dict:
    return _scale(model_name, 16, smoke, "base", BASE_ENV)


@app.local_entrypoint()
def run_base(models: str = "LiquidAI/LFM3-1.7B-Base,Qwen/Qwen3.5-4B-Base,Qwen/Qwen3.5-9B-Base,google/gemma-4-12B",
             smoke: bool = False) -> None:
    names = models.split(",")
    for name, result in zip(names, base_job.starmap([(m, smoke) for m in names], return_exceptions=True)):
        if isinstance(result, Exception):
            print(f"FAILED {name}: {result!r}"[:600], flush=True)
        elif smoke:
            print(f"SMOKE OK {name} trainer={result['trainer']}", json.dumps(result["curve"], default=str)[:400], flush=True)
        else:
            save_result(f"t16_base_{name.split('/')[-1].lower()}", result)


# Test 17: fix the norms group names (A), plus a who-disagrees loss (B), or plus twice the norms rows (C).
FIX_VARIANTS = {
    "fix": {"LGM_GROUP_AUG": "1"},
    "fix-contrast": {"LGM_GROUP_AUG": "1", "LGM_CONTRAST": "10"},
    "fix-norms2x": {"LGM_GROUP_AUG": "1", "LGM_NORMS_N": "12000"},
    "fix-us-norms": {"LGM_GROUP_AUG": "1", "LGM_NORMS_US_ONLY": "1"},
}


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=3 * 3600)
def fix_job(variant: str, model_name: str, smoke: bool = False) -> dict:
    return _scale(model_name, 16, smoke, variant, {**BASE_ENV, **FIX_VARIANTS[variant], "LGM_TAG": variant})


@app.local_entrypoint()
def run_fix(variants: str = "fix,fix-contrast,fix-norms2x", model: str = "Qwen/Qwen3.5-4B-Base", smoke: bool = False) -> None:
    names = variants.split(",")
    for name, result in zip(names, fix_job.starmap([(v, model, smoke) for v in names], return_exceptions=True)):
        if isinstance(result, Exception):
            print(f"FAILED {name}: {result!r}"[:600], flush=True)
        elif smoke:
            print(f"SMOKE OK {name}", json.dumps(result["curve"], default=str)[:500], flush=True)
        else:
            save_result(f"t17_{name}_{model.split('/')[-1].lower()}", result)


# Test 18: training-method sweep on test 17's winner (D), each variant changing one thing from the one above it.
FIXED = {**BASE_ENV, "LGM_GROUP_AUG": "1"}
RELABEL = {"LGM_NORMS_RELABEL": "1", "LGM_NORMS_N": "12000"}
SWEEP = {
    "d-again": {"LGM_NORMS_US_ONLY": "1"},
    "relabel": RELABEL,
    "relabel-sched": {**RELABEL, "LGM_SCHED": "1"},
    "relabel-sched-r64": {**RELABEL, "LGM_SCHED": "1", "LGM_RANK": "64"},
    "relabel-sched-rebal": {**RELABEL, "LGM_SCHED": "1", "LGM_REBAL": "1"},
    "relabel-sched-anchor": {**RELABEL, "LGM_SCHED": "1", "LGM_ANCHOR": "1"},
    "relabel-sched-contrast1": {**RELABEL, "LGM_SCHED": "1", "LGM_CONTRAST": "1"},
    # Relabelled DICES-990 rooms erased the benchmark's US who-disagrees (0.34 -> 0.06), so D's data, with the schedule.
    "us-sched": {"LGM_NORMS_US_ONLY": "1", "LGM_SCHED": "1"},
    # The sweep's winners combined: D's data, schedule, rank 64, rebalanced replies and decisions.
    "us-best": {"LGM_NORMS_US_ONLY": "1", "LGM_SCHED": "1", "LGM_RANK": "64", "LGM_REBAL": "1"},
}


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=3 * 3600)
def sweep_job(variant: str, model_name: str, env: dict, smoke: bool = False) -> dict:
    result = _scale(model_name, 16, smoke, f"t18-{variant}", {**FIXED, **env, "LGM_TAG": variant})
    return {**result, "variant": variant}


@app.local_entrypoint()
def run_sweep(variants: str = ",".join(SWEEP), model: str = "Qwen/Qwen3.5-4B-Base", smoke: bool = False) -> None:
    """Saves each variant as it finishes, so a slow one never holds back the others."""
    names = variants.split(",")
    args = [(v, model, SWEEP[v], smoke) for v in names]
    for result in sweep_job.starmap(args, order_outputs=False, return_exceptions=True):
        if isinstance(result, Exception):
            print(f"FAILED: {result!r}"[:800], flush=True)
        elif smoke:
            print(f"SMOKE OK {result['variant']} chosen={result.get('selection')}", flush=True)
        else:
            save_result(f"t18_{result['variant']}_{model.split('/')[-1].lower()}", result)


# Test 19: the sweep's best recipe, without and with the three new open datasets, both scored on them.
DATA_VARIANTS = {"best-v2": {"LGM_SCORE_V3": "1"}, "best-v3": {"LGM_SCORE_V3": "1", "LGM_V3": "1"}}
# Test 20: which data earns its place. Each new dataset alone, and twice the opinions rows with and without them.
DATA_SWEEP = {
    "data-offense": {"LGM_SCORE_V3": "1", "LGM_V3": "offense"},
    "data-hate": {"LGM_SCORE_V3": "1", "LGM_V3": "hate"},
    "data-prefs": {"LGM_SCORE_V3": "1", "LGM_V3": "prefs"},
    "data-opinions2x": {"LGM_SCORE_V3": "1", "LGM_OPINIONS_N": "16000"},
    "data-all-opinions2x": {"LGM_SCORE_V3": "1", "LGM_V3": "1", "LGM_OPINIONS_N": "16000"},
}


@app.local_entrypoint()
def run_data(recipe: str = "us-best", model: str = "Qwen/Qwen3.5-4B-Base", smoke: bool = False) -> None:
    names = list(DATA_VARIANTS)
    args = [(f"{v}-{recipe}", model, {**SWEEP[recipe], **DATA_VARIANTS[v]}, smoke) for v in names]
    for result in sweep_job.starmap(args, order_outputs=False, return_exceptions=True):
        if isinstance(result, Exception):
            print(f"FAILED: {result!r}"[:800], flush=True)
        elif smoke:
            print(f"SMOKE OK {result['variant']} chosen={result.get('selection')}", flush=True)
        else:
            save_result(f"t19_{result['variant']}_{model.split('/')[-1].lower()}", result)


@app.local_entrypoint()
def run_data_sweep(recipe: str = "us-best", model: str = "Qwen/Qwen3.5-4B-Base", smoke: bool = False) -> None:
    args = [(f"{v}-{recipe}", model, {**SWEEP[recipe], **env}, smoke) for v, env in DATA_SWEEP.items()]
    for result in sweep_job.starmap(args, order_outputs=False, return_exceptions=True):
        if isinstance(result, Exception):
            print(f"FAILED: {result!r}"[:800], flush=True)
        elif smoke:
            print(f"SMOKE OK {result['variant']} chosen={result.get('selection')}", flush=True)
        else:
            save_result(f"t20_{result['variant']}_{model.split('/')[-1].lower()}", result)


# Test 21: the final candidates. Two data mixes from test 20, a second seed of each, and mix B on the 9B base.
MIX_A = {**SWEEP["us-best"], "LGM_SCORE_V3": "1", "LGM_V3": "1"}
MIX_B = {**MIX_A, "LGM_OPINIONS_N": "16000"}
FINAL = [("mix-a-seed1", "Qwen/Qwen3.5-4B-Base", {**MIX_A, "LGM_SEED": "1"}),
         ("mix-b-seed1", "Qwen/Qwen3.5-4B-Base", {**MIX_B, "LGM_SEED": "1"}),
         ("mix-b-9b", "Qwen/Qwen3.5-9B-Base", MIX_B)]


@app.local_entrypoint()
def run_final(smoke: bool = False) -> None:
    args = [(name, model, env, smoke) for name, model, env in FINAL]
    for result in sweep_job.starmap(args, order_outputs=False, return_exceptions=True):
        if isinstance(result, Exception):
            print(f"FAILED: {result!r}"[:800], flush=True)
        elif smoke:
            print(f"SMOKE OK {result['variant']} chosen={result.get('selection')}", flush=True)
        else:
            save_result(f"t21_{result['variant']}", result)


# Test 24: beyond fine-tuning, one change each on test 21's mix B 4B. E8 (every weight) gets an H200 for its
# fp32 optimizer copies and a full-fine-tune learning rate.
LABS = {
    "e1-people": {"LGM_PEOPLE": "1"},
    "e2-retrieve": {"LGM_RETRIEVE": "2"},
    "e8-full": {"LGM_FULL": "1", "LGM_LR": "1e-5"},
    # rsLoRA (4x the scale) and LoRA+ (16x on B) stack; a quarter of the learning rate keeps it stable.
    "e9-rslora-loraplus": {"LGM_RSLORA": "1", "LGM_LORAPLUS": "1", "LGM_LR": "2.5e-5"},
    "e10-jsd": {"LGM_LOSS": "jsd"},
    # E1 v2: each person shown as their demographics and 6 of their own earlier answers.
    "e1v2-history": {"LGM_PEOPLE": "1", "LGM_PEOPLE_TRAIN": "/root/people_hist_train.jsonl",
                     "LGM_PEOPLE_SIM": "/root/people_hist_sim.jsonl"},
}


@app.function(image=image, gpu="H200", volumes={"/cache": cache}, timeout=4 * 3600)
def lab_job_big(variant: str, model_name: str, env: dict, smoke: bool = False) -> dict:
    result = _scale(model_name, 16, smoke, f"t24-{variant}", {**FIXED, **env, "LGM_TAG": variant})
    return {**result, "variant": variant}


@app.local_entrypoint()
def run_labs(variants: str = ",".join(LABS), model: str = "Qwen/Qwen3.5-4B-Base", smoke: bool = False) -> None:
    calls = [(lab_job_big if "LGM_FULL" in LABS[v] else sweep_job).spawn(v, model, {**MIX_B, **LABS[v]}, smoke)
             for v in variants.split(",")]
    for call in calls:
        try:
            result = call.get()
        except Exception as e:
            print(f"FAILED: {e!r}"[:800], flush=True)
            continue
        if smoke:
            print(f"SMOKE OK {result['variant']} {json.dumps(result.get('chosen', result.get('last')), default=str)[:300]}", flush=True)
        else:
            save_result(f"t24_{result['variant']}", result)


# Test 28: four ways to get more from the same data, each one change on mix B 4B, run side by side. The
# baselines are test 20's data-all-opinions2x (mix B, seed 0) and test 21's mix-b-seed1, so no run repeats them.
T28 = {
    "r1-pairs": {"LGM_V4": "/root/general_rows_v4.jsonl"},
    "r2-ordinal": {"LGM_ORDINAL": "1"},
    # Weight 1 hurt in test 18; Distribution Shift Alignment (ACL Findings 2026) suggests a lighter touch.
    "r3-shift": {"LGM_CONTRAST": "0.3"},
    "r4-shuffle-tta": {"LGM_SHUFFLE": "1", "LGM_TTA": "3"},
}


@app.local_entrypoint()
def run_t28(variants: str = ",".join(T28), model: str = "Qwen/Qwen3.5-4B-Base", smoke: bool = False) -> None:
    """Each result is saved the moment it lands. Smoke runs every flag at once to check the code path."""
    fast = {"LGM_EVAL_BATCH": "64"}
    if smoke:
        envs = [("smoke-all", {**MIX_B, **fast, **T28["r1-pairs"], **T28["r2-ordinal"], **T28["r4-shuffle-tta"]})]
    else:
        envs = [(v, {**MIX_B, **fast, **T28[v]}) for v in variants.split(",")]
    for result in sweep_job.starmap([(v, model, e, smoke) for v, e in envs], order_outputs=False, return_exceptions=True):
        if isinstance(result, Exception):
            print(f"FAILED: {result!r}"[:800], flush=True)
        elif smoke:
            print(f"SMOKE OK {result['variant']} rows={result['train_rows']} {json.dumps(result.get('chosen'), default=str)[:300]}", flush=True)
        else:
            save_result(f"t28_{result['variant']}", result)
            print(f"SAVED t28_{result['variant']}", flush=True)


# Test 29: a hidden-state probe and trait composition on test 21's mix B 4B adapter; no training of LGM itself.
@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=3600)
def probe_job(smoke: bool = False) -> dict:
    os.environ.update({"LGM_MODEL": "Qwen/Qwen3.5-4B-Base", "LGM_BF16": "1", **FIXED, **MIX_B, **({"LGM_SMOKE": "1"} if smoke else {})})
    import importlib
    import t6_global_opinions
    import t15_scale
    import t29_probe
    for m in (t6_global_opinions, t15_scale, t29_probe):
        importlib.reload(m)
    rows = ("/root/general_rows.jsonl", "/root/general_rows_v2.jsonl", "/root/norms990_locale.jsonl", "/root/general_rows_v3.jsonl")
    return t29_probe.run(rows, "/root/general_rows_v4_test.jsonl", "/cache/adapters/qwen3.5-4b-base-t18-mix-b-seed1/chosen")


@app.local_entrypoint()
def run_t29(smoke: bool = False) -> None:
    result = probe_job.remote(smoke)
    save_result("t29_probe_smoke" if smoke else "t29_probe", result)
    print("SAVED", {k: result[k] for k in ("lgm_probe_info", "base_probe_info", "train_rows")}, flush=True)


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=3 * 3600)
def people_curve_job(variant: str, model_name: str) -> dict:
    os.environ.update({"LGM_MODEL": model_name, "LGM_BF16": "1", "LGM_BATCH": "16", **FIXED, **MIX_B, **LABS[variant],
                       "LGM_TAG": variant})
    import importlib
    import t6_global_opinions
    import t10_general
    import t15_scale
    for m in (t6_global_opinions, t10_general):
        importlib.reload(m)
    t15 = importlib.reload(t15_scale)
    return t15.people_curve("/root/general_rows.jsonl", "/root/general_rows_v2.jsonl", "/root/norms990_locale.jsonl",
                            "/root/general_rows_v3.jsonl", f"/cache/adapters/{model_name.split('/')[-1].lower()}-t18-{variant}")  # sweep_job saves under t18-


@app.local_entrypoint()
def run_people_curve(variant: str = "e1v2-history", model: str = "Qwen/Qwen3.5-4B-Base") -> None:
    save_result(f"t24_{variant}_people_curve", people_curve_job.remote(variant, model))


# Test 22: OpinionQA rooms (Pew ATP, never trained on) for the candidates, the morning's model and untuned bases.
BENCH = {
    "lgm-1-9b": ("Qwen/Qwen3.5-9B-Base", "/cache/adapters/qwen3.5-9b-base-t18-mix-b-9b/chosen", "64"),
    "lgm-1-4b": ("Qwen/Qwen3.5-4B-Base", "/cache/adapters/qwen3.5-4b-base-t18-mix-b-seed1/chosen", "64"),
    "morning-d-4b": ("Qwen/Qwen3.5-4B-Base", "/cache/adapters/qwen3.5-4b-base-fix-us-norms/final", "16"),
    "base-9b": ("Qwen/Qwen3.5-9B-Base", None, "16"),
    "base-4b": ("Qwen/Qwen3.5-4B-Base", None, "16"),
}


@app.function(image=image, gpu="H100", volumes={"/cache": cache}, timeout=3600)
def bench_job(name: str) -> dict:
    model_name, adapter, rank = BENCH[name]
    os.environ.update({"LGM_MODEL": model_name, "LGM_BF16": "1", "LGM_UNSLOTH": "1", "LGM_RANK": rank})
    import importlib
    import t6_global_opinions
    import t15_scale
    import t22_opinionqa
    for m in (t6_global_opinions, t15_scale):
        importlib.reload(m)
    return {"name": name, **importlib.reload(t22_opinionqa).run("/root/opinionqa_rooms.jsonl", adapter)}


@app.local_entrypoint()
def run_bench(names: str = ",".join(BENCH)) -> None:
    done = {}
    for r in bench_job.map(names.split(","), order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception):
            print(f"FAILED: {r!r}"[:600], flush=True)
            continue
        done[r["name"]] = r
        save_result("t22_opinionqa", done)
        print(r["name"], {k: r[k] for k in ("miss", "who_disagrees", "rooms")}, flush=True)


@app.local_entrypoint()
def run_scale(model: str = "Qwen/Qwen3.5-4B", large: bool = False, smoke: bool = False) -> None:
    job = scale_large if large else scale_small
    result = job.remote(model, smoke)
    if smoke:
        print("SMOKE OK", json.dumps({k: result[k] for k in ("train_rows", "curve", "adapter")}, default=str)[:1500])
        return
    save_result(f"t15_scale_{model.split('/')[-1].lower()}", result)


@app.local_entrypoint()
def run_int8() -> None:
    save_result("t7_int8_overhead", int8_overhead.remote())


@app.local_entrypoint()
def run_prism() -> None:
    (LOCAL_DATA / "prism" / "emb_qwen3e4b.npy").write_bytes(prism_embed.remote())
    print("prism embeddings saved")


@app.local_entrypoint()
def all_jobs() -> None:
    import numpy as np
    jobs = {"opinions_4b": opinions.spawn("Qwen/Qwen3.5-4B", 6000, 2000),
            "opinions_9b": opinions.spawn("Qwen/Qwen3.5-9B", 6000, 2000),
            "int8": int8_overhead.spawn(), "prism": prism_embed.spawn()}
    from huggingface_hub import list_repo_files
    shards = sorted(f.split("/")[-1] for f in list_repo_files("pickapic-anonymous/pickapic_v1", repo_type="dataset") if "/train-" in f)
    chosen = shards[:: len(shards) // 40][:40]
    out = LOCAL_DATA / "pickapic_siglip"
    out.mkdir(parents=True, exist_ok=True)
    for r in pickapic_shard.map(chosen, return_exceptions=True):
        if isinstance(r, Exception):
            print("shard failed:", r)
            continue
        np.savez_compressed(out / r["name"].replace(".parquet", ".npz"), user=r["user"], y=r["y"], e0=r["e0"], e1=r["e1"])
    print("pickapic shards saved:", len(list(out.glob("*.npz"))))
    (LOCAL_DATA / "prism" / "emb_qwen3e4b.npy").write_bytes(jobs["prism"].get())
    print("prism embeddings saved")
    save_result("t7_int8_overhead", jobs["int8"].get())
    for name in ("opinions_4b", "opinions_9b"):
        try:
            save_result(f"t6_global_opinions_{name[-2:]}", jobs[name].get())
        except Exception as e:  # keep the other results if one model fails
            print(name, "failed:", e)
