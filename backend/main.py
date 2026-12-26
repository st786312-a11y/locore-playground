from __future__ import annotations

import os
import sys
import time
import uuid
import threading
import json
import math
import hashlib
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool


APP_DIR = Path(__file__).resolve().parent
CUSTOM_DATASET_ROOT = Path(os.getenv("LOCORE_DATASET_ROOT", "/datasets")).resolve()
CUSTOM_DATASET_PREFIX = "folder:"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
OFFICIAL_DATASETS = {"roxford5k", "rparis6k"}
CONFIG_PATH = Path(os.getenv("LOCORE_CONFIG", "/app/config.yaml"))
app = FastAPI(title="LOCORE Playground API", version="1.0.2")
_evaluation_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="locore-eval")
_evaluation_jobs: dict[str, dict[str, Any]] = {}
_evaluation_lock = threading.Lock()
_evaluation_results_dir = Path(os.getenv("LOCORE_RESULTS_DIR", "/app/results"))
_evaluation_results_dir.mkdir(parents=True, exist_ok=True)
_upload_feature_build_lock = threading.Lock()
for _job_file in _evaluation_results_dir.glob("evaluation-*.json"):
    try:
        _saved_job = json.loads(_job_file.read_text(encoding="utf-8"))
        if _saved_job.get("status") == "running":
            _saved_job.update({"status": "interrupted", "error": "後端服務在評測期間重新啟動；請重新執行。"})
        _evaluation_jobs[_saved_job["job_id"]] = _saved_job
    except (OSError, ValueError, KeyError):
        continue


def _persist_evaluation_job(job_id: str) -> None:
    job_file = _evaluation_results_dir / f"evaluation-{job_id}.json"
    temp_file = job_file.with_suffix(".tmp")
    temp_file.write_text(json.dumps(_evaluation_jobs[job_id], ensure_ascii=False), encoding="utf-8")
    temp_file.replace(job_file)


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_path(value: str) -> Path:
    path = Path(os.path.expandvars(value)).expanduser()
    return path.resolve()


def folder_images(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.rglob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
        and path.resolve().is_relative_to(folder)
    )


def custom_gallery(dataset: str) -> list[Path]:
    name = dataset.removeprefix(CUSTOM_DATASET_PREFIX)
    folder = CUSTOM_DATASET_ROOT / name
    if not name or folder.parent != CUSTOM_DATASET_ROOT or folder.resolve() != folder:
        raise HTTPException(status_code=422, detail="請選擇資料集清單中的資料夾。")
    if not folder.is_dir():
        raise HTTPException(status_code=404, detail="找不到所選的資料集資料夾。")
    images = folder_images(folder)
    if not images:
        raise HTTPException(status_code=422, detail="所選的資料集資料夾沒有可用的圖片。")
    return images


def required_model_files(config: dict[str, Any]) -> list[tuple[str, Path]]:
    return [
        ("官方評估入口", resolve_path(config["official_repo"]) / "eval_revisitop.py"),
        ("LOCORE checkpoint", resolve_path(config["checkpoint_path"]) / "model.safetensors"),
        ("Longformer config", resolve_path(config["longformer_config"]) / "config.json"),
    ]


def required_folder_files(config: dict[str, Any]) -> list[tuple[str, Path]]:
    return required_model_files(config) + [
        ("DINOv2 detector", resolve_path(config.get("dinov2_detector_path", "/models/dinov2_detector.pt"))),
    ]


def required_files(config: dict[str, Any]) -> list[tuple[str, Path]]:
    required = ("official_repo", "data_root", "checkpoint_path", "longformer_config", "dataset")
    absent = [key for key in required if not config.get(key)]
    if absent:
        raise ValueError(f"設定缺少欄位：{', '.join(absent)}")

    data_root = resolve_path(config.get("feature_root", config["data_root"]))
    index_root = resolve_path(config.get("index_root", config["data_root"]))
    dataset = config["dataset"]
    stem = dataset.removesuffix("+1m")
    return required_model_files(config) + [
        ("查詢局部特徵", data_root / stem / "dinov2_query_local.hdf5"),
        ("資料庫局部特徵", data_root / dataset / "dinov2_gallery_local.hdf5"),
        ("查詢全域特徵", data_root / stem / "dinov2_query_global.pt"),
        ("資料庫全域特徵", data_root / dataset / "dinov2_gallery_global.pt"),
        ("Top-K 索引", index_root / dataset / f"nn_{config.get('global_nn_name', 'superglobal')}.pkl"),
        ("Ground truth", data_root / stem / f"gnd_{stem}.pkl"),
    ]


@lru_cache(maxsize=2)
def dataset_image_names(dataset: str, data_root: str) -> tuple[list[str], list[str]]:
    """Return official RevisitOP gallery and query names in feature-index order."""
    import pickle

    stem = dataset.removesuffix("+1m")
    ground_truth = Path(data_root) / stem / f"gnd_{stem}.pkl"
    if not ground_truth.is_file():
        raise HTTPException(status_code=404, detail=f"找不到 {stem} 的 ground-truth 索引檔。")
    with ground_truth.open("rb") as handle:
        metadata = pickle.load(handle)
    return metadata["imlist"], metadata["qimlist"]


def image_response(dataset: str, image_id: int, *, query: bool = False):
    if dataset not in {"roxford5k", "rparis6k"}:
        raise HTTPException(status_code=422, detail="dataset 僅支援 roxford5k 或 rparis6k。")
    config = load_config()
    data_root = str(resolve_path(config.get("feature_root", config["data_root"])))
    gallery_names, query_names = dataset_image_names(dataset, data_root)
    names = query_names if query else gallery_names
    if image_id < 0 or image_id >= len(names):
        raise HTTPException(status_code=404, detail="圖片索引超出資料集範圍。")
    image_root = resolve_path(config.get("image_root", "/images"))
    image_path = (image_root / dataset / "jpg" / f"{Path(names[image_id]).name}.jpg").resolve()
    if image_root not in image_path.parents:
        raise HTTPException(status_code=400, detail="無效的圖片路徑。")
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="尚未安裝此資料集原圖。")
    return FileResponse(image_path, media_type="image/jpeg", filename=image_path.name)


def official_repo_path(config: dict[str, Any]) -> Path:
    repo = resolve_path(config["official_repo"])
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    return repo


@lru_cache(maxsize=2)
def load_eval_dataset(dataset: str, topk: int, num_descriptors: int, data_root: str, index_root: str):
    from common_utils.eval_data_utils_hdf5 import build_revisitop_eval_data_modules

    config = load_config()
    config["dataset"] = dataset
    config["data_root"] = data_root
    config["feature_root"] = data_root
    config["index_root"] = index_root
    files = {name: path for name, path in required_files(config)}
    data_module = build_revisitop_eval_data_modules(
        dataset_name=dataset,
        query_local_hdf5_path=str(files["查詢局部特徵"]),
        db_local_hdf5_path=str(files["資料庫局部特徵"]),
        nn_inds_path=str(files["Top-K 索引"]),
        gnd_pkl_path=str(files["Ground truth"]),
        query_global_pt_path=str(files["查詢全域特徵"]),
        db_global_pt_path=str(files["資料庫全域特徵"]),
        global_dim=768,
        local_dim=768,
        num_desc=num_descriptors,
        topk=topk,
        hard_split=False,
    )
    return data_module


@lru_cache(maxsize=1)
def load_model(checkpoint_path: str, longformer_path: str, num_descriptors: int, device_name: str):
    official_repo_path(load_config())
    import torch
    from safetensors.torch import load_model as load_safetensors_model
    from transformers import AutoConfig
    from models.longformer_universal_v2 import ExtractiveLongformerForCache

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("設定使用 GPU，但目前執行環境沒有可用的 CUDA GPU。請將 device 設為 cpu 或啟用 GPU 支援。")
    language_config = AutoConfig.from_pretrained(longformer_path, local_files_only=True)
    model = ExtractiveLongformerForCache(
        language_model=language_config,
        local_dim=768,
        global_dim=768,
        query_global_attention=True,
        pos_type="absolute",
        num_features=num_descriptors + 1,
    ).to(device)
    missing, unexpected = load_safetensors_model(model, str(Path(checkpoint_path) / "model.safetensors"))
    if missing or unexpected:
        raise RuntimeError(f"模型權重與模型設定不相符：missing={len(missing)}, unexpected={len(unexpected)}")
    model.eval()
    return model, device


@lru_cache(maxsize=1)
def load_dinov2_image_model(device_name: str):
    """Load the same DINOv2 backbone and AMES spatial detector used by Git extraction."""
    import torch
    from extract.spatial_attention_2d import SpatialAttention2d

    repo = Path("/root/.cache/torch/hub/facebookresearch_dinov2_main")
    if not repo.is_dir():
        raise RuntimeError("DINOv2 Git Hub cache is missing; restore the torch-cache volume and rebuild.")
    backbone = torch.hub.load(str(repo), "dinov2_vitb14_reg", source="local")
    detector = SpatialAttention2d(768)
    detector_weights = Path(load_config().get("dinov2_detector_path", "/models/dinov2_detector.pt"))
    if not detector_weights.is_file():
        raise RuntimeError(f"找不到官方 AMES DINOv2 detector 權重：{detector_weights}")
    state = torch.load(detector_weights, map_location="cpu")
    detector.load_state_dict(state["state"], strict=True)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("設定使用 GPU，但目前沒有可用 CUDA 裝置。")
    backbone.eval().to(device)
    detector.eval().to(device)
    return backbone, detector, device


def extract_uploaded_query(image_bytes: bytes, descriptor_count: int, device_name: str, image_size: int | None = 770):
    """Extract official DINOv2 CLS/global/local features for one uploaded image."""
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from extract.extract_dino import find_divisors

    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=422, detail="無法讀取上傳圖片，請改用 JPG 或 PNG。")
    backbone, detector, device = load_dinov2_image_model(device_name)
    height, width = image.shape[:2]
    patch = 14
    base_scale = image_size / max(height, width) if image_size else 1.0
    scale_x = max(round(base_scale * width / patch), 1) * patch / width
    scale_y = max(round(base_scale * height / patch), 1) * patch / height
    if scale_x != 1.0 or scale_y != 1.0:
        interpolation = cv2.INTER_AREA if scale_x < 1.0 or scale_y < 1.0 else cv2.INTER_LINEAR
        image = cv2.resize(image, dsize=(0, 0), fx=scale_x, fy=scale_y, interpolation=interpolation)
    # Match extract/image_dataset.py: normalize BGR, then swap channels before DINOv2.
    tensor = torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1) / 255.0)
    mean = torch.tensor([0.406, 0.456, 0.485], dtype=tensor.dtype)[:, None, None]
    std = torch.tensor([0.225, 0.224, 0.229], dtype=tensor.dtype)[:, None, None]
    tensor = ((tensor - mean) / std)[[2, 1, 0]].unsqueeze(0).to(device)
    with torch.inference_mode():
        features = backbone.forward_features(tensor)
        cls = F.normalize(features["x_norm_clstoken"], p=2, dim=-1)
        patches = features["x_norm_patchtokens"]
        divisor = int(find_divisors(patches.shape[1])[-1])
        spatial = patches.permute(0, 2, 1).reshape(1, patches.shape[-1], divisor, -1)
        spatial, weights = detector(spatial)
        global_feature = F.normalize((weights * spatial).mean((2, 3)), p=2, dim=-1)[0].cpu()
        flat_features = spatial.flatten(start_dim=-2).permute(0, 2, 1)
        flat_weights = weights.flatten(start_dim=1)
        count = min(int(descriptor_count), flat_features.shape[1])
        top_weights, indices = torch.topk(flat_weights, count, dim=1)
        local_features = torch.gather(flat_features, 1, indices.unsqueeze(-1).expand(-1, -1, flat_features.shape[-1]))
        h, w = spatial.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        locations = torch.stack(((xx.flatten() + 0.5) / w, (yy.flatten() + 0.5) / h), dim=-1)
        locations = locations[indices[0]]
        local_scales = torch.ones(count, dtype=torch.long, device=device)
        local_mask = torch.zeros(count, dtype=torch.long, device=device)
        if count < descriptor_count:
            missing = descriptor_count - count
            local_features = F.pad(local_features, (0, 0, 0, missing))
            local_scales = F.pad(local_scales, (0, missing), value=1)
            local_mask = F.pad(local_mask, (0, missing), value=1)
            top_weights = F.pad(top_weights, (0, missing))
            locations = F.pad(locations, (0, 0, 0, missing))
    return global_feature, local_features[0].cpu(), local_scales.cpu(), local_mask.cpu(), top_weights[0].cpu(), locations.cpu(), cls[0].cpu()


def ensure_upload_gallery_features(
    config: dict[str, Any], dataset: str, custom_images: list[Path] | None = None,
) -> tuple[Path, Path]:
    """Create one isolated feature cache with the exact extractor used for uploads."""
    import h5py
    import numpy as np

    cache_root = resolve_path(config.get("upload_feature_root", "/feature-cache"))
    if custom_images is None:
        root = cache_root / dataset
    else:
        image_versions = []
        for image_path in custom_images:
            stat = image_path.stat()
            image_versions.append((str(image_path.relative_to(CUSTOM_DATASET_ROOT)), stat.st_size, stat.st_mtime_ns))
        cache_version = json.dumps([config.get("dinov2_imsize", 770), image_versions])
        root = cache_root / "folders" / hashlib.sha256(cache_version.encode("utf-8")).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    local_path = root / "dinov2_gallery_local.hdf5"
    global_path = root / "dinov2_gallery_global.pt"
    if local_path.is_file() and global_path.is_file():
        return local_path, global_path
    with _upload_feature_build_lock:
        if local_path.is_file() and global_path.is_file():
            return local_path, global_path
        if custom_images is None:
            image_root = resolve_path(config.get("image_root", "/images")) / dataset / "jpg"
            gallery_names, _ = dataset_image_names(
                dataset, str(resolve_path(config.get("feature_root", config["data_root"])))
            )
            gallery_images = [image_root / f"{Path(name).name}.jpg" for name in gallery_names]
        else:
            gallery_images = custom_images
        gallery_size = len(gallery_images)
        local_temp = root / "dinov2_gallery_local.building.hdf5"
        global_temp = root / "dinov2_gallery_global.building"
        expected_global_bytes = gallery_size * 768 * np.dtype(np.float32).itemsize
        completed_rows = 0
        can_resume = local_temp.is_file() and global_temp.is_file() and global_temp.stat().st_size == expected_global_bytes
        if can_resume:
            try:
                with h5py.File(local_temp, "r") as partial_file:
                    partial_rows = partial_file["features"]
                    can_resume = partial_rows.shape == (gallery_size, 100, 773)
                    if can_resume:
                        completed_rows = min(int(partial_rows.id.get_num_chunks()), gallery_size)
            except (OSError, KeyError, AttributeError):
                can_resume = False
        if not can_resume:
            local_temp.unlink(missing_ok=True)
            global_temp.unlink(missing_ok=True)
            with h5py.File(local_temp, "w") as local_file:
                local_file.create_dataset(
                    "features", shape=(gallery_size, 100, 773), dtype=np.float32,
                    chunks=(1, 100, 773), compression="lzf",
                )
            global_features = np.memmap(global_temp, dtype=np.float32, mode="w+", shape=(gallery_size, 768))
            start_index = 0
        else:
            # Recompute the last written row in case the process stopped between
            # saving its local descriptors and its global vector.
            start_index = max(0, completed_rows - 1)
            print(f"[upload-gallery-cache] resuming {dataset}: {start_index}/{gallery_size}", flush=True)
            global_features = np.memmap(global_temp, dtype=np.float32, mode="r+", shape=(gallery_size, 768))
        try:
            with h5py.File(local_temp, "r+") as local_file:
                rows = local_file["features"]
                for index in range(start_index, gallery_size):
                    image_path = gallery_images[index]
                    if not image_path.is_file():
                        raise FileNotFoundError(f"找不到 Gallery 原圖：{image_path}")
                    global_feature, local_features, scales, mask, weights, locations, _ = extract_uploaded_query(
                        image_path.read_bytes(), 100, str(config.get("device", "cpu")),
                        int(config.get("dinov2_imsize", 770)),
                    )
                    rows[index] = np.concatenate([
                        locations.numpy(), scales.numpy().astype(np.float32)[:, None],
                        mask.numpy().astype(np.float32)[:, None], weights.numpy()[:, None],
                        local_features.numpy(),
                    ], axis=1)
                    global_features[index] = global_feature.numpy()
                    if (index + 1) % 50 == 0 or index + 1 == gallery_size:
                        global_features.flush()
                        local_file.flush()
                        print(f"[upload-gallery-cache] {dataset}: {index + 1}/{gallery_size}", flush=True)
            global_features.flush()
            global_features = None
            global_temp.replace(global_path)
            local_temp.replace(local_path)
        except Exception:
            global_features = None
            local_temp.unlink(missing_ok=True)
            global_temp.unlink(missing_ok=True)
            raise
    return local_path, global_path


def infer_query(
    config: dict[str, Any], request: "RunRequest", files: list[tuple[str, Path]],
    uploaded_image: bytes | None = None, custom_images: list[Path] | None = None,
) -> dict[str, Any]:
    import torch

    official_repo_path(config)
    descriptor_count = request.num_descriptors or int(config.get("num_descriptors", 48))
    alpha = request.alpha if request.alpha is not None else float(config.get("alpha", 0.5))
    temperature = request.temperature if request.temperature is not None else float(config.get("temperature", 0.1))
    sliding_topk = request.sliding_topk or int(config.get("sliding_topk", 400))
    use_sliding = request.sliding_reranking_type is not None
    feature_topk = sliding_topk if use_sliding else (request.topk or int(config.get("topk", 100)))
    if custom_images is None:
        data_module = load_eval_dataset(
            config["dataset"], feature_topk, descriptor_count,
            str(resolve_path(config.get("feature_root", config["data_root"]))),
            str(resolve_path(config.get("index_root", config["data_root"]))),
        )
        dataset = data_module["eval_dataset"]
        collator = data_module["data_collator"]
    else:
        from common_utils.eval_data_utils_hdf5 import EvalExtractiveCollatorCache

        collator = EvalExtractiveCollatorCache()
    if uploaded_image is None and request.query_index >= len(dataset):
        raise HTTPException(status_code=422, detail=f"Query index 超出範圍；此資料集共有 {len(dataset)} 筆查詢，索引從 0 到 {len(dataset) - 1}。")

    model, device = load_model(
        str(resolve_path(config["checkpoint_path"])),
        str(resolve_path(config["longformer_config"])),
        descriptor_count,
        str(config.get("device", "cpu")),
    )
    import h5py
    import numpy as np
    if uploaded_image is None:
        query_local_path = dict(files)["查詢局部特徵"]
        sample = dataset[request.query_index]
        query_global = torch.from_numpy(np.asarray(dataset.query_global_feats[request.query_index]).copy())
        with h5py.File(query_local_path, "r") as feature_file:
            query_feature_rows = feature_file["features"][request.query_index, :descriptor_count]
        query_local = torch.from_numpy(query_feature_rows[:, 5:].copy())
        nn_ids = dataset.nn_inds[request.query_index, :feature_topk].detach().cpu().long()
        nn_sims = dataset.nn_sims[request.query_index, :feature_topk].detach().cpu().float()
    else:
        gallery_local_path, upload_gallery_global_path = ensure_upload_gallery_features(
            config, config["dataset"], custom_images,
        )
        gallery_size = len(custom_images) if custom_images is not None else len(dataset.db_global_feats)
        query_global, query_local, query_scales, query_mask, query_weights, query_locations, _query_cls = extract_uploaded_query(
            uploaded_image, descriptor_count, str(config.get("device", "cpu")),
            int(config.get("dinov2_imsize", 770)),
        )
        upload_gallery_global = np.memmap(
            upload_gallery_global_path, dtype=np.float32, mode="r",
            shape=(gallery_size, 768),
        )
        all_gallery_global = torch.from_numpy(np.asarray(upload_gallery_global).copy())
        all_similarities = torch.mv(all_gallery_global, query_global)
        nn_sims, nn_ids = torch.topk(all_similarities, k=min(feature_topk, len(all_similarities)))
        query_feature_rows = np.concatenate([
            query_locations.numpy(),
            query_scales.numpy().astype(np.float32)[:, None],
            query_mask.numpy().astype(np.float32)[:, None],
            query_weights.numpy()[:, None],
            query_local.numpy(),
        ], axis=1)
        # Shape the temporary sample exactly as the Git evaluation collator expects.
        query_fields = {
            "global_feats": query_global,
            "local_feats": query_local,
            "local_scales": query_scales,
            "local_mask": query_mask,
        }
        sample = {
            "query_local_features": query_fields["local_feats"],
            "query_local_scales": query_fields["local_scales"],
            "query_local_mask": query_fields["local_mask"],
            "query_global_features": query_fields["global_feats"],
            "gallery_local_features": [],
            "gallery_local_scales": [],
            "gallery_local_mask": [],
            "gallery_global_features": [],
            "index": request.query_index,
            "gallery_indices": nn_ids,
        }
        with h5py.File(gallery_local_path, "r") as feature_file:
            for gallery_id in nn_ids.tolist():
                gallery_rows = feature_file["features"][int(gallery_id), :descriptor_count]
                sample["gallery_local_features"].append(torch.from_numpy(gallery_rows[:, 5:].copy()))
                sample["gallery_local_scales"].append(torch.from_numpy(gallery_rows[:, 2].astype(np.int64)))
                sample["gallery_local_mask"].append(torch.from_numpy(gallery_rows[:, 3].astype(np.int64)))
                if custom_images is None:
                    global_vector = torch.from_numpy(np.asarray(dataset.db_global_feats[int(gallery_id)]).copy())
                else:
                    global_vector = all_gallery_global[gallery_id]
                sample["gallery_global_features"].append(global_vector)
    if len(nn_ids) < feature_topk:
        feature_topk = len(nn_ids)
    if uploaded_image is not None:
        nn_sims = nn_sims[:feature_topk].detach().cpu().float()
        nn_ids = nn_ids[:feature_topk].detach().cpu().long()
    batch = collator([sample])

    valid_descriptors = int((query_feature_rows[:, 3] == 0).sum())
    local_values = np.abs(query_feature_rows[:, 5:]).reshape(descriptor_count, 32, -1).mean(axis=2)
    descriptor_magnitudes = np.abs(query_feature_rows[:, 5:]).mean(axis=1)
    low, high = float(local_values.min()), float(local_values.max())
    if high > low:
        heatmap = np.clip(np.rint((local_values - low) * 7 / (high - low)), 0, 7).astype(int).tolist()
    else:
        heatmap = [[0] * 32 for _ in range(descriptor_count)]
    query_has_global = batch.get("query_global_features") is not None
    local_token_count = int(batch["query_local_features"].shape[1])
    gallery_candidate_count = int(batch["gallery_local_features"].shape[1])
    tokens_per_image = local_token_count + int(query_has_global) + 1  # global (if enabled) + local + SEP
    model_candidates_per_call = min(request.topk or int(config.get("topk", 100)), gallery_candidate_count) if use_sliding else gallery_candidate_count
    sequence_summary = {
        "gallery_candidates": gallery_candidate_count,
        "model_candidates_per_call": model_candidates_per_call,
        "local_tokens_per_image": local_token_count,
        "has_global_token": bool(query_has_global),
        "tokens_per_image_including_sep": tokens_per_image,
        "total_tokens": (model_candidates_per_call + 1) * tokens_per_image,
        "query_valid_local_tokens": valid_descriptors,
        "query_padded_local_tokens": local_token_count - valid_descriptors,
        "separator_global_attention": True,
        "query_global_attention": bool(getattr(model, "query_global_attention", False)),
        "attention_window": getattr(model.language_model.config, "attention_window", None),
        "position_type": getattr(model, "pos_type", "absolute"),
    }
    batch.pop("visualized_positive_mask", None)
    batch.pop("index", None)
    batch.pop("gallery_indices", None)
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device)

    initial_ids = nn_ids[:(request.topk or int(config.get("topk", 100)))]
    initial_sims = nn_sims[:len(initial_ids)]
    started = time.perf_counter()
    window_trace: list[dict[str, Any]] = []
    with torch.inference_mode():
        if not use_sliding:
            output = model(**batch, with_softmax=False)
            local_scores = output.unpack_log["probs"]["max-end"].squeeze(0).detach().cpu().float()
            fused = alpha * nn_sims + (1 - alpha) / (1 + torch.exp(-temperature * local_scores))
            scores, order = torch.sort(fused, descending=True)
            order = order[:feature_topk]
            scores = scores[:feature_topk]
            ranked_ids = nn_ids[order]
        else:
            local_scores = torch.zeros(feature_topk, dtype=torch.float32)
            score_by_candidate = torch.full((feature_topk,), float("nan"), dtype=torch.float32)
            window_size = min(request.topk or int(config.get("topk", 100)), feature_topk)
            stride = request.sliding_stride or int(config.get("sliding_stride", 50))
            sliding_topk = feature_topk
            last_start = sliding_topk - window_size
            # Anchor both endpoints, even when the final step is shorter than the stride.
            start_range = list(range(0, last_start, stride)) + [last_start]
            end_range = list(range(last_start, 0, -stride)) + [0]
            mode = request.sliding_reranking_type
            if mode == "start-to-end":
                windows = start_range
            elif mode == "end-to-start":
                windows = end_range
            elif mode == "start-to-end-to-start":
                windows = start_range + end_range[1:]
            else:
                windows = end_range + start_range[1:]
            current_order = list(range(sliding_topk))
            candidate_gallery_ids = nn_ids.tolist()
            for start in windows:
                end = start + window_size
                selection = current_order[start:end]
                window_batch = {
                    key: value[:, selection] if key.startswith("gallery") else value
                    for key, value in batch.items()
                }
                output = model(**window_batch, with_softmax=False)
                local_scores = output.unpack_log["probs"]["max-end"].squeeze(0).detach().cpu().float()
                local_scores /= float(model.language_model.num_local_features + 1)
                raw = local_scores
                global_scores = nn_sims[selection]
                fused_window = alpha * global_scores + (1 - alpha) / (1 + torch.exp(-temperature * raw))
                score_by_candidate[torch.as_tensor(selection, dtype=torch.long)] = fused_window
                _, sort_order = torch.sort(fused_window, descending=True)
                current_order[start:end] = [selection[index] for index in sort_order.tolist()]
                after = current_order[start:end]
                window_trace.append({
                    "start": start,
                    "end": end,
                    "changed_positions": sum(before_id != after_id for before_id, after_id in zip(selection, after)),
                    "before_gallery_ids": [int(candidate_gallery_ids[index]) for index in selection],
                    "after_gallery_ids": [int(candidate_gallery_ids[index]) for index in after],
                })
            ranked_ids = nn_ids[current_order]
            scores = score_by_candidate[torch.as_tensor(current_order, dtype=torch.long)]

    elapsed = time.perf_counter() - started
    limit = request.topk or int(config.get("topk", 100))
    if uploaded_image is None:
        gt = dataset.gnd[request.query_index]
        positives = set(gt.get("easy", [])) | set(gt.get("hard", [])) | set(gt.get("ok", []))
        junk = set(gt.get("junk", []))
        eligible = [int(gid) for gid in ranked_ids[:limit].tolist() if int(gid) not in junk]
        relevant = [gid for gid in eligible if gid in positives]
        precision = len(relevant) / len(eligible) if eligible else 0.0
        recall = len(relevant) / len(positives) if positives else 0.0
        ap_total = 0.0
        seen = 0
        for rank, gid in enumerate(eligible, 1):
            if gid in positives:
                seen += 1
                ap_total += seen / rank
        average_precision = ap_total / len(positives) if positives else 0.0
        metrics = {"precision_at_k": round(precision, 6), "recall_at_k": round(recall, 6), "average_precision_at_k": round(average_precision, 6), "relevant_in_k": len(relevant), "positive_count": len(positives), "junk_excluded": len(eligible) != limit, "label": "Selected query AP@K; this is not dataset mAP"}
    else:
        metrics = None
    initial = [int(i) for i in initial_ids.tolist()]
    final_list = [int(i) for i in ranked_ids[:limit].tolist()]
    initial_positions = {gid: i + 1 for i, gid in enumerate(initial)}
    return {
        "dataset": config["dataset"],
        "query_index": request.query_index,
        "query_source": "uploaded" if uploaded_image is not None else "dataset",
        **({"gallery_paths": {
            gid: custom_images[gid].relative_to(CUSTOM_DATASET_ROOT).as_posix() for gid in nn_ids.tolist()
        }} if custom_images is not None else {}),
        "count": min(limit, len(ranked_ids)),
        "results": [
            {"rank": rank, "gallery_id": int(gallery_id), "score": round(float(score), 6) if scores is not None and math.isfinite(float(score)) else None}
            for rank, (gallery_id, score) in enumerate(
                zip(ranked_ids[:limit].tolist(), scores[:limit].tolist() if scores is not None else [None] * min(limit, len(ranked_ids))),
                start=1,
            )
        ],
        "score_type": "global-local fused score" if not use_sliding else "sliding-window fused score (last window each candidate appeared; scores across windows are not globally comparable)",
        "initial_results": [{"rank": i + 1, "gallery_id": int(gid), "score": round(float(sim), 6)} for i, (gid, sim) in enumerate(zip(initial_ids.tolist(), initial_sims.tolist()))],
        "elapsed_seconds": round(elapsed, 3),
        "feature_summary": {"global_dimension": int(len(query_global)), "global_l2_norm": round(float(torch.linalg.vector_norm(query_global.float()).item()), 6), "local_descriptors": descriptor_count, "valid_local_descriptors": valid_descriptors, "local_feature_dimension": int(query_local.shape[1]), "local_mean_abs": round(float(np.abs(query_feature_rows[:, 5:]).mean()), 6), "descriptor_mean_abs": [round(float(v), 6) for v in descriptor_magnitudes], "heatmap_levels": heatmap},
        "sequence_summary": sequence_summary,
        "window_trace": window_trace,
        "metrics": metrics,
        "rank_comparison": [{"gallery_id": gid, "initial_rank": initial_positions.get(gid), "final_rank": i + 1, "rank_change": (initial_positions.get(gid, i + 1) - (i + 1))} for i, gid in enumerate(final_list)],
        "run_config": {"topk": limit, "alpha": alpha, "temperature": temperature, "num_descriptors": descriptor_count, "sliding_reranking_type": request.sliding_reranking_type, "feature_topk": feature_topk, "sliding_topk": sliding_topk if use_sliding else None},
    }


class RunRequest(BaseModel):
    query_index: int = Field(default=0, ge=0)
    dataset: str | None = None
    topk: int | None = Field(default=None, ge=1, le=1000)
    alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    temperature: float | None = Field(default=None, ge=0.01, le=1.0)
    num_descriptors: int | None = Field(default=None, ge=1, le=256)
    sliding_reranking_type: str | None = None
    sliding_topk: int | None = Field(default=None, ge=1, le=1000)
    sliding_stride: int | None = Field(default=None, ge=1, le=500)


class EvaluationRequest(BaseModel):
    datasets: list[str] = Field(default_factory=lambda: ["roxford5k", "rparis6k"])
    topk: int = Field(default=100, ge=10, le=1000)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    temperature: float = Field(default=0.1, ge=0.01, le=1.0)
    num_descriptors: int = Field(default=48, ge=1, le=256)


def _run_full_evaluation(job_id: str, request: EvaluationRequest) -> None:
    import numpy as np
    from common_utils.eval_utils import compute_map

    started = time.perf_counter()
    try:
        outputs = {}
        for dataset_name in request.datasets:
            config = load_config()
            config["dataset"] = dataset_name
            files = required_files(config)
            missing = [name for name, path in files if not path.is_file()]
            if missing:
                raise RuntimeError(f"{dataset_name} 缺少必要檔案：{', '.join(missing)}")
            data_module = load_eval_dataset(
                dataset_name, request.topk, request.num_descriptors,
                str(resolve_path(config.get("feature_root", config["data_root"]))),
                str(resolve_path(config.get("index_root", config["data_root"]))),
            )
            eval_dataset = data_module["eval_dataset"]
            query_count = len(eval_dataset)
            rankings = []
            for query_index in range(query_count):
                run_request = RunRequest(
                    dataset=dataset_name, query_index=query_index, topk=request.topk,
                    alpha=request.alpha, temperature=request.temperature,
                    num_descriptors=request.num_descriptors,
                )
                output = infer_query(config, run_request, files)
                full_ranking = eval_dataset.nn_inds[query_index].detach().cpu().tolist()
                reranked_topk = [row["gallery_id"] for row in output["results"]]
                full_ranking[:len(reranked_topk)] = reranked_topk
                rankings.append(full_ranking)
                with _evaluation_lock:
                    _evaluation_jobs[job_id]["progress"] = {
                        "dataset": dataset_name, "completed_queries": query_index + 1,
                        "total_queries": query_count, "datasets_completed": len(outputs),
                        "datasets_total": len(request.datasets),
                    }
                    if (query_index + 1) % 5 == 0 or query_index + 1 == query_count:
                        _persist_evaluation_job(job_id)
            ranks = np.asarray(rankings, dtype=np.int64).T
            ground_truth = eval_dataset.gnd
            split_gnd = []
            for gnd in ground_truth:
                split_gnd.append({"ok": np.concatenate([gnd["easy"]]), "junk": np.concatenate([gnd["junk"], gnd["hard"]])})
            easy_map, _, easy_recall, _ = compute_map(ranks, split_gnd, [1, 5, 10])
            split_gnd = []
            for gnd in ground_truth:
                split_gnd.append({"ok": np.concatenate([gnd["easy"], gnd["hard"]]), "junk": np.concatenate([gnd["junk"]])})
            medium_map, _, medium_recall, _ = compute_map(ranks, split_gnd, [1, 5, 10])
            split_gnd = []
            for gnd in ground_truth:
                split_gnd.append({"ok": np.concatenate([gnd["hard"]]), "junk": np.concatenate([gnd["junk"], gnd["easy"]])})
            hard_map, _, hard_recall, _ = compute_map(ranks, split_gnd, [1, 5, 10])
            outputs[dataset_name] = {
                "query_count": query_count, "topk": request.topk,
                "easy_map": round(float(easy_map * 100), 3),
                "medium_map": round(float(medium_map * 100), 3),
                "hard_map": round(float(hard_map * 100), 3),
                "benchmark_map": round(float((medium_map + hard_map) / 2 * 100), 3),
                "medium_recall_at_1_5_10": [round(float(v * 100), 3) for v in medium_recall],
                "hard_recall_at_1_5_10": [round(float(v * 100), 3) for v in hard_recall],
                "easy_recall_at_1_5_10": [round(float(v * 100), 3) for v in easy_recall],
            }
        with _evaluation_lock:
            _evaluation_jobs[job_id].update({"status": "completed", "ranking_scope": "full_gallery", "results": outputs, "elapsed_seconds": round(time.perf_counter() - started, 2)})
            _persist_evaluation_job(job_id)
    except Exception as exc:
        with _evaluation_lock:
            _evaluation_jobs[job_id].update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": round(time.perf_counter() - started, 2)})
            _persist_evaluation_job(job_id)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    return load_config()


@app.get("/api/datasets")
def list_datasets() -> dict[str, list[dict[str, str]]]:
    folders = []
    if CUSTOM_DATASET_ROOT.is_dir():
        for folder in sorted(CUSTOM_DATASET_ROOT.iterdir()):
            if folder.is_dir() and not folder.is_symlink() and folder_images(folder):
                folders.append({"id": f"{CUSTOM_DATASET_PREFIX}{folder.name}", "name": folder.name})
    return {"folders": folders}


@app.get("/api/status")
def status(dataset: str | None = None) -> dict[str, Any]:
    config = load_config()
    if dataset is not None:
        config["dataset"] = dataset
    dataset = config["dataset"]
    custom = dataset.startswith(CUSTOM_DATASET_PREFIX)
    image_count = len(custom_gallery(dataset)) if custom else None
    if not custom and dataset not in OFFICIAL_DATASETS:
        raise HTTPException(status_code=422, detail="請選擇資料集清單中的項目。")
    try:
        checks = required_folder_files(config) if custom else required_files(config)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    files = [{"name": name, "path": str(path), "exists": path.is_file()} for name, path in checks]
    missing = [item["name"] for item in files if not item["exists"]]
    return {
        "ready": not missing,
        "image_count": image_count,
        "dataset": config.get("dataset"),
        "device": config.get("device", "cpu"),
        "files": files,
        "missing": missing,
        "message": "模型與資料檔案齊備，可執行單筆推論。" if not missing else "缺少模型或資料檔，完整推論尚未就緒。",
    }


@app.get("/api/images/{dataset}/gallery/{image_id}")
def get_gallery_image(dataset: str, image_id: int):
    return image_response(dataset, image_id)


@app.get("/api/images/{dataset}/query/{image_id}")
def get_query_image(dataset: str, image_id: int):
    return image_response(dataset, image_id, query=True)


def execute_locore(request: RunRequest, uploaded_image: bytes | None = None) -> dict[str, Any]:
    config = load_config()
    if request.dataset:
        config["dataset"] = request.dataset
    dataset = config["dataset"]
    custom_images = None
    if dataset.startswith(CUSTOM_DATASET_PREFIX):
        if uploaded_image is None:
            raise HTTPException(status_code=422, detail="自訂資料集需要上傳 Query 圖片。")
        if (request.num_descriptors or int(config.get("num_descriptors", 48))) > 100:
            raise HTTPException(status_code=422, detail="自訂資料集最多支援 100 個局部描述子。")
        custom_images = custom_gallery(dataset)
    elif dataset not in OFFICIAL_DATASETS:
        raise HTTPException(status_code=422, detail="請選擇資料集清單中的項目。")
    if request.topk:
        config["topk"] = request.topk
    if request.alpha is not None:
        config["alpha"] = request.alpha
    if request.temperature is not None:
        config["temperature"] = request.temperature
    if request.num_descriptors is not None:
        config["num_descriptors"] = request.num_descriptors
    if request.sliding_reranking_type is not None:
        allowed = {"start-to-end", "end-to-start", "start-to-end-to-start", "end-to-start-to-end"}
        if request.sliding_reranking_type not in allowed:
            raise HTTPException(status_code=422, detail="不支援的 Sliding Window 順序。")
        config["sliding_reranking_type"] = request.sliding_reranking_type
    if request.sliding_topk is not None:
        config["sliding_topk"] = request.sliding_topk
    if request.sliding_stride is not None:
        config["sliding_stride"] = request.sliding_stride
    if request.sliding_reranking_type is not None:
        effective_topk = request.topk or int(config.get("topk", 100))
        effective_sliding_topk = request.sliding_topk or int(config.get("sliding_topk", 400))
        effective_stride = request.sliding_stride or int(config.get("sliding_stride", 50))
        if effective_topk >= effective_sliding_topk:
            raise HTTPException(status_code=422, detail="Sliding Window Top-K 必須大於 Top-K。")
        if effective_stride >= effective_topk:
            raise HTTPException(status_code=422, detail="Sliding Window Stride 必須小於 Top-K，讓窗口能彼此重疊。")
    try:
        checks = required_folder_files(config) if custom_images is not None else required_files(config)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    missing = [name for name, path in checks if not path.is_file()]
    if missing:
        raise HTTPException(status_code=409, detail={"message": "缺少官方模型/資料檔。", "missing": missing})
    try:
        return infer_query(config, request, checks, uploaded_image=uploaded_image, custom_images=custom_images)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"LOCORE 推論失敗：{type(exc).__name__}: {exc}") from exc


@app.post("/api/run")
def run_locore(request: RunRequest) -> dict[str, Any]:
    return execute_locore(request)


@app.post("/api/run-upload")
async def run_uploaded_image(
    image: UploadFile = File(...),
    dataset: str = Form("roxford5k"),
    query_index: int = Form(0),
    topk: int = Form(100),
    alpha: float = Form(0.5),
    temperature: float = Form(0.1),
    num_descriptors: int = Form(48),
    sliding_reranking_type: str = Form(""),
    sliding_topk: int = Form(400),
    sliding_stride: int = Form(50),
) -> dict[str, Any]:
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="請上傳圖片檔。")
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=422, detail="上傳圖片是空檔案。")
    request = RunRequest(
        dataset=dataset, query_index=query_index, topk=topk, alpha=alpha,
        temperature=temperature, num_descriptors=num_descriptors,
        sliding_reranking_type=sliding_reranking_type or None,
        sliding_topk=sliding_topk, sliding_stride=sliding_stride,
    )
    return await run_in_threadpool(execute_locore, request, uploaded_image=image_bytes)




@app.post("/api/evaluate")
def start_evaluation(request: EvaluationRequest) -> dict[str, Any]:
    if not request.datasets or any(dataset not in {"roxford5k", "rparis6k"} for dataset in request.datasets):
        raise HTTPException(status_code=422, detail="datasets 需包含 roxford5k、rparis6k 中至少一項。")
    with _evaluation_lock:
        if any(job.get("status") == "running" for job in _evaluation_jobs.values()):
            raise HTTPException(status_code=409, detail="已有完整資料集評測正在執行。")
        job_id = uuid.uuid4().hex
        _evaluation_jobs[job_id] = {"job_id": job_id, "status": "running", "progress": None}
        _persist_evaluation_job(job_id)
    _evaluation_executor.submit(_run_full_evaluation, job_id, request)
    return {"job_id": job_id, "status": "running", "message": "已開始完整資料集評測；使用 status endpoint 查詢進度。"}


@app.get("/api/evaluate/{job_id}")
def evaluation_status(job_id: str) -> dict[str, Any]:
    with _evaluation_lock:
        job = _evaluation_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="找不到此評測工作。")
        return deepcopy(job)


@app.get("/api/evaluate-latest")
def latest_evaluation() -> dict[str, Any]:
    with _evaluation_lock:
        if not _evaluation_jobs:
            raise HTTPException(status_code=404, detail="目前沒有完整評測紀錄。")
        latest = max(
            _evaluation_jobs.values(),
            key=lambda job: (_evaluation_results_dir / f"evaluation-{job['job_id']}.json").stat().st_mtime
            if (_evaluation_results_dir / f"evaluation-{job['job_id']}.json").exists() else 0,
        )
        return deepcopy(latest)
