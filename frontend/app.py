from __future__ import annotations

import os
import pickle
import mimetypes
from pathlib import Path
from typing import Any

import gradio as gr
import requests

API_URL = os.getenv("LOCORE_API_URL", "http://backend:8000")
DATASETS = ["roxford5k", "rparis6k"]
CUSTOM_DATASET_ROOT = Path(os.getenv("LOCORE_DATASET_ROOT", "/datasets")).resolve()
OFFICIAL_QUERY_HELP = "上傳 Query 圖片，或使用官方資料集的 Query Index。"
FOLDER_QUERY_HELP = "請上傳 Query 圖片。首次使用這個資料夾時，系統會先建立影像特徵快取。"
IMAGE_ROOT = Path(os.getenv("LOCORE_IMAGE_ROOT", "/images"))
FEATURE_ROOT = Path(os.getenv("LOCORE_FEATURE_ROOT", "/data/ames_reproduce_files/ames/my_data"))
PAGES = ["儀表板", "影像輸入", "初始檢索", "特徵分析", "序列分析", "滑動視窗", "最終排序", "評估"]


def status(dataset: str = "roxford5k") -> dict[str, Any]:
    try:
        response = requests.get(f"{API_URL}/api/status", params={"dataset": dataset}, timeout=15)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        return {"ready": False, "device": "cpu", "dataset": dataset, "error": str(exc), "files": []}


def dataset_choices():
    choices = [(name, name) for name in DATASETS]
    try:
        response = requests.get(f"{API_URL}/api/datasets", timeout=15)
        response.raise_for_status()
        choices.extend((item["name"], item["id"]) for item in response.json()["folders"])
    except requests.RequestException as exc:
        print(f"無法更新資料集資料夾清單：{exc}", flush=True)
    return choices


def get_images(dataset: str, query_index: int, gallery_ids: list[int], result=None):
    if dataset.startswith("folder:"):
        paths = (result or {}).get("gallery_paths", {})
        gallery = []
        for gid in gallery_ids:
            relative_path = paths.get(str(gid))
            if relative_path:
                image_path = (CUSTOM_DATASET_ROOT / relative_path).resolve()
                if image_path.is_relative_to(CUSTOM_DATASET_ROOT) and image_path.is_file():
                    gallery.append((gid, str(image_path)))
        return None, gallery
    stem = dataset.removesuffix("+1m")
    gt_path = FEATURE_ROOT / stem / f"gnd_{stem}.pkl"
    if not gt_path.is_file():
        return None, []
    with gt_path.open("rb") as f:
        meta = pickle.load(f)
    qnames, names = meta.get("qimlist", []), meta.get("imlist", [])
    query = None
    if 0 <= query_index < len(qnames):
        p = IMAGE_ROOT / dataset / "jpg" / f"{Path(qnames[query_index]).name}.jpg"
        query = str(p) if p.is_file() else None
    gallery = []
    for gid in gallery_ids:
        if 0 <= gid < len(names):
            p = IMAGE_ROOT / dataset / "jpg" / f"{Path(names[gid]).name}.jpg"
            gallery.append((gid, str(p) if p.is_file() else None))
    return query, gallery


def run_model(image, dataset, query_index, topk, alpha, temperature, descriptors, window_mode, window_topk, stride):
    if dataset.startswith("folder:") and not image:
        return None, "請上傳 Query 圖片，再執行自訂資料集比對。"
    payload = {"dataset": dataset, "query_index": int(query_index or 0), "topk": int(topk), "alpha": alpha,
               "temperature": temperature, "num_descriptors": int(descriptors)}
    if window_mode and window_mode != "不使用":
        if not int(stride) < int(topk) < int(window_topk):
            return None, "滑動視窗需要 Stride < Top-K < Sliding Window Top-K，請調整後再執行。"
        payload.update({"sliding_reranking_type": window_mode,
                        "sliding_topk": int(window_topk), "sliding_stride": int(stride)})
    try:
        if image:
            image_path = Path(image)
            with image_path.open("rb") as image_file:
                response = requests.post(
                    f"{API_URL}/api/run-upload",
                    data=payload,
                    files={"image": (image_path.name, image_file, mimetypes.guess_type(image_path.name)[0] or "image/jpeg")},
                    timeout=7200,
                )
        else:
            response = requests.post(f"{API_URL}/api/run", json=payload, timeout=7200)
        body = response.json()
        if response.status_code >= 400:
            return None, f"執行失敗：{body.get('detail', body)}"
        qpath = image if image else get_images(dataset, int(query_index or 0), [])[0]
        body["_query_path"] = qpath
        note = ("已使用上傳圖片抽取 Git 原版 DINOv2 + AMES detector Query 特徵，並對資料集 Gallery 全域特徵檢索後執行 LOCORE 重排。" if image
                else "已依 Git 原版流程使用資料集預先計算的 Query 特徵、Top-K 索引與標註完成推論。")
        if body.get("score_type", "").startswith("sliding-window"):
            note += " 分數欄顯示每張候選圖最後一次參與視窗時的融合分數；不同視窗的分數不可直接互相比較。"
        return body, note
    except (requests.RequestException, ValueError) as exc:
        return None, f"後端請求失敗：{exc}"


def start_full_evaluation(datasets, topk, alpha, temperature, descriptors):
    if not datasets:
        return None, "請至少選擇一個資料集。", gr.update(active=False)
    payload = {"datasets": datasets, "topk": int(topk), "alpha": alpha,
               "temperature": temperature, "num_descriptors": int(descriptors)}
    try:
        response = requests.post(f"{API_URL}/api/evaluate", json=payload, timeout=15)
        body = response.json()
        if response.status_code >= 400:
            return None, f"無法開始評測：{body.get('detail', body)}", gr.update(active=False)
        return body["job_id"], "已開始完整評測。CPU 環境可能需要數分鐘，進度會自動更新。", gr.update(active=True)
    except (requests.RequestException, ValueError) as exc:
        return None, f"評測服務連線失敗：{exc}", gr.update(active=False)


def poll_full_evaluation(job_id):
    if not job_id:
        return "尚未開始完整評測。", "", gr.update(active=False)
    try:
        response = requests.get(f"{API_URL}/api/evaluate/{job_id}", timeout=15)
        response.raise_for_status()
        job = response.json()
    except requests.RequestException as exc:
        return f"讀取評測進度失敗：{exc}", "", gr.update(active=False)
    if job["status"] == "running":
        progress = job.get("progress") or {}
        if not progress:
            return "評測準備中…", "", gr.update(active=True)
        return (f"執行中：{progress.get('dataset','')} Query {progress.get('completed_queries',0)} / "
                f"{progress.get('total_queries',0)}；已完成資料集 {progress.get('datasets_completed',0)} / "
                f"{progress.get('datasets_total',0)}。", "", gr.update(active=True))
    if job["status"] in {"failed", "interrupted"}:
        return f"評測未完成：{job.get('error','未知錯誤')}", "", gr.update(active=False)
    if job.get("ranking_scope") != "full_gallery":
        return "此筆記錄僅計算 Top-K 候選，未涵蓋整套 Gallery。", "", gr.update(active=False)
    return "全 Gallery 評測完成。", format_evaluation_results(job), gr.update(active=False)


def format_evaluation_results(job):
    lines = ["## 完整資料集評測結果", "", "使用官方 ROxford/RParis Easy、Medium、Hard ground truth 與官方 trapezoidal AP；Benchmark mAP = (Medium mAP + Hard mAP) / 2。前 K 名由 LOCORE 重排，其餘 Gallery 保留初始全域排名；AP 在整套 Gallery 排名上計算。", "", "| 資料集 | Queries | Easy mAP | Medium mAP | Hard mAP | Benchmark mAP | R@1 / R@5 / R@10 (M) |", "|---|---:|---:|---:|---:|---:|---|"]
    for name, metrics in job.get("results", {}).items():
        recall = " / ".join(f"{x:.2f}%" for x in metrics["medium_recall_at_1_5_10"])
        lines.append(f"| {name} | {metrics['query_count']} | {metrics['easy_map']:.3f}% | {metrics['medium_map']:.3f}% | {metrics['hard_map']:.3f}% | **{metrics['benchmark_map']:.3f}%** | {recall} |")
    lines.extend(["", f"LOCORE 重排 Top-K：{next(iter(job.get('results', {}).values()), {}).get('topk', '—')} · 總耗時：{job.get('elapsed_seconds', 0):.1f} 秒。mAP 使用全 Gallery 排名計算。"])
    return "\n".join(lines)


def restore_latest_evaluation():
    try:
        response = requests.get(f"{API_URL}/api/evaluate-latest", timeout=15)
        response.raise_for_status()
        job = response.json()
    except requests.RequestException:
        return None, "尚未有完整評測紀錄。", "", gr.update(active=False)
    if job["status"] == "completed" and job.get("ranking_scope") == "full_gallery":
        return job["job_id"], "已載入最近一次完整評測結果。", format_evaluation_results(job), gr.update(active=False)
    if job["status"] == "completed":
        return job["job_id"], "舊版記錄只計算 Top-K 候選；請重新執行以計算全 Gallery mAP。", "", gr.update(active=False)
    if job["status"] == "running":
        progress = job.get("progress") or {}
        note = f"評測執行中：{progress.get('dataset','準備中')} Query {progress.get('completed_queries',0)} / {progress.get('total_queries',0)}。"
        return job["job_id"], note, "", gr.update(active=True)
    return job.get("job_id"), f"最近一次評測未完成：{job.get('error','')}", "", gr.update(active=False)


def page_content(page: str, result: dict | None, dataset: str):
    if page == "儀表板":
        s = status(dataset)
        files = "、".join(x["name"] for x in s.get("files", []) if x["exists"]) or "尚未就緒"
        return f"## 系統概況\n\n**模型：** LOCORE Base　 ·  **裝置：** {str(s.get('device','CPU')).upper()}　 ·  **資料集：** {dataset.upper()}　 ·  **狀態：** {'就緒' if s.get('ready') else '待設定'}\n\n**已確認資產：** {files}\n\n最近一次執行：{result.get('query_index') if result else '尚無執行紀錄'}。"
    if page == "影像輸入":
        return "## Query 與參數\n\n可選擇 Dataset Query Index 使用官方預先計算特徵，或上傳圖片作為實際 Query。上傳圖片會依 Git 的 DINOv2 + AMES detector 特徵抽取流程產生全域與局部特徵，先搜尋所選資料集 Gallery，再執行 LOCORE 重排。"
    if not result:
        return "## 尚無執行結果\n\n請先到「影像輸入」頁選擇查詢並執行 LOCORE。"
    if page == "初始檢索":
        rows = result.get("initial_results", [])
        note = ("未啟用 Sliding Window 時，LOCORE 只重排這批 Top-K 候選；兩頁圖片集合相同是正常的，請比較名次與順序。\n\n"
                if not result.get("window_trace") else "Sliding Window 可從較大的候選池重新選出前 K 名；請比較圖片與名次。\n\n")
        return "## LOCORE 前：全域初始排序\n\n" + note + ("| 名次 | Gallery ID | 全域相似度 |\n|---:|---:|---:|\n" + "\n".join(f"| {x['rank']} | {x['gallery_id']} | {x['score']:.6f} |" for x in rows[:30]) if rows else "未提供初始排序資料。")
    if page == "特徵分析":
        f = result.get("feature_summary", {})
        levels = f.get("heatmap_levels", [])
        ramp = "▁▂▃▄▅▆▇█"
        heatmap = "\n".join(f"{i:02d} {''.join(ramp[min(7, max(0, int(v)))] for v in row)}" for i, row in enumerate(levels))
        magnitudes = f.get("descriptor_mean_abs", [])
        strongest = sorted(enumerate(magnitudes, 1), key=lambda x: x[1], reverse=True)[:5]
        strongest_rows = "\n".join(f"| {i} | {v:.6f} |" for i, v in strongest) or "| — | — |"
        return f"## 本次 Query 的實際輸入特徵\n\n- 全域向量：**{f.get('global_dimension','—')} 維**；L2 範數 **{f.get('global_l2_norm','—')}**\n- 局部描述子：**{f.get('valid_local_descriptors','—')} / {f.get('local_descriptors','—')}** 個有效\n- 每個局部描述子：**{f.get('local_feature_dimension','—')} 維**；整體平均絕對值 **{f.get('local_mean_abs','—')}**\n\n### 局部特徵幅度圖\n\n每列代表一個 Query 描述子，32 欄各彙整 24 維的平均絕對值；字元越亮代表相對幅度越高。它呈現抽出的特徵數值，並非模型注意力或影像熱區。\n\n```text\n{heatmap or '尚無特徵圖'}\n```\n\n### 幅度最高的描述子\n\n| 描述子序號 | 平均絕對值 |\n|---:|---:|\n{strongest_rows}"
    if page == "序列分析":
        f, s = result.get("feature_summary", {}), result.get("sequence_summary", {})
        candidates = s.get("gallery_candidates", "—")
        per_call = s.get("model_candidates_per_call", "—")
        per_segment = s.get("tokens_per_image_including_sep", "—")
        total = s.get("total_tokens", "—")
        global_part = "1 個 global + " if s.get("has_global_token") else ""
        window = s.get("attention_window")
        if isinstance(window, list):
            window = ", ".join(str(x) for x in window)
        return f"## Longformer 本次輸入序列\n\n- Query 區段：{global_part}**{s.get('local_tokens_per_image','—')} 個局部 token** + 1 個 SEP\n- 每張候選 Gallery：相同結構，合計每張 **{per_segment} tokens**\n- 初始候選池：**{candidates} 張**；每次 Longformer 前向計算納入 **{per_call} 張** Gallery\n- 該次實際序列長度：**({per_call} + 1 個 Query) × {per_segment} = {total} tokens**\n- Query 局部 token：**{s.get('query_valid_local_tokens','—')} 有效 + {s.get('query_padded_local_tokens','—')} padding**；padding 仍佔序列位置，但會由 mask 排除\n\n### 注意力與位置設定\n\n- SEP token 使用全域注意力：**{'啟用' if s.get('separator_global_attention') else '未啟用'}**\n- Query 區段全域注意力：**{'啟用' if s.get('query_global_attention') else '未啟用'}**\n- Longformer attention window：**{window if window is not None else '模型預設'}**\n- 位置編碼模式：**{s.get('position_type','—')}**\n\n以上 token 數與設定取自這次實際組好的模型 batch / 載入模型。滑動視窗模式下，候選池可能大於單次前向計算的候選數；不顯示不存在的注意力權重。"
    if page == "滑動視窗":
        windows = result.get("window_trace", [])
        c = result.get("run_config", {})
        if not windows:
            return "## 滑動視窗處理\n\n本次執行未啟用 sliding-window reranking。可至影像輸入的進階設定選擇窗口順序後重新執行。"
        initial_ids = [row["gallery_id"] for row in result.get("initial_results", [])]
        final_ids = [row["gallery_id"] for row in result.get("results", [])]
        top_changes = sum(before != after for before, after in zip(initial_ids, final_ids))
        changed_steps = [str(i) for i, window in enumerate(windows, 1) if window["changed_positions"]]
        top_note = (f"最終前 {len(final_ids)} 名與初始排序相同；窗口內的變動沒有影響最終顯示的前 {len(final_ids)} 名。"
                    if top_changes == 0 else f"最終前 {len(final_ids)} 名有 **{top_changes}** 個位置與初始排序不同。")
        return (f"## 滑動視窗處理\n\n**順序：** {c.get('sliding_reranking_type')}　 **視窗數：** {len(windows)}\n\n"
                f"{top_note}\n\n**有位置變動的步驟：** {', '.join(changed_steps) if changed_steps else '無'}。"
                "按上方按鈕可逐步對照候選圖片；名次是當下候選池中的位置。\n\n"
                "| 步驟 | 候選位置起點 | 候選位置終點 | 視窗內位置變更數 |\n|---:|---:|---:|---:|\n"
                + "\n".join(f"| {i} | {w['start'] + 1} | {w['end']} | {w['changed_positions']} |" for i, w in enumerate(windows, 1)))
    if page == "最終排序":
        rows = result.get("rank_comparison", [])
        score_note = "**分數定義：** 每張候選圖最後一次參與視窗時的 global-local 融合分數；候選圖可能來自不同視窗，因此分數不可跨視窗作全域比較。\n\n" if result.get("score_type", "").startswith("sliding-window") else "**分數定義：** global-local 融合分數，可在本次候選集合內比較。\n\n"
        return "## 初始與最終名次對照\n\n" + score_note + ("| Gallery ID | 初始名次 | 最終名次 | 名次變化（正值代表上升） |\n|---:|---:|---:|---:|\n" + "\n".join(f"| {x['gallery_id']} | {x['initial_rank'] or '—'} | {x['final_rank']} | {x['rank_change']:+d} |" for x in rows[:100]) if rows else "沒有排序對照。")
    if page == "評估":
        m = result.get("metrics") or {}
        return f"## 單一查詢評估\n\n- Precision@K：**{m.get('precision_at_k', 0):.4f}**\n- Recall@K：**{m.get('recall_at_k', 0):.4f}**\n- AP@K：**{m.get('average_precision_at_k', 0):.4f}**\n- K 內相關影像：**{m.get('relevant_in_k', 0)} / {m.get('positive_count', 0)}**\n- 推論耗時：**{result.get('elapsed_seconds', 0):.3f} 秒**\n\n> {m.get('label', '單一查詢指標')}。完整資料集 mAP 請使用下方 Benchmark 評測。"
    return ""


def window_step_content(result: dict | None, dataset: str, step: int):
    windows = (result or {}).get("window_trace", [])
    if not windows:
        return "尚無滑動視窗結果。", [], [], []
    index = min(max(int(step or 1) - 1, 0), len(windows) - 1)
    window = windows[index]
    before = window.get("before_gallery_ids", [])
    after = window.get("after_gallery_ids", [])
    if not before or not after:
        return "此結果尚未記錄逐張圖片的名次，請重新執行推論。", [], [], []
    start = window["start"]
    before_ranks = {gid: start + rank for rank, gid in enumerate(before, 1)}
    after_ranks = {gid: start + rank for rank, gid in enumerate(after, 1)}
    _, paths = get_images(dataset, int(result.get("query_index", 0)), list(dict.fromkeys(before + after)), result)
    image_paths = dict(paths)

    def movement(gid):
        change = before_ranks[gid] - after_ranks[gid]
        return f"↑{change}" if change > 0 else f"↓{-change}" if change < 0 else "—"

    def gallery(ids):
        return [(image_paths[gid], f"#{before_ranks[gid]} → #{after_ranks[gid]} {movement(gid)} · Gallery {gid}")
                for gid in ids if image_paths.get(gid)]

    rows = [[gid, before_ranks[gid], after_ranks[gid], movement(gid)] for gid in after]
    summary = (f"### 窗口 {index + 1} / {len(windows)}\n\n"
               f"當下候選池位置 **#{start + 1}–#{window['end']}**，"
               f"其中 **{window['changed_positions']}** 個位置更換了圖片。"
               "↑ 表示上升，↓ 表示下降；同張圖片在下個窗口可能再次移動。")
    return summary, gallery(before), gallery(after), rows


def ranking_view(page: str, result: dict | None, dataset: str):
    if not result or page not in {"初始檢索", "最終排序"}:
        return "", None, [], []
    initial = page == "初始檢索"
    rows = result.get("initial_results" if initial else "results", [])
    ids = [int(row["gallery_id"]) for row in rows]
    query_path, paths = get_images(dataset, int(result.get("query_index", 0)), ids, result)
    image_paths = dict(paths)
    gallery = []
    for row in rows:
        gid = int(row["gallery_id"])
        path = image_paths.get(gid)
        if path:
            caption = f"#{row['rank']} · Gallery {gid}"
            if row.get("score") is not None:
                caption += f" · {row['score']:.4f}"
            gallery.append((path, caption))
    table = [[row["rank"], row["gallery_id"],
              Path(image_paths[row["gallery_id"]]).name if image_paths.get(row["gallery_id"]) else "—",
              "" if row.get("score") is None else f"{row['score']:.6f}"] for row in rows]
    heading = ("### 初始檢索圖片 · 全域相似度排序" if initial
               else "### 最終排序圖片 · LOCORE 重排後")
    return heading, result.get("_query_path") or query_path, gallery, table


def export_csv(result: dict | None):
    if not result:
        return None
    import csv, tempfile
    rows = result.get("results", [])
    ids = [int(row["gallery_id"]) for row in rows]
    _, paths = get_images(result.get("dataset", "roxford5k"), int(result.get("query_index", 0)), ids, result)
    image_paths = dict(paths)
    path = Path(tempfile.gettempdir()) / "locore-ranking.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "gallery_id", "filename", "score"])
        for row in rows:
            image_path = image_paths.get(int(row["gallery_id"]))
            filename = Path(image_path).name if image_path else ""
            writer.writerow([row["rank"], row["gallery_id"], filename, row.get("score")])
    return str(path)


CSS = """
:root{--ink:#20313b;--muted:#6f818a;--line:#dce5e8;--teal:#087f82;--paper:#f3f7f6;--body-text-color:#20313b;--body-text-color-subdued:#6f818a;--block-background-fill:#fff;--background-fill-primary:#fff;--background-fill-secondary:#f7faf9}
body,.gradio-container{font-family:Arial,sans-serif!important;background:var(--paper)!important;color:#20313b!important}
.gradio-container{--body-text-color:#20313b!important;--body-text-color-subdued:#6f818a!important;--block-background-fill:#fff!important;--block-label-text-color:#52666f!important;--background-fill-primary:#fff!important;--background-fill-secondary:#f7faf9!important;max-width:1700px!important;padding:0 24px 22px!important;color:#20313b!important}
.topbar{display:flex;justify-content:space-between;align-items:center;padding:16px 2px;border-bottom:1px solid var(--line);margin-bottom:18px}
.brand{font-weight:800;font-size:17px;color:#17323a}.brand small{display:block;color:var(--muted);font-size:9px;letter-spacing:.12em;margin-top:3px}
.navlabel,.eyebrow{color:#71858d;font-size:10px;letter-spacing:.13em}.shell{background:#fff!important;border:1px solid var(--line)!important;border-radius:12px;padding:16px;box-shadow:0 5px 18px #19353d08}
.side-shell{min-height:620px}.page-title{font-size:24px;margin:0 0 5px}.gradio-container button{background:#f5f9f8!important;color:#35505a!important;border:1px solid #d8e2e5!important}
.gradio-container button.primary{background:#087f82!important;color:white!important;border:0!important;font-weight:700}
.gradio-container .block{background:#fff!important;border-color:var(--line)!important}.gradio-container input,.gradio-container textarea{background:white!important;color:var(--ink)!important}
.gradio-container label,.gradio-container p,.gradio-container h1,.gradio-container h2,.gradio-container h3,.gradio-container .prose,.gradio-container .markdown,.gradio-container [data-testid="markdown"]{color:#20313b!important}
.gradio-container .prose{color:#435b64!important}.navbtn button{text-align:left!important;justify-content:flex-start!important;width:100%}
"""

with gr.Blocks(title="LOCORE · Visualization Playground", theme=gr.themes.Soft(primary_hue="teal", neutral_hue="gray"), css=CSS) as demo:
    result_state = gr.State(None)
    evaluation_job = gr.State(None)
    selected_page = gr.State("儀表板")
    gr.HTML("<div class='topbar'><div class='brand'>LOCORE<small>IMAGE RE-RANKING LAB</small></div><div class='navlabel'>VISUALIZATION PLAYGROUND · RESEARCH EDITION</div></div>")
    with gr.Row(equal_height=True):
        with gr.Column(scale=1, min_width=205):
            with gr.Group(elem_classes="shell side-shell"):
                gr.HTML("<div class='eyebrow'>功能導覽 / NAVIGATION</div>")
                navs = [gr.Button(f"{icon}　{name}", elem_classes="navbtn") for icon, name in zip(["⌂","＋","◉","▦","▤","▥","⇄","▧"], PAGES)]
                gr.Markdown("**模型**　LOCORE Base  \n**資料集**　官方資料集 / 自訂資料夾  \n**執行裝置**　CPU", elem_classes="section-hint")
                refresh = gr.Button("↻ 重新檢查模型狀態")
                status_box = gr.Markdown()
        with gr.Column(scale=3, min_width=500):
            title = gr.Markdown("# 儀表板", elem_classes="page-title")
            desc = gr.Markdown("系統、模型與最近一次執行概況。")
            # Input form remains mounted so the model can be run from its dedicated page.
            with gr.Group(elem_classes="shell", visible=False) as input_page:
                gr.Markdown("## 影像與參數設定")
                with gr.Row():
                    image = gr.Image(label="上傳 Query 圖片（上傳後會實際推論）", type="filepath", height=175, sources=["upload"])
                    with gr.Column():
                        dataset = gr.Dropdown(DATASETS, value="roxford5k", label="資料集或資料夾")
                        query = gr.Number(value=0, precision=0, minimum=0, label="Dataset Query Index")
                with gr.Row():
                    topk = gr.Slider(10,100,value=100,step=10,label="Top-K")
                    alpha = gr.Slider(0,1,value=0.5,step=.05,label="Alpha")
                    temperature = gr.Slider(.01,1,value=.1,step=.01,label="Temperature")
                with gr.Accordion("進階設定", open=False):
                    with gr.Row():
                        descriptors = gr.Dropdown([23,48,98],value=48,label="局部描述子數")
                        window_mode = gr.Dropdown(["不使用","end-to-start","start-to-end","start-to-end-to-start","end-to-start-to-end"],value="end-to-start",label="Sliding Window 順序")
                    with gr.Row():
                        window_topk = gr.Slider(100,1000,value=400,step=50,label="Sliding Window Top-K")
                        stride = gr.Slider(5,95,value=50,step=5,label="Stride")
                run = gr.Button("執行 LOCORE 推論　→", variant="primary")
                run_note = gr.Markdown(OFFICIAL_QUERY_HELP)
            with gr.Group(elem_classes="shell", visible=False) as output_page:
                ranking_heading = gr.Markdown()
                query_preview = gr.Image(label="本次實際使用的 Query 圖片", height=190, interactive=False)
                result_gallery = gr.Gallery(label="候選影像", columns=5, height=390, object_fit="contain", allow_preview=True)
                results_table = gr.Dataframe(headers=["名次", "Gallery ID", "檔名", "分數"], datatype=["number", "number", "str", "str"], interactive=False)
                download = gr.DownloadButton("匯出最終排名 CSV")
            with gr.Group(elem_classes="shell", visible=False) as evaluation_panel:
                gr.Markdown("## 完整資料集 Benchmark 評測")
                gr.Markdown("對所選資料集的所有 Query 執行 LOCORE，將 Top-K 前綴重排、其餘候選沿用全域初始次序，再對整套 Gallery 排名依官方 Easy / Medium / Hard 標註計算 mAP。此流程使用一般 reranking，不啟用成本較高的 sliding-window 模式。")
                evaluation_datasets = gr.CheckboxGroup(DATASETS, value=DATASETS, label="評測資料集")
                evaluate_button = gr.Button("開始完整資料集評測", variant="primary")
                evaluation_progress = gr.Markdown("尚未開始完整評測。")
                evaluation_results = gr.Markdown()
                evaluation_timer = gr.Timer(4, active=False)
            with gr.Group(elem_classes="shell", visible=False) as window_button_group:
                show_window_images = gr.Button("顯示圖片排名變化", variant="primary")
                gr.Markdown("需要時再載入逐窗口縮圖；不會重新執行模型。")
            with gr.Group(elem_classes="shell", visible=False) as window_panel:
                window_step = gr.Slider(1, 1, value=1, step=1, label="窗口步驟", interactive=False)
                window_summary = gr.Markdown("尚無滑動視窗結果。")
                with gr.Row():
                    window_before = gr.Gallery(label="處理前順序", columns=5, height=350, object_fit="contain", allow_preview=True)
                    window_after = gr.Gallery(label="處理後順序", columns=5, height=350, object_fit="contain", allow_preview=True)
                window_table = gr.Dataframe(headers=["Gallery ID", "處理前名次", "處理後名次", "變動"],
                                            datatype=["number", "number", "number", "str"], interactive=False)
            details = gr.Markdown(page_content("儀表板", None, "roxford5k"))
            gr.Markdown("**模型流程**　影像輸入 → 全域初始檢索 → 特徵/序列分析 → 滑動視窗 → 最終排序 → 評估")

    def render_page(page, result, ds):
        intros = {"儀表板":"系統、模型與最近一次執行概況。","影像輸入":"選擇查詢、資料集與 LOCORE 推論參數。","初始檢索":"查看 LOCORE 重排前的全域檢索候選。","特徵分析":"查看模型實際使用的全域與局部特徵規格。","序列分析":"檢視傳入 Longformer 的序列組成。","滑動視窗":"檢視本次 sliding-window 的窗口位置及排序變更。","最終排序":"比較初始名次與 LOCORE 最終名次。","評估":"查看所選 Query 的標註指標與推論耗時。"}
        summary = page_content(page,result,ds)
        if page == "儀表板":
            return (f"# {page}", intros[page], summary, gr.update(visible=False),
                    gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False))
        if page == "影像輸入":
            return (f"# {page}", intros[page], summary, gr.update(visible=True),
                    gr.update(visible=False), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False))
        return (f"# {page}", intros[page], summary, gr.update(visible=False),
                gr.update(visible=page in {"初始檢索", "最終排序"}), gr.update(visible=page == "評估"),
                gr.update(visible=page == "滑動視窗" and bool((result or {}).get("window_trace"))),
                gr.update(visible=False))

    def open_window_page(page, result, ds):
        windows = (result or {}).get("window_trace", []) if page == "滑動視窗" else []
        if not windows:
            return gr.update(visible=False), gr.update(maximum=1, value=1, interactive=False), "尚無滑動視窗結果。", [], [], []
        first_change = next((index for index, window in enumerate(windows, 1)
                             if window.get("changed_positions", 0) > 0), 1)
        return (gr.update(visible=True), gr.update(maximum=len(windows), value=first_change, interactive=True),
                *window_step_content(result, ds, first_change))

    for button, page in zip(navs, PAGES):
        button.click(lambda p=page: p, outputs=selected_page).then(
            render_page, [selected_page,result_state,dataset],
            [title,desc,details,input_page,output_page,evaluation_panel,window_button_group,window_panel]).then(
            ranking_view, [selected_page,result_state,dataset],
            [ranking_heading,query_preview,result_gallery,results_table])
    def dataset_changed(ds):
        custom = ds.startswith("folder:")
        return (None, "影像輸入", *render_page("影像輸入", None, ds), "", None, [], [],
                FOLDER_QUERY_HELP if custom else OFFICIAL_QUERY_HELP,
                gr.update(visible=not custom, value=0))

    dataset.input(dataset_changed, dataset,
                  [result_state, selected_page, title, desc, details, input_page, output_page,
                   evaluation_panel, window_button_group, window_panel, ranking_heading, query_preview, result_gallery,
                   results_table, run_note, query])

    def update_stride(topk_value, mode, current_stride):
        maximum = int(topk_value) - 5 if mode and mode != "不使用" else 100
        return gr.update(maximum=maximum, value=min(int(current_stride), maximum))

    gr.on([topk.change, window_mode.change], update_stride, [topk, window_mode, stride], stride,
          queue=False, show_progress="hidden")

    def execute(*args):
        result, note = run_model(*args)
        if not result:
            gr.Warning(note)
            return None, note, "", None, [], [], "影像輸入", *render_page("影像輸入",None,args[1])
        gr.Info("LOCORE 推論完成。")
        return result,note,*ranking_view("最終排序",result,args[1]),"最終排序",*render_page("最終排序",result,args[1])
    run.click(execute,[image,dataset,query,topk,alpha,temperature,descriptors,window_mode,window_topk,stride],
              [result_state,run_note,ranking_heading,query_preview,result_gallery,results_table,selected_page,title,desc,
               details,input_page,output_page,evaluation_panel,window_button_group,window_panel])
    show_window_images.click(open_window_page, [selected_page,result_state,dataset],
                             [window_panel,window_step,window_summary,window_before,window_after,window_table])
    window_step.change(window_step_content, [result_state,dataset,window_step],
                       [window_summary,window_before,window_after,window_table])
    evaluate_button.click(start_full_evaluation,[evaluation_datasets,topk,alpha,temperature,descriptors],[evaluation_job,evaluation_progress,evaluation_timer])
    evaluation_timer.tick(poll_full_evaluation,evaluation_job,[evaluation_progress,evaluation_results,evaluation_timer])
    def refresh_datasets(ds):
        choices = dataset_choices()
        available = {value for _, value in choices}
        selected = ds if ds in available else "roxford5k"
        ready = status(selected).get("ready")
        return gr.update(choices=choices, value=selected), f"就緒狀態：{'已就緒' if ready else '待設定'}。"

    refresh.click(refresh_datasets, dataset, [dataset, status_box])
    download.click(export_csv,result_state,download)
    demo.load(refresh_datasets, dataset, [dataset, status_box])
    demo.load(restore_latest_evaluation,outputs=[evaluation_job,evaluation_progress,evaluation_results,evaluation_timer])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1,max_size=8)
    demo.launch(server_name="0.0.0.0",server_port=7860,allowed_paths=[str(IMAGE_ROOT), str(CUSTOM_DATASET_ROOT)])
