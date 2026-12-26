# LOCORE Visualization Playground

LOCORE Playground 使用 Gradio 前端、FastAPI 後端和 Docker Compose。官方模型程式碼以 Git submodule 固定版本；模型權重和 Revisited Oxford/Paris 資料需另外取得並放到指定位置。

## 啟動

初次取得專案時，先下載官方程式碼 submodule，並建立本機設定：

```powershell
git submodule update --init --recursive
Copy-Item .env.example .env
```

確認 `.env` 的 `LOCORE_OFFICIAL_REPO_ROOT` 指向官方程式碼目錄；再依「必要模型及資料」取得資產。Docker Desktop 啟動後，執行：

```powershell
docker compose up --build
```

- 前端介面：<http://localhost:7860>
- 後端 API 文件：<http://localhost:8000/docs>
- 後端健康狀態：<http://localhost:8000/health>

停止服務：

```powershell
docker compose down
```

## 服務分工

- `frontend/`：操作介面、參數輸入、狀態與結果呈現。
- `backend/`：FastAPI、資料檔案檢查、推論 API 入口。
- `config.yaml`：資料集、裝置與推論參數。容器內掛載的路徑已映射至 `/opt/LongContextReranker`、`/models`、`/data`、`/longformer`。
- `docker-compose.yml`：建立兩個服務及前後端網路；本機官方程式碼目錄由 `.env` 的 `LOCORE_OFFICIAL_REPO_ROOT` 指定。

## 功能與推論

API 提供 `/health`、`/api/config`、`/api/status`、`/api/run`、`/api/run-upload` 及背景完整評測 `/api/evaluate`、`/api/evaluate/{job_id}`。前端包含 ROxford/Paris 切換、Dataset Query index、上傳 Query 圖片、Top-K、Alpha、Temperature，以及 Local descriptors、Sliding Window 順序/Top-K/stride 進階參數。切換資料集時會重新檢查該資料集並清除先前結果。

自訂資料集可放在專案的 `datasets/`，每套資料放一個子資料夾，支援巢狀圖片目錄。也可以在 `.env` 設定 `LOCORE_DATASET_ROOT_HOST` 指向另一個資料集根目錄，並重新建立 Docker 容器。新增資料夾後，重新整理頁面即可在「影像輸入」的「資料集或資料夾」選單選取，並上傳 Query 圖片。首次查詢會為所選資料夾建立特徵快取。

啟用 Sliding Window 時，設定需符合 `Stride < Top-K < Sliding Window Top-K`。降低 Top-K 時，前端會在需要時同步下調 Stride。推論完成或失敗會顯示通知。

`/api/run` 使用官方資料集預先計算的 Query/Gallery 特徵與 Top-K 索引。`/api/run-upload` 呼叫 Git 原版 DINOv2 ViT-B/14 Reg 與 AMES `SpatialAttention2d` detector，沿用官方正規化、patch 對齊和全域/局部特徵定義。上傳 Query 和 Gallery 會以 `config.yaml` 的 `dinov2_imsize`（預設 224）使用同一抽取器；首次對某資料集上傳時，系統會建立獨立 Gallery 特徵快取到 `feature-cache/`，後續直接重用。上傳圖沒有官方 Query 標註，因此不顯示 Precision/Recall/AP。結果頁顯示實際上傳圖，候選縮圖依官方 `imlist` 對應。滑動視窗模式會顯示候選最後一次參與視窗時的融合分數，並提醒不同視窗分數不可全域比較。

DINOv2 Hub 原始碼與預訓練權重快取在 `torch-cache/`，AMES detector 使用官方程式碼目錄中的 `checkpoints/dinov2_detector.pt`。初次建置或第一次下載模型需網路連線；CPU 上處理上傳圖片及 reranking 會較慢。

後端以 CPU 執行；首次推論會載入模型權重，耗時較久。若沒有完整 CUDA-enabled PyTorch 容器，請保持 `device: cpu`。

## 本機執行紀錄

已在 Docker Compose 中完成真實模型推論：ROxford5k Query 0 與 RParis6k Query 0 各回傳 100 個候選。這兩次採用 `end-to-start` sliding-window 設定；官方此模式只定義排名順序，不提供可比較分數。前端 `http://localhost:7860` 與後端 `http://localhost:8000` 目前可用，後端健康檢查通過。此環境以 CPU 推論，時間較長。

Revisited Oxford/Paris 的人臉模糊原圖已掛載，介面可顯示 Query 與候選縮圖。此主機只有 Intel Iris Xe，且 Docker 映像使用 CPU 版 PyTorch，沒有 NVIDIA/CUDA 裝置，因此目前不能啟用 CUDA。若要使用 GPU，需改用具備 NVIDIA GPU、驅動、NVIDIA Container Toolkit 與相容 CUDA PyTorch 的主機/映像。

### 完整 benchmark 評測

完整評測對每個 Query 的 Top-100 前綴執行 LOCORE reranking，並保留整個 Gallery 中其餘影像的初始全域排序；官方 trapezoidal AP 在完整 Gallery 排名上計算。ROxford5k 與 RParis6k 各有 70 筆 Query。這與只截取 Top-100 候選計算 AP 不同。

最近一次完整 Gallery 評測（Top-K=100、Alpha=0.5、Temperature=0.1、每筆 48 個 local descriptors；CPU 執行約 27 分鐘）結果如下。每個資料集包含 70 個 Query，官方 benchmark mAP = (Medium mAP + Hard mAP) / 2。

| Dataset | Easy mAP | Medium mAP | Hard mAP | Benchmark mAP |
| --- | ---: | ---: | ---: | ---: |
| ROxford5k | 99.290 | 89.742 | 80.462 | 85.102 |
| RParis6k | 96.100 | 92.104 | 83.480 | 87.792 |

此數字按完整 Gallery 排名計算 AP：LOCORE 重排初始全域排序的前 100 名，其他 Gallery 項目保留原始順序；不是只對 Top-100 截斷列表計算。每次完整評測的結果、參數和進度會保存在 `results/evaluation-*.json`，介面評估頁會自動載入最新結果。

## 八個操作頁面

側欄提供可切換的儀表板、影像輸入、初始檢索、特徵分析、序列分析、滑動視窗、最終排序與評估頁。各分析頁讀取同一次實際推論回傳的資料；尚未執行前會顯示提示，不填入示例數字。

- **儀表板**：模型/裝置/資料集就緒狀態及最近一次查詢。
- **影像輸入**：可用 Dataset Query index，或上傳圖片作為 Query。上傳圖使用 Git 原版 DINOv2 + AMES detector 特徵抽取流程，依全域 Gallery 特徵檢索候選並交由 LOCORE 重排。另可設定 Top-K、Alpha、Temperature、局部描述子及視窗參數。
- **初始檢索**：依 LOCORE 前的全域相似度順序顯示候選圖片、分數及 Gallery ID；切換至最終排序時會改用重排後順序。
- **特徵分析**：顯示本次實際特徵維度、描述子數與有效描述子數，並以實際局部特徵值呈現 48 × 32 幅度圖（非模型注意力圖）。
- **序列分析**：說明輸入 Longformer 的 global/local 特徵組成。
- **滑動視窗**：滑動模式啟用時列出窗口範圍與窗口內排序變更。按「顯示圖片排名變化」後，才載入縮圖並開啟步驟滑桿，逐窗口對照處理前後的候選圖片、當下名次與升降方向；不會重新執行模型。未啟用時會清楚提示。
- **最終排序**：對照初始與最終名次，正向名次變化表示上升。
- **評估**：以官方 ground truth 計算所選 Query 的 Precision@K、Recall@K、AP@K 和推論時間，並可匯出 CSV；另提供全資料集 Easy/Medium/Hard mAP 與 Recall@K。完整評測使用一般 Top-K reranking，不執行成本較高的 sliding-window 模式，並對全 Gallery 次序計算 AP。

## 必要模型及資料

狀態頁檢查模型、設定及所選資料集的下列項目：

- `checkpoints/dinov2_locore_base/model.safetensors`
- `longformer-base-5120/config.json`
- 查詢/資料庫 DINOv2 局部特徵 HDF5
- 查詢/資料庫全域特徵檔
- Top-K 索引 pickle
- Revisited Oxford/Paris ground-truth pickle

資料根目錄分為 `feature_root`（HDF5 特徵與 ground truth）、`index_root`（Top-K 索引）及 `image_root`（Oxford/Paris 原圖）。影像需放在官方程式碼目錄的 `data/datasets/{roxford5k,rparis6k}/jpg/`，檔名須符合 ground-truth pickle 中的官方 `imlist`。官方 RevisitOP 下載程式使用 Oxford/Paris 的人臉模糊版本；本專案掛載該目錄供縮圖呈現。Docker 以唯讀方式掛載 checkpoint、資料、影像、Longformer 權重及官方程式碼。

### GitHub 資產注意事項

大型模型和資料不直接寫入 Git 歷史，而是以低於 GitHub Release 單檔限制的 tar 附件發布；這樣可保留可瀏覽的程式碼倉庫，也避免 Git LFS 額度。資產包包含 LOCORE/AMES 權重、Longformer 權重和設定、預先計算特徵、資料索引、Revisited Oxford/Paris 圖片，以及 DINOv2 Hub 程式與權重快取。GitHub Release 單檔必須低於 2 GiB，整個 Release 沒有總容量限制。[GitHub Release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)

程式版本 `v1.0.2` 沿用 [`assets-v1.0.0`](https://github.com/st786312-a11y/locore-playground/releases/tag/assets-v1.0.0) 的模型與資料包，不重複上傳約 9 GB 的附件。在私人倉庫的該 Release 下載全部 `locore-assets-*.tar` 和 `SHA256SUMS.txt`，放進 `release-assets/`，再從專案根目錄執行：

```powershell
.\scripts\restore_assets.ps1
```

若本機已透過 Git 登入 GitHub，也可用 `python scripts/download_release_assets.py` 下載最近一個含資產包的 Release；此腳本需要 Python 的 `requests` 套件。

腳本會先驗證 SHA-256，再把檔案解壓至 `LongContextReranker/` 和 `torch-cache/`。不包含可重新產生的 `feature-cache/`、`results/` 或重複的來源下載壓縮檔。
