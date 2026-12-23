# PLAN：米色寶寶的悲哀（Beyond Beige Babies）

> 更新：2026-12-23｜期末 6 分鐘報告 12/22 或 12/24，另交 final report 與程式 repo
> 相關文件：提案 [docs/Proposal：米色寶寶的悲哀.md](docs/Proposal：米色寶寶的悲哀.md)・幼教系研究資料 [docs/project背景.md](docs/project背景.md)・設計分析 [docs/app-design-analysis.md](docs/app-design-analysis.md)・技術說明 [docs/technologies.md](docs/technologies.md)・功能進度 [PROGRESS.md](PROGRESS.md)

## 1. 目標與範圍

給家長用的 Web App：拍下玩具、家具或整個房間，依寶寶月齡告訴家長顏色明不明顯、可能在寶寶眼中是什麼樣子，以及可以補哪些顏色。

**核心**
1. 拍照 → 選取物件（自動偵測＋點選分割）→ 色彩校正 → 特徵 → 偵測條件（低彩度、藍色、與背景相近…）
2. 對目前月齡的明顯程度（明顯／普通／不太明顯）＋提醒卡（幼教系「月齡 × 條件」規則）
3. 0–12 個月各階段的明顯程度
4. 主要顏色：大人的色名、彩度高低、寶寶色類（紅黃綠藍紫）
5. 寶寶視角模擬、配色建議、發展里程與生活舉例
6. 房間評估：一次切出房間裡每件物品，整理成房間報告

**不做**：宣稱能診斷或預防發展問題、手機端離線推論。

## 2. 與原提案的差異

| 原提案 | 現在 | 原因 |
| --- | --- | --- |
| 低彩度對辨色發展「非常負面」 | 改用建議語氣，主張以研究資料為準（Skelton et al., 2022 等） | 文獻支持的是嬰兒較容易注意高彩度、高對比刺激，沒有證據顯示低彩度會傷害發展 |
| 適合度＋月齡分類器 | 各月齡明顯程度＋規則提醒卡，規則寫在 `web/data/stages.json` | 標註資料只有照片層級的色名，沒有適合度或月齡真值 |
| 學習模型判斷適合度 | 色名分類（14 類多標籤）與低彩度門檻校準 | 有標註可評估的只有色名 |
| gray world 白平衡 | 灰卡校正為主，shades-of-gray 作為沒有參考物時的備案 | gray world 假設畫面平均是灰色，米色房間正好讓它失效 |
| 手機瀏覽器內推論 | 伺服器端 GPU（Docker + FastAPI），手機只負責拍照與顯示 | YOLO-World + MobileSAM 在手機上太慢 |
| 房間評分（延伸） | 已提前做成房間評估 | 偵測與分割做好後，多物件彙整的成本不高 |

## 3. 系統架構

```
手機瀏覽器                     Docker（本機 RTX 4050）
┌──────────────┐  HTTPS  ┌───────┐     ┌────────────── FastAPI (api) ──────────────┐
│ 輸入月齡      │ ──────▶ │ Caddy │ ──▶ │ detect   YOLO-World 文字提示               │
│ 拍照／點選物件 │         │ (web) │     │ segment  MobileSAM（框或點）               │
│ 顯示結果      │ ◀────── │ :8443 │ ◀── │ color    白平衡 → CIELAB → 特徵 → 條件     │
└──────────────┘         └───────┘     └───────────────────────────────────────────┘
```

- **API**：`GET /api/health`、`POST /api/detect`（候選物件框）、`POST /api/analyze`（單件分析）、`POST /api/room`（房間評估，可帶 `wb` 與 `card_box`）。寶寶視角目前在瀏覽器端計算。
- **程式**：`app/pipeline/`（`models`、`single`、`room`、`analysis`、`color`、`whitebalance`）、`web/`（純靜態，規則與參數在 `web/data/stages.json`）、`experiments/`、`tests/`。
- **示範模式**：連不到伺服器，或 `api` 容器還在啟動、已經停止（Caddy 回 502／503／504）時，前端改用瀏覽器內的估算（單件 `web/js/mock.js`、房間 `web/js/mock-room.js`），數值只供介面展示。網址加 `?demo` 可強制進入。

## 4. 方法重點

- **物件選取**：YOLO-World 偵測候選框，MobileSAM 依框或點切出遮罩。房間裡物件重疊時，較小的物件優先（例如沙發上的玩具）。
- **色彩校正**：先把 sRGB 轉成線性 RGB 再校正。灰卡用 von Kries 對角校正，沒有參考物時用 shades-of-gray，gray world 只作比較。
- **特徵**（只用遮罩內像素）：主要彩度（第 80 百分位 C\*）、平均與第 90 百分位彩度、高彩度比例、主色數（Lab k-means k ≤ 6，合併 ΔE00 < 10，佔比 > 5%）、物件與外圍環帶的 ΔE00 與 WCAG 亮度對比。
- **規則引擎**：門檻在 `stages.json` 的 `thresholds`（`low_chroma` 20、`vivid` 40、`close_delta_e` 15、`low_luminance_contrast` 1.5）。明顯程度取「依月齡扣除辨色限制後的有效彩度」與「亮度對比」兩者中較高的一項。
- **寶寶視角**：依月齡視力做低通濾波，紅綠（a\*）與藍黃（b\*）分開衰減，再扣掉彩度閾值並降低對比。參數在 `stages.json` 的 `babyview`，介面標示為示意。
- **學習模型**：色名分類比較固定色區規則、logistic regression 和 kNN，低彩度門檻用 ROC 校準。標註有 33 組重複影像，交叉驗證以重複群組為單位（GroupKFold）。

## 5. 目前進度

| 項目 | 狀態 |
| --- | --- |
| 房間評估（`/api/room`） | ✅ 11/27 |
| 白平衡模組（none、gray_world、shades_of_gray、gray_card） | 🔄 後端完成，`/api/room` 可用；前端還沒送 `wb`，單件分析也還沒接上，所以目前的結果都沒有校正 |
| 單件分析後端（`/api/detect`、`/api/analyze`） | ✅ 12/10 合併，待在 GPU 上實測 |
| 低彩度門檻分析（`experiments/eda_labels.py`） | ✅ 未分割、未白平衡時 AUC ≈ 0.88，大人的色名邊界約 C\* ≈ 10 |
| 色名分類實驗（`experiments/eval_colorname.py`） | 🔄 腳本 12/11 合併，還沒跑出結果 |
| 黃光與門檻敏感度（`experiments/eval_robustness.py`） | 🔄 合成場景 12/23 完成，真實照片待跑 |
| AI 佈置建議（`vlm` 服務）與公開網址 | ✅ 12/13 |
| 網頁改版、房間評估的示範模式 | ✅ 12/17 合併進 master |
| 家長觀察紀錄、相似色比對、單件 AI 解說 | ✅ 12/21 合併進 master |
| 手機版面、選物件頁的物件輪廓 | ✅ 12/22 合併進 master |
| 判斷原因說明、英文介面 | ✅ 12/23 合併進 master |

## 6. 剩下的工作（建議時程）

| 日期 | 資工系 | 幼教系 |
| --- | --- | --- |
| 12/11–12/14 | 網頁改版與示範模式收尾並合併。前端接上灰卡框選，房間評估與單件分析都送 `wb` | 用灰卡補拍玩具：同一件物品在白光與黃光下各拍一組 |
| 12/15–12/17 | 跑色名分類實驗、用補拍的照片做白平衡實驗、在 GPU 上實測單件分析 | 確認 `low_chroma` 暫定門檻 20 是否合理 |
| 12/16–12/18 | 手機實測（`https://<LAN_IP>:8443`） | 家長試用 3 個任務：掃一個玩具、看寶寶視角、讀配色建議 |
| 12/18–12/21 | 投影片、demo 備案（示範模式與錄影）、final report 技術部分 | 投影片、final report 動機與研究資料、試用回饋 |
| 12/22 或 12/24 | 期末報告 | 期末報告 |

**補拍規範**：灰卡入鏡（一般白紙含螢光增白劑，不要用）、關閉美顏／濾鏡／HDR、記錄光源與手機型號，檔名 `{物件ID}_{光源}_{手機}_{張次}.jpg`。

## 7. 評估

| 項目 | 做法與指標 | 狀態 |
| --- | --- | --- |
| 色名分類 | 固定色區規則 vs LR vs kNN，GroupKFold(5)，指標為各色 F1、macro-F1 與 95% bootstrap 信賴區間 | 待跑 |
| 低彩度門檻 | 主要彩度對「無彩色／彩色」標籤的 ROC AUC | 已有初步結果 |
| 標註一致性 | 33 組重複影像的兩次標註 | 68% 完全一致、Jaccard 0.85 |
| 色彩校正 | 同一物件在白光與黃光下，比較無校正、gray world、shades-of-gray、灰卡，看 ΔE00 中位數與第 95 百分位，以及明顯程度改變的比例 | 合成場景已完成：5000 K 的色偏讓 18% 的結果改變，shades-of-gray 降到 5%、灰卡降到 1%（[技術說明 §7.3](docs/technologies.md)）。真實照片待跑，實拍待補拍 |
| 門檻敏感度 | 把單一門檻調整 ±10–30%，看結果改變的比例 | 合成場景已完成：彩度與明暗對比調整 ±20% 時最多改變 3%，低彩度提醒改變 8–12% |
| 物件選取 | recall@IoU ≥ 0.5、點選分割 mIoU | 沒有框與遮罩標註，期末前改做定性展示 |
| 家長試用 | 5–8 位、3 個固定任務，看完成率、SUS 問卷、訪談 | 待辦 |

## 8. 風險與備案

| 風險 | 備案 |
| --- | --- |
| demo 當天 GPU 伺服器出問題 | 示範模式在瀏覽器裡跑完整流程，另備錄影 |
| 手機連不上本地 HTTPS 憑證 | 用 `<input capture>` 上傳，或 ngrok／Cloudflare Tunnel |
| 來不及補拍灰卡照片 | 用合成場景與現有照片模擬黃光做比較（`eval_robustness.py`），報告中註明光線是模擬的 |
| 招募不到家長 | 由幼教系同學扮演家長，報告中註明 |

## 9. 倫理

- 結果只是色彩參考，介面與報告都不宣稱診斷或預防任何發展問題，最後由家長自己判斷。
- 照片只在記憶體中處理，伺服器不留存，只有同意加入資料集的照片才會保存並去識別。
- 家長試用前取得知情同意。

## 10. 開發環境

| 服務 | 用途 | 位址 |
| --- | --- | --- |
| `api` | FastAPI + PyTorch（GPU），程式以 volume 掛載、`--reload` 熱更新 | `127.0.0.1:8000` |
| `web` | Caddy：靜態前端、`/api` 反向代理、本地 HTTPS | `http://localhost:8080`、`https://<LAN_IP>:8443` |
| `lab` | JupyterLab（`dev` profile，預設不啟動） | `http://127.0.0.1:8888` |

```bash
# 建置映像
docker compose -f docker/compose.yaml build

# 啟動 API 與前端（手機要連線時帶入本機區網 IP）
LAN_IP=192.168.x.x docker compose -f docker/compose.yaml up -d

# 檢查 GPU
curl -k https://localhost:8443/api/health

# 啟動 JupyterLab（token 預設 beige）
docker compose -f docker/compose.yaml --profile dev up -d lab

# 停止
docker compose -f docker/compose.yaml --profile dev down
```

前置需求是 Docker + Compose v2、NVIDIA driver 與 nvidia-container-toolkit。模型權重存在具名 volume `cache`，重建映像不會重新下載。`data/` 與 `*.pt` 不會打包進映像。手機第一次連 8443 會出現憑證警告（Caddy 本地 CA），接受即可。

## 11. 參考文獻

嬰幼兒色彩視覺的文獻見 [docs/project背景.md](docs/project背景.md)。技術部分：

- Buchsbaum, G. (1980). A spatial processor model for object colour perception. *Journal of the Franklin Institute*.（gray world）
- Finlayson, G. D., & Trezzi, E. (2004). Shades of gray and colour constancy. *Color Imaging Conference*.
- Sharma, G., Wu, W., & Dalal, E. N. (2005). The CIEDE2000 color-difference formula: Implementation notes. *Color Research & Application*.
- Cheng, T., et al. (2024). YOLO-World: Real-time open-vocabulary object detection. *CVPR*.
- Zhang, C., et al. (2023). Faster Segment Anything: Towards lightweight SAM for mobile applications. arXiv.（MobileSAM）
