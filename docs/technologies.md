# 技術說明：本專案用到的技術

> 對象：接手開發、審查報告或想了解系統怎麼運作的組員。
> 每項技術都標示目前狀態：**✅ 使用中**（程式裡已在跑）、**🔶 已驗證**（環境裝好、能載入，但尚未接進流程）、**📋 規劃中**（寫在 PLAN.md，還沒有程式碼）。

---

## 1. 系統總覽

```
 手機／電腦瀏覽器                         Docker（本機 RTX 4050）
┌──────────────────────┐   HTTPS :8443   ┌──────────┐        ┌───────────────────────────┐
│ web/（純靜態前端）      │ ──────────────▶ │  Caddy   │ /api/* │ FastAPI + Uvicorn (api)    │
│  index.html            │   HTTP  :8080   │  (web)   │ ─────▶ │  PyTorch / CUDA            │
│  js/app.js  流程與畫面  │ ◀────────────── │ 靜態檔案  │        │  Ultralytics: YOLO-World,  │
│  js/api.js  API＋備援   │                 └──────────┘        │  MobileSAM ✅              │
│  js/mock.js 示範模式    │                                     └───────────────────────────┘
│  js/color.js 色彩運算   │                                     ┌───────────────────────────┐
│  data/stages.json 規則  │                                     │ JupyterLab (lab, dev)      │
└──────────────────────┘                                     │  experiments/ 資料分析      │
                                                              └───────────────────────────┘
```

一張照片的處理流程（後端已實作 ✅，色彩校正目前只接在房間評估，寶寶視角在瀏覽器計算。連不到後端時由示範模式在瀏覽器內近似）：

```
拍照 → 選取物件 → 色彩校正 → 轉 CIELAB → 主色與特徵 → 偵測條件 → 規則引擎 → 明顯程度／提醒卡
                                                                      └→ 寶寶視角模擬
```

---

## 2. 開發與部署環境

### 2.1 Docker 與 Docker Compose ✅

所有服務都在容器裡跑，設定檔在 `docker/`。

| 檔案 | 內容 |
|------|------|
| `Dockerfile` | 以 `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` 為基底，安裝 `requirements.txt`，建立與主機同 UID 的非 root 使用者 `app` |
| `compose.yaml` | 三個服務：`api`、`web`、`lab`（`lab` 屬於 `dev` profile，預設不啟動） |
| `requirements.txt` | 固定版本的 Python 套件（見 §8） |
| `Caddyfile` | 反向代理與 HTTPS 設定 |

值得注意的設計：

- **YAML anchor（`x-app: &app`）**：`api` 與 `lab` 共用同一份映像、volume 與 GPU 設定，用 `<<: *app` 合併，避免重複。
- **GPU 存取**：`deploy.resources.reservations.devices` 宣告需要 NVIDIA GPU，主機需安裝 **NVIDIA Container Toolkit**，Docker 才能把 GPU 交給容器。
- **非 root 使用者**：容器內以 UID 1000 執行，掛載進來的專案目錄在主機上不會出現 root 擁有的檔案。
- **具名 volume `cache`**：掛在 `/home/app/.cache`，存放模型權重與 torch／CLIP／Ultralytics 快取，重建映像不會重新下載。
- **程式碼以 bind mount 掛載**：`..:/workspace`，搭配 Uvicorn `--reload`，改 `app/` 不用重建映像。
- **`.dockerignore`**：排除 `data/`、模型權重與 PDF，避免原始照片被打包進映像。

### 2.2 Caddy（反向代理與 HTTPS）✅

| 入口 | 用途 |
|------|------|
| `https://<LAN_IP>:8443` | 給同一個 Wi-Fi 的手機，使用 Caddy **本地 CA（`tls internal`）**簽發的憑證 |
| `http://localhost:8080` | 只綁在 127.0.0.1，給電腦開發用 |

為什麼需要 HTTPS：瀏覽器只在 **secure context** 開放相機 API（`getUserMedia`）。`localhost` 本身就算 secure context，所以電腦用 HTTP 即可；手機透過區網 IP 連線就必須用 HTTPS。兩個入口共用同一段設定（Caddyfile snippet `(app)` + `import app`）：`/api/*` 轉給 `api:8000`，其他路徑提供 `web/` 的靜態檔案。

### 2.3 JupyterLab ✅

`lab` 服務使用同一個映像，用來做資料分析與評估實驗（`docker compose --profile dev up -d lab`）。

---

## 3. 後端

### 3.1 FastAPI + Uvicorn ✅

- **FastAPI**：Python 的非同步 Web 框架，以型別註記定義 API，自動產生互動文件（`/docs`）。
- **Uvicorn**：ASGI 伺服器，開發時用 `--reload` 監看 `app/`。
- **python-multipart**：處理 `multipart/form-data`，用於照片上傳。

| 端點 | 狀態 | 內容 |
|------|------|------|
| `GET /api/health` | ✅ | PyTorch 版本與 CUDA 狀態 |
| `POST /api/detect` | ✅ | YOLO-World 找出候選物件，回傳座標正規化到 0–1 的框 |
| `POST /api/outlines` | ✅ | 用 MobileSAM 把候選框切成輪廓，回傳標籤圖 PNG（像素值 = 物件編號，0 = 沒有物件） |
| `POST /api/analyze` | ✅ | 單件分析（`app/pipeline/single.py`）：依使用者的點或框用 MobileSAM 切出遮罩，做和房間評估相同的色彩分析（`analysis.py`），回傳遮罩 PNG、主色、特徵、條件、各月齡明顯程度與配色建議 |
| `POST /api/room` | ✅ | 房間評估（§3.5），可帶白平衡參數 `wb`、`card_box`（§3.7） |
| `POST /api/babyview` | 📋 | 還沒實作，寶寶視角目前在瀏覽器計算 |

請求與回應格式寫在 `web/js/api.js` 開頭。參數錯誤回 400，照片超過 25 MB 回 413，`/api/analyze` 切出的遮罩少於 50 像素時回 422（「切不出這個物件」）。模型推論是同步運算，以 `run_in_threadpool` 執行，避免卡住事件迴圈。照片只在記憶體中處理，不會存檔。

### 3.2 PyTorch / CUDA ✅（環境）

基底映像內建 PyTorch 2.5.1 + CUDA 12.4 + cuDNN 9。健康檢查已確認容器能使用 RTX 4050（6 GB VRAM）。

### 3.3 物件偵測：YOLO-World ✅（房間評估、單件分析）

- **用途**：找出照片中的玩具或家具。
- **為什麼選它**：COCO 預訓練模型只有少數家具類別，玩具大多不在其中。YOLO-World 是 **open-vocabulary** 偵測器：用 **CLIP** 把文字提示（如 `"toy"`、`"stuffed animal"`）轉成向量，再和影像特徵比對，不必重新訓練就能偵測新類別。
- **實作**（`app/pipeline/models.py`）：透過 **Ultralytics** 載入 `yolov8s-worldv2.pt`，以 `set_classes([...])` 設定 27 個英文提示詞（家具、玩具、布品），各對應一個中文名稱。使用類別無關 NMS（`agnostic_nms`），避免同一物品被不同類別重複框出。模型在第一次請求時載入（約 6 秒），之後常駐。CLIP 使用 Ultralytics 維護的分支版本（`requirements.txt` 中的 `clip @ git+...`）。
- **已知限制**：對低對比的米色物品漏抓較多（正是本專題關心的情況），所以介面提供「點一下加入」補救。

### 3.4 分割：MobileSAM ✅（房間評估、單件分析）

- **用途**：把每個偵測框或使用者點選的位置切成精確的遮罩，讓色彩分析只用物件本身的像素。
- **原理**：Segment Anything（SAM）的輕量版，把大型影像編碼器換成小模型，適合 6 GB VRAM；接受「點」或「框」作為提示。
- **實作**：偵測框一次全部送入（`bboxes=[...]`）；點選則每個點單獨推論，避免多個點被當成同一個物件。
- **已知限制**：單一點提示有時只切到物件的一部分（例如疊疊樂只切到上半部），可再點一次補上。

### 3.5 房間評估流程 ✅（`app/pipeline/room.py`）

```
照片（最長邊縮到 1024 px）
 → YOLO-World 偵測（信心 ≥ 0.05；佔畫面 > 30% 的框需信心 ≥ 0.15，否則多半是地板或牆被誤認成家具）
 → MobileSAM 切割偵測框 + 使用者點選的位置
 → 處理重疊：由大到小塗上遮罩，小物品覆蓋大物品（例如沙發上的玩具）；
   被遮住超過 65% 或小於畫面 0.3% 的物品捨棄
 → 每件物品做單件色彩分析（app/pipeline/analysis.py，與瀏覽器示範模式同一套規則）
 → 房間總結
```

| 房間指標 | 定義 |
|---------|------|
| 物品低彩度比例 | 被判為低彩度的物品佔全部物品面積的比例 |
| 物品鮮豔比例 | 物品像素中 C\* ≥ 40 的比例 |
| 寶寶色類分布 | 各物品主色依面積加權，歸入紅黃綠藍紫五類；佔 2% 以上視為「有」 |
| 房間色盤 | 所有物品主色依面積加權後重新分群 |
| 各月齡明顯程度 | 物品明顯程度（低 0／普通 1／高 2）依面積加權平均：≥ 1.5 明顯、≥ 0.75 普通 |
| 建議補充顏色 | 缺少的寶寶色類；0–1 個月不建議藍色（研究：對紅色反應較明顯），3 個月以下加上黑白對比 |

回傳的 `label_map` 是一張灰階 PNG，像素值就是物品編號（0 = 不屬於任何物品），前端用它上色、畫輪廓、判斷點到哪件物品，省去逐一傳送遮罩。

### 3.6 單元測試 ✅（`tests/`）

以 Python 內建的 `unittest` 撰寫，共 54 項，不需要 GPU 或模型權重。

| 檔案 | 涵蓋範圍 |
|------|---------|
| `test_pipeline.py` | CIEDE2000 對照論文測試值、色名、寶寶色類、WCAG 對比、白平衡、單件分析的條件判斷、重疊處理與整個房間流程，用 `unittest.mock` 取代偵測與分割模型 |
| `test_records.py`、`test_records_api_gate.py` | 觀察紀錄、相似色比對，以及伺服器端紀錄 API 預設停用 |
| `test_vlm_prompt.py`、`test_vlm_backends.py` | AI 建議的提示詞、輸出解析與過濾，agy 模式不留照片與對話紀錄 |
| `test_eval_robustness.py` | 黃光實驗（§7.3）的光線模擬與灰卡校正，並檢查實驗用的門檻和 app 一致 |

### 3.7 色彩校正 ✅（`app/pipeline/whitebalance.py`，目前只接在房間評估）

`/api/room` 的 `wb` 參數決定白平衡方法，預設 `none`。單件分析還沒接上，前端也還沒送 `wb`，所以 app 目前的結果都沒有校正過。合成場景的實驗（§7.3）中灰卡最準，沒有灰卡時以 shades-of-gray 的誤差最小；預設值要等真實照片跑過再決定。

| 方法 | `wb` | 原理 | 使用時機 |
|------|------|------|---------|
| von Kries 對角校正 | `gray_card` | 取灰卡範圍的中位數，讓 R、G、B 三通道等比例回到中性。需要 `card_box`（灰卡的 `[x1, y1, x2, y2]`，0–1），灰卡過曝時回 400 | 照片中有灰卡（主方案） |
| Shades-of-Gray | `shades_of_gray` | 假設影像的 p-範數平均為灰色（p = 6，gray world 的推廣） | 沒有參考物時的備案 |
| Gray world | `gray_world` | 假設整張影像平均為灰色（p = 1） | 只作比較組，在米色場景會失效 |
| ColorChecker 色彩校正矩陣 | 📋 未實作 | 以色卡的已知色值，用最小平方法解 3×3 矩陣 | 照片中有色卡 |

三個通道的增益限制在 0.25–4 倍，回應的 `white_balance` 欄位會附上實際使用的方法與增益。

校正前要先把 sRGB 轉成**線性 RGB**（見 §4.1），否則等比例縮放不成立。

---

## 4. 色彩科學（`web/js/color.js`）✅

### 4.1 sRGB → 線性 RGB → XYZ → CIELAB

照片的 sRGB 數值經過 gamma 編碼，要先還原成和光量成正比的線性值：

```
c ≤ 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055)^2.4
```

再用 sRGB（D65 白點）的 3×3 矩陣轉成 **CIE XYZ**，最後轉成 **CIELAB**：

- **L\***：明度（0 黑 – 100 白）
- **a\***：紅（+）↔ 綠（−）
- **b\***：黃（+）↔ 藍（−）

選 CIELAB 而不是 HSV，是因為 CIELAB 的距離比較接近人眼感受到的色差。

### 4.2 LCh：彩度與色相

從 a\*、b\* 換成極座標：

- **彩度 C\* = √(a\*² + b\*²)**：顏色有多鮮豔，0 代表灰階。本專案「低彩度」的判斷全部以 C\* 為準。
- **色相 h = atan2(b\*, a\*)**：用來判斷色名（紅、黃、藍…）與寶寶色類。

`lchToHex` 在產生建議色時，會逐步降低 C\* 直到顏色落在 sRGB 色域內。

### 4.3 CIEDE2000（ΔE00）

國際照明委員會的色差公式，修正了 CIELAB 歐氏距離在藍色區與低彩度區不夠準的問題。用於：合併相近的主色、判斷物件與背景是否相近。實作依 Sharma, Wu & Dalal (2005)，已用該論文的 5 組測試資料驗證到小數點後 4 位。

### 4.4 WCAG 相對亮度與對比

物件與背景的明暗對比沿用網頁無障礙標準 WCAG 的公式：

```
相對亮度 Y = 0.2126 R + 0.7152 G + 0.0722 B   （線性 RGB）
對比 = (Y亮 + 0.05) / (Y暗 + 0.05)              （1:1 ～ 21:1）
```

研究資料指出新生兒以明暗對比為主，所以「明顯程度」同時參考彩度與亮度對比。

### 4.5 色名與寶寶色類

- **色名**：依 L\*、C\*、h 的區間對應到客戶標註用的 14 類（紅、橙、黃、綠、藍、紫、粉紅、棕、米色、黑、白、灰…），讓 app 用語與標註一致。「米色」直接用色區定義（C\* < 20、h 50–100°、L\* ≥ 60），不依賴不穩定的人工色名。
- **寶寶色類**：Skelton et al. (2022) 指出嬰兒會把顏色歸為藍、紅、黃、綠、紫五類；C\* ≥ 20 的顏色依色相歸類，3 個月以上顯示。

---

## 5. 分析演算法（示範模式 `web/js/mock.js`）✅

示範模式是後端正式流程的瀏覽器版近似，與後端遵守同一份 API 規格，讓前端可以先開發與展示。差別是它**沒有分割與白平衡**，只分析使用者點選的圓形或框形範圍。房間評估的示範模式（`web/js/mock-room.js`）用 Felzenszwalb 圖分割依 CIELAB 顏色把照片切成色塊，再對每個色塊做同一套分析。

### 5.1 主色擷取

1. 影像縮到 320 px，取選取範圍內的像素轉成 Lab。
2. **k-means（k = 6）**：以「最遠點」初始化（結果可重現）。
3. 把 ΔE00 < 10 的群合併，保留佔面積 ≥ 5% 的群作為主色。

### 5.2 特徵

| 特徵 | 定義 |
|------|------|
| 主要彩度 | 物件中最鮮豔的 20% 像素達到的 C\*（第 80 百分位） |
| 高彩度像素比例 | C\* > 30 的面積比例 |
| 與背景的色差 | 最大主色與周圍環帶平均色的 ΔE00 |
| 與背景的亮度對比 | WCAG 對比 |

### 5.3 偵測條件與規則引擎

特徵經門檻（`stages.json` 的 `thresholds`）轉成條件，例如 `low_chroma`、`blue`、`low_bg_contrast`。前端再用 `stages.json` 的 `rules`（月齡階段 × 條件 → 提醒文字與出處）組出提醒卡。規則與程式分離，幼教系改 JSON 就能調整內容。

### 5.4 明顯程度模型

對每個月齡階段：

1. 依該階段的參數縮放 a\*、b\*（藍黃比紅綠晚成熟），再扣掉彩度閾值，得到「有效彩度」。
2. **顏色**：有效彩度 ≥ 25 的面積佔 20% 以上 → 明顯；≥ 8 → 普通；其餘 → 不太明顯。
3. **明暗**：與背景的亮度對比依該階段的 `contrast` 縮小後，≥ 3 → 明顯；≥ 1.8 → 普通；其餘 → 不太明顯。
4. 取兩項中比較好的一項當結果。

結果頁的「為什麼是…」由 `web/js/explain.js` 產生，和 `mock.js` 的判斷共用同一個函式 `visibilityChecks`。改門檻時，`mock.js` 的 `COLOR_CUTS`、`LIGHT_CUTS` 要和 `app/pipeline/analysis.py` 的 `stage_visibility` 一起改。

這是**依研究資料設計的啟發式模型**，不是學出來的模型；門檻待幼教系確認，調整門檻對結果的影響見 §7.3。

**月齡的角色**（助教提問）：月齡不是學習模型的輸入特徵。量顏色時不看月齡；月齡用在兩個地方：選出該階段的視覺參數來計算明顯程度（上面的步驟 1、3），以及查出該階段的提醒規則（§5.3）。

**標註的內容與依據**（助教提問）：目前的標註只有照片裡的色名（14 類多標籤，1 位標註者，85 張），沒有「適合哪個月齡」或「整件物品適不適合」的標註，所以不能訓練適合度分類器。月齡規則的依據是幼教系整理的研究資料（主要是 Skelton et al., 2022），不是標註。

### 5.5 寶寶視角模擬

| 步驟 | 方法 |
|------|------|
| 視力（模糊） | 小數視力 × 30 ≈ 可分辨的 cycles/degree；假設照片涵蓋約 60° 視野，換算成縮小比例。用**逐步減半縮小再放大**做低通濾波，比單次縮放平滑 |
| 紅綠／藍黃 | 在 Lab 中分別乘上 `a_scale`、`b_scale` |
| 飽和度閾值 | C′ = max(0, C − 閾值)：淡色先變灰、鮮豔色保留 |
| 對比 | L\* 往 50 收斂 |

為了速度，模擬在最長邊 720 px 的影像上進行，sRGB→線性的轉換用 256 格查表（LUT）。

---

## 6. 前端（`web/`）✅

| 技術 | 用途 |
|------|------|
| **原生 ES Modules** | 不需要打包工具（no build），`<script type="module">` 直接載入；Caddy 直接提供檔案 |
| **Canvas 2D** | 顯示照片、畫選取框與遮罩（`fill("evenodd")` 做挖空的暗化效果）、讀像素（`getImageData`）做色彩分析與模擬 |
| **`<input type="file" capture>`** | 呼叫手機相機拍完整解析度照片；不需要 `getUserMedia` 串流，也不受 secure context 限制 |
| **History API** | 每個畫面 `pushState`，手機返回鍵可回上一步；分析中畫面用 `replaceState` 避免被返回到 |
| **CSS 自訂屬性** | 顏色與明顯程度（`--lvl`）用變數控制，`prefers-color-scheme` 提供深色模式 |
| **現代 CSS** | `clip-path` 做左右比較滑桿、`color-mix` 與 `backdrop-filter` 做半透明導覽列、`env(safe-area-inset-*)` 處理瀏海與底部手勢區 |
| **無障礙** | 按鈕與單選群組有 `role`／`aria-checked`／`aria-label`，結果有 `aria-live` 提示 |
| **localStorage** | 記住月齡（包在 try/catch 中，私密模式下也能正常運作） |

**API 備援模式**：`api.js` 呼叫後端失敗時，改用瀏覽器內的估算（單件 `mock.js`、房間 `mock-room.js`），回傳格式和後端相同，右上角顯示「示範模式」。連不上伺服器，或 Caddy 回 502／503／504（`api` 容器還在啟動、重新載入或已經停止）時，只有這一次改用估算，下一次請求會再試伺服器，成功後標示自動消失。端點回 404／405／501 代表後端沒有這個端點，該端點在本次開啟頁面期間都不再呼叫。其他錯誤（400、413、422、500）不會切換，畫面會顯示伺服器回傳的錯誤訊息。網址加上 `?demo` 可以強制整頁使用示範模式。

**模組分工**：`app.js`（畫面切換、單一物件流程）、`room.js`（房間評估：遮罩上色與輪廓、點選物品／加入漏抓物品、報告）、`explain.js`（單件結果的判斷原因）、`babyview.js`（可重複使用的寶寶視角比較元件）、`ui.js`（共用的元素建立、提醒卡、色彩清單、月齡色帶等）。

---

## 7. 資料分析與機器學習（`experiments/`）

### 7.1 已完成的分析 ✅（`eda_labels.py`）

| 技術 | 用途 |
|------|------|
| **Pillow** | 讀照片；手動處理 EXIF 方向（部分照片 EXIF 損壞，`exif_transpose` 會出錯） |
| **scikit-image `rgb2lab`** | 色彩空間轉換 |
| **scikit-learn `KMeans`** | 擷取主色 |
| **近似重複偵測** | sha256 抓不到重新編碼的副本，改用像素統計（平均彩度、P90、平均明度）比對，找出 33 組重複 |
| **重測信度** | 同一張影像兩次標註的完全一致率與 Jaccard 相似度 |
| **ROC／AUC**（`roc_curve`、`roc_auc_score`） | 評估彩度能否分辨「無彩色」與「彩色」標籤，用 Youden's J 選門檻 |

### 7.2 色名分類實驗 🔧（`eval_colorname.py`，程式完成，待用真實資料跑）

照片 → 標註者給的色名集合（14 類多標籤）。三種方法用同一個取色範圍（目前是畫面中央 50%，有遮罩後用 `--masks`），只換分類器：

| 方法 | 做法 |
|------|------|
| rule | k-means 取 4 個主色，佔比 ≥10% 的以 `color_name` 命名（app 用的規則），不需訓練 |
| logreg | 每個顏色一個 logistic regression（class_weight balanced），特徵是 43 維 LCh 直方圖 |
| knn | 同一組特徵，k=5、距離加權 |

切分用 GroupKFold(5)，重複影像放在同一組；指標為各色 F1、macro-F1（只算正例 ≥5 的顏色）、micro-F1、平均 Jaccard，95% 信賴區間以重複群組為單位 bootstrap。結果寫到 `data/eval/colorname_<region>.json`。

### 7.3 黃光與門檻敏感度 ✅（`eval_robustness.py`，合成場景）

黃光會讓米色看起來更鮮豔，所以照片沒有校正時，系統會高估明顯程度，也會漏掉低彩度提醒。這個實驗量出影響有多大，並比較 §3.7 的三種校正方法。

**做法**：25 種玩具配色放進白色、米色、彩色三種房間，共 75 個場景，物件遮罩與真正的顏色都已知。每個場景在線性 RGB 乘上不同色溫的黑體光增益，模擬手機自動白平衡之後還殘留的色偏，再交給 app 的 `white_balance` 與 `analyze_region`。參考答案是同一個場景在亮度相同的中性光下的結果，因此差異只來自光的顏色。

**明顯程度改變的比例**（物件 × 0–12 個月的 6 個階段）：

| 殘留的色偏 | 不校正（app 現況） | gray world | shades-of-gray | 灰卡 |
|------|------|------|------|------|
| 沒有色偏 | 0% | 6% | 5% | 0% |
| 5000 K | 18% | 6% | 5% | 1% |
| 4000 K | 35% | 5% | 3% | 0% |
| 3000 K | 47% | 2% | 2% | 0% |

**物件平均顏色的 ΔE00**，中位數（第 95 百分位）：

| 殘留的色偏 | 不校正 | gray world | shades-of-gray | 灰卡 |
|------|------|------|------|------|
| 沒有色偏 | 0.0（0.0） | 3.0（9.1） | 1.4（7.1） | 0.0（0.0） |
| 5000 K | 7.3（10.7） | 2.9（8.7） | 1.3（6.8） | 0.6（1.0） |
| 4000 K | 12.8（19.0） | 2.7（8.3） | 1.3（6.5） | 0.1（0.2） |
| 3000 K | 19.1（27.6） | 2.1（4.8） | 1.1（3.6） | 0.6（1.1） |

- **漏掉的提醒**：5000 K 下，45 個低彩度場景有 18 個不再出現低彩度提醒，4000 K 時增加到 36 個。以白色房間裡的米色球為例，主要彩度在 5000 K 下從 11 升到 24，超過門檻 20。
- **沒有灰卡時的代價**：shades-of-gray 在 5000 K 下把改變的比例從 18% 降到 5%，但照片原本沒有色偏時也會改錯 5%。米色房間的畫面本來就偏黃，它會把真正的米色一起當成色偏消掉，所以在 5000 K 下仍有 10% 改變。

**門檻敏感度**（中性光下，把單一門檻調高或調低後，結果改變的比例）：

| 門檻 | 目前的值 | −30% | −20% | −10% | +10% | +20% | +30% |
|------|------|------|------|------|------|------|------|
| 彩度：明顯 | 25 | 3% | 1% | 1% | 1% | 1% | 2% |
| 彩度：普通 | 8 | 3% | 3% | 2% | 1% | 3% | 3% |
| 顏色面積比例 | 0.2 | 7% | 7% | 0% | 0% | 0% | 0% |
| 明暗對比：明顯 | 3 | 5% | 3% | 1% | 2% | 2% | 3% |
| 明暗對比：普通 | 1.8 | 14% | 2% | 0% | 0% | 1% | 2% |
| 低彩度提醒 | 20 | 16% | 12% | 8% | 4% | 8% | 8% |

彩度與明暗對比的門檻調整 20% 以內，最多只有 3% 的結果改變。低彩度提醒的門檻最敏感，應優先請幼教系確認。顏色面積比例調低時的 7% 主要來自測試用的配色，因為其中有點綴色剛好佔 15% 的玩具。

**限制**：玩具配色是人工挑的，光線是模擬的，物件遮罩也沒有誤差，所以這些比例只能用來比較各種方法，不能當成 app 的實際錯誤率。真實照片用 `--photos` 執行，會先去除重複影像並附上 95% 信賴區間，目前還沒跑。

```bash
docker compose -f docker/compose.yaml run --rm api python experiments/eval_robustness.py
```

結果寫到 `data/eval/robustness_<來源>.json` 與 `.csv`。

### 7.4 規劃中的評估 📋

| 技術 | 用途 |
|------|------|
| **GroupKFold** | 交叉驗證時以重複群組或物件為單位切分，避免同一張影像同時出現在訓練與測試集 |
| **Bootstrap 信賴區間** | 小樣本下估計指標的不確定性 |
| **Cohen's κ** | 兩位標註者的一致性 |
| **IoU／mIoU** | 偵測框與分割遮罩的準確度（需要先補標註） |

### 7.5 範例照片生成 ✅（`make_samples.py`）

用 Pillow 畫出合成的套圈與積木場景，加上暖色光與雜訊，產生 `web/samples/` 的米色與鮮豔兩張範例。米色配色刻意對齊客戶資料中真實米色物品的彩度（C\* 約 5–12）。

---

## 8. 版本一覽

| 類別 | 套件 | 版本 |
|------|------|------|
| 基底映像 | pytorch/pytorch | 2.5.1-cuda12.4-cudnn9-runtime |
| 反向代理 | caddy | 2.8 |
| 偵測／分割 | ultralytics | 8.3.40 |
| | clip（Ultralytics 分支） | git |
| Web API | fastapi | 0.115.6 |
| | uvicorn[standard] | 0.32.1 |
| | python-multipart | 0.0.19 |
| 影像／色彩 | opencv-python-headless | 4.10.0.84 |
| | pillow | 11.0.0 |
| | scikit-image | 0.24.0 |
| | colour-science | 0.4.6 |
| 分析 | numpy | < 2.2 |
| | scikit-learn | 1.5.2 |
| | pandas | 2.2.3 |
| | matplotlib | 3.9.3 |
| | pyyaml | 6.0.2 |
| 實驗環境 | jupyterlab | 4.3.2 |

前端沒有任何第三方套件。

---

## 9. 參考資料

- Sharma, G., Wu, W., & Dalal, E. N. (2005). The CIEDE2000 color-difference formula: Implementation notes, supplementary test data, and mathematical observations. *Color Research & Application*.
- W3C. *Web Content Accessibility Guidelines (WCAG) 2.x*：relative luminance 與 contrast ratio 的定義。
- IEC 61966-2-1：sRGB 色彩空間與 gamma 轉換。
- Cheng, T., et al. (2024). YOLO-World: Real-time open-vocabulary object detection. *CVPR*.
- Zhang, C., et al. (2023). Faster Segment Anything: Towards lightweight SAM for mobile applications（MobileSAM）. arXiv.
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision（CLIP）. *ICML*.
- Finlayson, G. D., & Trezzi, E. (2004). Shades of gray and colour constancy. *Color Imaging Conference*.
- Skelton, A. E., et al. (2022)：嬰兒色彩知覺回顧（客戶研究資料的主要出處）。

上述文獻與規格請在報告引用前核對原文。
