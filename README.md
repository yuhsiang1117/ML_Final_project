# 米色寶寶色彩篩選器（Beyond Beige Babies）

家長用手機拍下玩具或家具，系統判斷它的顏色是否適合嬰幼兒的視覺發展，並模擬寶寶眼中的樣子。
模型推論在伺服器端 GPU 執行，手機瀏覽器只負責拍照與顯示結果。

> **目前進度**：
> - **房間評估**（`/api/room`）已在後端實作：YOLO-World 偵測物品、MobileSAM 切割，再逐件分析顏色。白平衡可選（`wb` 欄位，預設不校正，待光線實驗決定預設值）。
> - **單一物件分析**（`/api/detect`、`/api/analyze`）已在後端實作：YOLO-World 找候選物件，點選或框選後用 MobileSAM 切出物件再分析顏色。連不到伺服器，或 `api` 容器還在啟動時，前端會自動切換成**示範模式**（右上角顯示「示範模式」），改由瀏覽器粗略估算。
> - **寶寶視角**目前由瀏覽器計算（`/api/babyview` 尚未實作）。

## 介面截圖

截圖都在示範模式下拍攝（網址加上 `?demo` 就會強制進入示範模式），數值由瀏覽器估算，物件切割和接上伺服器時不同。

**首頁**：左邊是標題，右邊設定月齡、拍照或點範例照片。往下捲是從米白到紅、黃、藍的色條，標出每個顏色的彩度。

<img src="screenshots/home.jpg" alt="首頁：標題、月齡滑桿、拍照按鈕與兩張範例照片" width="360">

**說明視窗**：首頁標題下的「說明」打開研究背景，整理四項研究發現、色彩視覺的發展時間軸和參考文獻。

<img src="screenshots/about.jpg" alt="說明視窗：標題「大人覺得溫柔的米色，寶寶不一定看得出來」與四項研究發現的示意圖" width="360">

**專案說明**：首頁下方用流程圖說明一張照片怎麼變成提醒卡，捲到這裡時五個步驟會依序亮起。

<img src="screenshots/method.jpg" alt="專案說明：找出物件、校正顏色、量測顏色、套用規則、寶寶視角五個步驟" width="360">

流程圖下面是訓練資料與學習模型：標註資料的規模、色名分類的評估方式、低彩度門檻和標註一致性。

<img src="screenshots/method-data.jpg" alt="資料與學習模型：85 張標註照片、約 50 張不重複影像、14 類色名、ROC AUC 0.88，以及三種模型評估" width="360">

**色名分類器的訓練流程**：再往下用五張圖走一遍 [experiments/eval_colorname.py](experiments/eval_colorname.py)：重複照片合併成 50 組、各色名的標籤次數、43 維 LCh 特徵、三種分類器和 GroupKFold(5)。特徵長條是瀏覽器用兩張範例照片即時算的；分類器那張用示意資料，但 logistic regression 的界線是用梯度下降實際訓練出來的，kNN 也是實際投票。頁面列出這 50 組照片的結果；App 實際採用的模型以更多資料訓練，見〈色名分類〉。

<img src="screenshots/train.jpg" alt="訓練流程前三步：85 張照片合併成 50 組、各色名標籤次數與 macro-F1 的 5 次門檻、米色範例照片算出的 43 維特徵" width="360">

<img src="screenshots/train-cv.jpg" alt="訓練流程後兩步：logistic regression 學到的藍與黃兩條界線，以及 GroupKFold(5) 五輪訓練與測試" width="360">

**單一物件的結果**：判定結果是一整條色帶，綠色代表明顯、琥珀色代表普通、灰色代表不太明顯。判定下方直接說明原因：「顏色鮮不鮮豔」和「和背景的明暗差別」兩項各在哪一級、以哪一項為準。空心點是照片量到的值，實心點是依月齡調整後的值。最下面的時間軸說明同一件物品的結果怎麼隨月齡改變。

<img src="screenshots/result.jpg" alt="結果頁：放大的物件照片、判定「明顯」、兩項判斷原因與月齡時間軸" width="360">

**寶寶視角**：左右拖曳比較寶寶和大人看到的畫面，可以切換模擬的月齡。

<img src="screenshots/result-babyview.jpg" alt="寶寶視角：左半邊是 6 個月寶寶看到的模糊低彩度畫面，右半邊是大人看到的畫面" width="360">

**主要顏色**：色條的寬度是每個顏色佔物件的面積比例。

<img src="screenshots/result-colors.jpg" alt="主要顏色：依面積比例排列的色條，以及每個顏色的彩度高低與寶寶色類" width="360">

**詳細數字和算法**：先列出這件物品的四個計算步驟，再列出色彩指標。每個數值畫在自己的刻度上，黑色刻度線是 [web/data/stages.json](web/data/stages.json) 的門檻，斜線區是會觸發提醒的範圍。這張是米色玩具，主要彩度 13.2 落在低彩度門檻 20 以下。

<img src="screenshots/result-metrics.jpg" alt="色彩指標：主要彩度、平均彩度、高彩度像素比例、主要顏色、與背景的色差與亮度對比，各自標出門檻" width="360">

**房間評估**：照片上的每件物品都有編號，顏色代表對目前年齡的明顯程度。右側是整體判定、房間層級的提醒和房間色盤。

<img src="screenshots/room.jpg" alt="房間評估：12 件編號物品、整體判定「整體明顯」與房間色盤" width="360">

**手機版**

<img src="screenshots/phone-home.jpg" alt="手機版首頁" width="140">

<img src="screenshots/phone-result.jpg" alt="手機版結果頁：米色玩具判定為不太明顯，並出現低彩度提醒" width="140">

---

## 1. 環境需求

| 項目 | 說明 |
|------|------|
| 作業系統 | Linux（已在 Ubuntu 上測試） |
| Docker | Docker Engine + Compose v2（`docker compose version` 能執行） |
| GPU | NVIDIA 顯示卡 + 驅動程式 + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |
| 網路 | 第一次建置要下載約 3 GB 的映像與模型權重 |

確認 Docker 可以使用 GPU：

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

> 沒有 NVIDIA GPU 時，刪掉 `docker/compose.yaml` 中 `deploy:` 那一段即可用 CPU 執行（推論會較慢）。

---

## 2. 快速開始

以下指令都在專案根目錄（本 README 所在目錄）執行。

### 2.1 建置映像（第一次或修改 `docker/requirements.txt` 後）

```bash
docker compose -f docker/compose.yaml build
```

### 2.2 啟動服務

只在本機電腦使用：

```bash
docker compose -f docker/compose.yaml up -d
```

要讓**同一個 Wi-Fi 的手機**連線，先查電腦的區網 IP，啟動時帶入 `LAN_IP`：

```bash
hostname -I | awk '{print $1}'
```

```bash
LAN_IP=192.168.2.123 docker compose -f docker/compose.yaml up -d
```

（把 `192.168.2.123` 換成上一個指令查到的 IP。）

### 2.3 確認服務正常

```bash
curl http://localhost:8080/api/health
```

正常會回傳類似：

```json
{"status":"ok","torch":"2.5.1+cu124","cuda":true,"device":"NVIDIA GeForce RTX 4050 Laptop GPU"}
```

`cuda` 為 `false` 代表容器沒有拿到 GPU，請見 [§6 疑難排解](#6-疑難排解)。

AI 佈置建議服務（`vlm`）第一次啟動會下載模型，載入完成前 `ready` 為 `false`：

```bash
curl http://localhost:8080/api/advice/health
```

### 2.4 部署到另一台機器

目標機器需要 Docker、Compose v2 與 NVIDIA Container Toolkit。

1. 把專案複製過去（不要帶原始照片與 PDF），例如：

   ```bash
   rsync -az --exclude=/data/ --exclude=/data_backup/ --exclude='*.pdf' --exclude=.git/ ./ <主機>:beige-babies/
   ```

2. 在目標機器建立 `docker/.env`（此檔不進版控）：

   ```bash
   cd ~/beige-babies
   printf "LAN_IP=<這台機器的區網 IP>\nUID=%s\nGID=%s\nVLM_MODE=local\n" "$(id -u)" "$(id -g)" > docker/.env
   ```

   使用 agy 模式時改成 `VLM_MODE=agy`，並設定 `GEMINI_API_KEY=...` 或在啟動後用 Google 帳號登入（見〈AI 佈置建議〉）。

3. 建置並啟動：

   ```bash
   docker compose -f docker/compose.yaml build
   docker compose -f docker/compose.yaml up -d
   ```

4. 用手機或電腦開啟 `https://<LAN_IP>:8443`。

**GPU 記憶體**：房間評估約需 1.5 GB，AI 建議（4-bit 本地模型）約 3.3 GB。若機器上還有其他程式在用 GPU，可改用 `VLM_MODE=agy` 或 `VLM_DEVICE=cpu`。

### 2.5 不用 Docker，只看介面

沒有 GPU，或只想改介面時，可以只開前端：

```bash
python3 tools/serve_web.py
```

Windows 用 `python`。開啟 <http://localhost:5180>，因為連不到後端，右上角會顯示「示範模式」，結果改由瀏覽器估算。

不要直接雙擊 `web/index.html` 開啟，瀏覽器會擋掉從檔案載入的 ES module，按鈕全部沒有反應。也不要用 `python -m http.server`，它同時送十幾個模組時偶爾會斷線，而且不送 `no-cache`，改完程式後瀏覽器可能混用新舊檔案。

---

## 3. 使用方式

### 3.1 在電腦上

用瀏覽器開啟 <http://localhost:8080>（只開放給本機，不需要憑證）。

也可以用 <https://localhost:8443>；第一次會看到「連線不是私人連線」之類的警告，這是因為憑證由本機 Caddy 自行簽發，選擇「進階 → 繼續前往」即可。

### 3.2 操作流程

1. **輸入月齡**：首頁用滑桿或 −／＋ 設定孩子月齡（0–12 個月），下次開啟會記住。
2. **選模式並拍照**：首頁上方切換「玩具」（看一件物品）或「房間」（看整個房間），再點「拍照」或「相簿」；沒有照片時可點「範例」。
3. **選物件**：在照片上點一下要分析的玩具或家具，會馬上開始分析。示範模式下會以圓圈表示取色範圍，可用「小／中／大」調整。
4. **看結果**：
   - **明顯程度**：這個物品對目前年齡的孩子是「明顯／普通／不太明顯」，並用一句話和兩條量尺說明原因（顏色鮮不鮮豔、和背景的明暗差別，取比較好的一項）
   - **提醒**：依研究資料，針對這個年齡與偵測到的狀況（低彩度、藍色、與背景相近…）給出提醒與出處
   - **月齡怎麼影響結果**：0–1 個月到 7–12 個月共 6 個階段，畫成一條時間軸，並說明從哪個月齡開始變明顯
   - **寶寶視角**：左右拖曳比較孩子與大人看到的畫面，可用滑桿調整月齡
   - **主要顏色**：依面積比例排列的色條，加上大人看到的色名、彩度高低，以及寶寶的色類（藍紅黃綠紫，3 個月以上顯示）
   - **建議搭配的顏色**、**這個階段的視覺發展**（含生活舉例）
   - **詳細數字和算法**：這次結果的計算步驟，以及主要彩度、平均彩度、高彩度像素比例、主要顏色、與背景的色差與亮度對比，各自畫成量條並標出門檻，最後列出偵測到的條件
   - **切換語言**：右上角的語言按鈕可在中文與英文之間切換，下次開啟會記住。AI 建議與 AI 解說的內容目前只有中文
5. 點「再掃一件」繼續，或用左上角的返回鍵回到上一步。

**房間評估**（首頁切到「房間」）：連不到伺服器時改用示範模式，由瀏覽器依顏色把照片切成色塊，結果僅供介面展示。

1. 拍下嬰兒房或遊戲區（或點「範例」）。
2. 系統自動偵測並切出家具與玩具，照片上會依「對目前年齡的明顯程度」上色並編號（綠＝明顯、黃＝普通、灰＝不太明顯）；可切換成「只看輪廓」。
3. **點照片上的物品**：展開該物品的顏色、提醒與數值；**點沒被框到的位置**：用點選方式把漏掉的物品切出來加入分析（可「清除點選加入的物品」）。
4. 報告內容：整體明顯程度與各等級件數、房間層級的提醒（低彩度比例、寶寶色類是否足夠、與周圍顏色相近的物品）、房間色盤、五大寶寶色類、各月齡明顯程度、逐件物品清單、建議補充的顏色、寶寶眼中的房間。

年齡分段、提醒規則（月齡 × 條件 → 文字與出處）、判斷門檻、發展里程與寶寶視角參數都在 [web/data/stages.json](web/data/stages.json)，內容整理自客戶的研究資料，幼教系可以直接修改，重新整理頁面即生效。研究資料尚未涵蓋的部分列在該檔的 `_gaps`。

### 3.3 在手機上

1. 手機與電腦連到**同一個 Wi-Fi**。
2. 手機瀏覽器開啟 `https://<LAN_IP>:8443`（例如 `https://192.168.2.123:8443`）。
3. 出現憑證警告時選擇繼續前往。
4. 依 [§3.2](#32-操作流程) 操作；「拍照」會直接開啟手機相機。

**拍照建議**（讓之後的色彩分析更準確）：

- 物品旁邊放一張**灰卡**或 **ColorChecker** 色卡（不要用一般白紙，白紙常含螢光增白劑）。
- 關閉手機的美顏、濾鏡與 HDR。
- 物品盡量佔畫面中央的一半以上。

### 3.4 不想每次看到憑證警告（可選）

把 Caddy 的根憑證匯出後，安裝到手機或電腦的「信任的憑證」：

```bash
docker compose -f docker/compose.yaml cp web:/data/caddy/pki/authorities/local/root.crt ./caddy-root.crt
```

- **iPhone**：把檔案傳到手機 → 設定 → 一般 → VPN 與裝置管理 → 安裝描述檔 → 再到 一般 → 關於本機 → 憑證信任設定 → 開啟。
- **Android**：設定 → 安全性 → 加密與憑證 → 安裝憑證 → CA 憑證。

### 3.5 讓外網的使用者連線（Cloudflare 快速通道，可選）

不在同一個 Wi-Fi 的人也要使用時，啟動 `tunnel` 服務。它由伺服器主動連到 Cloudflare，不需要帳號、不用開 port，也不需要 sudo：

```bash
docker compose -f docker/compose.yaml --profile tunnel up -d tunnel
docker compose -f docker/compose.yaml logs tunnel | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```

把印出的 `https://xxxx.trycloudflare.com` 給使用者即可：憑證是正式的，不會出現警告，手機相機也能直接用。停止時執行 `docker compose -f docker/compose.yaml --profile tunnel stop tunnel`。

注意：

- **網址每次重啟都會變**，Cloudflare 也不保證快速通道的穩定性，只適合展示與短期試用；要固定網址需改用有帳號的 Cloudflare Tunnel 或 Tailscale Funnel。
- **拿到網址的任何人都能使用**，包括 AI 建議（`agy` 模式會用到登入帳號的額度）。不用時請停止通道，或另外加上登入保護。
- 照片會經過 Cloudflare 轉送（HTTPS 加密）；Cloudflare 對單一請求有約 100 秒的逾時，AI 建議若用 CPU 跑本地模型會超時，請搭配 GPU 或 `agy` 模式。

---

## 4. 服務一覽

| 服務 | 用途 | 位址 | 預設是否啟動 |
|------|------|------|-------------|
| `web` | Caddy：前端網頁、HTTPS、把 `/api` 轉給後端 | `http://localhost:8080`（僅本機）、`https://<LAN_IP>:8443` | 是 |
| `api` | FastAPI + PyTorch（GPU），修改 `app/` 後自動重新載入 | `http://127.0.0.1:8000`（僅本機） | 是 |
| `vlm` | AI 佈置建議：視覺語言模型（本地）或 Antigravity CLI，見下方說明 | `http://127.0.0.1:8001`（僅本機） | 是 |
| `lab` | JupyterLab，做資料分析與評估實驗 | `http://127.0.0.1:8888` | 否（`dev` profile） |
| `tunnel` | Cloudflare 快速通道，讓外網連線，見 [§3.5](#35-讓外網的使用者連線cloudflare-快速通道可選) | `https://xxxx.trycloudflare.com`（隨機） | 否（`tunnel` profile） |

### AI 佈置建議（`vlm` 服務）

房間評估報告下方的「AI 佈置建議」會把**房間照片**和**已量測好的分析結果**（各物品的顏色、彩度、明顯程度、研究資料提醒）交給視覺語言模型，產生 3 條佈置建議與親子遊戲。顏色是否鮮豔一律以量測結果為準，模型只負責看懂房間配置並給出具體做法。

在 [docker/compose.yaml](docker/compose.yaml) 的 `vlm.environment` 設定（也可以用環境變數或 `docker/.env` 覆寫）：

| 參數 | 預設 | 說明 |
|------|------|------|
| `VLM_MODE` | `local` | `local`：在容器的 GPU 上跑模型，照片不離開伺服器；`agy`：呼叫 Antigravity CLI（`agy -p`），照片會傳到 Google Gemini |
| `VLM_LOCAL_MODEL` | `Qwen/Qwen2.5-VL-3B-Instruct` | 任一 Hugging Face image-text-to-text 模型；第一次啟動會下載（約 7.5 GB） |
| `VLM_LOAD_IN_4BIT` | `true` | 4-bit 量化，約 3 GB VRAM；`false` 約 8 GB |
| `VLM_DEVICE` | `cuda` | `cpu` 可在沒有 GPU 時使用，但很慢 |
| `VLM_MAX_NEW_TOKENS`／`VLM_MAX_PIXELS`／`VLM_PRELOAD` | `700`／`409600`／`true` | 回答長度上限、送進模型的照片大小、啟動時預先載入 |
| `GEMINI_API_KEY` | 空 | `agy` 模式用金鑰登入時設定，**寫在 `docker/.env`，不要寫進版控**；有設定時優先於 Google 帳號登入 |
| `AGY_MODEL`／`AGY_TIMEOUT` | 空／`120` | 指定 agy 使用的模型（空白＝預設）與逾時秒數 |

切換成 agy 模式，有兩種登入方式擇一：

**A. Google 帳號登入**（不需要金鑰）：

```bash
echo "VLM_MODE=agy" >> docker/.env
docker compose -f docker/compose.yaml up -d vlm
docker compose -f docker/compose.yaml exec -it vlm agy login --no-browser
```

終端機會印出一個 Google 登入網址：在任何一台電腦的瀏覽器打開、登入並同意後，把頁面上的授權碼貼回終端機。登入資料存在 `agy_auth` volume，重建容器後仍保留，不需要重新啟動服務。用 `docker compose -f docker/compose.yaml exec vlm agy login --status` 確認登入狀態，`agy usage` 查看帳號的使用額度。所有家長的建議都會用這個帳號的額度，建議使用專案專用的 Google 帳號；要登出時執行 `agy logout`。

**B. API 金鑰**：

```bash
echo "GEMINI_API_KEY=你的金鑰" >> docker/.env
VLM_MODE=agy docker compose -f docker/compose.yaml up -d vlm
```

agy 在容器內被限制為唯讀：每次請求有獨立的工作資料夾，裡面只有這張照片；agy 只能讀取這個資料夾，讀不到其他請求的照片或登入憑證，也不能執行指令、寫檔或開啟網址（deny 規則）。目前版本的 agy 無法關閉內建的網路搜尋，但搜尋內容只會來自提示詞（量測結果與月齡）。agy 預設會把每次對話（含照片副本與完整提示詞）存在自己的資料夾；服務讓每次請求使用獨立的暫存 agy 資料夾，結束後連同照片一起刪除，啟動時也會清掉舊版本留下的紀錄，伺服器不保留家長的照片。建置時以 `INSTALL_AGY=false` 可略過安裝 agy。登入或設定金鑰後可先用 `docker compose -f docker/compose.yaml exec vlm python -m vlm._agy_smoke` 確認 agy 能正常回應。

**速度參考**（Qwen2.5-VL-3B，一次建議）：GPU（4-bit）約 13–15 秒；CPU（32 核）約 5 分鐘。

### 育兒問答（RAG，`vlm` 服務）

家長用自己的話提問，系統先從幼教系整理的研究資料（[docs/project背景.md](docs/project背景.md)）找出相關段落，再只根據這些段落回答並附上出處；資料裡沒有的就直接說不知道。

1. **切段**（[vlm/corpus.py](vlm/corpus.py)）：依文件的標題、條列和表格切成 43 段，每段帶著月齡和出處。文件改了會自動重建索引。提案裡「非常負面的影響」的說法，以及和視力表互相矛盾的英文階段表，刻意不收進來。
2. **檢索**（[vlm/rag.py](vlm/rag.py)）：關鍵字（BM25）、語意（`bge-small-zh-v1.5`，92 MB，在 CPU 上一次約 20 毫秒）和月齡三種線索合併排序，取前 8 段。「米色、莫蘭迪」這類日常用語會對應到資料裡的「低彩度」。
3. **回答**（[vlm/qa.py](vlm/qa.py)）：
   - `local` 模式：3B 小模型即使拿到正確段落也會寫錯（曾把「新生兒並非只能看見黑白」說成相反的意思），所以只讓它**挑句子**，畫面顯示的是研究資料的原文。
   - `agy` 模式：Gemini 可以改寫，但每一句都要附上原文片段；程式核對片段真的存在、數字有根據、沒有和研究相反，不符合就刪掉那一句。
   - 就醫提醒、嬰兒床睡眠安全、淡色物品不必丟掉，這三種提醒由人寫好，不經過模型。

| 參數 | 預設 | 說明 |
|------|------|------|
| `RAG_EMBED_MODEL` | `BAAI/bge-small-zh-v1.5` | 把文字轉成向量的模型；設成空白就只用關鍵字檢索。第一次啟動會下載，下載失敗時也會先用關鍵字檢索 |
| `AGY_QA_EFFORT` | `low` | `agy` 模式回答問題時的思考程度。`low` 約 5 秒一題，不設定（agy 預設）約 17–35 秒 |

**Gemini 額度**：`agy` 以 Google 帳號登入時有每週上限，用完後所有 AI 功能都會停到額度重置（`agy usage` 可查）。實測約 60 次請求就用完，所以不要對 `agy` 模式跑評估程式；公開展示建議用 `local` 模式。

**評估**（48 題，一半用來調整，下表是沒參與調整的另一半；方括號是 95% 信賴區間）：

| 檢索方法 | recall@1 | recall@8 | MRR@8 |
|------|------|------|------|
| 只用關鍵字 | 0.24 [0.06, 0.41] | 0.71 [0.47, 0.88] | 0.42 [0.24, 0.62] |
| 只用語意 | 0.53 [0.29, 0.76] | 0.82 [0.65, 1.00] | 0.62 [0.43, 0.82] |
| 關鍵字＋語意＋月齡＋詞彙對應 | 0.71 [0.47, 0.88] | 0.82 [0.65, 1.00] | 0.75 [0.55, 0.91] |

整體測試（`local` 模式）：17 題有答案的都有回答，其中 13 題引用到正確段落；7 題不相關的全部拒答；每題約 1.5 秒（RTX 4050）或 0.4 秒（RTX 4090）。`agy` 模式只跑完調整用的一半：17 題都引用到正確段落、7 題全部拒答。題目是開發者自己寫的，數量也少，還需要幼教系審題。換成大 5–24 倍的模型（multilingual-e5-small、bge-m3）在這批題目上沒有比較好。

```bash
# 檢索（在 vlm 映像裡執行）
docker compose -f docker/compose.yaml run --rm --no-deps -v "$PWD:/repo:ro" -w /repo -e CUDA_VISIBLE_DEVICES= vlm python -m experiments.eval_rag BAAI/bge-small-zh-v1.5
# 整體（服務啟動後，在主機上執行）
python3 -m experiments.eval_qa
```

也試過用 NLI 模型（mDeBERTa）自動檢查「段落支不支持這句話」，但 10 句正確的會誤刪 6 句，還放過 1 句錯的，所以沒有採用（[experiments/eval_faithfulness.py](experiments/eval_faithfulness.py)）。

### 物件偵測：米色房間為什麼容易漏找

用 Open Images 驗證集的玩具（534 件、270 張照片）量測 App 的偵測器：低彩度玩具找到 52%，高彩度 74%。但這個差距混了別的原因（低彩度的多半是灰色模型、機器人），所以再做一個控制實驗：拿 241 件鮮豔玩具，形狀不變，只改顏色和明暗。

| 照片 | 原本的偵測 | 現在（原圖＋增強對比各找一次） |
|------|------|------|
| 原本鮮豔 | 74% [66, 81] | 78% [71, 85] |
| 只有物品變米色 | 71% [64, 77] | 74% [68, 80] |
| 整張變米色 | 66% [58, 73] | 71% [64, 78] |
| 整張變米色，明暗對比也低（奶油色房間） | 53% [45, 61] | **68% [61, 76]** |

單獨換顏色影響不大，**顏色淡又缺少明暗對比時才會大量漏找**。所以偵測時多看一次增強過對比的照片（[app/pipeline/models.py](app/pipeline/models.py) 的 `enhance`），約多花 40 毫秒、每張多 1 個框左右；量顏色時仍然用原圖。團隊自己的 85 張照片裡，完全找不到物品的從 8 張降到 4 張。

限制：增強方法是邊看這批照片的結果邊調整的，沒有另外保留照片做最後測試，所以 68% 可能偏樂觀；這些照片以公仔、模型為主，不是嬰兒玩具；米色版本是改色模擬，還需要用真正的淡色玩具照片驗證。照片為 CC BY 2.0，只下載到 `data/`，不進版控。

```bash
python3 experiments/fetch_open_images_toys.py
docker compose -f docker/compose.yaml exec api python -m experiments.eval_detection_chroma    # 找到率與彩度
docker compose -f docker/compose.yaml exec api python -m experiments.eval_detection_recolor   # 控制實驗，約 10 分鐘
```

### 色名分類：規則與學習模型

App 用 logistic regression 替每塊主色命名（`app/pipeline/color.py` 的 `color_name`），輸入一個 CIELAB 顏色，權重在 [web/data/color_names.json](web/data/color_names.json)，後端和瀏覽器示範模式共用。原本的固定色區規則保留為 `color_name_rule`，當作實驗的基準，也用來替「建議搭配的顏色」命名。色名只影響顯示和 AI 建議的輸入，低彩度、明顯程度和提醒仍由量測值決定。

在 550 件 Open Images 物品（每張照片一件）上做 5 折交叉驗證，並用這 550 件訓練、在團隊人工標註的 50 張照片上測試，macro-F1：

| 方法 | 交叉驗證 | 團隊 50 張 |
|------|------|------|
| 每塊主色：固定規則（原本） | 0.54 | 0.54 |
| **每塊主色：logistic regression（採用）** | **0.65** | **0.68** |
| 整件物品：logistic regression | 0.58 | 0.63 |
| 整件物品：kNN | 0.45 | 0.54 |
| 整件物品：random forest | 0.51 | 0.49 |

採用的模型比規則高 0.10 [0.08, 0.13]，在團隊照片上高 0.14 [0.05, 0.23]。已知的代價：陰影中的米色或灰色表面有時會被叫成白色。

色名是 AI 助理（Claude）看圖標的，不是人工標註；和團隊標註的平均 Jaccard 是 0.71（團隊自己標兩次是 0.85），正式使用前需要由人抽查。

```bash
python3 experiments/fetch_open_images_objects.py   # 先跑過 fetch_open_images_toys.py
docker compose -f docker/compose.yaml exec api python -m experiments.label_colors
docker compose -f docker/compose.yaml exec -e PYTHONPATH=/workspace:/workspace/experiments api python -m experiments.eval_colorname_large   # 整件物品的模型，約 15 分鐘
docker compose -f docker/compose.yaml exec -T api python -m experiments.colorname_model           # App 用的模型：評估，約 2 分鐘
docker compose -f docker/compose.yaml exec -T api python -m experiments.colorname_model --train   # 重新訓練並寫出權重，約 30 秒
docker compose -f docker/compose.yaml restart api                                                 # 載入新權重
```

### API

| 方法 | 路徑 | 狀態 | 說明 |
|------|------|------|------|
| GET | `/api/health` | ✅ 可用 | 服務與 GPU 狀態 |
| POST | `/api/room` | ✅ 可用 | 房間照片 + 月齡（+ 點選座標）→ 每件物品的遮罩、顏色分析與房間總結。可選 `wb`：`none`／`gray_world`／`shades_of_gray`／`gray_card`（需 `card_box`：灰卡的 `[x1, y1, x2, y2]`，0–1） |
| POST | `/api/detect` | ✅ 可用 | 上傳照片，回傳候選物件框 |
| POST | `/api/outlines` | ✅ 可用 | 照片 + 候選物件框 → 每個物件的輪廓（標籤圖 PNG） |
| POST | `/api/analyze` | ✅ 可用 | 照片 + 月齡 + 點選或框選 → 物件遮罩、色彩特徵、明顯程度、配色建議 |
| POST | `/api/babyview` | 🚧 開發中 | 照片 + 月齡 → 寶寶視角模擬影像 |
| GET | `/api/advice/health` | ✅ 可用 | AI 建議服務的模式、模型與是否就緒（`vlm` 服務） |
| POST | `/api/advice` | ✅ 可用 | 房間照片 + 分析結果摘要 → 佈置建議與親子遊戲（`vlm` 服務） |
| POST | `/api/advice/ask` | ✅ 可用 | 育兒問答：`{question, age_months}` → 答案、出處與提醒（`vlm` 服務） |
| POST | `/api/advice/object` | ✅ 可用 | 單件照片 + 量測結果 + 規則 + 相似色過往紀錄 → 白話解說與互動建議（`vlm` 服務） |
| GET / POST | `/api/records` | ⏸ 預設停用 | 伺服器端觀察紀錄（SQLite `data/records.db`）。網頁版的紀錄只存在各自手機的瀏覽器裡；這組 API 沒有帳號機制，所有人會共用同一份資料，只在本機開發時以 `RECORDS_API=1` 開啟 |
| PATCH / DELETE | `/api/records/{id}` | ⏸ 預設停用 | 編輯或刪除伺服器端觀察紀錄（同上） |
| POST | `/api/records/similar` | ⏸ 預設停用 | 依 CIELAB ΔE00 比對相似顏色的紀錄；網頁版在手機上用相同演算法計算 |
| GET | `/api/records/insights` | ⏸ 預設停用 | 寶寶反應統計；網頁版在手機上計算 |

遇到下列情況，前端會改用瀏覽器內的估算，右上角顯示「示範模式」：

| 情況 | 示範模式持續多久 |
|------|----------------|
| 連不到伺服器（沒有啟動 Docker） | 只有這一次，下一次請求會再試伺服器 |
| 回 502／503／504（Caddy 在，但 `api` 容器還在啟動、重新載入或已經停止） | 只有這一次，下一次請求會再試伺服器，成功後「示範模式」標示自動消失 |
| 端點回 404／405／501（後端沒有這個端點） | 這個端點在本次開啟頁面期間都不再呼叫 |
| 網址加上 `?demo` | 整個頁面都用示範模式，適合報告時展示 |

其他錯誤不會切換，畫面會顯示伺服器回傳的錯誤訊息，例如 400（參數格式錯誤）、413（照片超過 25 MB）、422（切不出點選的物件）和 500。完整的請求／回應格式寫在 [web/js/api.js](web/js/api.js) 開頭。

API 互動文件：<http://127.0.0.1:8000/docs>

### 單元測試

```bash
docker compose -f docker/compose.yaml run --rm api python -m unittest discover -s tests -t . -v
```

測試以假資料取代偵測與分割模型，不需要 GPU 或模型權重。

### JupyterLab

```bash
docker compose -f docker/compose.yaml --profile dev up -d lab
```

瀏覽 <http://127.0.0.1:8888>，token 預設為 `beige`。要改 token：

```bash
JUPYTER_TOKEN=自訂密碼 docker compose -f docker/compose.yaml --profile dev up -d lab
```

專案目錄掛載在容器的 `/workspace`，在 Jupyter 中建立或修改的檔案會直接出現在本機。

---

## 5. 常用指令

| 目的 | 指令 |
|------|------|
| 查看服務狀態 | `docker compose -f docker/compose.yaml ps` |
| 查看 API log | `docker compose -f docker/compose.yaml logs -f api` |
| 進入 API 容器 | `docker compose -f docker/compose.yaml exec api bash` |
| 重啟前端（改了 `Caddyfile`） | `docker compose -f docker/compose.yaml restart web` |
| 停止所有服務 | `docker compose -f docker/compose.yaml --profile dev down` |
| 停止並清除模型快取與憑證 | `docker compose -f docker/compose.yaml --profile dev down -v` |

- `app/` 修改後 API 會自動重新載入；`web/`（包含 `web/data/stages.json`）修改後重新整理瀏覽器即可，後端也會自動讀取新的 `stages.json`。
- 模型權重（YOLO-World、MobileSAM 等）存在 Docker volume `cache` 中，第一次使用時自動下載，之後不會重複下載；`down -v` 會刪掉它們。

---

## 6. 疑難排解

| 症狀 | 可能原因與解法 |
|------|---------------|
| `/api/health` 回傳 `"cuda": false` | 確認 `nvidia-smi` 在主機上正常；安裝 NVIDIA Container Toolkit 後執行 `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`。 |
| `could not select device driver "nvidia"` | 同上，NVIDIA Container Toolkit 未安裝或 Docker 未重啟。 |
| 手機打不開頁面 | ① 手機與電腦是否同一個 Wi-Fi（訪客網路通常互相隔離）；② 啟動時是否有帶 `LAN_IP`；③ 主機防火牆是否放行：`sudo ufw allow 8443/tcp`。 |
| 手機出現 SSL / 憑證錯誤且無法繼續 | `LAN_IP` 與實際 IP 不符（例如換了網路），用正確的 `LAN_IP` 重新執行 `up -d`。 |
| Docker 已啟動，右上角卻顯示「示範模式」 | `api` 容器還在啟動，這段期間 Caddy 回 502，分析會先用示範模式。等 `docker compose -f docker/compose.yaml ps` 顯示 `api` 為 healthy 後再分析一次就會改用伺服器，不需重新整理。一直沒恢復就用 `docker compose -f docker/compose.yaml logs -f api` 查看錯誤。 |
| `port is already allocated` | 8443 / 8000 / 8888 被其他程式佔用，關閉該程式或修改 `docker/compose.yaml` 的 `ports`。 |
| 容器內產生的檔案權限不對 | 主機使用者 UID 不是 1000 時，建置時帶入：`UID=$(id -u) GID=$(id -g) docker compose -f docker/compose.yaml build`。 |
| 顯示卡記憶體不足（CUDA out of memory） | 關閉其他使用 GPU 的程式；`lab` 與 `api` 同時載入模型時會各佔一份記憶體。 |
| 改了 JS 或 CSS 但畫面沒變 | 用 `tools/serve_web.py` 或 Docker 開啟（兩者都送 `no-cache`），或按 Cmd／Ctrl + Shift + R 強制重新整理。 |

---

## 7. 專案結構

```
final_project/
├── README.md          本文件
├── PLAN.md            提案檢討與執行計畫
├── docker/
│   ├── Dockerfile     GPU 映像（PyTorch + ultralytics + FastAPI + JupyterLab）
│   ├── compose.yaml   api / web / vlm / tunnel / lab 服務定義
│   ├── vlm.Dockerfile AI 佈置建議服務的映像
│   ├── requirements.txt
│   └── Caddyfile      HTTPS 與反向代理設定
├── app/               FastAPI 後端
│   ├── main.py        API 路由（/api/health、/api/detect、/api/analyze、/api/room）
│   └── pipeline/      config.py（讀 stages.json）、color.py、analysis.py（單件分析）、
│                      models.py（YOLO-World、MobileSAM）、room.py（房間評估）、
│                      single.py（單一物件）
│                      whitebalance.py（白平衡）
├── vlm/               AI 佈置建議服務：server.py、backends.py（local／agy）、prompt.py
├── tests/             後端單元測試（不需 GPU）
├── tools/serve_web.py  不用 Docker 預覽前端的靜態伺服器（送 no-cache）
├── web/               前端靜態網頁（不需 build）
│   ├── index.html     五個畫面：首頁／選物件／分析中／結果／房間評估，以及說明視窗
│   ├── css/style.css  樣式（支援深色模式）
│   ├── js/app.js      畫面流程與結果呈現
│   ├── js/api.js      後端 API 呼叫與介面規格，連不到後端時切換示範模式
│   ├── js/explain.js  單件結果的判斷原因（為什麼是明顯／普通／不太明顯）
│   ├── js/i18n.js     中英切換：把畫面上的中文換成 en.js 的英文
│   ├── js/en.js       英文文字（以中文原文為鍵；改中文文案時要一起改，沒有對應的會顯示中文）
│   ├── js/mock.js     示範模式的瀏覽器端估算
│   ├── js/mock-room.js  示範模式的房間評估（依顏色切出色塊）
│   ├── js/about.js    說明視窗的相容處理、專案說明的捲動動畫
│   ├── js/train.js    訓練流程的五張圖：重複分組、標籤分布、43 維特徵、三種分類器、GroupKFold
│   ├── js/ask.js      育兒問答畫面
│   ├── js/color.js    sRGB ⇄ CIELAB、色名
│   ├── data/color_names.json  色名模型的權重（由 experiments/colorname_model.py 產生）
│   ├── data/stages.json  年齡分段、提醒規則、門檻、發展里程、寶寶視角參數（整理自研究資料）
│   └── samples/       範例照片
├── docs/              目前進度（progress.md）、設計分析（app-design-analysis.md）、技術說明（technologies.md）
│   └── paper/         期末論文（paper.html）、流程圖（diagrams.py）、實驗圖表（charts.py）；執行 build.sh 產生 PDF
├── screenshots/       README 用的介面截圖（示範模式）
├── experiments/       評估實驗程式（eda_labels.py：標註資料去重、重測信度、彩度門檻；eval_colorname.py：色名分類 rule vs LR vs kNN（團隊 50 張）；eval_colorname_large.py：同一實驗放大到 550 件 Open Images 物品，標註在 color_labels.csv（AI 標註）；colorname_model.py：訓練並評估 App 採用的色名模型；eval_rag.py、eval_qa.py：育兒問答的檢索與整體評估；eval_detection_*.py：淡色玩具的漏找率與改善）
└── data/              照片與標註（不進映像、不進版控）
```

---

## 8. 隱私

照片只在分析時送到本機伺服器，預設不保存。若要把照片加入研究資料集，須先取得家長同意，並存放在 `data/`（已列入 `.gitignore` 與 `.dockerignore`）。
