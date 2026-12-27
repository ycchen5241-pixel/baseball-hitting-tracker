# Baseball Hitting Tracker（Flow — Your personal baseball trainer）

本文件記錄**專案目標與架構**。進度、待決問題、決策紀錄與物理驗證原則見 [`md/PROJECT_PROGRESS.md`](md/PROJECT_PROGRESS.md)。

## 專案目標

用側面架設的手機拍攝打擊慢動作影片，自動算出並視覺化：

| 指標 | 說明 |
|---|---|
| Exit Velocity（擊球初速） | 球離棒瞬間的速度（km/h） |
| Launch Angle（仰角） | 球離棒瞬間的飛行角度（deg） |
| 軌跡疊圖 | 球軌跡（紅→紫漸層）與揮棒軌跡（白→黃漸層） |

最終產品是手機 App（Android 優先，iOS 之後）。目前本 repo 是 **Python 原型**，用來驗證偵測與物理計算。規劃中的做法是現有 Python 管線跑在伺服器上，App 只負責錄影、上傳、顯示結果（尚未實作）。

- 拍攝條件：固定側拍、畫面含本壘板、**240fps**。
- MVP 範圍：T 座打擊；投球情境需完成實測驗證後再納入。
- 精度目標：初速誤差 5–10%，不超過 10%（尚未完成驗證）。
- 授權：現行 YOLO 模型受 AGPL-3.0 拘束；商用前規劃改用 Apache 2.0 的 NanoDet-Plus 重訓。

## 架構

### 處理流程（`main.py`）

```
影片
 ├─ 1. YOLO 逐幀偵測（球、球棒、棒頭、棒尾、本壘板）
 ├─ 2. 資料彙整：全部球偵測／棒頭／球棒／本壘板 bbox
 ├─ 3. BatCloudTracker：靜止叢集移除 → 雜訊過濾 → 揮棒視窗
 ├─ 4. CloudBallTracker：靜止叢集移除 → 情境判斷（T座／投球／側拋）
 │      → TrajectoryFitter（Sequential RANSAC）→ Contact Frame
 ├─ 5. compute_ball_physics()：Velocity Window → LA → EV
 ├─ 6. 軌跡合理性驗證（只影響繪圖與除錯面板）
 └─ 7. 輸出 <影片檔名>_tracked.mp4
```

球與球棒都採**離線點雲式分析**：先收集全片偵測，再用密度聚類移除靜止背景、用穩健擬合重建軌跡。原因是 240fps 下飛行球偵測稀疏，逐幀線上追蹤訊號不足。

### 物理計算

- **Contact Frame**：優先用 `CloudBallTracker` 內建判定（軌跡轉折點或 T 座球位置），失敗才用 `physics/contact.py` 備援。球棒只作信心度佐證。
- **Exit Velocity**：接觸後軌跡的 vx、vy 各做 Theil-Sen 斜率，以本壘板 bbox 寬度（43.14 cm）定標後合成 `√(vx²+vy²)`。
- **Launch Angle**：像素 Y/X 位移比例（割線法）。

### 目錄

```
├── main.py                     # 整合入口
├── config/constants.py         # 全部數值常數
├── detector/
│   ├── yolo_tracker.py         # YOLO 推論與偵測資料結構
│   ├── ball_tracker_cloud.py   # CloudBallTracker（球，主線）
│   ├── trajectory_fitter.py    # Sequential RANSAC 軌跡擬合
│   ├── bat_tracker_cloud.py    # BatCloudTracker（球棒，主線）
│   ├── barrel_tracker.py       # 棒頭位置，Contact Frame 備援用
│   ├── centroid.py             # 位置資料結構
│   ├── clustering.py           # XY 密度聚類
│   └── pose_tracker.py         # MediaPipe 姿勢追蹤（實驗性，未接入）
├── physics/
│   ├── pipeline.py             # 物理計算唯一入口
│   ├── contact.py              # 擊球幀備援判定
│   ├── velocity.py             # Exit Velocity
│   ├── angle.py                # Launch Angle
│   ├── trajectory.py           # 球棒偵測前處理、圓弧擬合
│   └── trajectory_validator.py # 軌跡合理性驗證
├── visualizer/overlay.py       # 軌跡與數據面板繪製
├── tools/                      # 輔助工具：homography、raw YOLO 視覺化、Claude 審查
├── diagnostics/                # 需真實影片的手動診斷腳本
├── tests/unit/                 # pytest 單元測試
├── md/PROJECT_PROGRESS.md      # 專案進度
├── Training/                   # 模型權重（不進版控）
├── Test_vod/                   # 測試影片（不進版控）
├── extract_training_frames.py  # 擷取訓練影格
└── test_detection_frames.py    # 偵測視覺化小工具（路徑寫死）
```

## 快速開始

需要 Python 3.12。

```bash
pip install opencv-python numpy ultralytics
pip install pytest                    # 單元測試
pip install matplotlib                # 選用：診斷腳本的點雲圖
pip install mediapipe                 # 選用：姿勢追蹤
pip install anthropic python-dotenv   # 選用：tools/claude_reviewer.py

py -3.12 main.py <影片路徑>
py -3.12 -m pytest

py -3.12 diagnostics/side_view_ev.py <影片路徑>      # 側拍 EV/LA 診斷
py -3.12 diagnostics/cloud_tracker.py <影片路徑>     # 球軌跡點雲診斷
py -3.12 diagnostics/bat_trail_cloud.py <影片路徑>   # 球棒軌跡診斷
```

> ⚠️ 目前固定假設影片為 240fps，其他幀率的初速數值不可用。

## 編碼規範

KISS · YAGNI · DRY · SOLID；Google Python 風格；pylint（設定見 `.pylintrc`）。
**嚴禁**：魔術數字、硬編碼、靜默忽略例外、`from x import *`、被註解的死碼、旗標參數。所有配置集中於 `config/constants.py`。
