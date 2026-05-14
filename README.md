# AI Cup 2025 — 羽球擊球預測

> 2025 AI Cup 競賽解題專案：給定羽球對局序列，預測下一拍的擊球動作、落點，以及發球方是否得分。

## 專案簡介

本專案為 [AI Cup 2025](https://www.aicup.tw/) 羽球擊球預測競賽的參賽程式。競賽任務是 **多任務序列分類**：

| 預測目標 | 說明 | 任務類型 |
|---|---|---|
| `actionId` | 下一拍擊球動作類型 | 多元分類 |
| `pointId` | 下一拍落點 | 多元分類 |
| `serverGetPoint` | 發球方是否最終得分 | 二元分類 |

模型以對局中每一拍的特徵（持拍手、力道、旋轉、位置等）作為輸入，以 LSTM 編碼整段序列後同時輸出三個預測。

## 功能特色

- **多任務 LSTM 模型**：三個預測頭共享序列 Encoder，參數效率高
- **前綴樣本訓練**：把完整 rally 切成多段前綴，模擬 test 資料「rally 進行中」的情境
- **特徵工程**：自動衍生前一拍特徵（`prev_actionId` 等）、落點 × 持拍手交叉特徵
- **類別不平衡處理**：依類別頻率自動計算 class weight
- **實驗追蹤**：整合 MLflow，自動記錄超參數與指標
- **TensorBoard 視覺化**：訓練曲線即時監控
- **多種子 Ensemble**：以不同隨機種子訓練多個模型，平均機率提升穩定性
- **RunPod 雲端支援**：自動偵測執行環境，無縫切換本地端與雲端 GPU

## 使用技術

| 類型 | 套件 |
|---|---|
| 深度學習 | PyTorch |
| 資料處理 | pandas, NumPy |
| 評估指標 | scikit-learn（F1-score, AUC） |
| 實驗追蹤 | MLflow |
| 訓練視覺化 | TensorBoard |
| 環境 | Python 3.10+，支援 CUDA / Apple MPS / CPU |

## 安裝方式

```bash
# 1. 複製專案
git clone https://github.com/<your-username>/ai-cup.git
cd ai-cup

# 2. 建立虛擬環境（建議）
python -m venv venv
source venv/bin/activate       # macOS / Linux
# venv\Scripts\activate        # Windows

# 3. 安裝套件
pip install -r requirements.txt
```

## 資料準備

競賽資料請從 [AI Cup 官網](https://www.aicup.tw/) 下載，將以下檔案放到專案根目錄：

```
ai-cup/
├── train.csv
└── test.csv
```

> **注意**：本 repo 內已附上 `train.csv` 與 `test.csv`，若官方有更新版本請以官網為準。

## 使用方式

### 基本訓練（本地端）

```bash
python Baseline.py
```

常用參數：

```bash
python Baseline.py \
  --train train.csv \
  --test  test.csv \
  --out   submission.csv \
  --epochs 30 \
  --batch  128 \
  --hidden 128 \
  --layers 1 \
  --drop   0.3 \
  --lr     1e-3 \
  --cv_folds 5   # 0 = 單次 train/val split，>0 = K-Fold CV
```

### 多種子訓練（生成 ensemble 用）

```bash
python Baseline_3seed_train.py
```

此腳本會以多個隨機種子各訓練一次，分別輸出 `proba_seed*.csv`。

### Ensemble 平均機率

```bash
python ensemble_probs.py \
  --proba_files proba_seed42.csv proba_seed123.csv proba_seed2024.csv \
  --out submission_ensemble.csv
```

### RunPod 雲端訓練

```bash
# 自動偵測環境
python Baseline_runpod.py

# 顯式指定
python Baseline_runpod.py --env runpod --amp
```

### 監控訓練過程

```bash
# TensorBoard
tensorboard --logdir output/tensorboard --host 0.0.0.0 --port 6006

# MLflow UI
mlflow ui --backend-store-uri file:./output/mlruns --host 127.0.0.1 --port 5001
```

## 專案結構

```
ai-cup/
├── Baseline.py              # 主要訓練腳本（含完整中文註解）
├── Baseline_runpod.py       # RunPod 雲端版（含環境自動偵測）
├── Baseline_3seed_train.py  # 多種子訓練腳本（生成 ensemble 輸入）
├── ensemble_probs.py        # Ensemble 工具（平均多模型機率）
├── requirements.txt         # Python 套件需求
├── train.csv                # 訓練資料（競賽提供）
├── test.csv                 # 測試資料（競賽提供）
├── sample_submission.csv    # 提交格式範例
└── output/                  # 訓練產出（.gitignore 已排除）
    ├── best_model.pt        # 最佳模型權重
    ├── submission.csv       # 預測結果
    ├── mlruns/              # MLflow 實驗紀錄
    └── tensorboard/         # TensorBoard log
```

## 模型架構

```
輸入序列（每拍特徵）
  ↓
Embedding 層（類別特徵） + 標準化（數值特徵）
  ↓
LSTM Encoder（可設定層數、隱藏層大小）
  ↓
取最後時間步的隱藏狀態
  ├─ ActionHead  → actionId 分類
  ├─ PointHead   → pointId 分類
  └─ RallyHead   → serverGetPoint 二元分類
```

## CLI 參數說明

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--train` | `train.csv` | 訓練資料路徑 |
| `--test` | `test.csv` | 測試資料路徑 |
| `--out` | `submission.csv` | 輸出預測檔名 |
| `--epochs` | `30` | 最大訓練輪數 |
| `--batch` | `128` | Batch size |
| `--emb` | `16` | Embedding 維度 |
| `--hidden` | `128` | LSTM 隱藏層大小 |
| `--layers` | `1` | LSTM 層數 |
| `--drop` | `0.3` | Dropout 比例 |
| `--lr` | `1e-3` | 初始學習率 |
| `--weight_decay` | `5e-4` | L2 正則化係數 |
| `--patience` | `4` | Early stopping 容忍輪數 |
| `--val_size` | `0.10` | 驗證集比例（single split 時） |
| `--cv_folds` | `0` | K-Fold 折數（0 = 不使用 CV） |
| `--run_name` | `stable_v1` | MLflow run 名稱 |

## 授權

本專案採用 [MIT License](LICENSE)。

## 作者

**Mr.chenTB**  
GitHub: [@Mr.chenTB](https://github.com/Mr.chenTB)
# AI-CUP-Table-Tennis-Prediction
