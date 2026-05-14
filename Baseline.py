from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

import mlflow


# ============================================================
# 全域常數
# ============================================================

SEED = 42
PAD_TOKEN = 0       # Embedding 的 padding 索引（0 號保留給填充位）
IGNORE_INDEX = -100 # PyTorch CrossEntropy 預設忽略的標籤值（用於遮蔽無效標籤）

# ---- 特徵分類 ----
# 類別型特徵：原始欄位 + 前一拍對應欄位（用 groupby shift 產生）
# 注意：scoreSelf / scoreOther 已移除，因為它們洩漏 rally 最終結果
CATEGORICAL_FEATURES = [
    "sex", "handId", "strengthId", "spinId",
    "pointId", "actionId", "positionId", "strikeId",
    # 前一拍的類別特徵（透過 shift(1) 衍生，NaN 填 -1）
    'prev_actionId', 'prev_pointId', 'prev_positionId',
    'prev_strikeId', 'prev_spinId', 'prev_strengthId',
]

# 數值型特徵：目前只有拍次編號
NUMERIC_FEATURES = [
    "strikeNumber",
]

# 手工衍生的類別特徵
ENGINEERED_CATEGORICAL = [
    "is_server_turn",   # 拍次奇偶（1=發球方回擊，0=接球方回擊）
    "point_hand",       # 落點 × 持拍手（字串拼接，解決左右手鏡像問題）
]

# 手工衍生的數值特徵（score_diff 因洩漏已移除，目前為空）
ENGINEERED_NUMERIC = []


# ============================================================
# 設備與隨機種子
# ============================================================

def set_seeds(seed: int = SEED) -> None:
    """固定所有隨機源，確保實驗可重現。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """依優先順序選擇運算設備：CUDA GPU > Apple MPS > CPU。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ============================================================
# 第一階段：探索性資料分析（EDA）
# ============================================================

def run_eda(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """印出資料統計，特別關注 train 和 test 的序列長度差異。

    train rally 是完整比賽；test rally 是「進行中片段」，長度通常較短。
    這個差異說明為什麼訓練時要把 rally 切成多段前綴樣本。
    """
    print("\n" + "=" * 60)
    print(" EDA: 探索性資料分析")
    print("=" * 60)

    # ---- 1. 序列長度（同時比較 train 和 test）----
    train_lengths = train_df.groupby("rally_uid").size()
    test_lengths = test_df.groupby("rally_uid").size()

    print(f"\n[Train 序列長度] 共 {len(train_lengths)} 個 rally")
    print(f"  平均: {train_lengths.mean():.1f}  P50: {int(train_lengths.quantile(0.50))}  "
          f"P95: {int(train_lengths.quantile(0.95))}  最長: {train_lengths.max()}")

    print(f"\n[Test 序列長度] 共 {len(test_lengths)} 個 rally")
    print(f"  平均: {test_lengths.mean():.1f}  P50: {int(test_lengths.quantile(0.50))}  "
          f"P95: {int(test_lengths.quantile(0.95))}  最長: {test_lengths.max()}")

    print(f"\n  → Train 和 Test 長度差異說明 test 給的是「rally 進行中」的片段")
    print(f"  → 訓練資料會切成「前綴樣本」來模擬 test 的情境")

    # ---- 2. 類別分佈 ----
    print("\n[actionId 類別分佈]")
    action_counts = train_df["actionId"].value_counts().sort_index()
    print(action_counts.to_string())
    imbalance = action_counts.max() / max(action_counts.min(), 1)
    print(f"  → 最大/最小類別比例: {imbalance:.1f}x")  # 越大代表類別越不平衡

    print("\n[pointId 類別分佈]")
    point_counts = train_df["pointId"].value_counts().sort_index()
    print(point_counts.to_string())

    # rally 層級的勝負分佈（每個 rally 取第一列即可，因為同一 rally 值相同）
    rally_labels = train_df.groupby("rally_uid")["serverGetPoint"].first()
    print("\n[serverGetPoint 分佈（rally 層級）]")
    print(rally_labels.value_counts().to_string())

    print("=" * 60 + "\n")

    return {
        "train_p95_length": int(train_lengths.quantile(0.95)),
        "test_max_length": int(test_lengths.max()),
    }


# ============================================================
# 第二階段：特徵工程
# ============================================================

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """在原始欄位之外加入手工衍生特徵，豐富模型的輸入資訊。"""
    df = df.copy()

    # 拍次奇偶：strikeNumber 為奇數時通常是發球方在打球
    df["is_server_turn"] = (df["strikeNumber"] % 2).astype(int)

    # 落點 × 持拍手：把兩個欄位拼成字串
    # 目的：同一個落點對左手拍和右手拍意義不同（鏡像問題）
    df["point_hand"] = (
        df["pointId"].astype(str) + "_" + df["handId"].astype(str)
    )

    # 前一拍特徵：把指定欄位往後移一格（shift(1)），NaN 用 -1 填充
    # 這讓模型可以直接看到「上一拍打了什麼」，不需要自己從序列推斷
    prev_cols = ['actionId', 'pointId', 'positionId', 'strikeId', 'spinId', 'strengthId']
    for col in prev_cols:
        df[f"prev_{col}"] = df.groupby("rally_uid")[col].shift(1).fillna(-1).astype(int)

    # 截斷 strikeNumber 異常值，避免極端值影響標準化
    df["strikeNumber"] = df["strikeNumber"].clip(0, 40)

    return df


# ============================================================
# 第三階段：類別編碼與數值標準化
# ============================================================

class CategoryEncoder:
    """把類別欄位的原始值映射成整數索引，供 Embedding 層使用。

    規則：
      - 索引從 1 開始，0 保留給 padding（PAD_TOKEN）
      - 以 train 的唯一值為準；test 若出現未知值，映射結果為 0（padding）
    """

    def __init__(self):
        self.maps: dict[str, dict] = {}  # {欄位名: {原始值: 整數索引}}

    def fit(self, df: pd.DataFrame, columns: list[str]) -> None:
        """從訓練集建立每個欄位的值→索引映射表。"""
        for col in columns:
            unique_values = sorted(df[col].dropna().unique().tolist())
            # idx+1 讓索引從 1 開始，0 留給 padding
            self.maps[col] = {value: idx + 1 for idx, value in enumerate(unique_values)}

    def transform_column(self, series: pd.Series, column: str) -> np.ndarray:
        """將一個欄位的值轉換為整數索引陣列。未知值填 0（padding）。"""
        mapping = self.maps[column]
        return series.map(mapping).fillna(0).astype(np.int64).values

    def vocab_size(self, column: str) -> int:
        """回傳該欄位的詞彙表大小（包含 padding 位，所以 +1）。"""
        return len(self.maps[column]) + 1


class NumericScaler:
    """對數值特徵做 z-score 標準化：(x - mean) / std。

    以 train 統計量為準，同樣的參數套用到 val 和 test。
    """

    def __init__(self):
        self.stats: dict[str, tuple[float, float]] = {}  # {欄位名: (mean, std)}

    def fit(self, df: pd.DataFrame, columns: list[str]) -> None:
        """從訓練集計算每個數值欄位的 mean 和 std。"""
        for col in columns:
            mean = float(df[col].mean())
            std = float(df[col].std()) or 1.0  # 防止除以零
            self.stats[col] = (mean, std)

    def transform_column(self, series: pd.Series, column: str) -> np.ndarray:
        """對單一欄位做標準化，NaN 用 mean 填充。"""
        mean, std = self.stats[column]
        return ((series.fillna(mean) - mean) / std).astype(np.float32).values


# ============================================================
# 第四階段：序列建構（核心改動）
# ============================================================

class RallyDataset(Dataset):
    """將每個完整 rally 切成多筆「前綴預測」樣本。

    給定完整 rally [r1, r2, r3, r4, r5]，切成：
      樣本 1: 輸入 [r1]              → 預測 r2 的 action/point
      樣本 2: 輸入 [r1, r2]          → 預測 r3 的 action/point
      樣本 3: 輸入 [r1, r2, r3]      → 預測 r4 的 action/point
      樣本 4: 輸入 [r1, r2, r3, r4]  → 預測 r5 的 action/point

    這樣做的好處：
      1. 訓練分佈和 test 一致（test 也是給前幾拍，預測下一拍）
      2. 輸入序列永遠不包含要預測的那一拍，避免標籤洩漏
      3. 每個 rally 產生多筆樣本，有效增加訓練資料量
    """

    def __init__(
        self,
        df: pd.DataFrame,
        cat_encoder: CategoryEncoder,
        num_scaler: NumericScaler,
        action_class_to_idx: dict,  # actionId 原始值 → 模型輸出索引
        point_class_to_idx: dict,   # pointId  原始值 → 模型輸出索引
        max_len: int,               # 序列最大長度（超過則保留最近的 max_len 拍）
    ):
        self.cat_encoder = cat_encoder
        self.num_scaler = num_scaler

        all_cat_columns = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
        all_num_columns = NUMERIC_FEATURES + ENGINEERED_NUMERIC

        self.samples = []
        for rally_uid, group in df.groupby("rally_uid"):
            if len(group) < 2:
                continue  # 至少要 2 拍才能形成「前綴 → 下一拍」的配對

            group = group.sort_values("strikeNumber").reset_index(drop=True)

            # 一次把整個 rally 全部編碼，後面再依前綴長度切片（效率較高）
            full_cat = np.stack([
                cat_encoder.transform_column(group[col], col)
                for col in all_cat_columns
            ], axis=1)  # shape: (rally_len, n_cat)

            full_num = np.stack([
                num_scaler.transform_column(group[col], col)
                for col in all_num_columns
            ], axis=1)  # shape: (rally_len, n_num)

            action_ids = group["actionId"].values
            point_ids = group["pointId"].values
            # 每筆樣本的 rally 勝負都用整個 rally 的真實結果
            y_rally = int(group["serverGetPoint"].iloc[0])

            # 對每個前綴長度 k = 1, 2, ..., len-1，各建立一筆樣本
            for k in range(1, len(group)):
                # 若前綴超過 max_len，只保留最近的 max_len 拍（滑動視窗）
                if k > max_len:
                    cat_slice = full_cat[k - max_len:k]
                    num_slice = full_num[k - max_len:k]
                else:
                    cat_slice = full_cat[:k]
                    num_slice = full_num[:k]

                # 標籤：第 k+1 拍（0-indexed，所以取 index k）
                next_action = action_class_to_idx.get(action_ids[k], IGNORE_INDEX)
                next_point = point_class_to_idx.get(point_ids[k], IGNORE_INDEX)

                # 跳過標籤無效的樣本（例如 test 出現訓練集沒見過的類別）
                if next_action == IGNORE_INDEX or next_point == IGNORE_INDEX:
                    continue

                self.samples.append({
                    "cat": cat_slice,         # 類別特徵序列
                    "num": num_slice,         # 數值特徵序列
                    "y_action_next": next_action,   # 下一拍的 actionId（整數索引）
                    "y_point_next": next_point,     # 下一拍的 pointId（整數索引）
                    "y_rally": y_rally,             # 這場 rally 誰得分（0/1）
                    "length": len(cat_slice),       # 前綴實際長度（供 pack_padded 使用）
                    "rally_uid": int(rally_uid),
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def collate_fn(batch: list[dict]) -> dict:
    """自訂 batch 整理函式：將長度不一的前綴序列右補零至同一長度。

    PyTorch 預設的 collate 無法處理長度不同的序列，
    這裡手動補 zero-padding，並記錄每個樣本的真實長度，
    供 LSTM 的 pack_padded_sequence 跳過 padding 位置。
    """
    max_len = max(item["length"] for item in batch)
    n_cat = batch[0]["cat"].shape[1]   # 類別特徵數量
    n_num = batch[0]["num"].shape[1]   # 數值特徵數量
    batch_size = len(batch)

    # 預先分配補零矩陣（預設全 0）
    cat = np.zeros((batch_size, max_len, n_cat), dtype=np.int64)
    num = np.zeros((batch_size, max_len, n_num), dtype=np.float32)
    y_action = np.zeros(batch_size, dtype=np.int64)
    y_point = np.zeros(batch_size, dtype=np.int64)
    y_rally = np.zeros(batch_size, dtype=np.float32)
    lengths = np.zeros(batch_size, dtype=np.int64)

    for i, item in enumerate(batch):
        L = item["length"]
        cat[i, :L] = item["cat"]        # 只填前 L 個時間步，後面保持 0（padding）
        num[i, :L] = item["num"]
        y_action[i] = item["y_action_next"]
        y_point[i] = item["y_point_next"]
        y_rally[i] = item["y_rally"]
        lengths[i] = L

    return {
        "cat": torch.from_numpy(cat),
        "num": torch.from_numpy(num),
        "y_action": torch.from_numpy(y_action),
        "y_point": torch.from_numpy(y_point),
        "y_rally": torch.from_numpy(y_rally),
        "lengths": torch.from_numpy(lengths),
    }


# ============================================================
# 第五階段：模型
# ============================================================

class MultiTaskLSTM(nn.Module):
    """多任務 LSTM，同時預測三個目標。

    架構概覽：
      輸入序列 → [Embedding] + [數值特徵] → LSTM → 取最後有效隱藏狀態
        ├─ action_head → 預測下一拍的 actionId（多分類）
        ├─ point_head  → 預測下一拍的 pointId（多分類）
        └─ rally_head  → 預測發球方是否得分（二元分類）

    輸入：
      - cat:     (B, T, n_cat)  類別特徵（整數 ID）
      - num:     (B, T, n_num)  數值特徵（已標準化的浮點數）
      - lengths: (B,)           每筆樣本的真實序列長度

    輸出：
      - action_logits: (B, n_action)  action 的未正規化分數
      - point_logits:  (B, n_point)   point  的未正規化分數
      - rally_logit:   (B,)           rally  的未正規化分數（sigmoid 後為機率）
    """

    def __init__(
        self,
        cat_vocab_sizes: list[int],   # 每個類別特徵的詞彙表大小
        num_numeric_features: int,    # 數值特徵的維度數
        n_action: int,                # actionId 的類別數
        n_point: int,                 # pointId  的類別數
        emb_dim: int = 16,            # 每個類別特徵的 Embedding 維度
        hidden: int = 128,            # LSTM 隱藏層大小
        num_layers: int = 1,          # LSTM 層數
        dropout: float = 0.3,         # Dropout 比例（防止過擬合）
    ):
        super().__init__()

        # 每個類別特徵各有自己的 Embedding 表
        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_TOKEN)
            for vocab_size in cat_vocab_sizes
        ])

        # LSTM 輸入維度 = 所有類別 Embedding 拼接 + 數值特徵
        lstm_input_dim = emb_dim * len(cat_vocab_sizes) + num_numeric_features

        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            # 單層 LSTM 不支援 dropout（dropout 在層間才有意義）
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        # 三個任務頭：各自一個線性層
        self.action_head = nn.Linear(hidden, n_action)
        self.point_head = nn.Linear(hidden, n_point)
        self.rally_head = nn.Linear(hidden, 1)   # 輸出純量，接 sigmoid 得機率

    def forward(
        self,
        cat: torch.Tensor,
        num: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        # ---- 步驟 1：Embed 所有類別特徵，再與數值特徵拼接 ----
        # cat[:, :, i] 取第 i 個類別特徵的所有時間步
        embedded_cats = [
            emb(cat[:, :, i]) for i, emb in enumerate(self.embeddings)
        ]
        # x shape: (B, T, emb_dim * n_cat + n_num)
        x = torch.cat(embedded_cats + [num], dim=-1)

        # ---- 步驟 2：LSTM 前向傳播（使用 pack 自動略過 padding 位置）----
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        # pad_packed_sequence 還原成一般張量，out shape: (B, T, hidden)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        out = self.dropout(out)

        # ---- 步驟 3：取每個樣本「最後一個有效時間步」的隱藏狀態 ----
        # 不能直接取 out[:, -1]，因為後面有 padding，
        # 必須用 lengths - 1 找到真正最後一步的索引。
        batch_size = out.size(0)
        last_idx = (lengths - 1).clamp(min=0)          # 防止長度為 0 的邊界情況
        batch_idx = torch.arange(batch_size, device=out.device)
        last_hidden = out[batch_idx, last_idx]          # shape: (B, hidden)

        # ---- 步驟 4：三個任務頭各自做線性投影 ----
        action_logits = self.action_head(last_hidden)   # (B, n_action)
        point_logits = self.point_head(last_hidden)     # (B, n_point)
        rally_logit = self.rally_head(last_hidden).squeeze(-1)  # (B,)

        return action_logits, point_logits, rally_logit


# ============================================================
# 第六階段：類別權重
# ============================================================

def compute_class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """計算類別權重，用於緩解類別不平衡問題。

    策略：1 / sqrt(count)（溫和版反頻率加權）
      - 比 1 / count 更溫和，避免對極少數類別懲罰過強
      - 正規化後平均權重 = 1，保持整體損失規模不變

    罕見類別 → 出現次數少 → sqrt(count) 小 → 權重大 → 損失被放大
    常見類別 → 出現次數多 → sqrt(count) 大 → 權重小 → 損失被縮小
    """
    valid_labels = labels[labels != IGNORE_INDEX]
    counts = np.bincount(valid_labels, minlength=n_classes) + 1  # +1 避免除以零
    weights = 1.0 / np.sqrt(counts)
    weights = weights * (n_classes / weights.sum())  # 正規化：平均權重 = 1
    return torch.tensor(weights, dtype=torch.float32)


# ============================================================
# 第七階段：訓練與評估
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    action_weights: torch.Tensor,
    point_weights: torch.Tensor,
    device: torch.device,
    loss_weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
) -> float:
    """執行一個 epoch 的訓練，回傳平均訓練損失。

    損失由三個任務的加權和組成：
      total_loss = 0.4 * loss_action + 0.4 * loss_point + 0.2 * loss_rally
    """
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        # 將資料移到目標設備
        cat = batch["cat"].to(device)
        num = batch["num"].to(device)
        y_action = batch["y_action"].to(device)
        y_point = batch["y_point"].to(device)
        y_rally = batch["y_rally"].to(device)
        lengths = batch["lengths"].to(device)

        action_logits, point_logits, rally_logit = model(cat, num, lengths)

        # 三個任務各自的損失
        loss_action = F.cross_entropy(
            action_logits, y_action,
            weight=action_weights.to(device),  # 類別加權，緩解不平衡
        )
        loss_point = F.cross_entropy(
            point_logits, y_point,
            weight=point_weights.to(device),
        )
        # rally 是二元分類，用 BCE with logits（數值穩定，不需先 sigmoid）
        loss_rally = F.binary_cross_entropy_with_logits(rally_logit, y_rally)

        w_a, w_p, w_r = loss_weights
        loss = w_a * loss_action + w_p * loss_point + w_r * loss_rally

        optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪：防止 LSTM 出現梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bs = cat.size(0)
        total_loss += loss.item() * bs  # 累計總損失（乘以 batch size 做加權平均）
        total_samples += bs

    return total_loss / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    action_weights: torch.Tensor,
    point_weights: torch.Tensor,
    device: torch.device,
    loss_weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
) -> dict:
    """在驗證集上評估模型，回傳損失、F1 和最終競賽分數。

    競賽評分公式：
      Score = 0.4 * F1_macro(action) + 0.4 * F1_macro(point) + 0.2 * AUC(rally)
    """
    model.eval()  # 關閉 Dropout，啟用 BatchNorm 的推論模式
    total_loss = 0.0
    total_samples = 0

    # 收集所有樣本的真實標籤與預測結果
    a_true, a_pred   = [], []
    p_true, p_pred   = [], []
    r_true, r_prob   = [], []
    lengths_all      = []   # [PREFIX-LEN] 收集每筆樣本的前綴長度

    for batch in loader:
        cat = batch["cat"].to(device)
        num = batch["num"].to(device)
        y_action = batch["y_action"].to(device)
        y_point = batch["y_point"].to(device)
        y_rally = batch["y_rally"].to(device)
        lengths = batch["lengths"].to(device)

        action_logits, point_logits, rally_logit = model(cat, num, lengths)

        loss_action = F.cross_entropy(
            action_logits, y_action, weight=action_weights.to(device)
        )
        loss_point = F.cross_entropy(
            point_logits, y_point, weight=point_weights.to(device)
        )
        loss_rally = F.binary_cross_entropy_with_logits(rally_logit, y_rally)

        w_a, w_p, w_r = loss_weights
        loss = w_a * loss_action + w_p * loss_point + w_r * loss_rally

        bs = cat.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        # 收集預測結果（轉回 CPU + numpy，方便 sklearn 計算指標）
        a_true.extend(y_action.cpu().numpy().tolist())
        a_pred.extend(action_logits.argmax(dim=-1).cpu().numpy().tolist())
        p_true.extend(y_point.cpu().numpy().tolist())
        p_pred.extend(point_logits.argmax(dim=-1).cpu().numpy().tolist())
        r_true.extend(y_rally.cpu().numpy().tolist())
        r_prob.extend(torch.sigmoid(rally_logit).cpu().numpy().tolist())
        lengths_all.extend(lengths.cpu().numpy().tolist())   # [PREFIX-LEN]

    # 計算各任務指標
    f1_action = f1_score(a_true, a_pred, average="macro", zero_division=0)
    f1_point = f1_score(p_true, p_pred, average="macro", zero_division=0)
    # 若驗證集只有一個 rally 類別（極少見），AUC 無法計算，回傳 0.5（隨機基準）
    auc = roc_auc_score(r_true, r_prob) if len(set(r_true)) > 1 else 0.5

    # 競賽最終分數
    final_score = 0.4 * f1_action + 0.4 * f1_point + 0.2 * auc

    return {
        "loss": total_loss / total_samples,
        "f1_action": f1_action,
        "f1_point": f1_point,
        "auc": auc,
        "final_score": final_score,
        # 保留原始預測，供 classification_report 與 prefix-length 分析
        "a_true": a_true,
        "a_pred": a_pred,
        "p_true": p_true,
        "p_pred": p_pred,
        "lengths": lengths_all,   # [PREFIX-LEN]
    }


# ============================================================
# 第八階段：測試集推論
# ============================================================

@torch.no_grad()
def predict_test(
    model: nn.Module,
    test_df: pd.DataFrame,
    cat_encoder: CategoryEncoder,
    num_scaler: NumericScaler,
    action_classes: list,   # 模型輸出索引 → actionId 原始值（list，索引即位置）
    point_classes: list,    # 模型輸出索引 → pointId  原始值
    device: torch.device,
    max_len: int,
) -> pd.DataFrame:
    """對 test 中的每個 rally 推論下一拍動作與 rally 結果。

    test 的每個 rally 已是「進行中片段」，直接把整段序列餵入模型，
    模型輸出「下一拍最可能的 actionId / pointId」以及「發球方得分機率」。
    """
    model.eval()

    all_cat_columns = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
    all_num_columns = NUMERIC_FEATURES + ENGINEERED_NUMERIC

    rows = []
    for rally_uid, group in test_df.groupby("rally_uid"):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        L = len(group)

        # 編碼類別與數值特徵
        cat_array = np.stack([
            cat_encoder.transform_column(group[col], col)
            for col in all_cat_columns
        ], axis=1)
        num_array = np.stack([
            num_scaler.transform_column(group[col], col)
            for col in all_num_columns
        ], axis=1)

        # 若序列超過 max_len，只保留最近的 max_len 拍（與訓練保持一致）
        if L > max_len:
            cat_array = cat_array[-max_len:]
            num_array = num_array[-max_len:]
            L = max_len

        # 加上 batch 維度（unsqueeze(0) 讓 shape 從 (L,*) → (1, L,*)）
        cat_t = torch.from_numpy(cat_array).long().unsqueeze(0).to(device)
        num_t = torch.from_numpy(num_array).float().unsqueeze(0).to(device)
        lengths_t = torch.tensor([L], dtype=torch.long).to(device)

        action_logits, point_logits, rally_logit = model(cat_t, num_t, lengths_t)

        # argmax 取最高分的類別索引，再查表得原始 ID
        a_idx = int(action_logits[0].argmax().item())
        p_idx = int(point_logits[0].argmax().item())
        rally_p = float(torch.sigmoid(rally_logit[0]).item())  # 轉為 [0,1] 機率

        action_pred = int(action_classes[a_idx])
        point_pred = int(point_classes[p_idx])

        rows.append({
            "rally_uid": int(rally_uid),
            "actionId": action_pred,
            "pointId": point_pred,
            "serverGetPoint": rally_p,
        })

    return pd.DataFrame(rows).sort_values("rally_uid")


# ============================================================
# 輔助：JSON 序列化
# ============================================================

def to_jsonable(obj):
    """遞迴將 numpy / set / tuple 等型別轉換為 JSON 可序列化的 Python 原生型別。

    mlflow.log_dict 和 json.dump 只接受標準 Python 型別，
    numpy 的整數/浮點數/陣列必須先轉換。
    """
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            # dict 的 key 也必須轉成可序列化型別
            if isinstance(k, np.integer):
                k = int(k)
            elif isinstance(k, np.floating):
                k = float(k)
            elif not isinstance(k, (str, int, float, bool)) and k is not None:
                k = str(k)
            result[k] = to_jsonable(v)
        return result
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ============================================================
# [MODIFIED] Next-step label helpers（用於建立 target class space 與分佈統計）
# ============================================================

def collect_next_labels(df: pd.DataFrame, label_col: str) -> list:
    """收集每個 rally 第 2 拍以後的 target labels，回傳排序後的唯一值 list。

    這確保 action_classes / point_classes 只包含真正作為「next-step target」的類別，
    而非所有出現在第一拍的類別（第一拍沒有前綴，不會是預測目標）。
    """
    labels = []
    for _, group in df.groupby("rally_uid"):
        group = group.sort_values("strikeNumber")
        if len(group) >= 2:
            labels.extend(group[label_col].values[1:].tolist())
    return sorted(pd.Series(labels).dropna().unique().tolist())


def collect_next_label_distribution(df: pd.DataFrame, label_col: str) -> pd.Series:
    """收集 next-step target 的類別分佈（用於印出 train / val 分佈比較）。"""
    labels = []
    for _, group in df.groupby("rally_uid"):
        group = group.sort_values("strikeNumber")
        if len(group) >= 2:
            labels.extend(group[label_col].values[1:].tolist())
    return pd.Series(labels).dropna().value_counts().sort_index()


# ============================================================
# [PREFIX-LEN] Prefix length 分組分析
# ============================================================

def report_by_length(
    y_true: list,
    y_pred: list,
    lengths: list,
    name: str,
) -> None:
    """印出各 prefix 長度區間的 macro F1 與 accuracy。

    bins: 1 | 2 | 3 | 4-5 | 6-10 | 11+
    此分析對應競賽 test 短序列（P50=2）的實際情境。
    """
    df_eval = pd.DataFrame({
        "y_true":  y_true,
        "y_pred":  y_pred,
        "length":  lengths,
    })

    bins   = [0, 1, 2, 3, 5, 10, 999]
    labels = ["1", "2", "3", "4-5", "6-10", "11+"]

    df_eval["len_bin"] = pd.cut(
        df_eval["length"],
        bins=bins,
        labels=labels,
        right=True,
    )

    print(f"\n[{name} macro F1 by prefix length]")
    for b in labels:
        sub = df_eval[df_eval["len_bin"] == b]
        if len(sub) == 0:
            continue
        score = f1_score(
            sub["y_true"],
            sub["y_pred"],
            average="macro",
            zero_division=0,
        )
        acc = (sub["y_true"] == sub["y_pred"]).mean()
        print(f"  {b:>5}: n={len(sub):>5}  macro_f1={score:.4f}  acc={acc:.4f}")


# ============================================================
# [CV] 核心訓練流程（single split 和 CV 各 fold 共用，避免重複程式碼）
# ============================================================

def train_one_run(
    train_subset: pd.DataFrame,
    val_subset: pd.DataFrame,
    all_cat_columns: list[str],
    all_num_columns: list[str],
    max_len: int,
    args: argparse.Namespace,
    device: torch.device,
    run_dir: Path,
    fold_idx: int | None = None,
) -> dict:
    """執行一次完整的 encoder fit → 訓練 → 驗證，回傳最佳指標與模型產物。

    呼叫端必須已在有效的 MLflow run context 內（parent 或 nested run 皆可）。

    Parameters
    ----------
    train_subset / val_subset  已切好的子集（encoder/scaler 不能看 val）
    all_cat_columns / all_num_columns  特徵欄位列表
    max_len        序列截斷長度
    args           全局超參數
    device         運算設備
    run_dir        本次 run 的輸出目錄（存 best_model.pt / TensorBoard logs）
    fold_idx       CV fold 索引（None = single split，影響 log 標籤與 report 輸出）
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    tag = f"Fold {fold_idx}" if fold_idx is not None else "SingleSplit"

    # ---- Encoder / Scaler：只 fit train_subset，避免 validation leakage ----
    cat_encoder = CategoryEncoder()
    cat_encoder.fit(train_subset, all_cat_columns)
    num_scaler = NumericScaler()
    num_scaler.fit(train_subset, all_num_columns)

    # ---- Target class space：只從 train_subset 的 next-step labels 建立 ----
    action_classes      = collect_next_labels(train_subset, "actionId")
    point_classes       = collect_next_labels(train_subset, "pointId")
    action_class_to_idx = {c: i for i, c in enumerate(action_classes)}
    point_class_to_idx  = {c: i for i, c in enumerate(point_classes)}
    n_action = len(action_classes)
    n_point  = len(point_classes)

    print(f"\n[{tag}] n_action={n_action}  n_point={n_point}")
    print(f"  action_classes = {action_classes}")
    print(f"  point_classes  = {point_classes}")

    for split_name, subset in [("Train", train_subset), ("Val", val_subset)]:
        a_dist = collect_next_label_distribution(subset, "actionId")
        p_dist = collect_next_label_distribution(subset, "pointId")
        print(f"\n  [{split_name}] target action distribution:\n{a_dist.to_string()}")
        print(f"\n  [{split_name}] target point distribution:\n{p_dist.to_string()}")

    # ---- Dataset / DataLoader ----
    train_dataset = RallyDataset(
        train_subset, cat_encoder, num_scaler,
        action_class_to_idx, point_class_to_idx, max_len,
    )
    val_dataset = RallyDataset(
        val_subset, cat_encoder, num_scaler,
        action_class_to_idx, point_class_to_idx, max_len,
    )
    print(f"\n[{tag}] train samples={len(train_dataset)}  val samples={len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch, shuffle=True,
        collate_fn=collate_fn, num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch * 2, shuffle=False,
        collate_fn=collate_fn, num_workers=0,
    )

    # ---- Class weights：只從 train_dataset 的標籤分佈計算 ----
    all_y_action = np.array([s["y_action_next"] for s in train_dataset.samples])
    all_y_point  = np.array([s["y_point_next"]  for s in train_dataset.samples])
    action_weights = compute_class_weights(all_y_action, n_action)
    point_weights  = compute_class_weights(all_y_point,  n_point)

    # ---- Feature config → MLflow artifact ----
    feature_config = {
        "tag": tag,
        "features": {
            "categorical": list(all_cat_columns),
            "numerical":   list(all_num_columns),
        },
        "targets": {
            "action_classes": to_jsonable(action_classes),
            "point_classes":  to_jsonable(point_classes),
        },
        "data": {
            "n_train_rallies": int(train_subset["rally_uid"].nunique()),
            "n_val_rallies":   int(val_subset["rally_uid"].nunique()),
            "n_train_samples": len(train_dataset),
            "n_val_samples":   len(val_dataset),
        },
        "encoders": {"categorical_maps": to_jsonable(cat_encoder.maps)},
        "scalers":  {
            "numerical_stats": {
                col: {"mean": float(m), "std": float(s)}
                for col, (m, s) in num_scaler.stats.items()
            },
        },
    }
    artifact_key = f"feature_config_{tag.replace(' ', '_')}.json"
    mlflow.log_dict(feature_config, artifact_file=f"feature_engineering/{artifact_key}")

    # ---- Model ----
    cat_vocab_sizes = [cat_encoder.vocab_size(c) for c in all_cat_columns]
    n_numeric = len(all_num_columns)

    model = MultiTaskLSTM(
        cat_vocab_sizes=cat_vocab_sizes,
        num_numeric_features=n_numeric,
        n_action=n_action,
        n_point=n_point,
        emb_dim=args.emb,
        hidden=args.hidden,
        num_layers=args.layers,
        dropout=args.drop,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{tag}] 模型參數量: {n_params:,}")

    mlflow.log_params({"n_action": n_action, "n_point": n_point, "n_params": n_params})

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=args.scheduler_patience,
    )

    # ---- Training loop（含 Early Stopping + TensorBoard）----
    writer     = SummaryWriter(log_dir=str(run_dir / "runs"))
    model_path = run_dir / "best_model.pt"

    history    = []
    best_score = -1.0
    best_epoch = 0
    no_improve = 0

    print(f"\n[{tag}] 開始訓練（最多 {args.epochs} epochs）...")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer,
            action_weights, point_weights, device,
        )
        val_metrics = evaluate(
            model, val_loader, action_weights, point_weights, device,
        )
        scheduler.step(val_metrics["final_score"])

        print(
            f"  [{tag} E{epoch}/{args.epochs}] "
            f"loss={train_loss:.4f}  val_loss={val_metrics['loss']:.4f}  "
            f"F1_a={val_metrics['f1_action']:.4f}  F1_p={val_metrics['f1_point']:.4f}  "
            f"AUC={val_metrics['auc']:.4f}  Score={val_metrics['final_score']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **{k: v for k, v in val_metrics.items()
               if k not in ("a_true", "a_pred", "p_true", "p_pred")},
            "lr": optimizer.param_groups[0]["lr"],
        })

        mlflow.log_metrics({
            "train_loss":  train_loss,
            "val_loss":    val_metrics["loss"],
            "f1_action":   val_metrics["f1_action"],
            "f1_point":    val_metrics["f1_point"],
            "auc":         val_metrics["auc"],
            "final_score": val_metrics["final_score"],
            "lr":          optimizer.param_groups[0]["lr"],
        }, step=epoch)

        writer.add_scalars("Loss", {"train": train_loss, "val": val_metrics["loss"]}, epoch)
        writer.add_scalars("F1", {
            "action": val_metrics["f1_action"],
            "point":  val_metrics["f1_point"],
        }, epoch)
        writer.add_scalar("AUC",          val_metrics["auc"],         epoch)
        writer.add_scalar("Final_Score",  val_metrics["final_score"], epoch)
        writer.add_scalar("LearningRate", optimizer.param_groups[0]["lr"], epoch)

        if val_metrics["final_score"] > best_score:
            best_score = val_metrics["final_score"]
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), model_path)
            print(f"    → New best! Score={best_score:.4f}")
        else:
            no_improve += 1
            print(f"    → No improvement {no_improve}/{args.patience}")
            if no_improve >= args.patience:
                print(f"    Early stopping at epoch {epoch}. Best={best_score:.4f}")
                break

    writer.close()
    print(f"\n[{tag}] 最佳 Epoch={best_epoch}  Score={best_score:.4f}")
    print(f"TensorBoard: tensorboard --logdir={run_dir / 'runs'}")

    mlflow.log_metric("best_score", best_score)
    mlflow.log_metric("best_epoch", best_epoch)
    mlflow.log_artifact(str(model_path))

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    mlflow.log_artifact(str(run_dir / "history.json"))

    # ---- 載入最佳模型做最終 val 評估 ----
    model.load_state_dict(torch.load(model_path, map_location=device))
    final_val = evaluate(model, val_loader, action_weights, point_weights, device)

    # single split 才印詳細 per-class 報告與 prefix-length 分析
    # （CV 下 fold 數量多，精簡輸出）
    if fold_idx is None:
        print(f"\n=== 最終 val 詳細報告 ({tag}) ===")
        print("[actionId 的 per-class 表現]")
        print(classification_report(
            final_val["a_true"], final_val["a_pred"], zero_division=0, digits=3,
        ))
        print("[pointId 的 per-class 表現]")
        print(classification_report(
            final_val["p_true"], final_val["p_pred"], zero_division=0, digits=3,
        ))

        # [PREFIX-LEN] prefix length 分組分析
        len_series = pd.Series(final_val["lengths"])
        print(f"\n[Val prefix length distribution]")
        print(f"  count={len(len_series)}  mean={len_series.mean():.2f}  "
              f"std={len_series.std():.2f}  "
              f"P50={int(len_series.quantile(0.50))}  "
              f"P95={int(len_series.quantile(0.95))}  "
              f"max={int(len_series.max())}")
        print(f"  value_counts:\n{len_series.value_counts().sort_index().to_string()}")

        report_by_length(
            final_val["a_true"], final_val["a_pred"], final_val["lengths"], "actionId"
        )
        report_by_length(
            final_val["p_true"], final_val["p_pred"], final_val["lengths"], "pointId"
        )

    return {
        "best_score":     best_score,
        "best_epoch":     best_epoch,
        "f1_action":      final_val["f1_action"],
        "f1_point":       final_val["f1_point"],
        "auc":            final_val["auc"],
        "model":          model,
        "cat_encoder":    cat_encoder,
        "num_scaler":     num_scaler,
        "action_classes": action_classes,
        "point_classes":  point_classes,
        "model_path":     model_path,
    }


# ============================================================
# 主流程
# ============================================================

def main(args: argparse.Namespace) -> None:
    set_seeds(SEED)
    device = get_device()
    print(f"使用設備: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 設定 MLflow 追蹤目錄與實驗名稱
    mlflow_dir = Path(args.mlflow_dir)
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlflow_dir.resolve().as_uri())
    mlflow.set_experiment("Table_Tennis_Prediction")
    print(f"MLflow tracking uri: {mlflow.get_tracking_uri()}")

    with mlflow.start_run(run_name=args.run_name):

        # ---- 步驟 1：讀取原始資料 ----
        print(f"\n[1/8] 讀取資料...")
        train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"])
        test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"])
        print(f"  train: {len(train_df)} 列  test: {len(test_df)} 列")

        # ---- 步驟 2：加入手工衍生特徵 ----
        print(f"\n[2/8] 特徵工程...")
        train_df = add_engineered_features(train_df)
        test_df = add_engineered_features(test_df)
        print(f"  新增特徵: {ENGINEERED_CATEGORICAL + ENGINEERED_NUMERIC}")

        # ---- 步驟 3：EDA（了解資料分佈，決定 max_len）----
        print(f"\n[3/8] EDA...")
        eda_info = run_eda(train_df, test_df)

        # max_len：取 train P95 和 test 最長值的較大者，但不超過 30
        # 目的：兼顧 train 的長序列 rally 和 test 的長度上限
        max_len = min(max(eda_info["train_p95_length"], eda_info["test_max_length"]), 30)
        print(f"  → 採用 max_len = {max_len}")

        all_cat_columns = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
        all_num_columns = NUMERIC_FEATURES + ENGINEERED_NUMERIC
        all_matches     = sorted(train_df["match"].unique())

        # ---- 共用超參數一次記錄至 MLflow ----
        mlflow.log_params({
            "feature_version":    args.feature_version,
            "seed":               SEED,
            "epochs":             args.epochs,
            "batch":              args.batch,
            "emb":                args.emb,
            "hidden":             args.hidden,
            "layers":             args.layers,
            "dropout":            args.drop,
            "lr":                 args.lr,
            "weight_decay":       args.weight_decay,
            "patience":           args.patience,
            "scheduler_patience": args.scheduler_patience,
            "max_len":            max_len,
            "class_weight":       "1/sqrt(count)",
            "n_cat_features":     len(all_cat_columns),
            "n_num_features":     len(all_num_columns),
            "cv_folds":           args.cv_folds,
        })

        # ================================================================
        # [CV] 分支：CV 模式 vs Single Split 模式
        # ================================================================

        if args.cv_folds > 1:
            # ============================================================
            # CV 模式：match-level KFold，只做 validation，不產 submission
            # ============================================================
            print(f"\n{'='*60}")
            print(f" {args.cv_folds}-Fold Match-Level Cross Validation")
            print(f"{'='*60}")
            print(f"  共 {len(all_matches)} 場比賽，切成 {args.cv_folds} folds")
            print(f"  KFold(shuffle=True, random_state={SEED})")

            kf = KFold(n_splits=args.cv_folds, shuffle=True, random_state=SEED)
            fold_results = []

            for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(all_matches)):
                train_matches_f = [all_matches[i] for i in tr_idx]
                val_matches_f   = [all_matches[i] for i in va_idx]

                train_subset = train_df[train_df["match"].isin(train_matches_f)]
                val_subset   = train_df[train_df["match"].isin(val_matches_f)]

                print(f"\n{'─'*60}")
                print(f" Fold {fold_idx} / {args.cv_folds - 1}")
                print(f"  train match: {len(train_matches_f)} 場  "
                      f"rally: {train_subset['rally_uid'].nunique()}")
                print(f"  val   match: {len(val_matches_f)} 場  "
                      f"rally: {val_subset['rally_uid'].nunique()}")

                fold_dir = output_dir / f"fold_{fold_idx}"

                # 每個 fold 開一個 nested MLflow run
                with mlflow.start_run(run_name=f"fold_{fold_idx}", nested=True):
                    mlflow.log_params({
                        "fold_idx":           fold_idx,
                        "fold_train_matches": len(train_matches_f),
                        "fold_val_matches":   len(val_matches_f),
                    })
                    result = train_one_run(
                        train_subset, val_subset,
                        all_cat_columns, all_num_columns,
                        max_len, args, device,
                        run_dir=fold_dir,
                        fold_idx=fold_idx,
                    )

                fold_results.append(result)
                print(f"  [Fold {fold_idx} done] "
                      f"Score={result['best_score']:.4f}  "
                      f"F1_a={result['f1_action']:.4f}  "
                      f"F1_p={result['f1_point']:.4f}  "
                      f"AUC={result['auc']:.4f}")

            # ---- 彙總 CV 結果 ----
            metrics_keys = ["best_score", "f1_action", "f1_point", "auc"]
            print(f"\n{'='*60}")
            print(f" {args.cv_folds}-Fold CV 彙總結果")
            print(f"{'='*60}")
            header = (f"  {'Fold':>4}  {'Score':>8}  "
                      f"{'F1_action':>10}  {'F1_point':>9}  {'AUC':>8}")
            print(header)
            print("  " + "─" * (len(header) - 2))
            for i, r in enumerate(fold_results):
                print(f"  {i:>4}  {r['best_score']:>8.4f}  "
                      f"{r['f1_action']:>10.4f}  {r['f1_point']:>9.4f}  "
                      f"{r['auc']:>8.4f}")
            print("  " + "─" * (len(header) - 2))

            cv_summary = {}
            for k in metrics_keys:
                vals = np.array([r[k] for r in fold_results])
                mean, std = float(vals.mean()), float(vals.std())
                cv_summary[f"cv_mean_{k}"] = mean
                cv_summary[f"cv_std_{k}"]  = std
                print(f"  {'mean ' + k:>22}:  {mean:.4f}  std={std:.4f}")

            mlflow.log_metrics(cv_summary)
            print(f"\n  → CV mean score = {cv_summary['cv_mean_best_score']:.4f}  "
                  f"std = {cv_summary['cv_std_best_score']:.4f}")
            print("  → CV 模式不產 submission；請以 --cv_folds 0 執行 single split。")

        else:
            # ============================================================
            # Single Split 模式：維持原本邏輯，訓練完畢後產 submission
            # ============================================================
            print(f"\n[4/8] 切分 Train / Val（按 match 編號，模擬 test 來自未來比賽）...")
            n_val_matches = max(1, int(len(all_matches) * args.val_size))
            # 取最後 n_val_matches 場作為驗證集（時間序列切法）
            val_matches   = all_matches[-n_val_matches:]
            train_matches = all_matches[:-n_val_matches]

            train_subset = train_df[train_df["match"].isin(train_matches)]
            val_subset   = train_df[train_df["match"].isin(val_matches)]

            print(f"  train match: {len(train_matches)} 場  "
                  f"val match: {len(val_matches)} 場")
            print(f"  train rally: {train_subset['rally_uid'].nunique()}  "
                  f"val rally: {val_subset['rally_uid'].nunique()}")

            mlflow.log_params({
                "val_size":        args.val_size,
                "n_train_matches": len(train_matches),
                "n_val_matches":   len(val_matches),
            })

            result = train_one_run(
                train_subset, val_subset,
                all_cat_columns, all_num_columns,
                max_len, args, device,
                run_dir=output_dir,
                fold_idx=None,
            )

            # ---- 對 test 推論並存檔 ----
            print(f"\n=== 對 test 推論 ===")
            pred_df = predict_test(
                result["model"], test_df,
                result["cat_encoder"], result["num_scaler"],
                result["action_classes"], result["point_classes"],
                device, max_len,
            )

            pred_df     = pred_df[["rally_uid", "actionId", "pointId", "serverGetPoint"]]
            output_path = output_dir / args.out
            pred_df.to_csv(output_path, index=False)
            print(f"\n預測結果已存至: {output_path}（共 {len(pred_df)} 筆）")

            mlflow.log_artifact(str(output_path))
            mlflow.log_artifact(__file__)


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")             # 訓練資料路徑
    parser.add_argument("--test", default="test.csv")               # 測試資料路徑
    parser.add_argument("--out", default="submission.csv")          # 輸出預測檔案名
    parser.add_argument("--output_dir", default="output")           # 輸出目錄
    parser.add_argument("--epochs", type=int, default=30)           # 最大訓練輪數
    parser.add_argument("--batch", type=int, default=128)           # 批次大小
    parser.add_argument("--emb", type=int, default=16)              # Embedding 維度
    parser.add_argument("--hidden", type=int, default=128)          # LSTM 隱藏層大小
    parser.add_argument("--layers", type=int, default=1)            # LSTM 層數
    parser.add_argument("--drop", type=float, default=0.3)          # Dropout 比例
    parser.add_argument("--lr", type=float, default=1e-3)           # 初始學習率
    parser.add_argument("--weight_decay", type=float, default=5e-4) # L2 正則化係數
    parser.add_argument("--patience", type=int, default=4)          # Early Stopping 容忍輪數
    parser.add_argument("--scheduler_patience", type=int, default=1)# LR Scheduler 容忍輪數
    parser.add_argument("--val_size", type=float, default=0.10)     # 驗證集比例（按場次數，single split 時使用）
    parser.add_argument("--run_name", default="stable_v1")          # MLflow run 名稱
    parser.add_argument("--feature_version", default="baseline")    # 特徵版本標籤
    parser.add_argument("--mlflow_dir", default="output/mlruns")    # MLflow 儲存目錄
    # [CV] 新增：cv_folds=0 → single split；cv_folds>1 → match-level KFold CV（不產 submission）
    parser.add_argument("--cv_folds", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())


# 啟動 MLflow UI 查看訓練紀錄：
# mlflow ui --backend-store-uri ./output/mlruns
