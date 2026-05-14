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
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

import mlflow


# ============================================================
# 全域常數
# ============================================================

SEED = 42
PAD_TOKEN = 0
IGNORE_INDEX = -100

# ---- 特徵分類 ----
# 注意：scoreSelf / scoreOther 已移除（洩漏 rally 結果）
CATEGORICAL_FEATURES = [
    "sex", "handId", "strengthId", "spinId",
    "pointId", "actionId", "positionId", "strikeId",
]

NUMERIC_FEATURES = [
    "strikeNumber",
]

ENGINEERED_CATEGORICAL = [
    "is_server_turn",   # 拍次奇偶（誰在打）
    "point_hand",       # 落點 × 持拍手（解決鏡像問題）
    'prev_actionId', 'prev_pointId', 'prev_positionId', 'prev_strikeId', 'prev_spinId', 'prev_strengthId',  # 前一拍的類別特徵
    
]

ENGINEERED_NUMERIC = [

    ] 


# ============================================================
# 設備與隨機種子
# ============================================================

def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ============================================================
# 第一階段：探索性資料分析（EDA）
# ============================================================

def run_eda(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """印出資料統計，特別關注 train 和 test 的長度差異。"""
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
    print(f"  → 最大/最小類別比例: {imbalance:.1f}x")

    print("\n[pointId 類別分佈]")
    point_counts = train_df["pointId"].value_counts().sort_index()
    print(point_counts.to_string())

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
    """加入手工特徵。"""
    df = df.copy()
    df = df.sort_values(["rally_uid", "strikeNumber"])

    # 拍次奇偶：奇數拍通常是發球方
    df["is_server_turn"] = (df["strikeNumber"] % 2).astype(int)

    # 落點 × 持拍手：解決左右手鏡像問題
    df["point_hand"] = (
        df["pointId"].astype(str) + "_" + df["handId"].astype(str)
    )
    
    # 前一拍的類別特徵（shift 後填 -1 表示無前一拍）
    prev_cols = ['actionId', 'pointId', 'positionId', 'strikeId', 'spinId', 'strengthId']
    for col in prev_cols:
        df[f"prev_{col}"] = df.groupby("rally_uid")[col].shift(1).fillna(-1).astype(int)

    # 截斷異常值
    df["strikeNumber"] = df["strikeNumber"].clip(0, 40)
    

    return df


# ============================================================
# 第三階段：類別編碼與數值標準化
# ============================================================

class CategoryEncoder:
    """以 train 為準，把類別欄位轉成整數索引。0 保留給 padding。"""

    def __init__(self):
        self.maps: dict[str, dict] = {}

    def fit(self, df: pd.DataFrame, columns: list[str]) -> None:
        for col in columns:
            unique_values = sorted(df[col].dropna().unique().tolist())
            self.maps[col] = {value: idx + 1 for idx, value in enumerate(unique_values)}

    def transform_column(self, series: pd.Series, column: str) -> np.ndarray:
        mapping = self.maps[column]
        return series.map(mapping).fillna(0).astype(np.int64).values

    def vocab_size(self, column: str) -> int:
        return len(self.maps[column]) + 1


class NumericScaler:
    """數值特徵的 z-score 標準化。"""

    def __init__(self):
        self.stats: dict[str, tuple[float, float]] = {}

    def fit(self, df: pd.DataFrame, columns: list[str]) -> None:
        for col in columns:
            mean = float(df[col].mean())
            std = float(df[col].std()) or 1.0
            self.stats[col] = (mean, std)

    def transform_column(self, series: pd.Series, column: str) -> np.ndarray:
        mean, std = self.stats[column]
        return ((series.fillna(mean) - mean) / std).astype(np.float32).values


# ============================================================
# 第四階段：序列建構（核心改動）
# ============================================================

class RallyDataset(Dataset):
    """每一筆 = 一個 rally 的「前綴片段」。

    對於完整 rally [r1, r2, r3, r4, r5]，切成多筆樣本：
      樣本 1: 輸入 [r1]            → 預測 r2 的 action/point
      樣本 2: 輸入 [r1, r2]        → 預測 r3 的 action/point
      樣本 3: 輸入 [r1, r2, r3]    → 預測 r4 的 action/point
      樣本 4: 輸入 [r1, r2, r3, r4] → 預測 r5 的 action/point

    每筆樣本的 rally 結果（serverGetPoint）都用整個 rally 的真實答案。
    這樣訓練分佈才會和 test 一致：模型練的就是「給你前 k 拍，預測未來」。

    重要：輸入序列永遠不包含「答案那一拍」，洩漏自然消失。
    """

    def __init__(
        self,
        df: pd.DataFrame,
        cat_encoder: CategoryEncoder,
        num_scaler: NumericScaler,
        action_class_to_idx: dict,
        point_class_to_idx: dict,
        max_len: int,
    ):
        self.cat_encoder = cat_encoder
        self.num_scaler = num_scaler

        all_cat_columns = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
        all_num_columns = NUMERIC_FEATURES + ENGINEERED_NUMERIC

        self.samples = []
        for rally_uid, group in df.groupby("rally_uid"):
            if len(group) < 2:
                continue  # 至少要 2 拍才能形成「前綴 → 下一拍」的對

            group = group.sort_values("strikeNumber").reset_index(drop=True)

            # 先把整個 rally 都編碼好，後面再依不同前綴長度切片
            full_cat = np.stack([
                cat_encoder.transform_column(group[col], col)
                for col in all_cat_columns
            ], axis=1)
            full_num = np.stack([
                num_scaler.transform_column(group[col], col)
                for col in all_num_columns
            ], axis=1)

            action_ids = group["actionId"].values
            point_ids = group["pointId"].values
            y_rally = int(group["serverGetPoint"].iloc[0])

            # 對每個可能的前綴長度 k = 1, 2, ..., len-1，建立一筆樣本
            for k in range(1, len(group)):
                # 截斷過長的前綴（保留最近的 max_len 拍）
                if k > max_len:
                    cat_slice = full_cat[k - max_len:k]
                    num_slice = full_num[k - max_len:k]
                else:
                    cat_slice = full_cat[:k]
                    num_slice = full_num[:k]

                # 標籤：第 k+1 拍（list 是 0-index，所以 index 是 k）
                next_action = action_class_to_idx.get(action_ids[k], IGNORE_INDEX)
                next_point = point_class_to_idx.get(point_ids[k], IGNORE_INDEX)

                # 跳過標籤無效的樣本（test 出現的未知類別）
                if next_action == IGNORE_INDEX or next_point == IGNORE_INDEX:
                    continue

                self.samples.append({
                    "cat": cat_slice,
                    "num": num_slice,
                    "y_action_next": next_action,
                    "y_point_next": next_point,
                    "y_rally": y_rally,
                    "length": len(cat_slice),
                    "rally_uid": int(rally_uid),
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def collate_fn(batch: list[dict]) -> dict:
    """把一個 batch 內長度不一的前綴補齊到該 batch 的最長值。

    注意：標籤現在是純量（每個樣本只預測「下一拍」）。
    """
    max_len = max(item["length"] for item in batch)
    n_cat = batch[0]["cat"].shape[1]
    n_num = batch[0]["num"].shape[1]
    batch_size = len(batch)

    cat = np.zeros((batch_size, max_len, n_cat), dtype=np.int64)
    num = np.zeros((batch_size, max_len, n_num), dtype=np.float32)
    y_action = np.zeros(batch_size, dtype=np.int64)
    y_point = np.zeros(batch_size, dtype=np.int64)
    y_rally = np.zeros(batch_size, dtype=np.float32)
    lengths = np.zeros(batch_size, dtype=np.int64)

    for i, item in enumerate(batch):
        L = item["length"]
        cat[i, :L] = item["cat"]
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
    """多任務 LSTM。

    輸入：
      - cat: (B, T, n_cat)
      - num: (B, T, n_num)
      - lengths: (B,)

    輸出（純量預測，因為標籤都是純量）：
      - action_logits: (B, n_action)
      - point_logits:  (B, n_point)
      - rally_logit:   (B,)
    """

    def __init__(
        self,
        cat_vocab_sizes: list[int],
        num_numeric_features: int,
        n_action: int,
        n_point: int,
        emb_dim: int = 16,
        hidden: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_TOKEN)
            for vocab_size in cat_vocab_sizes
        ])

        lstm_input_dim = emb_dim * len(cat_vocab_sizes) + num_numeric_features

        self.lstm = nn.LSTM(
            input_size=lstm_input_dim,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.action_head = nn.Linear(hidden, n_action)
        self.point_head = nn.Linear(hidden, n_point)
        self.rally_head = nn.Linear(hidden, 1)

    def forward(
        self,
        cat: torch.Tensor,
        num: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # ---- 1. Embed 類別特徵後與數值特徵串接 ----
        embedded_cats = [
            emb(cat[:, :, i]) for i, emb in enumerate(self.embeddings)
        ]
        x = torch.cat(embedded_cats + [num], dim=-1)
        # x shape: (B, T, lstm_input_dim)

        # ---- 2. LSTM（用 pack_padded_sequence 自動處理 padding）----
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        out = self.dropout(out)
        # out shape: (B, T, hidden)

        # ---- 3. 取每個樣本「最後有效時間步」的 hidden state ----
        # 因為標籤是純量（下一拍），所以只需要最後一個時間步的輸出
        batch_size = out.size(0)
        last_idx = (lengths - 1).clamp(min=0)
        batch_idx = torch.arange(batch_size, device=out.device)
        last_hidden = out[batch_idx, last_idx]  # (B, hidden)

        # ---- 4. 三個任務頭都從 last_hidden 出發 ----
        action_logits = self.action_head(last_hidden)
        point_logits = self.point_head(last_hidden)
        rally_logit = self.rally_head(last_hidden).squeeze(-1)

        return action_logits, point_logits, rally_logit


# ============================================================
# 第六階段：類別權重
# ============================================================

def compute_class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """較溫和的反頻率加權：1 / sqrt(count)。

    原本的 1 / count 對極少數類別懲罰太強，容易讓模型過度預測少數類別。
    這裡改成 1 / sqrt(count)，並正規化到平均權重 = 1。
    """
    valid_labels = labels[labels != IGNORE_INDEX]
    counts = np.bincount(valid_labels, minlength=n_classes) + 1
    weights = 1.0 / np.sqrt(counts)
    weights = weights * (n_classes / weights.sum())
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
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        cat = batch["cat"].to(device)
        num = batch["num"].to(device)
        y_action = batch["y_action"].to(device)
        y_point = batch["y_point"].to(device)
        y_rally = batch["y_rally"].to(device)
        lengths = batch["lengths"].to(device)

        action_logits, point_logits, rally_logit = model(cat, num, lengths)

        loss_action = F.cross_entropy(
            action_logits, y_action,
            weight=action_weights.to(device),
        )
        loss_point = F.cross_entropy(
            point_logits, y_point,
            weight=point_weights.to(device),
        )
        loss_rally = F.binary_cross_entropy_with_logits(rally_logit, y_rally)

        w_a, w_p, w_r = loss_weights
        loss = w_a * loss_action + w_p * loss_point + w_r * loss_rally

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        bs = cat.size(0)
        total_loss += loss.item() * bs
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
    model.eval()
    total_loss = 0.0
    total_samples = 0

    a_true, a_pred = [], []
    p_true, p_pred = [], []
    r_true, r_prob = [], []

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

        a_true.extend(y_action.cpu().numpy().tolist())
        a_pred.extend(action_logits.argmax(dim=-1).cpu().numpy().tolist())
        p_true.extend(y_point.cpu().numpy().tolist())
        p_pred.extend(point_logits.argmax(dim=-1).cpu().numpy().tolist())
        r_true.extend(y_rally.cpu().numpy().tolist())
        r_prob.extend(torch.sigmoid(rally_logit).cpu().numpy().tolist())

    f1_action = f1_score(a_true, a_pred, average="macro", zero_division=0)
    f1_point = f1_score(p_true, p_pred, average="macro", zero_division=0)
    auc = roc_auc_score(r_true, r_prob) if len(set(r_true)) > 1 else 0.5

    final_score = 0.4 * f1_action + 0.4 * f1_point + 0.2 * auc

    return {
        "loss": total_loss / total_samples,
        "f1_action": f1_action,
        "f1_point": f1_point,
        "auc": auc,
        "final_score": final_score,
        "a_true": a_true,
        "a_pred": a_pred,
        "p_true": p_true,
        "p_pred": p_pred,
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
    action_classes: list,
    point_classes: list,
    device: torch.device,
    max_len: int,
) -> pd.DataFrame:
    """對 test 中每個 rally，使用全部已知拍次預測下一拍與 rally 結果。

    注意：test 中的 rally 已經是「進行中的片段」，所以直接把整段餵進去
    模型，模型會回傳「下一拍應該是什麼」的預測。
    """
    model.eval()

    all_cat_columns = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
    all_num_columns = NUMERIC_FEATURES + ENGINEERED_NUMERIC

    rows = []
    for rally_uid, group in test_df.groupby("rally_uid"):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        L = len(group)

        cat_array = np.stack([
            cat_encoder.transform_column(group[col], col)
            for col in all_cat_columns
        ], axis=1)
        num_array = np.stack([
            num_scaler.transform_column(group[col], col)
            for col in all_num_columns
        ], axis=1)

        # 截斷過長序列（保持與訓練一致）
        if L > max_len:
            cat_array = cat_array[-max_len:]
            num_array = num_array[-max_len:]
            L = max_len

        cat_t = torch.from_numpy(cat_array).long().unsqueeze(0).to(device)
        num_t = torch.from_numpy(num_array).float().unsqueeze(0).to(device)
        lengths_t = torch.tensor([L], dtype=torch.long).to(device)

        action_logits, point_logits, rally_logit = model(cat_t, num_t, lengths_t)

        a_idx = int(action_logits[0].argmax().item())
        p_idx = int(point_logits[0].argmax().item())
        rally_p = float(torch.sigmoid(rally_logit[0]).item())

        action_pred = int(action_classes[a_idx])
        point_pred = int(point_classes[p_idx])

        rows.append({
            "rally_uid": int(rally_uid),
            "actionId": action_pred,
            "pointId": point_pred,
            "serverGetPoint": rally_p,
        })

    return pd.DataFrame(rows).sort_values("rally_uid")



@torch.no_grad()
def predict_test_proba(
    model: nn.Module,
    test_df: pd.DataFrame,
    cat_encoder: CategoryEncoder,
    num_scaler: NumericScaler,
    action_classes: list,
    point_classes: list,
    device: torch.device,
    max_len: int,
) -> pd.DataFrame:
    """輸出 test 每個 rally 的 action / point 機率，以及 serverGetPoint 機率。

    這個檔案不是直接上傳 leaderboard 用，而是給多 seed probability ensemble 使用。
    """
    model.eval()

    all_cat_columns = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
    all_num_columns = NUMERIC_FEATURES + ENGINEERED_NUMERIC

    rows = []
    for rally_uid, group in test_df.groupby("rally_uid"):
        group = group.sort_values("strikeNumber").reset_index(drop=True)
        L = len(group)

        cat_array = np.stack([
            cat_encoder.transform_column(group[col], col)
            for col in all_cat_columns
        ], axis=1)
        num_array = np.stack([
            num_scaler.transform_column(group[col], col)
            for col in all_num_columns
        ], axis=1)

        if L > max_len:
            cat_array = cat_array[-max_len:]
            num_array = num_array[-max_len:]
            L = max_len

        cat_t = torch.from_numpy(cat_array).long().unsqueeze(0).to(device)
        num_t = torch.from_numpy(num_array).float().unsqueeze(0).to(device)
        lengths_t = torch.tensor([L], dtype=torch.long).to(device)

        action_logits, point_logits, rally_logit = model(cat_t, num_t, lengths_t)

        action_prob = torch.softmax(action_logits[0], dim=-1).cpu().numpy()
        point_prob = torch.softmax(point_logits[0], dim=-1).cpu().numpy()
        rally_prob = float(torch.sigmoid(rally_logit[0]).item())

        row = {
            "rally_uid": int(rally_uid),
            "serverGetPoint": rally_prob,
        }

        for idx, class_id in enumerate(action_classes):
            row[f"action_prob_{int(class_id)}"] = float(action_prob[idx])

        for idx, class_id in enumerate(point_classes):
            row[f"point_prob_{int(class_id)}"] = float(point_prob[idx])

        rows.append(row)

    return pd.DataFrame(rows).sort_values("rally_uid")


# ============================================================
# 輔助：JSON 序列化
# ============================================================

def to_jsonable(obj):
    """把 numpy / set / tuple / 巢狀結構轉成 JSON 可序列化型別。"""
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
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
# 主流程
# ============================================================

def main(args: argparse.Namespace) -> None:
    set_seeds(args.seed)
    device = get_device()
    print(f"使用設備: {device}")
    print(f"使用 seed: {args.seed}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 使用MLflow記錄實驗參數和指標
    mlflow_dir = Path(args.mlflow_dir)

    mlflow_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(mlflow_dir.resolve().as_uri())
    mlflow.set_experiment("Table_Tennis_Prediction")
    print(f"MLflow tracking uri: {mlflow.get_tracking_uri()}")

    with mlflow.start_run(run_name=args.run_name):
        # ---- 1. 讀資料 ----
        print(f"\n[1/8] 讀取資料...")
        train_df = pd.read_csv(args.train).sort_values(["rally_uid", "strikeNumber"])
        test_df = pd.read_csv(args.test).sort_values(["rally_uid", "strikeNumber"])
        print(f"  train: {len(train_df)} 列  test: {len(test_df)} 列")

        # ---- 2. 特徵工程 ----
        print(f"\n[2/8] 特徵工程...")
        train_df = add_engineered_features(train_df)
        test_df = add_engineered_features(test_df)
        print(f"  新增特徵: {ENGINEERED_CATEGORICAL + ENGINEERED_NUMERIC}")

        # ---- 3. EDA ----
        print(f"\n[3/8] EDA...")
        eda_info = run_eda(train_df, test_df)

        # max_len 取 train P95 和 test 最長值的較大者，但設一個合理上限
        max_len = min(max(eda_info["train_p95_length"], eda_info["test_max_length"]), 30)
        print(f"  → 採用 max_len = {max_len}")

        # ---- 4. 編碼器與標準化器 ----
        print(f"\n[4/8] 編碼類別與標準化數值...")
        all_cat_columns = CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL
        all_num_columns = NUMERIC_FEATURES + ENGINEERED_NUMERIC

        cat_encoder = CategoryEncoder()
        cat_encoder.fit(train_df, all_cat_columns)
        num_scaler = NumericScaler()
        num_scaler.fit(train_df, all_num_columns)

        # ---- 5. 建立 action / point 索引對照 ----
        action_classes = sorted(train_df["actionId"].unique().tolist())
        point_classes = sorted(train_df["pointId"].unique().tolist())
        action_class_to_idx = {c: i for i, c in enumerate(action_classes)}
        point_class_to_idx = {c: i for i, c in enumerate(point_classes)}
        n_action = len(action_classes)
        n_point = len(point_classes)
        print(f"  n_action = {n_action}, n_point = {n_point}")

        # ---- 6. Train / Val 切分（按 match 編號）----
        print(f"\n[5/8] 切分 Train / Val（按 match 編號，模擬 test 來自未來比賽）...")
        all_matches = sorted(train_df["match"].unique())
        n_val_matches = max(1, int(len(all_matches) * args.val_size))
        val_matches = all_matches[-n_val_matches:]
        train_matches = all_matches[:-n_val_matches]

        train_subset = train_df[train_df["match"].isin(train_matches)]
        val_subset = train_df[train_df["match"].isin(val_matches)]

        print(f"  train match: {len(train_matches)} 場  val match: {len(val_matches)} 場")
        print(f"  train rally: {train_subset['rally_uid'].nunique()}  "
              f"val rally: {val_subset['rally_uid'].nunique()}")

        # ---- 7. 建立 Dataset ----
        print(f"\n[6/8] 建立 Dataset（每個 rally 切成多筆前綴樣本）...")
        train_dataset = RallyDataset(
            train_subset, cat_encoder, num_scaler,
            action_class_to_idx, point_class_to_idx, max_len,
        )
        val_dataset = RallyDataset(
            val_subset, cat_encoder, num_scaler,
            action_class_to_idx, point_class_to_idx, max_len,
        )
        print(f"  train samples: {len(train_dataset)}  val samples: {len(val_dataset)}")
        print(f"  （樣本數比 rally 數多很多，因為一個 rally 切出多筆前綴）")

        train_loader = DataLoader(
            train_dataset, batch_size=args.batch, shuffle=True,
            collate_fn=collate_fn, num_workers=0,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch * 2, shuffle=False,
            collate_fn=collate_fn, num_workers=0,
        )

        # ---- 8. 計算類別權重：1 / sqrt(count) ----
        all_y_action = np.array([s["y_action_next"] for s in train_dataset.samples])
        all_y_point = np.array([s["y_point_next"] for s in train_dataset.samples])
        action_weights = compute_class_weights(all_y_action, n_action)
        point_weights = compute_class_weights(all_y_point, n_point)

        print("\n[Class weights] 使用 1 / sqrt(count) 並正規化到平均權重 = 1")

        # ---- 8.5. 記錄完整特徵工程設定 ----
        feature_config = {
            "features": {
                "categorical": list(all_cat_columns),
                "numerical": list(all_num_columns),
            },
            "encoders": {
                "categorical_maps": to_jsonable(cat_encoder.maps),
            },
            "scalers": {
                "numerical_stats": {
                    col: {"mean": float(mean), "std": float(std)}
                    for col, (mean, std) in num_scaler.stats.items()
                },
            },
            "targets": {
                "action_classes": to_jsonable(action_classes),
                "point_classes": to_jsonable(point_classes),
                "rally_target": "serverGetPoint",
            },
            "data_split": {
                "split_unit": "match_id",
                "val_size": float(args.val_size),
                "train_matches": to_jsonable(train_matches),
                "val_matches": to_jsonable(val_matches),
                "n_train_matches": len(train_matches),
                "n_val_matches": len(val_matches),
                "n_train_rallies": int(train_subset["rally_uid"].nunique()),
                "n_val_rallies": int(val_subset["rally_uid"].nunique()),
                "n_train_samples": len(train_dataset),
                "n_val_samples": len(val_dataset),
            },
            "sequence_config": {
                "max_len": int(max_len),
                "padding_strategy": (
                    "right_pad_zero_to_batch_max_then_pack_padded_sequence"
                ),
                "inputs": ["categorical_ids", "numerical_values", "lengths"],
            },
        }
        mlflow.log_dict(
            feature_config,
            artifact_file="feature_engineering/feature_config.json",
        )
        mlflow.log_params({
            "n_cat_features": len(all_cat_columns),
            "n_num_features": len(all_num_columns),
            "feature_config_artifact": "feature_engineering/feature_config.json",
        })

        # ---- 9. 建立模型 ----
        print(f"\n[7/8] 建立模型...")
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
        print(f"  模型參數量: {n_params:,}")
        print(f"  dropout = {args.drop}")
        print(f"  weight_decay = {args.weight_decay}")
        print(f"  scheduler patience = {args.scheduler_patience}")
        print(f"  early stopping patience = {args.patience}")

        mlflow.log_params({
            "feature_version": args.feature_version,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch": args.batch,
            "emb": args.emb,
            "hidden": args.hidden,
            "layers": args.layers,
            "dropout": args.drop,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "scheduler_patience": args.scheduler_patience,
            "val_size": args.val_size,
            "max_len": max_len,
            "class_weight": "1/sqrt(count)",
            "n_action": n_action,
            "n_point": n_point,
            "n_params": n_params,
        })

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=args.scheduler_patience,
        )

        # ---- 10. 訓練迴圈 ----
        print(f"\n[8/8] 開始訓練（最多 {args.epochs} epochs）...")

        writer = SummaryWriter(log_dir=str(output_dir / "runs"))

        history = []
        best_score = -1.0
        best_epoch = 0
        epochs_without_improvement = 0

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model, train_loader, optimizer,
                action_weights, point_weights, device,
            )
            val_metrics = evaluate(
                model, val_loader, action_weights, point_weights, device,
            )

            scheduler.step(val_metrics["final_score"])

            log_line = (
                f"[Epoch {epoch}/{args.epochs}] "
                f"train_loss={train_loss:.4f}  val_loss={val_metrics['loss']:.4f}  "
                f"F1_a={val_metrics['f1_action']:.4f}  F1_p={val_metrics['f1_point']:.4f}  "
                f"AUC={val_metrics['auc']:.4f}  Score={val_metrics['final_score']:.4f}"
            )
            print(log_line)

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                **{k: v for k, v in val_metrics.items()
                   if k not in ("a_true", "a_pred", "p_true", "p_pred")},
                "lr": optimizer.param_groups[0]["lr"],
            })

            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "f1_action": val_metrics["f1_action"],
                "f1_point": val_metrics["f1_point"],
                "auc": val_metrics["auc"],
                "final_score": val_metrics["final_score"],
                "lr": optimizer.param_groups[0]["lr"],
            }, step=epoch)

            # TensorBoard
            writer.add_scalars("Loss", {
                "train": train_loss,
                "val": val_metrics["loss"],
            }, epoch)
            writer.add_scalars("F1", {
                "action": val_metrics["f1_action"],
                "point": val_metrics["f1_point"],
            }, epoch)
            writer.add_scalar("AUC", val_metrics["auc"], epoch)
            writer.add_scalar("Final_Score", val_metrics["final_score"], epoch)
            writer.add_scalar("LearningRate", optimizer.param_groups[0]["lr"], epoch)

            # 儲存最佳模型 + Early Stopping
            if val_metrics["final_score"] > best_score:
                best_score = val_metrics["final_score"]
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(model.state_dict(), output_dir / "best_model.pt")
                print(f"  → New best model saved. Score={best_score:.4f}")
            else:
                epochs_without_improvement += 1
                print(
                    f"  → No improvement for {epochs_without_improvement}/"
                    f"{args.patience} epochs."
                )

                if epochs_without_improvement >= args.patience:
                    print(
                        f"\nEarly stopping triggered at epoch {epoch}. "
                        f"Best epoch = {best_epoch}, Best Score = {best_score:.4f}"
                    )
                    break

        writer.close()
        print(f"\n最佳模型來自 Epoch {best_epoch}（Score={best_score:.4f}）")
        print(f"TensorBoard 啟動指令: tensorboard --logdir={output_dir / 'runs'}")

        mlflow.log_metric("best_score", best_score)
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_artifact(str(output_dir / "best_model.pt"))

        # ---- 11. 載入最佳模型做最終評估 ----
        model.load_state_dict(torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True))

        print(f"\n=== 最終 val 詳細報告 ===")
        final_val = evaluate(model, val_loader, action_weights, point_weights, device)

        print(f"\n[actionId 的 per-class 表現]")
        print(classification_report(
            final_val["a_true"], final_val["a_pred"],
            zero_division=0, digits=3,
        ))

        print(f"\n[pointId 的 per-class 表現]")
        print(classification_report(
            final_val["p_true"], final_val["p_pred"],
            zero_division=0, digits=3,
        ))

        # ---- 12. Test 推論 ----
        print(f"\n=== 對 test 推論 ===")
        pred_df = predict_test(
            model, test_df, cat_encoder, num_scaler,
            action_classes, point_classes, device, max_len,
        )

        pred_df = pred_df[["rally_uid", "actionId", "pointId", "serverGetPoint"]]
        output_path = output_dir / args.out
        pred_df.to_csv(output_path, index=False)
        print(f"\n預測結果已存至: {output_path}（共 {len(pred_df)} 筆）")

        proba_df = predict_test_proba(
            model, test_df, cat_encoder, num_scaler,
            action_classes, point_classes, device, max_len,
        )
        proba_path = output_dir / args.out.replace(".csv", "_proba.csv")
        proba_df.to_csv(proba_path, index=False)
        print(f"機率預測已存至: {proba_path}（共 {len(proba_df)} 筆）")

        with open(output_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        print(f"訓練紀錄已存至: {output_dir / 'history.json'}")

        mlflow.log_artifact(str(output_path))
        mlflow.log_artifact(str(proba_path))
        mlflow.log_artifact(str(output_dir / "history.json"))
        mlflow.log_artifact(str(Path(__file__).resolve()))


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test", default="test.csv")
    parser.add_argument("--out", default="submission.csv")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--emb", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--drop", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--scheduler_patience", type=int, default=1)
    parser.add_argument("--val_size", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_name", default="prev_features_v1")
    parser.add_argument("--feature_version", default="baseline")
    parser.add_argument("--mlflow_dir", default="output/mlruns")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
