from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main(args: argparse.Namespace) -> None:
    proba_paths = [Path(p) for p in args.proba_files]

    dfs: list[pd.DataFrame] = []
    for path in proba_paths:
        if not path.exists():
            raise FileNotFoundError(f"找不到檔案: {path}")
        df = pd.read_csv(path).sort_values("rally_uid").reset_index(drop=True)
        dfs.append(df)

    if len(dfs) == 0:
        raise ValueError("至少需要一個 proba 檔案")

    # 檢查 rally_uid 是否完全一致
    base_uid = dfs[0]["rally_uid"].values
    for i, df in enumerate(dfs[1:], start=2):
        if not np.array_equal(base_uid, df["rally_uid"].values):
            raise ValueError(f"第 {i} 個 proba 檔案的 rally_uid 順序不一致")

    action_cols = [c for c in dfs[0].columns if c.startswith("action_prob_")]
    point_cols = [c for c in dfs[0].columns if c.startswith("point_prob_")]

    if not action_cols or not point_cols:
        raise ValueError("proba 檔案中找不到 action_prob_* 或 point_prob_* 欄位")

    action_cols = sorted(action_cols, key=lambda x: int(x.split("_")[-1]))
    point_cols = sorted(point_cols, key=lambda x: int(x.split("_")[-1]))

    # 確認每個檔案都有相同的 probability 欄位
    for i, df in enumerate(dfs, start=1):
        if action_cols != sorted([c for c in df.columns if c.startswith("action_prob_")], key=lambda x: int(x.split("_")[-1])):
            raise ValueError(f"第 {i} 個 proba 檔案的 action probability 欄位不一致")
        if point_cols != sorted([c for c in df.columns if c.startswith("point_prob_")], key=lambda x: int(x.split("_")[-1])):
            raise ValueError(f"第 {i} 個 proba 檔案的 point probability 欄位不一致")

    # 平均 action / point 機率
    action_probs = np.mean([df[action_cols].values for df in dfs], axis=0)
    point_probs = np.mean([df[point_cols].values for df in dfs], axis=0)

    # 平均 serverGetPoint 機率
    rally_probs = np.mean([df["serverGetPoint"].values for df in dfs], axis=0)

    action_classes = [int(c.split("_")[-1]) for c in action_cols]
    point_classes = [int(c.split("_")[-1]) for c in point_cols]

    action_pred = [action_classes[i] for i in action_probs.argmax(axis=1)]
    point_pred = [point_classes[i] for i in point_probs.argmax(axis=1)]

    submission = pd.DataFrame({
        "rally_uid": base_uid,
        "actionId": action_pred,
        "pointId": point_pred,
        "serverGetPoint": rally_probs,
    })

    out_path = Path(args.out)
    submission.to_csv(out_path, index=False)

    print(f"Ensemble submission saved to: {out_path}")
    print(f"Used {len(dfs)} proba files:")
    for path in proba_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--proba_files",
        nargs="+",
        required=True,
        help="多個 proba_seed*.csv 檔案路徑",
    )
    parser.add_argument(
        "--out",
        default="submission_ensemble.csv",
        help="輸出的 ensemble submission 檔名",
    )
    main(parser.parse_args())
