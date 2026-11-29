# 沙箱环境

`kernels/env_probe/probe.py` 在 Kaggle 上跑了一遍，把镜像版本、可用 API、耗时和竞赛 API 的返回格式都测了出来。下面的数字都是实测值。

重跑：`kaggle kernels push -p kernels/env_probe`。本地跑用 `PROBE_DATA_DIR=data`，加 `PROBE_SKIP_HEAVY=1` 跳过读全量 CSV 的计时。

## 镜像与版本

镜像固定为 `gcr.io/kaggle-images/python@sha256:d6c239c7…`（tag `v154`）。这是最后一个 Python 3.10 的镜像，`v155` 之后换成 Python 3.11+，`optiver2023/*.so` 会导入失败。

| | 实测 |
| --- | --- |
| Python | 3.10.14，abi tag `cpython-310` |
| numpy / pandas / pyarrow | 1.26.4 / 2.2.3 / 18.1.0（与 `pyproject.toml` 的 pin 一致） |
| polars | 1.15.0 |
| lightgbm / xgboost / catboost | 4.2.0 / 2.0.3 / 1.2.7 |
| scipy / sklearn / numba / h5py | 1.14.1 / 1.2.2 / 0.60.0 / 3.11.0 |
| torch | 2.4.0+cpu |
| CPU / 内存 / 磁盘 | 4 核，cgroup 上限 30 GB，`/kaggle/working` 19.5 GB |
| GPU | **没有**：无 `nvidia-smi`、无 `/dev/nvidia*`、无驱动、`CUDA_VISIBLE_DEVICES` 未设置 |

CPU 机器由 `enable_gpu: false` 决定，所以只有 GBDT 路线可走。

移植 writeup 代码时注意两点：

- **polars**：`group_by`（不是 `groupby`）；`rolling_mean(100, min_periods=1)`、`when/then/otherwise`、`over([...])`、`rank(method='ordinal')`、`shift(-n).over(...)` 都能用，hyd 的特征代码可以直接照抄。
- **xgboost**：`reg:absoluteerror` 可用，`device=` 也生效。9 名代码里的 `device="gpu"` 要改成 `device="cpu"` 或去掉、只留 `tree_method="hist"`。

## 耗时与预算

| 操作 | 耗时 |
| --- | --- |
| 读 612 MB `train.csv`（polars / pandas） | 2.2 s / 11.1 s |
| 8 族特征全量计算（520 万行，polars） | 5.1 s |
| LightGBM 200 树（110 万行 × 8 特征，MAE） | 11.3 s |
| XGBoost `hist` 200 树（同数据） | 95.6 s |
| 单轮 predict（200 行） | 1.6 ms |
| h5 写 / 读单日（11,000 × 300 float32 = 13 MB） | 0.01 s / 7.9 ms |

推断：

- XGB 比 LGB 慢约 **8.5 倍**，在线学习的 refit 只能用 LightGBM。
- 全量 refit 单价约 **6.4 ns/(行·特征·树)**，「524 万行 × 157 特征 × 1000 树」约 **88 分钟**。
- 于是 2 次 refit 约 2.9 小时、5 次约 7.3 小时（还未含特征工程）。第一版按 2 次设计比较安全。
- 按天存 h5 逐天读，峰值内存 13 MB 而不是 5.9 GB，480 天读取约 4 秒。

## 竞赛 API 返回什么

| 项 | 实测 |
| --- | --- |
| 轮数 | 165 轮（公开部分；隐藏测试集更长） |
| 每轮 `test` | 200 行 = 200 只股票 × 1 个时点 |
| `sample_prediction` | `(200, 2)`，列是 `row_id, target` |
| `revealed_targets` | 普通轮 1 行；跨日时 11,000 行（= 200 × 55 一整天） |
| `test` 列 | 16 个，**没有 `time_id`**，多一个 `currently_scored` |

两点直接影响代码结构：

1. **`time_id` 不提供**，跨轮状态（历史 target、rolling）必须自己用 `(stock_id, date_id, seconds_in_bucket)` 维护，历史标签只能靠 `revealed_targets` 累积。
2. **dtype 混合**：价格列（`reference_price / far_price / near_price / bid_price / ask_price / wap`）是 `float32`，size 列（`imbalance_size / matched_size / bid_size / ask_size`）是 `float64`，而 `train.csv` 全是 `float64`，cast 必须显式做。

## 数据事实

- `train.csv` 5,237,980 行 / 481 天，611 MB。
- **88 行 `target` 是 NaN**，散在 `date_id` 35、328、388、438。LGB 和 XGB 都拒绝 NaN 标签，fit 前要 drop。
- `far_price` 缺 55.26%、`near_price` 缺 54.55%，结构性缺失，按 EDA 的结论走哑变量而不是填充。

## 提交接口已验证

用零模型提交过一次，确认整条链路可用：

```
kaggle competitions submit optiver-trading-at-the-close \
  -k hominglukas/optiver-env-probe -v N -f submission.csv
```

- 状态 `COMPLETE`，**privateScore 5.6036**，与 `AGENTS.md` 记录的 all-zero 基线一致 → 「全零 kernel → 隐藏集重跑 → 打分」是通的，提交文件的列（`row_id, target`，不带 `time_id`）被接受。
- **publicScore 0.0000 不是真实分数**：全零预测不可能 MAE = 0，赛后公开榜不再计分，只看 private。
- `submit` 只登记版本，分数来自 Kaggle 在隐藏测试集上重跑整个 kernel，返回时还没有分。

## 还没验证的

- API 只跑过公开部分（`currently_scored` 全 False），隐藏测试集的实际轮数未知。
- refit 预算是线性外推，实际受 `num_leaves`、分箱数影响，只适合判断量级。
- polars 的 `rolling_mean` / `over` 只验证可执行，没和 pandas 做数值对拍。
