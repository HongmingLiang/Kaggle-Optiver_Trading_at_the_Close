# Optiver 收盘竞价 EDA 任务说明

> 来源：内培任务书整理（Kaggle *Optiver Trading at the Close*）。
> 本文档只做结构化整理，未改动任务要求。

## 目录

- [一、研究对象](#一研究对象)
- [二、竞价阶段](#二竞价阶段)
- [三、目标与路线](#三目标与路线)
- [四、知识索引](#四知识索引)
- [五、TODO 详解](#五todo-详解)
- [六、提交方式](#六提交方式)
- [七、参考资料](#七参考资料)

---

## 一、研究对象

- **比赛**：Kaggle 比赛 Optiver Trading at the Close（比赛介绍、数据说明）。
- **目标**：预测 `target`，即个股未来 60 秒 WAP（加权平均价）收益减去合成指数同期收益；评价指标为 **MAE**（平均绝对误差）。
- **数据**：收盘前 15:50–15:59 的订单簿和竞价快照，每 10 秒一条，`seconds_in_bucket`（竞价窗口内的秒数）取 0–540。

---

## 二、竞价阶段

| 阶段 | seconds_in_bucket | 时间 | 阶段起点的制度事件 |
| --- | --- | --- | --- |
| 一 | 0–290 秒 | 15:50–15:54:50 | 开始发布 NOII（净订单不平衡指标） |
| 二 | 300–470 秒 | 15:55–15:57:50 | MOC（收盘市价单）截止 |
| 三 | 480–540 秒 | 15:58–15:59 | LOC（收盘限价单）截止；16:00 收盘撮合 |

> 提示：阶段边界（290 / 470 / 540）本身是制度产物，做时间维度分析时应当先按阶段切分，再看阶段内的变化。

---

## 三、目标与路线

| 步骤 | 主题 | 要回答的问题 |
| --- | --- | --- |
| TODO 1 | 数据分布、缺失与时间结构 | 竞价数据最明显的结构是什么？ |
| TODO 2 | 订单不平衡 | 买卖不平衡带来的价格压力是延续，还是被吸收？ |
| TODO 3 | 价格偏离与动态变化 | 价格偏离更像修复（反转），还是延续（动量）？ |

---

## 四、知识索引

### 1. 此前内培资料

- **2024 年内培**：仓库总览 · 比赛复现组课件。
- **2025 年内培材料**：仓库总览；因子与泄漏检查 · 算子库 · 特征筛选 · 模型目录。

### 2. 比赛评论与方案

- **总入口**：Kaggle Discussions · Competition Q&A。
- **理解竞价机制与字段（TODO 1）**：*Nasdaq closing auction: mechanism and key data columns* · *Features as explained to a kid*。
- **不平衡与价格特征（TODO 2–3）**：*Some ideas and implementation of features*。
- **动态特征与实现（TODO 3）**：*Rolling features* · *Faster solution for building features*。
- **后续验证参考**：*Local CV and Public Score Correlation* · *9th Place Solution*。

### 3. 比赛数据

- **官方数据说明与下载**：Competition Data。先阅读字段定义，再下载 `train.csv`、`example_test_files` 和官方时间序列 API 文件。
- **已整理材料包**：见内部飞书文档（内容未在本文档内嵌）。

---

## 五、TODO 详解

### TODO 1｜数据分布、缺失与时间结构

**目的**：分清哪些变化来自竞价制度，哪些是数据问题。

- [ ] 核对「股票 × 日期 × 时点」的覆盖和主键唯一性，区分**结构性缺失**、**异常缺失**和**有效零值**；分析前段 `near_price`、`far_price` 的缺失及原因。
- [ ] 按**价格类**、**数量类**（各类 `size`）、**标签类**看分布和长尾，比较股票间差异。
- [ ] 抽取几个「股票-日期」样本，观察价格、不平衡、撮合量和价差在十分钟内如何变化。

### TODO 2｜订单不平衡

**目的**：判断买卖不平衡带来的价格压力是延续，还是被后续订单吸收。

| 指标 | 公式 |
| --- | --- |
| 带方向的不平衡 | `signed_imbalance = imbalance_size * imbalance_buy_sell_flag` |
| 相对撮合量的不平衡 | `signed_imbalance / matched_size` |
| 盘口量差 | `(bid_size - ask_size) / (bid_size + ask_size)` |

- [ ] 按指标**分位数分组**看 `target`，关注关系是否单调、是否只在极端分位显著。
- [ ] 按**三个竞价阶段**、**流动性高低**分层比较。
- [ ] 做「不平衡 × 撮合量（或价差）」**二维分组**。

### TODO 3｜价格偏离与动态变化

**目的**：判断价格偏离的方向，以及最近的变化是否比当前水平多提供信息。

| 指标 | 公式 |
| --- | --- |
| 价格偏离 | `D_t = (reference_price - wap) / wap` |
| 30 秒偏离变化 | `ΔD_30s = D_t - D_(t-30s)` |
| 相对价差 | `(ask_price - bid_price) / mid` |

- [ ] 对**价格偏离**和**价差分箱**，看未来收益更像反转还是动量。
- [ ] 比较不平衡的**当前水平**与**最近几个时点的变化量**。

---

## 六、提交方式

完成后，将 notebook 以 `名字_EDA` 的形式提交。

- 链接：<https://disk.pku.edu.cn/link/AA8DA384B35DF34090B067CA613AFB08BE>
- 文件夹名：`EDA`

---

## 七、参考资料

| 资料 | 相关部分 |
| --- | --- |
| Kaggle 比赛介绍 | 研究对象 |
| Kaggle 数据说明 | 研究对象、TODO 1 |
| Nasdaq 官方 Closing Cross 介绍 | 竞价阶段 |
| Nasdaq Closing Cross FAQ | 竞价阶段 |
| 收盘竞价机制讨论 | TODO 1 |
| Features as explained to a kid | TODO 2 |
| Some ideas and implementation of features | TODO 2、TODO 3 |
| Rolling features | TODO 3 |
| Faster solution for building features | TODO 3 |
