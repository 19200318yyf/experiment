# 论文检索记录：联邦多模态跌倒检测实验组织

检索式：`federated multimodal fall detection human activity recognition experimental evaluation ablation`

时间范围：2020--2026；每个来源最多返回 3 条。

## Semantic Scholar（3 条）

| # | Title | Date | Venue | Citations |
|---|---|---|---|---:|
| [1](https://www.semanticscholar.org/paper/cdf4cf94f2d2dda25c742beb8a1d5cc20118d265) | Federated Learning for Hierarchical Fall Detection and Human Activity Recognition | 2024 | World Forum on Internet of Things | 4 |
| [2](https://www.semanticscholar.org/paper/aff2558c3d62c3c50077f547f88183b09dd281ac) | Recent Advances in Human Activity Recognition for Healthcare (2019--2025) | 2026 | 2026 6th International Symposium on Intelligent Robotics and Systems | 0 |
| [3](https://www.semanticscholar.org/paper/ac3ca6aed036423321c772c67b59c5a3cf987b4f) | Enhanced Human Activity Recognition Using Mixture of Swin Transformers With Recurrence Plots of Triaxial Sensor Data | 2025 | IEEE Access | 2 |

## OpenAlex（0 条）

未返回结果。错误：`504 Server Error: Gateway Timeout for url: https://api.openalex.org/works?search.semantic=federated+multimodal+fall+detection+human+activity+recognition+experimental+evaluation+ablation&filter=publication_year%3A2020-2026&sort=relevance_score%3Adesc&page=1&per-page=3`

## arXiv（未检索）

本轮按论文正式出版与表格组织核查的需要，未将 arXiv 纳入脚本检索源。

## OpenReview（未检索）

本轮主题以跌倒检测和联邦感知期刊、会议论文为主，未将 OpenReview 纳入脚本检索源。

## Crossref（3 条）

| # | Title | Date | Venue | Citations |
|---|---|---|---|---:|
| [1](https://doi.org/10.1109/wf-iot62078.2024.10811273) | Federated Learning for Hierarchical Fall Detection and Human Activity Recognition | 2024 | 2024 IEEE 10th World Forum on Internet of Things (WF-IoT) | 4 |
| [2](https://doi.org/10.31234/osf.io/h6evz) | A systematic survey on the application of federated learning in mental state detection and human activity recognition | 未提供 | 未提供 | 0 |
| [3](https://doi.org/10.21203/rs.3.rs-9419666/v1) | Explainable Fall Detection for Elderly Care via Temporally Stable SHAP in Skeleton-Based Human Activity Recognition | 未提供 | 未提供 | 0 |

## DBLP（0 条）

未返回结果。错误：`503 Server Error: Service Unavailable for url: https://dblp.org/search/publ/api?q=federated+multimodal+fall+detection+human+activity+recognition+experimental+evaluation+ablation&format=json&h=3&f=0`

## Model Knowledge（0 条）

未使用未经数据库或正式出版页面复核的模型记忆条目，以避免把不确定题名加入论文检索记录。

## Summary of all searched results

### 1. Overview

脚本检索共返回 6 条记录，去除跨来源重复后为 5 个不同题名。结果覆盖分层联邦跌倒检测、医疗人体活动识别综述、传感器时序表征和可解释跌倒识别，但精确命中多模态联邦跌倒检测的结果较少，因此又结合本地正式论文和出版商页面核查实验表组织方式。

### 2. Trends

结果主要集中在 2024--2026 年，主题由基础联邦人体活动识别逐步延伸至分层跌倒识别、医疗场景综述和更复杂的传感器时序模型。检索结果规模较小，不能据此判断整个领域的年度增长速度或作者群分布。

### 3. Key themes

1. 联邦跌倒检测与细粒度活动识别：以 Afandy 等的分层识别工作为代表（Semantic Scholar 1；Crossref 1）。
2. 医疗人体活动识别综述：关注联邦学习在健康感知中的应用边界（Semantic Scholar 2；Crossref 2）。
3. 传感器时序表征：使用 recurrence plot 和 Swin Transformer 强化三轴传感器活动识别（Semantic Scholar 3）。
4. 类别级解释：通过稳定 SHAP 分析骨架活动识别中的跌倒判断（Crossref 3）。

### 4. Keywords frequency

| Keyword | Count |
|---|---:|
| Human activity recognition | 5 |
| Federated learning | 3 |
| Fall detection | 3 |
| Healthcare / elderly care | 3 |
| Sensor representation / explainability | 2 |

### 5. Most cited by accepted paper

| Rank | Title | Year | Citations |
|---:|---|---:|---:|
| 1 | Federated Learning for Hierarchical Fall Detection and Human Activity Recognition | 2024 | 4 |
| 2 | Enhanced Human Activity Recognition Using Mixture of Swin Transformers With Recurrence Plots of Triaxial Sensor Data | 2025 | 2 |
| 3 | Recent Advances in Human Activity Recognition for Healthcare (2019--2025) | 2026 | 0 |

预印本和研究平台条目未计入 accepted paper 排名。

### 6. Most cited by first author

| Rank | Author | Papers in set | Total citations |
|---:|---|---:|---:|
| 1 | Peter Febrianto Afandy | 1 | 4 |
| 2 | Mohammed Ayub | 1 | 2 |
| 3 | Hongnian Yu | 1 | 0 |
| 4 | Albin Grataloup | 1 | 0 |
| 5 | Mohammad Saleh | 1 | 0 |

跨来源重复记录按一个论文计数。

### 7. Recommendations for reading

1. Afandy et al. (2024)：直接对应联邦跌倒检测与细粒度活动识别，可用于检查任务分层和结果表口径。
2. Ayub and El-Alfy (2025)：适合补充传感器频域/二维表示与现代时序模型的对照背景。
3. Yu et al. (2026)：可用于检查近期医疗 HAR 研究覆盖范围，但引用前需通过正式出版页面进一步核对卷期页码。

针对本文表格重排，另外重点核查了 FL-FD、TinyCFL 和 IEEE TPAMI 2024 跨模态联邦人体活动识别论文：三者都将主结果、联邦基线、消融、鲁棒性或资源开销分表呈现，而不是把训练组织方式、模型结构和不同实现协议放进同一排行榜。

---

# 2025--2026 年联邦多模态跌倒检测相关论文检索记录

检索日期：2026-07-29  
检索式：`federated multimodal fall detection human activity recognition TinyML`  
年份范围：2025--2026  
数据源：Crossref、OpenAlex、Semantic Scholar、DBLP、arXiv、OpenReview

## 检索状态

- 共返回 30 条候选记录：Crossref 10、OpenAlex 10、Semantic Scholar 10。
- DBLP 本轮组合检索返回 0 条。
- arXiv 请求超时；OpenReview 本地接口缺少 `openreview-py`。这两个失败不影响下列 30 条已返回记录，但意味着本报告不是全领域穷尽检索。
- 本表是“候选发现记录”，不等同于论文纳入清单。预印本、SSRN、Research Square、TechRxiv、普通会议和非顶刊记录均明确保留来源标签，不能被写成顶刊正式对比文献。

## Crossref 返回的 10 条记录

| 序号 | 年份 | 题名与作者 | 出版来源/DOI | 初筛意见 |
|---|---:|---|---|---|
| C1 | 未标明 | *Explainable Fall Detection for Elderly Care via Temporally Stable SHAP in Skeleton-Based HAR*, Mohammad Saleh, Azadeh Tabatabaei | Research Square, doi: 10.21203/rs.3.rs-9419666/v1 | 预印本，不作为正式顶刊证据。 |
| C2 | 2026 | *Machine Learning in Human Activity Recognition*, Suparna Biswas | Springer book chapter, doi: 10.1007/978-3-032-09241-0_3 | 书章，可作背景，不作核心对比。 |
| C3 | 2026 | *Machine Learning in Fall Detection Systems*, Suparna Biswas | Springer book chapter, doi: 10.1007/978-3-032-09241-0_5 | 书章，可作综述线索。 |
| C4 | 未标明 | *Embedded TinyML Approach for Fall Detection in Geriatric Care*, Abdou et al. | TechRxiv, doi: 10.36227/techrxiv.174918043.39615584/v1 | 预印本，不纳入正式顶刊集合。 |
| C5 | 2025 | *HAR-Based Fall Detection with GCRNN via Ninja Optimizer*, S. Banushri, R. Jagadeesha | IEEE ICICI 2025, doi: 10.1109/ICICI65870.2025.11069616 | 普通会议，方法相关但优先级低。 |
| C6 | 未标明 | *Research on Federated Multimodal Human Morphology Recognition...*, Zhang et al. | Research Square, doi: 10.21203/rs.3.rs-9443065/v1 | 预印本，不作正式对比。 |
| C7 | 2025 | *Dendron: Enhancing HAR With On-Device TinyML Learning*, Shalby, Roveri | IEEE CIES 2025, doi: 10.1109/CIES64955.2025.11007628 | 与在线 TinyML/HAR 相关；会议论文。 |
| C8 | 未标明 | *Decision Tree Real-Time Personalized HAR/Fall Detection on Microcontrollers*, Rafee et al. | SSRN, doi: 10.2139/ssrn.5146354 | 工作论文，不纳入正式顶刊集合。 |
| C9 | 2025 | *Enhanced Detection for Vehicle-Scene HAR*, Jin, Wang, Zhuge | IEEE VTC-Fall 2025, doi: 10.1109/VTC2025-Fall65116.2025.11310532 | 场景偏离跌倒检测，不推荐。 |
| C10 | 未标明 | *Tiny-Fed: Federated TinyML Framework...*, Jahanian et al. | SSRN, doi: 10.2139/ssrn.5221400 | 工作论文，只作引用链线索。 |

## OpenAlex 返回的 10 条记录

| 序号 | 年份 | 题名与作者 | 出版来源/DOI | 初筛意见 |
|---|---:|---|---|---|
| O1 | 2025 | *TinyML and Federated Learning for Resource-Constrained Medical Devices*, Fusco, Rimoli, Ficco | Springer chapter, doi: 10.1007/978-3-031-70775-9_7 | TinyCFL 作者团队的背景材料；不是期刊对比。 |
| O2 | 2025 | *Multi-Modal Sensor Fusion and Federated Learning for TinyML...*, Do et al. | *International Journal of Parallel, Emergent and Distributed Systems*, doi: 10.1080/17445760.2025.2592705 | 主题直接相关，需阅读全文判断协议能否复现。 |
| O3 | 2025 | *TinyML Approach for Pre-Fall Motion Pattern Detection...*, Sarmiento-Rojas et al. | CCIS, doi: 10.1007/978-3-032-08203-9_13 | 预跌倒方向；会议书系，不作顶刊对比。 |
| O4 | 2025 | *LFD-YOLO...*, Wang et al. | *Scientific Reports*, doi: 10.1038/s41598-025-89214-7 | 正式期刊、视觉单模态；适合相关工作，不适合作同协议数值对比。 |
| O5 | 2025 | *SF2D: Semi-Supervised Federated Learning for Fall Detection*, Azghadi et al. | doi: 10.21428/594757db.645366b3 | 需核实出版载体，当前不按顶刊处理。 |
| O6 | 2025 | *Fall Detection Using Federated Lightweight CNN Models...*, Haref, Long, Yang | *Applied Sciences*, doi: 10.3390/app15158315 | 正式期刊联邦跌倒检测，可作补充相关工作。 |
| O7 | 2025 | *A Heterogeneous Federated Learning Framework for HAR*, Yu, Tashakori, McKeown et al. | *Knowledge-Based Systems*, doi: 10.1016/j.knosys.2025.114008 | 高相关正式期刊；优先阅读全文并评估其聚合基线。 |
| O8 | 2025 | *Explainable Federated Learning for Fall Detection*, Hamid Ali et al. | SSRN, doi: 10.2139/ssrn.5929637 | 工作论文，不作正式顶刊证据。 |
| O9 | 2026 | *TinyHAR-UQ*, Lamaakal et al. | *Internet of Things*, doi: 10.1016/j.iot.2026.101889 | 2026 正式期刊；关注 TinyML 与不确定性，但不是联邦多模态同协议。 |
| O10 | 未标明 | *Embedded TinyML Approach for Fall Detection in Geriatric Care*, Abdou et al. | TechRxiv, doi: 10.36227/techrxiv.174918043.39615584/v1 | 与 C4 重复，预印本。 |

## Semantic Scholar 返回的 10 条记录

| 序号 | 年份 | 题名与作者 | 出版来源 | 初筛意见 |
|---|---:|---|---|---|
| S1 | 2025 | *FedFusionQuant*, A. Khan et al. | *IEEE Transactions on Sustainable Computing* | 正式 IEEE Transactions 候选；主题涉及联邦、融合和量化，优先核对 DOI、任务与代码。 |
| S2 | 2026 | *Recent Advances in HAR for Healthcare 2019--2025*, Yu, Wang, Cang | ISoIRS | 综述性会议材料，非核心对比。 |
| S3 | 2025 | *Multimodal Deep Fusion Architecture for HAR and Fall Detection in Elderly Care*, Das et al. | Trust/Privacy/Security conference | 相关会议论文，优先级低于正式期刊。 |
| S4 | 2026 | *Transformer-Based Multimodal Fall Detection on VARISHTA-MM15*, Tewari, Kalbande | ICETEMS | 会议论文；数据集与协议不同。 |
| S5 | 2025 | *IMU HAR Using CNN and Multi-Head Attention*, Tran, Ninh | Journal of Science and Technology | 单模态 HAR，方法背景材料。 |
| S6 | 2026 | *Optimized Multimodal HAR and Anomaly Detection*, Dinachandran | 未确认期刊 | 出版信息不足，暂不纳入。 |
| S7 | 2025 | *WiFi-Based Human Fall and Activity Recognition Using Transformer Encoder--Decoder GNN*, Cho et al. | *IEEE Sensors Journal* | 正式 IEEE 期刊，适合扩充相关工作；模态和协议不同。 |
| S8 | 2026 | *CSI and Computer-Vision Agentic-AI Workflow for HAR and Crisis Prevention*, Pendyala, Patil | ICCIDS | 会议论文，非同协议对比。 |
| S9 | 2025 | *Multimodal Intelligent Biosensors Framework...*, Abro et al. | *Frontiers in Bioengineering and Biotechnology* | 医疗多模态背景，需判断是否实际包含跌倒检测。 |
| S10 | 2026 | *AI-Enabled HAR Review for Contact and RF Sensors*, Parveen, Khan, Saeed | *IEEE Sensors Journal* | 2026 正式 IEEE 综述候选，适合补相关工作，不是实验基线。 |

## 主题归纳

1. **联邦跌倒检测**：FedFall、SF2D、轻量 CNN 联邦跌倒检测是最直接的任务相关线索，但不同数据集和划分协议下的论文结果不能直接并表。
2. **异构/多模态联邦学习**：2025 年 KBS 异构联邦 HAR、跨模态 TinyCFL、FedFusionQuant 等更适合支持联邦算法和端侧约束讨论。
3. **TinyML 与端侧部署**：TinyHAR-UQ、Dendron、WatchHAR 等能支持参数量、时延和端侧部署背景，但不能替代真实 MCU 能耗实验。
4. **模态与鲁棒性**：WiFi、视觉、惯性、多传感器研究说明模态差异显著，支持补充模态缺失、噪声和时间错位测试。
5. **临床/告警相关性**：近期综述仍普遍报告 sensitivity、specificity、false-alarm 相关指标，适合在二分类实验中统一补充。

## 高频检索关键词（建议后续组合）

1. `federated fall detection subject-independent`
2. `multimodal federated human activity recognition missing modality`
3. `TinyML fall detection IEEE Transactions 2025 2026`
4. `fall detection sensitivity specificity false alarm rate`
5. `cross-modal federated learning wearable vision`

## 优先阅读全文的正式出版候选

1. 2026 TinyCFL, *IEEE Journal of Biomedical and Health Informatics*, doi: 10.1109/JBHI.2026.3679191。
2. 2026 Towards Unconstrained Fall Detection, *IEEE Journal of Biomedical and Health Informatics*, doi: 10.1109/JBHI.2026.3675687。
3. 2025 heterogeneous federated HAR, *Knowledge-Based Systems*, doi: 10.1016/j.knosys.2025.114008。
4. 2025 WiFi-based fall/HAR, *IEEE Sensors Journal*，需进一步核对 DOI。
5. 2026 TinyHAR-UQ, *Internet of Things*, doi: 10.1016/j.iot.2026.101889。
6. 2025 Fall-Mamba, *IEEE Internet of Things Journal*, doi: 10.1109/JIOT.2024.3510712。
7. 2025 WatchHAR, ICMI, doi: 10.1145/3716553.3750775。

## 作者线索

检索结果中值得沿引用链继续追踪的团队包括：Ibrar/Fusco/Ficco（TinyCFL 与医疗 TinyML）、Yu/Tashakori/McKeown（异构联邦 HAR）、Yeon/Xu/Hoffmann/Ahuja（端侧多模态 HAR）、Zhang/Xu/Feng/Lu/Xu（Fall-Mamba）以及 Wu/Chen/Zha 等（非受限跌倒检测）。作者出现频次受数据库去重和同名影响，本报告不据此做影响力排名。

## 对本文实验的直接建议

- 只把**同数据、同划分、同输入和同训练预算**下复现的模型放入主数值对比表。
- 外部正式论文若协议不同，应放在“外部研究结果”或相关工作表，并明确数据集/任务/协议，不做不公平排名。
- 2026 年新论文优先选正式 DOI 和出版社版本；arXiv 只用于查引用链，不作为用户要求的“顶刊最新对比”证据。
- 本轮检索没有发现可以无条件替代 TinyCFL 和 FL-FD 的 2026 同协议顶刊基线；更稳妥的补强仍是 FedProx/SCAFFOLD、Local-only、Centralized、个性化联邦以及严格未见受试者测试。

## 2026-08-04 跌倒检测评价指标文献核对

检索主题：跌倒检测系统的真实场景评价指标，包括敏感度、报警精确率、F1、单位时间误报和检测延迟。

| 文献 | 年份 | 期刊 | 与本文指标设计的关系 |
|---|---:|---|---|
| Broadley et al., *Methods for the Real-World Evaluation of Fall Detection Technology: A Scoping Review* | 2018 | Sensors | 建议以敏感度、精确率和 F-measure 作为跌倒检测的核心评价组合，并讨论单位时间误报率。 |
| Palmerini et al., *Accelerometer-Based Fall Detection Using Machine Learning: Training and Testing on Real-World Falls* | 2020 | Sensors | 同时报告敏感度、特异度、单位小时误报率、PPV 和 F-measure，强调 AUC 不能替代固定阈值下的实际报警指标。 |

结论：当前论文可直接报告样本级敏感度、特异度、PPV、NPV、平衡准确率、MCC、AUROC、AUPRC 以及每 100 个样本的误报和漏检负担。单位时间误报率和检测延迟属于连续事件流指标，需要监护时长、跌倒起始时刻和报警时刻，不能由现有固定窗口汇总直接换算。
