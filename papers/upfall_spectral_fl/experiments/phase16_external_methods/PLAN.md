# Phase16：外部方法（参与客户端 + 严格五折）

锁定 O2 后的下一批。全部 11 类 Macro-F1 选模。不看测试集改超参。

| 方法 | 参与客户端 | 严格五折 | 轮数 | 优化 |
|---|---:|---:|---:|---|
| TinyCFL | 5 种子 | 5×5，折内 Trial2 选轮；前端按折在 12 名训练受试者上预训练 | 400 | Adam `1e-3` |
| FedMultimodal-Attention | 5 | 5×5，折内 Trial2 | 200 | 与 MACSF 相同的 O2 |
| MFedMC | 5 | 本批不做严格五折 | 200 | SGD `1e-3` |
| FL-FD | Phase13 已有 5 种子 | 5×5，GASF，折内 Trial2 | 200 | SGD `1e-3` / momentum `1e-4` |

FL-FD 参与客户端不再重跑。Trial3 本批不做。FLPCS-MRF 仍无可靠实现。

共 **90** 次训练（另含严格折上 TinyCFL 前端预训练，写在对应 A2 作业里）。

补充：`queue_tinycfl_r200.txt` 再跑 TinyCFL **200** 轮（A1 5 + A2 25），与 200 轮主表对齐；400 轮结果保留给通信曲线。**已完成 30/30。**
