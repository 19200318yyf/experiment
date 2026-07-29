# 2025--2026 年参考文献正式出版信息核对

核对日期：2026-07-29

本文件只记录能够由正式 DOI、出版社页面、正式会议记录或本地出版 PDF 核实的信息。对于仍处于 IEEE Early Access 阶段的论文，不填写尚未分配的卷、期和正式连续页码。

## 核对结论

| BibTeX 键 | 核对后的出版信息 | 状态与处理 |
|---|---|---|
| `shin2025multimodalfall` | J. Shin, A. S. M. Miah, R. Egawa, N. Hassan, K. Hirooka, and Y. Tomioka, “Multimodal Fall Detection Using Spatial--Temporal Attention and Bi-LSTM-Based Feature Fusion,” *Future Internet*, vol. 17, no. 4, Art. no. 173, 2025, doi: 10.3390/fi17040173. | 正式期刊论文；原条目基本正确。 |
| `ibrar2026tinycfl` | K. Ibrar, P. Fusco, G. P. Rimoli, F. Palmieri, and M. Ficco, “Cross-Modal Federated TinyML for MCU-Based Internet of Medical Things,” *IEEE Journal of Biomedical and Health Informatics*, pp. 1--14, 2026, doi: 10.1109/JBHI.2026.3679191. | IEEE Early Access；保留 `pages=1--14` 并增加 `note={Early Access}`，不虚构卷期。 |
| `wu2026unconstrainedfall` | S. Wu, T. Chen, Z. Zha, B. Wu, Y. Li, R. Wang, Y. Li, C. Tian, and Y. Xiao, “Towards Unconstrained Fall Detection Using Vision Language Model: Dataset, Theory and Practices,” *IEEE Journal of Biomedical and Health Informatics*, pp. 1--14, 2026, doi: 10.1109/JBHI.2026.3675687. | IEEE Early Access；本地 IEEE PDF 首页确认 9 位作者、DOI 和 14 页篇幅；不虚构卷期。 |
| `zhang2025fallmamba` | X. Zhang, Q. Xu, F. Feng, X. Lu, and L. Xu, “Fall-Mamba: A Multimodal Fusion and Masked Mamba-Based Approach for Fall Detection,” *IEEE Internet of Things Journal*, vol. 12, no. 8, pp. 10493--10505, 2025, doi: 10.1109/JIOT.2024.3510712. | 正式期刊论文；本地 IEEE PDF 首页和末页确认页码。 |
| `yu2025realtime` | X. Yu, C. Wang, W. Wu, and S. Xiong, “A Real-Time Skeleton-Based Fall Detection Algorithm Based on Temporal Convolutional Networks and Transformer Encoder,” *Pervasive and Mobile Computing*, vol. 107, Art. no. 102016, 2025, doi: 10.1016/j.pmcj.2025.102016. | 正式期刊论文。 |
| `pathan2025fedfall` | N. Pathan, H. Yu, M. Vassallo, and P. Koufaki, “FedFall: Federated Learning Based Framework for Fall Detection,” in *2025 30th International Conference on Automation and Computing (ICAC)*, pp. 1--9, 2025, doi: 10.1109/ICAC65379.2025.11196291. | 正式 IEEE 会议论文；补入页码 1--9。 |
| `dahal2025felmar` | A. Dahal, S. Moulik, and R. Mukherjee, “FeL-MAR: Federated Learning Based Multi-Resident Activity Recognition in IoT-Enabled Smart Homes,” *Future Generation Computer Systems*, vol. 163, Art. no. 107552, 2025, doi: 10.1016/j.future.2024.107552. | 正式期刊论文。 |
| `yeon2025watchhar` | T. Yeon, V. Xu, H. Hoffmann, and K. Ahuja, “WatchHAR: Real-Time On-Device Human Activity Recognition System for Smartwatches,” in *Proceedings of the 27th International Conference on Multimodal Interaction*, pp. 387--394, 2025, doi: 10.1145/3716553.3750775. | 已由 arXiv 条目改为 ICMI 2025 正式会议版本。 |
| `mahmud2026elderlyfall` | M. J. Al Nahian, J. F. Raisa, M. Mahmud, M. S. Kaiser, M. A. R. Ahad, T. Ghosh, M. H. Al Banna, M. S. Hossain, and K. Andersson, “Artificial Intelligence for Elderly Fall Detection: State-of-the-Art Methods, Applications and Challenges,” *Cognitive Computation*, vol. 18, Art. no. 12, 2026, doi: 10.1007/s12559-026-10550-5. | 补全题名和全部 9 位作者；正式期刊论文。 |

## 已对 `forecastSleep.bib` 进行的修正

1. 删除重复的 `mcmahan2017communication` 和 `kairouz2021advances` 条目，避免 BibTeX 的 repeated entry 错误。
2. 将 `yeon2025watchhar` 从 arXiv 预印本改为 ICMI 2025 正式会议论文。
3. 为 `pathan2025fedfall` 补充 `pages={1--9}` 和 IEEE 出版者字段。
4. 为两篇 2026 年 JBHI 论文标记 `Early Access`，不填写未正式分配的卷期。
5. 补全 `mahmud2026elderlyfall` 的完整题名与作者列表。
6. 保留 `1.tex` 使用的所有 42 个引用键；未改动正文引用键。

## 核对来源

- Shin et al.: <https://doi.org/10.3390/fi17040173>
- Ibrar et al.: <https://doi.org/10.1109/JBHI.2026.3679191>
- Wu et al.: <https://doi.org/10.1109/JBHI.2026.3675687>，并核对本地 IEEE PDF 首页与末页。
- Zhang et al.: <https://doi.org/10.1109/JIOT.2024.3510712>，并核对本地 IEEE PDF 首页与末页。
- Yu et al.: <https://doi.org/10.1016/j.pmcj.2025.102016>
- Pathan et al.: <https://doi.org/10.1109/ICAC65379.2025.11196291>
- Dahal et al.: <https://doi.org/10.1016/j.future.2024.107552>
- Yeon et al.: <https://doi.org/10.1145/3716553.3750775>
- Al Nahian et al.: <https://doi.org/10.1007/s12559-026-10550-5>

## 后续复核规则

两篇 JBHI 论文未来若从 Early Access 分配到正式卷期，应在终稿提交前再次查询 DOI，仅在出版社已经给出卷、期和正式页码后更新；当前版本不得根据其他论文的卷号推测填写。

