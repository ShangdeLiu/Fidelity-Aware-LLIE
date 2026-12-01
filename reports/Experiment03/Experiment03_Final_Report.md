# Experiment 03 — Final analysis / 最终分析

**Project:** EC601 — Fidelity-Aware Low-Light Image Enhancement  
**Comparison:** Gamma correction (γ=0.4) vs official pretrained Retinexformer LOL-v1  
**Scope:** 15 LOL eval15 pairs; 3 perturbation strengths; 3 seeds; 270 model–perturbation trials.

## 核心结论

Retinexformer 明显改善了本次配对参考指标，但当前输出敏感度尚未得到验证为跨图像稳定的可靠性指标。
在预先指定的主要设置（σ=0.01、20 个暗度分箱、全部像素）下，两模型的调整后平均相关接近零，探索性图像级 bootstrap 置信区间均包含零。
Retinexformer 的逐图相关有正有负，整体接近零包含图像间抵消；输入截断也不可忽略。

这是一项对测量指标的限定性发现，不是对所有敏感度方法的否定，也不是误差预测、因果关系或幻觉检测的验证。

## 1. 数据来源与完成情况

本报告根据用户本机运行后上传的六份输出分析，不使用合成验证结果：

- `summary(1).csv`：108 条双模型汇总记录。
- `paired_model_differences.csv`：18 项模型间配对比较。
- `quality_by_image.csv`：30 条图像–模型质量记录。
- `experiment03_final_check.zip` 内的 `by_image.csv`：540 条图像/模型/σ/分箱/掩膜记录。
- 同一 ZIP 内的 `clipping_diagnostics.csv`：270 条扰动试验记录。
- 同一 ZIP 内的 `manifest.json`：已完成状态、参数、源代码和权重信息。

核对结果：

- 15 个不同图像名，每图有两个模型的质量指标；各图均为 400×600 RGB。
- 明细中所有分组都有 3 个有效 seed。
- 全部 108 项 summary 的均值和图像间 SD 可由 `by_image.csv` 重建。
- 全部 18 项配对差的均值与相应模型均值之差一致。
- 按交付脚本的随机流规则重算全部 108 项汇总 CI 与 18 项配对差 CI，均与上传值在数值容差内一致。
- 同一图像/σ/seed 在两个模型下的实际输入 RMS 与截断比例完全一致，与配对扰动设计相符。这里核对的是诊断值，未取得全部噪声张量作逐位比较。
- manifest 中的脚本 SHA-256 与交付的 `experiment03.py` 一致。

这些检查支持输出的一致性，但不替代对原始图像配准、原始数据来源或 MPS/CPU 数值等价的独立检查。

## 2. 研究问题和统计目标

研究问题：**输出对小输入扰动的敏感度，是否与配对参考误差存在超出粗略输入暗度分层的稳定正关联？**

增强输入为归一化的编码 RGB，而非 RAW。Gaussian proposal 的 σ 为 0.005、0.01、0.02。

```text
enhanced = f(low)
reference_difference(p) = mean_RGB |enhanced(p) - high(p)|
sensitivity(p) = mean_RGB |f(clip(low + noise))(p) - enhanced(p)|
darkness(p) = 1 - mean_RGB low(p)
```

按每张图的 darkness 分位数建立 10/20/40 组，分别对 sensitivity 和 reference difference 去除组内均值，计算残差 Pearson r。
分箱只是粗略调整，不意味着亮度、颜色、结构与空间相关性已全部控制。

主要统计量是每图先平均三个 seed 的相关系数，再对 15 张图等权平均。
`r_within_mean_map` 是先平均敏感度图再求相关，作为另一统计量单独保存。
图像级 percentile bootstrap 使用 10,000 次重采样。它依赖图像可交换等假设，且仅有 15 张图；所有 CI 均按探索性解释。

## 3. 配对参考质量

下表为图像级等权算术均值；PSNR 是每张图的 dB 值再平均。

| Metric | Gamma | Retinexformer |
|---|---:|---:|
| Mean RGB PSNR ↑ | 14.5862 dB | 25.1554 dB |
| Mean RGB MAE ↓ | 0.18398 | 0.04683 |
| Mean unperturbed output clipping fraction, RGB components | 0% | 0.2453% |

Retinexformer 在 15/15 张图上具有更高 PSNR 和更低 MAE。
平均配对 PSNR 改善为 10.5692 dB；图像平均 MAE 的相对降幅为 74.55%（两个均值之比，不是逐图百分比降幅的均值）。
这些结果描述相对于配对正常曝光参考的接近程度，不单独证明摄影细节真实或未产生伪影。

## 4. 主要分析：σ=0.01、20 bins、全部像素

| Model | Raw mean r | Raw 95% CI | Adjusted mean r | Adjusted 95% CI |
|---|---:|---|---:|---|
| Gamma | −0.46565 | [−0.55029, −0.37036] | +0.00608 | [−0.00764, +0.02042] |
| Retinexformer | +0.11233 | [+0.01375, +0.20223] | +0.00734 | [−0.03110, +0.04530] |

Retinexformer 的原始正关联在粗略暗度调整后大幅减弱。
主要设置下，Retinexformer−Gamma 的调整后相关配对差为 **+0.00126**，95% CI **[−0.03958, +0.04236]**。

这没有提供稳定正向关联或清晰模型间差异的证据；置信区间包含零并不等于证明真实效应恰好为零，也不构成两个模型等效的证明。
相关强弱的模型差异与图像增强质量的模型差异是两个不同问题。

## 5. 逐图差异：平均值包含正负抵消

主要设置的描述性分布：

| Statistic | Gamma | Retinexformer |
|---|---:|---:|
| Positive / negative image-mean adjusted r | 8 / 7 | 7 / 8 |
| Median adjusted r | +0.00173 | −0.00252 |
| Mean absolute adjusted r | 0.02329 | 0.06038 |
| Range | [−0.04578, +0.05817] | [−0.11525, +0.16587] |
| SD across images | 0.02875 | 0.07815 |
| Mean within-image SD across 3 seeds | 0.00142 | 0.00418 |

Retinexformer 示例：

| Image | Adjusted r |
|---|---:|
| `780.png` | +0.16587 |
| `23.png` | +0.10369 |
| `22.png` | +0.08077 |
| `748.png` | −0.07962 |
| `55.png` | −0.10681 |
| `665.png` | −0.11525 |

因此，不能写成“所有图像的关联都为零”。更准确的表述是：没有观察到跨图像一致的正关联方向。
逐图图表展示全部 15 张图，避免只展示上述事后挑选的例子。

主要设置下，Retinexformer 的逐图关联在当前三个 seed 间的波动通常小于图像间差异。
这提示图像间异质性不能仅用当前 seed 的随机波动解释；但三个 seed 不足以证明敏感度图已收敛，更没有测量像素级地图重现性。

留一图诊断的 Retinexformer 平均调整后 r 范围为 [−0.00398, +0.01609]。删去 `780.png` 后均值变为 −0.00398。
这是事后影响诊断，不用于剔除图像或修改主要结论。

## 6. 分箱与扰动强度检查

Retinexformer、全部像素的调整后平均 r：

| σ | 10 bins | 20 bins | 40 bins |
|---|---:|---:|---:|
| 0.005 | +0.00570 | +0.00253 | +0.00349 |
| 0.010 | +0.01222 | +0.00734 | +0.00819 |
| 0.020 | −0.02948 | −0.02602 | −0.02181 |

这 9 个设置的各自探索性 95% CI 均包含零，且更强扰动下平均符号改变。
在 20 分箱下，15 张图中有 10 张的相关系数在三个 σ 间改变符号；其中包含接近零的微小改变。
若事后使用 ±0.02 作为描述性门槛，有 6 张图在不同 σ 下同时出现 r>+0.02 和 r<−0.02；该门槛不是预设显著性标准。
不能只挑选某个 σ 或某种分箱给出正面结论。

## 7. 输入与输出截断

输入截断是原始 RGB 分量越过 [0,1] 后被压到边界的比例，不是“唯一受影响像素”的比例。
下表先在每图平均 seed，再对图像等权平均。

| Nominal σ | Input clipping, RGB components | Actual input RMS | Actual RMS / σ | Retinexformer perturbed-output clipping, RGB components |
|---|---:|---:|---:|---:|
| 0.005 | 5.007% | 0.004854 | 97.08% | 0.2123% |
| 0.010 | 7.095% | 0.009561 | 95.61% | 0.3035% |
| 0.020 | 10.662% | 0.018630 | 93.15% | 0.4516% |

σ=.01 时，不同图像的平均输入截断比例约为 0.52%–17.96%。
同一扰动在两个模型间共享，输入诊断相同；因此不是简单由两个模型施加了不同输入噪声造成模型比较差异。

但“共享截断”不代表不存在截断影响：不同增强函数可对相同边界变化产生不同响应。
本实验准确测量的是 **Gaussian proposal + 输入截断 + 模型 + 输出截断（如有）** 的响应。
仅凭这些诊断不能量化截断对相关系数的因果贡献，更不能断言它就是结果接近零的原因。

## 8. Interior-mask 子集为何只能作补充

`interior_3sigma` 保留三个输入通道均距边界大于 3σ 的像素。

| σ | Mean retained pixels | Min–max retained fraction across images |
|---|---:|---|
| 0.005 | 69.00% | 37.66%–96.92% |
| 0.010 | 55.98% | 19.01%–89.75% |
| 0.020 | 30.95% | 0.36%–69.21% |

σ=.02 时，`665.png` 仅保留 853/240,000 个像素（约 0.355%）。
阈值随 σ 改变，保留的是不同亮度范围与空间区域；该分析改变了研究对象，不能视为同一像素群体的无截断反事实。
Gaussian 仍有尾部，学习模型还可能受邻近被截断像素影响。

σ=.01、20 分箱时，interior 子集的 Retinexformer 调整后 r 为 +0.05795，95% CI [−0.00135, +0.12459]。
对应 Retinexformer−Gamma 配对差为 +0.07310，CI [+0.00828, +0.14786]。
σ=.01、10 分箱的子集配对差也为正且区间不含零。

这些子集差异应如实报告，但它们是多设置下未经多重比较校正的探索性结果，且未在全部像素的主要分析中体现。
模型间差异区间不含零，与单个模型区间包含零并不矛盾；二者统计目标和配对协方差不同。
不能据此宣称整体 sensitivity 已成为可靠性指标。

当前打包明细没有每个子集实际占用的分箱数；大量暗像素被移除时，分箱调整有效程度也需要谨慎解释。

## 9. 运行配置与复现边界

- Python 3.14.7；NumPy 2.5.5；Matplotlib 3.11.2。
- macOS 27.0、arm64；Retinexformer 使用 MPS、PyTorch 2.15.0；Gamma 使用 NumPy CPU。
- Gamma γ=.4；σ=.005/.01/.02；seeds=0/1/2；bins=10/20/40；bootstrap=10,000。
- 官方代码 commit：`2dd9ae05f34a34e2df3b955f743215ac3cda0f82`；manifest 报告工作树无修改。
- 模型配置：n_feat=40，stage=1，num_blocks=[1,2,2]。
- 官方 LOL-v1 权重 SHA-256：`9b4810dc51322fab70be8658ee0ad1df64a54aa814497b7849767baa2ff32cd1`。
- 脚本 SHA-256：`492cad84d094933ca6c7ffc4527ce4bf697820412e3eecb84d67f9bb66237024`。
- GT_mean=false，self_ensemble=false；save_maps=false。

原始数据哈希由 manifest 记录；本次没有原始图像字节，未独立验证每个图像哈希或像素配准。
没有通过实际重复 MPS 运行证明逐位确定性，也没有进行正式 CPU/MPS 数值等价测试。
当前原始 trial_results.csv 不在补充 ZIP 中；seed 级平均输入诊断与逐图 seed SD 可检查，但无法逐项重算所有原始 trial r。

## 10. 可直接用于报告的英文段落

### Results

Across 15 LOL evaluation pairs, Retinexformer improved mean RGB PSNR from 14.59 to 25.16 dB and reduced mean RGB MAE from 0.1840 to 0.0468 relative to gamma correction. However, under the prespecified primary setting (σ=0.01, 20 darkness bins, all pixels), its mean sensitivity–reference-error correlation decreased from 0.1123 before adjustment to 0.0073 after within-bin centering (exploratory 95% image-bootstrap CI: −0.0311 to 0.0453). The adjusted Retinexformer–Gamma difference was 0.0013 (95% CI: −0.0396 to 0.0424). Image-specific adjusted correlations were positive for seven images and negative for eight, indicating heterogeneous associations rather than a consistent positive relationship.

### Limitations and interpretation

The measured response includes input clipping: the mean proportion of clipped RGB components was 7.10% at σ=0.01. Interior-mask analyses changed the evaluated pixel population and yielded exploratory subgroup differences, which did not replace the primary all-pixel result. These findings do not validate output sensitivity as a general reliability or hallucination indicator. They instead show that improved reference-based enhancement quality does not, by itself, establish the validity of this sensitivity measure. Conclusions remain limited by the small evaluation set, coarse darkness adjustment, finite encoded-RGB perturbations, and the use of paired-reference differences as a fidelity proxy.

### Short presentation version

We compared gamma correction with a pretrained Retinexformer on fifteen LOL images. Retinexformer substantially improved image quality, but its sensitivity–error correlation became nearly zero after darkness adjustment. Image-level correlations had mixed signs, and clipping affected the perturbations. Therefore, we have not yet validated sensitivity as a reliable fidelity indicator.

## 11. 本阶段完成状态

Experiment 03 的计划执行与输出一致性核对已完成，结果可用于研究进展报告。
适合保留的结论是“测量指标的有效性尚未建立”，而不是“方法证明可靠”或“所有图像都无关联”。

下一项有价值的验证应把 brightness-only 与 brightness+sensitivity 放到独立图像/场景的预测比较中，并预先固定扰动和边界处理规则。
这属于后续研究，不是本次 Experiment 03 已完成的证据，也不需要为提交本次探索性结果立即补做。

## 文件与图注

- `Experiment03_results.png` / `.pdf`：A 为逐图参考 PSNR；B 为主要设置均值与图像 bootstrap CI；C 为全部 15 图的调整后 r 与三个 seed 的 SD。C 中误差条不是置信区间。
- `primary_per_image.csv`：主要设置的逐图数值与质量指标。
- `primary_heterogeneity.csv`：正负计数、均值、范围、seed 变异和留一图诊断。
- `clipping_by_sigma.csv`：截断、实际扰动 RMS、子集保留比例。
- `all_pixel_robustness.csv`：全部像素的分箱/σ 检查。
- `analysis_checks.json`：输入文件哈希和校验摘要。
- `analyze_experiment03.py`：从原始上传输出重建派生统计与图表的脚本。

本报告所有测量值来自本次用户上传的实验输出或对它们的明确计算。未使用外部论文数字替代本次结果。
