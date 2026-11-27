# Quark 集成与 1126b 补丁核对

1126b 测试报告使用的 QDA 改动已经包含在本仓库提交
`146b162bf96a92fbd70e556150a671e7b77aee56` 中，父提交为
`dc39a02bfd87bb2790e34001708d54ce9131e076`。该提交包含以下八个补丁的源码、测试和知识库改动。

| 补丁 | 改动 |
|---|---|
| `0001-qda-rocm-vllm-and-quark-backend.patch` | ROCm/vLLM 适配与 qda-quark 构建后端 |
| `0002-35b-native-quark-fixes.patch` | 35B 原生 Quark 链路、校验性能、构建元数据和相对导出路径修复 |
| `0003-no-mixed-precision.patch` | 禁止混合精度的准备、规划与搜索约束 |
| `0004-quark-provenance.patch` | Quark 构建来源核查 |
| `0005-build-receipt-quark.patch` | judge 受控 Quark 构建与构建收据 |
| `0006-review3-knowledge-baseline-guards.patch` | 知识库、scaling map 守卫、视觉 R1 映射与实际 bpw 定价 |
| `0007-provenance-no-handin.patch` | 没有 hand-in 时的 provenance 修复 |
| `0008-packed-experts.patch` | GPTQ/GPTAQ 的 packed MoE 专家求解与服务配置改写 |

整理时使用临时 Git index，从父提交依次应用 `0001–0008`，重建得到的 Git tree 为
`e2223e1cc6b9102c4dde29e1d5ba9520f8f6b067`，与报告提交的 tree 完全一致。
原始补丁文件名、SHA256 与核对结果保存在 [report-patches.json](report-patches.json)。
仓库中的源码已经应用这些补丁，使用本仓库时无需再次 `git apply`。

原始报告位于本工作区的 `1126_commit_src/run-1126b/REPORT.zh-CN.md`，补丁包位于
`1126_commit_src/patches/delete/qda/`（已归档，代码以本仓库为准）。这些路径是来源记录；本仓库中的源码与以下方法指导可独立进行 Git 管理。

## Quark 依赖与执行边界

1126b 报告使用 AMD Quark `580b305062f98c77beb1899f1ce828274c378d48` 加
`quark/0001-quark-w4a16-algorithm-fixes.patch` 和 `quark/0002-quark-w4a16-review3-fixes.patch`
构建的 wheel（版本 `0.15+580b305062f`，SHA256 `f5dc7fc7e86d0d0bfbd44a821d57348bbeef3644e98f75b6a1b933edb7115e4c`）。
当前 `main` 需要再加两个 Quark 补丁。Quark 源码在 `1126_commit_src/Quark` 的分支 `user/yuzho/qda`（`580b305062f` 上依次提交 quark/0001–0004），补丁文件和验证已归档到 `1126_commit_src/patches/delete/quark/`：

| Quark 补丁 | 内容 |
|---|---|
| `0003-quark-rotation-packed-experts.patch` | `QUARK_FUSED_MOE_ALGO=1` 时允许 `rotation` 位于 gptq/gptaq/qronos 之前；R1 通过等价 2D 视图旋转 packed 专家组和 router；GPTQ `importance_weighting` 对 packed 专家按各自 diag(H) 加权（此前静默保留 min/max） |
| `0004-quark-pr7047-vectorize-pack4.patch` | AMD-NeuralOpt/Quark PR #7047（QUARK-2047）：`Pack_4_bits.pack` 向量化，导出逐位不变，35B 导出 1714 s → 43 s |

PR #7003（QUARK-1288，fused-expert Hessian 批量化）已于 2026-11-24 合入上游（`8b4eb14ee54`），是
`580b305062f` 的祖先，源码改动已包含在基线中，无需单独打补丁。四个补丁叠加后，从 `1126_commit_src/Quark` 构建的 wheel 版本为 `0.15+b50a800be4c`（与开发副本 `0.15+41c6b5e388d` 源码 tree 相同，只有版本号不同）。安装未打补丁的 Quark 不能复现。

packed 专家的范围：MoE recipe 的 steps 只含 `gptq`/`gptaq`，或 `rotation` 后接其中之一时，自动启用 packed 专家
（`build.json`: `packed_experts`）。包含 AutoSmoothQuant、AWQ、Imatrix 的 recipe 与 RTN 使用逐专家路径。

## `main` 相对报告提交的改动

1126b 报告的执行版本是 `146b162`（qda/0001–0008）。`debb551` 增加方法选择指导。其后的三个提交增加：

- qda/0009：`rotation` + `gptq`/`gptaq` 走 packed 专家（需要 quark/0003）；知识库与测试同步。
- `provenance`：开启 build receipt 时，构建作业没有 `jobs/<id>/files` 快照；改为从作业的 `build_private`
  读取 judge 的 recipe 副本和发布的 `resolved.yaml`，否则 "steps 只含 Quark 方法" 一项检查不到。找不到 recipe 视为违规。
- `baselines`：AMD 发布版只下载权重、索引、config 与原模型同名的文件，不再取到仓库顶层的评测 json
  （如 `ppl_wikitext2.json`），拒绝理由反映真实的准入结果。
- TASK（Quark + build receipt）：说明受控构建的 checkpoint 留在 judge custody、`out` 目录在 agent shell 中看起来为空，
  以及 `out` 与校准路径的相对路径解析基准不同，建议写绝对路径。
- 知识库：`recipes.md` 改正相对路径说明；`stacking.md` 注明 rotation 本身不读数据但 `qda plan` 要求 calib；
  `capability.md` 补齐未使用的 Quark 功能（QAT/learned observer、剪层、brevitas 扩展）并修正 observer 说明；
  `cond-autosmoothquant.md` 记录 attention/GDN scaling group 在大批样本下的 Triton 启动失败；
  `method-selection.md`、`quark-bugs.md` 与本文的审计汇总改为 quark/0003 修复后的行为。

## 方法选择指导

新增的英文选择指导在
[method-selection.md](../../packages/qda-quark/src/qda_quark/wiki/method-selection.md)。
skill 入口、capability 和 selection 页面均已连接到它；后续生成 `quant-methods` skill 时会自动包含该文件。

[中文审计汇总](method-selection-audit.zh-CN.md) 记录每种方法的适用条件、作用、优点、缺点、对照方式和停止条件，
并区分独立 Imatrix 与 GPTQ-IW，以及尚未开放的 Quark 方法。
[验证记录](method-selection-validation.txt) 保存已有 wiki 测试与生成 skill 的校验结果：57 项通过，
100 个本地 Markdown 链接有效。此次文档补充没有重新运行量化搜索。

```{toctree}
:hidden:

method-selection-audit.zh-CN
```
