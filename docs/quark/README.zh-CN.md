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
`1126_commit_src/patches/qda/`。这些路径是来源记录；本仓库中的源码与以下方法指导可独立进行 Git 管理。

## Quark 依赖与执行边界

报告使用 AMD Quark `580b305062f98c77beb1899f1ce828274c378d48` 加
`quark/0001-quark-w4a16-algorithm-fixes.patch` 和
`quark/0002-quark-w4a16-review3-fixes.patch` 构建的 wheel，版本为
`0.15+580b305062f`。报告 wheel 的 SHA256 为
`f5dc7fc7e86d0d0bfbd44a821d57348bbeef3644e98f75b6a1b933edb7115e4c`。
这些 Quark 改动属于另一个源码仓库，安装未打补丁的 Quark 不能复现报告环境。

该版本仅在 MoE recipe 的 steps 全部属于 `gptq`/`gptaq` 时自动启用 packed 专家。
包含 R1、AutoSmoothQuant、AWQ、Imatrix 的 recipe 与 RTN 使用逐专家路径。
旧 Quark 的 packed GPTQ 会跳过 routed experts 的 `importance_weighting`；相关限制已写入方法指导。

补丁包中的 `qda/0009-packed-rotation.patch` 是报告之后的续跑改动，依赖后续
`quark/0003` 修复。它不属于报告使用的八个 QDA 补丁，本次整理保持报告的执行版本。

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
