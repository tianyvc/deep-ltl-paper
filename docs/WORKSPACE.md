# 工作区维护与恢复

## 1. 目录职责

论文只以 `overleaf/HiLTL-final/` 为基准；`overleaf/HiLTL-ISJ/` 和 `overleaf/HiLTL-PAKDD/` 是由它派生的目标适配稿，修改对照见 [PAPER_VERSIONS.md](PAPER_VERSIONS.md)。`src/`、`configurations/`、`scripts/`、`tests/` 为维护主线；`eval_datasets/`、`results/reference/` 为原始资源。`results/validation/` 存紧凑运行证据，`results/submission/` 存终稿哈希、编译结果、投稿官网快照和文献核查证据。

项目文档维护方法、验证、投稿指南、论文版本对照和本说明；README负责入口和使用，排查不再新增长期MD。AGENTS.md与第三方README/许可证为必要元信息。新实验放忽略的 `experiments/<唯一名称>/`，保留配置、seed、checkpoint哈希、逐回合和失败记录；精选紧凑证据再进入results，不提交权重、缓存或成套编译中间文件。论文适配稿的成品PDF随源码保留，编译中间文件及可重建ZIP导出放experiments。

## 2. 阶段 0 恢复与清理

2026-12-06 从 Git 对象及 2026-11-08 投稿导出包恢复缺失文件和当前终稿。修复后的远端 `wty_LTL` 通过合同测试、三环境微型训练及评估。恢复来源、哈希、环境检查和运行证据见 [阶段 0 记录](../results/validation/stage0-20261206/README.md)。

随后清理了旧投稿修订目录、重复源码 ZIP、历史 checkpoint、临时构建产物和两个同级 archive。历史报告中的原始路径仅用于追溯。自动机 jar、定制环境 mesh/XML/纹理、评估数据、参考 CSV、论文源文件和紧凑验证证据保留在当前仓库中。此前的归档范围和 manifest 哈希见 [archive.json](../results/validation/archive.json)。

## 3. 发布与认证

构建、检查、Git提交在远端 `wty_LTL`；推送通过本地Windows Git和既有Credential Manager：远端生成提交bundle，本地临时bare仓库导入并正常推送main，再核对GitHub SHA。禁止force覆盖他人提交。

服务器仅保留无凭证的 `https://github.com/tianyvc/deep-ltl-paper.git` URL，不新增token、credential helper或凭证文件，不复制本地凭证到服务器。发布完成后移除临时发布仓库与bundle，服务器origin/main按已确认GitHub SHA同步。

公开实名仓库与双盲稿分别处理：PAKDD审稿稿及附件避免实名GitHub URL和作者标识，需要代码时另准备匿名材料。公开仓库不自动成为双盲合规附件。
