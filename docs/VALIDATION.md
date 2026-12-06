# 验证与证据边界

## 2026-12-06 阶段 2 与阶段 3

阶段 2 的课程、模型合同、任务映射、DeepLTL 兼容和协议检查均在远端 `wty_LTL` 通过。19 项模型合同覆盖环境输入梯度、actor advantage 裁剪、v1 权重迁移和历史重放梯度。Rabinizer 审计保存了原始 HOA 的哈希和各处理阶段的状态数。[合同结果](../results/validation/stage2-20261206/contracts.json) · [自动机审计](../results/validation/stage2-20261206/automaton-audit.json)

阶段 3 采用固定种子和评估公式。下表以成功回合数展示探索性结果。每个训练 seed 是一个实验单位。

|训练预算与范围|baseline|hv_track|
|---|---:|---:|
|ZoneEnv，32,768 步，3 seeds|0/90|0/90|
|ZoneEnv，256 步，3 seeds|0/27|0/27|
|LetterEnv，256 步，3 seeds|20/27|18/27|
|FlatWorld，256 步，3 seeds|6/27|1/27|

256 步全配置矩阵完成三环境共 18 组，补充种子完成 12 组。2048 步试验完成 25/30 组，五组 LetterEnv HV 运行触发硬时限。逐组摘要包含实际训练步数、回合数、回报、违例和 checkpoint 哈希。原始命令、日志和逐回合记录位于各组 `experiments/stage3-20261206-*/`。三组完整试验使用补充 v1 兼容处理之前的 v2 源码，试验文件哈希与实现补丁分别保存在各组 `plan.json` 和 `experiments/stage2-20261206/implementation.patch`。[阶段 3 汇总](../results/validation/stage3-20261206/summary.json)

按 README 的环境设定，以下命令可复跑 ZoneEnv 配对试验。请为新运行使用新的输出路径。

```bash
python scripts/run_light_validation.py --output experiments/zone-paired-retry \
  --envs PointLtl2-v0 --seeds 1 2 3 --devices cpu cpu cpu cpu cpu cpu \
  --steps 32768 --episodes 10 --train-seconds 1800 --eval-seconds 600
```

1,000,000 步、五个种子和每 seed 500 回合的论文规模实验仍待完成。短预算试验没有复现论文的 ZoneEnv 成功率。评估回合在三个公式间的历史分配仍待核实。

## 2026-10-29 历史验证

检查在 SSH 服务器 conda `wty_LTL` 执行，环境变量见 README。

## 1. 当前检查

|检查|结果|证据|
|---|---|---|
|`tests/test_curriculum_transition.py`|跨阶段结果隔离、合法统计与阈值推进通过|[test-0.log](../results/validation/current/test-0.log)|
|`tests/test_tlt_curriculum.py`|15项合同通过：奖励、MC、梯度、更新、缓存、严格加载等|[test-1.log](../results/validation/current/test-1.log)|
|`tests/test_paper_mapping.py`|三环境15任务转换、特征及六配置等通过|[mapping.json](../results/validation/current/mapping.json)|
|`scripts/verify_tlt_upstream.py`|固定上游构建器兼容检查通过|[upstream.json](../results/validation/current/upstream.json)|
|`tests/test_runtime.py`|9/9微型训练返回0，参数有限并成功保存|[runtime.json](../results/validation/current/runtime.json)|
|LaTeX/BibTeX四步编译|13页，40条引用，无悬空引用、重复label、Overfull|[paper-build.json](../results/submission/paper-build.json)|

执行命令与返回码见 [tests.json](../results/validation/current/tests.json)。runtime覆盖Zone baseline/hv_track各128步、FlatWorld六配置各32步、Letter hv_track32步，每组两次更新，不是论文性能实验。

作者PDF `TLT.pdf` 与重新编译PDF均13页，提取文本完全一致；不等于所有图片的PDF像素级比较。仅有两处 `h` → `ht` 浮动警告。终稿所有文件哈希见 [final-manifest.json](../results/submission/final-manifest.json)，本次未修改终稿。编译中间产物留在外部档案，避免重复PDF和日志进入终稿包。

## 2. 先导实验：保留负面结果

2026-10-25的12组短训、360个完整有限评估回合和90回合冻结actor搜索诊断，见 [report.json](../results/validation/pilot-20261025/report.json)。训练seed1/2/3，每任务每seed评估10回合；Zone/Letter、baseline/hv_track，每组目标32768步、360秒训练软上限。

|环境|seed|baseline步数|hv_track步数|baseline SR|hv_track SR|
|---|---:|---:|---:|---:|---:|
|Zone|1|32768|32768|3.33%|0.00%|
|Zone|2|32768|32768|3.33%|0.00%|
|Zone|3|32768|32768|10.00%|0.00%|
|Letter|1|32768|30720|56.67%|60.00%|
|Letter|2|32768|32768|76.67%|76.67%|
|Letter|3|32768|24576|73.33%|56.67%|

Zone等步数baseline 5/90、hv_track 0/90，没有正向提升信号；独立训练单位为3个seed，不能把90回合当90次训练。Letter两组预算不等，描述性平均68.89%和64.44%不能作为严格等预算差异；唯一等步数seed2均76.67%。早期模型不能验证或推翻历史成熟模型结果。

首轮Zone hv_track seed2在26624步触发课程统计异常。修复跨阶段污染后全部12组从头重跑；失败和修复前后证据见 [curriculum-regression.json](../results/validation/pilot-20261025/curriculum-regression.json)。没有删除失败seed或负面结果。

冻结actor、仅换搜索排序critic后，Zone hv_track各seed仍0/30；换回base搜索值没有修复该批模型，但不能证明critic完全无影响。正式长训前应找回成熟原模型与词表，先验证冻结基线，再进行固定预算和seed对照。

## 3. 文献与原始数据

40个引用key均有BibTeX条目并进入编译。上一轮逐条联网记录保留在 [reference-live.json](../results/submission/reference-live.json)、[reference-extra.json](../results/submission/reference-extra.json)：多数有出版社、会议录、Crossref或arXiv元数据；Baier书籍官网403、DeepLTL OpenReview为浏览器验证页，另有补充来源。HTTP 200不等于条目正确，也不等于文献支持正文的具体论断；本轮未把旧访问记录表述为重新逐篇核读。

`results/reference/finite/`、`infinite/` 的8份原始CSV逐字节保留，来源和哈希见 [provenance.json](../results/reference/provenance.json)。外部基线未在当前管线重跑，旧CSV、短测和终稿主表不得混为同一批实验。

程序执行、核心梯度、保存和编译正常，不代表终稿99.3%成功率或6.4%相对增益已复现。覆盖差异见[方法文档](METHOD_AND_IMPLEMENTATION.md)，投稿问题见[投稿指南](SUBMISSION_GUIDE.md)。历史JSON内路径和哈希保留原样，归档恢复见[工作区维护](WORKSPACE.md)。
