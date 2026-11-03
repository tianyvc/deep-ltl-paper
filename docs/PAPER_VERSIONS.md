# IEEE Systems Journal 与 PAKDD 两版论文修改说明

更新日期：2026-10-30。本文件已按本轮图文恢复、引文恢复及排版复查重写，替代上一版“6/10页、18篇引用”的说明。内容基准始终是作者确认的 [HiLTL-final 长稿](../overleaf/HiLTL-final/LTL/manuscript.tex)。长稿、原始图片和原始参考文献没有修改；本轮没有修改训练代码、编造数据、重跑性能实验、提交 Git 或推送。

## 1. 当前交付

|版本|LaTeX入口|PDF|页数，含参考文献|图/表/算法|实际引用|
|---|---|---|---:|---|---:|
|IEEE Systems Journal|[IEEE源文件](../overleaf/HiLTL-ISJ/manuscript.tex)|[IEEE PDF](../overleaf/HiLTL-ISJ/manuscript.pdf)|**6 / 目标8**|4组图、4张表、1个算法|**34**|
|PAKDD 2027 Research Track|[PAKDD源文件](../overleaf/HiLTL-PAKDD/manuscript.tex)|[PAKDD PDF](../overleaf/HiLTL-PAKDD/manuscript.pdf)|**12 / 上限12**|4组图、4张表、1个算法|**34**|

两版均为独立目录，含 `manuscript.tex`、三份矢量图源码 `architecture.tex` / `semantics_gate.tex` / `performance.tex`、`ref.bib`、原始轨迹图和成品PDF；PAKDD另含官方 `llncs.cls` 与 `splncs04.bst`。

可直接导入Overleaf的完整源文件包，由构建脚本生成在忽略的输出目录：

- [IEEE源文件ZIP](../experiments/venue-versions-20261030/exports/HiLTL-ISJ-source.zip)
- [PAKDD源文件ZIP](../experiments/venue-versions-20261030/exports/HiLTL-PAKDD-source.zip)

## 2. 本轮针对四项反馈的处理

### 2.1 图片与信息密度

IEEE从2组图、PAKDD从1组图，恢复为两版各4组复合图。方法图压缩重复框架，同时补回语义分类、不同消息传递深度、门控曲线与配置性能图。两幅原始轨迹PNG的全部8个子图均恢复，文件哈希与长稿一致。增加图片并未以删掉实验表或负面结果为代价。

|新图|承接长稿内容|处理与理由|
|---|---|---|
|Figure 1：整体架构|原 `figure6_architecture.pdf` 与 `figure2_fusion.pdf` 的方法信息|重新绘制紧凑矢量布局，呈现环境/逻辑上下文、SE-GNN、序列、可选历史、TD/MC双头、固定融合及独立actor；不把critic输出误画成actor的唯一输入|
|Figure 2：语义结构与门控双panel|原自动机示意、语义编码示意和 `figure4_fusion_weight.png` 的门控信息|左图是部分结构示例，明确progress、remaining、epsilon、距离、4D/6D特征和1/2/3-hop；右图直接由既有公式绘制，不是新增测量；修正旧图约0.1/0.9的端点注释与γ/κ混用|
|Figure 3：配置性能|原 `figure5_performance.png` 左panel与长稿主表|以相同聚合增益重新绘制矢量柱图，并补齐原左panel未显示的 `full_no_options` −0.4% 负结果；7个值逐一核对，不重新估计SR|
|Figure 4：循环与驻留行为|原 `zoneenv_gFblue_yellow.png.png`、`zoneenv_FGgreen.png.png`|直接嵌入原文件，保留全部8个子图、路径、区域颜色与排列；位置前移到对应实验段落附近|

并未把所有文件机械塞回论文。旧示意中的skip/backward四分类、状态接受暗示、dense/sparse标识与现有公式存在差异，因此保留科学信息并按长稿定义重绘。原 `figure1_se_gnn.png`、`figure3_ldba_transitions.png` 本来就没有被长稿正文调用，且旧分类不应再充当当前分类定义。

原性能图右panel的 +1.2/+2.9/+4.3% 与主表 +6.4% 没有可追溯的同口径聚合关系，因此本轮恢复的是可与主表逐项核对的聚合panel。原门控右panel的示意价值曲线也不作为实测结果恢复。没有根据这些图补造逐任务SR、误差条或新批次说明。

### 2.2 浮动体与分页

上一版IEEE将多张小表都做成跨栏表，又在参考文献前使用 `\clearpage`，使尚未排出的浮动体被集中清空，出现零散图表页。这一做法已取消。

本轮将配置与结果合并为单栏表；跨环境表、任务指标表和消融表也采用能正常容纳的单栏布局。任务指标的重复平均列由主表承载，两版都不丢数字。架构、结构与门控、轨迹采用需要的宽图；性能图随实验表就近浮动。图表顺序随论证展开，不再存在IEEE末尾独立堆积的图表页。

PAKDD保持LNCS默认文字区、字号与正文行距，使用标准 `\raggedbottom` 避免齐底排版把段间和公式周围的可伸缩间距过度拉大；两张小指标表允许在正文位置排入，讨论小节前用 `\FloatBarrier` 排完对应结果表，避免表格打断讨论段落。没有修改类文件、页边距、正文基线、全局浮动阈值，或用负间距压页。IEEE表格采用常规表内字号和列间距，文献标题前用 `\Needspace` 保留标题和首几条文献的空间，避免孤立的一条文献留在上一页；没有整体缩放正文或把表缩成不可读的小图。

两版所有页面均已导出预览并检查，方法图中的标签重叠和长词断行也已调整。图表在PDF中的页码由 [layout-review.json](../results/submission/venue-versions-20261030/layout-review.json) 记录；缩略图仅用于总览，检查也包含单页大图。

### 2.3 贡献、理论叙述与结论

引言重新交代问题、两个设计动机和三项贡献，保留SE-GNN与Long–Short Term Fusion命名。相关工作单独成节，分别说明逻辑条件RL、图表示、时间抽象与形式保证，避免方法突然出现。论证按“问题与结构距离 → 语义编码 → 双头与融合 → 监督及训练 → 实验 → 讨论和结论”展开。

正文删除了“恢复长稿图片”等改稿过程用语，也不再用当前代码生成4/8/5状态的审计信息打断实验叙述。原实验的5/12/18状态仍保留，附转换与简化依赖说明；代码产物差异仍见仓库的 [方法与实现](METHOD_AND_IMPLEMENTATION.md)，没有反向改写论文方法。

IEEE补充说明两头都保留环境状态的原因，以及图汇总、当前节点、历史和监督的不同作用。PAKDD在页限内保留完整定义，合并重复讨论和算法相邻步骤；没有添加未经证明的收敛定理、保证或新贡献。

### 2.4 参考文献

两版均从18篇恢复至 **34篇实际引用**，没有用 `\nocite{*}` 凑数量。恢复的16篇为：Bozkurt、Hahn、Toro Icarte的LTL教学、Gaon的非Markov奖励、Kipf、Hamilton、Gilmer、Morris、Sato、Dwivedi、Ying、Rampášek、Nachum、Vezhnevets、Hasanbeig、Katz。每组引用均有对应的方法定位和限定，避免只保留模型名字而缺少上下文。

仍未引用长稿bib中的6条：`brandstetter2022message`（PDE求解）、`li2019graph`（图匹配）、`murphy2018machine`（通用教材）、`pong2022offline`（离线元RL）、`wang2023graph`（图混合专家）、`glanois2024survey`（可解释RL综述）。这些不是当前编码器、监督或实验的直接依据，恢复它们会重新引入缺少展开的外围主题。保留34条是按论证相关性取舍，不是为满足页限删掉直接相关工作。

IEEE的34条BibTeX条目与长稿逐字一致。PAKDD保留相同作者、题名、年份、出版物、卷页与DOI，仅对已有正式出版信息的条目省略可选URL，避免官方样式把同一DOI打印两次和大量冗长网页路径。预印本和DeepLTL保留直接链接；长稿仍保存全部来源URL。脚本逐条检查，除这一明示的URL省略规则外不允许元数据变化。

重新联网核查34条引文的存在与题名：16条由Crossref出版元数据匹配，16条在所引来源页面找到题名；MIT Press教材页面和DeepLTL的OpenReview/API返回403，未把访问失败称为核验通过。这两条的ISBN或稳定标识、作者与出处均保留，需人工打开来源复核。记录见 [reference-checks.json](../results/submission/venue-versions-20261030/reference-checks.json)。该检查不等于逐篇验证其对每一句论断的支持，更不等于实验复现。

## 3. 长稿与两版的逐项位置对照

下表行号指当前 `manuscript.tex`，可直接点击定位；修改后应同时按label核查。三份图源码位于各版本同目录。

|长稿位置|IEEE当前位置|PAKDD当前位置|本轮处理|
|---|---|---|---|
|65–80：引言与动机|[L36](../overleaf/HiLTL-ISJ/manuscript.tex#L36)|[L39](../overleaf/HiLTL-PAKDD/manuscript.tex#L39)|恢复两个动机和三项贡献，明确SE-GNN与Long–Short Term Fusion|
|81–95：相关工作|[L44](../overleaf/HiLTL-ISJ/manuscript.tex#L44)|[L47](../overleaf/HiLTL-PAKDD/manuscript.tex#L47)|单独成节，恢复逻辑RL、图表示、时间抽象/保证三条脉络及16篇引用|
|97–102、154–160：架构与融合图|[L59](../overleaf/HiLTL-ISJ/manuscript.tex#L59)|[L62](../overleaf/HiLTL-PAKDD/manuscript.tex#L62)|Figure 1；紧凑矢量架构，图源architecture.tex|
|104–137：问题、接受与距离|[L63](../overleaf/HiLTL-ISJ/manuscript.tex#L63)|[L66](../overleaf/HiLTL-PAKDD/manuscript.tex#L66)|保留概率目标、回报代理、转移接受、不可达状态与归一化|
|177–249：语义编码与MSGNN|[L89](../overleaf/HiLTL-ISJ/manuscript.tex#L89)|[L92](../overleaf/HiLTL-PAKDD/manuscript.tex#L92)|完整保留4D/6D、guard、注意力、残差归一化与多层池化|
|162–175、436–441：结构/门控图|[L139](../overleaf/HiLTL-ISJ/manuscript.tex#L139)|[L142](../overleaf/HiLTL-PAKDD/manuscript.tex#L142)|Figure 2；语义图与解析门控合并，图源semantics_gate.tex|
|139–152、251–260、281–291：双头与融合|[L143](../overleaf/HiLTL-ISJ/manuscript.tex#L143)|[L146](../overleaf/HiLTL-PAKDD/manuscript.tex#L146)|环境状态、图/节点、历史、固定β与端点均保留|
|553–670：算法及监督细节|[L167](../overleaf/HiLTL-ISJ/manuscript.tex#L167)|[L168](../overleaf/HiLTL-PAKDD/manuscript.tex#L168)|保留TD/MC边界、辅助损失、PPO与历史；重复附录算法合并|
|298–332：协议与任务|[L215](../overleaf/HiLTL-ISJ/manuscript.tex#L215)|[L215](../overleaf/HiLTL-PAKDD/manuscript.tex#L215)|保留全部超参数、三任务公式、原状态数与指标；移除代码审计插叙|
|262–279、459–476：配置/总表|[L236](../overleaf/HiLTL-ISJ/manuscript.tex#L236)|[L236](../overleaf/HiLTL-PAKDD/manuscript.tex#L236)|Table 1/I；合并开关和结果，7配置及2外部参考全保留，单栏排版|
|350–434：整体比较|[L255](../overleaf/HiLTL-ISJ/manuscript.tex#L255)|[L254](../overleaf/HiLTL-PAKDD/manuscript.tex#L254)|保留+6.4%、奖励/步数权衡、负结果及外部历史比较限定|
|390–395：性能图|[L265](../overleaf/HiLTL-ISJ/manuscript.tex#L265)|[L264](../overleaf/HiLTL-PAKDD/manuscript.tex#L264)|Figure 3；聚合panel矢量重绘，新增显示原主表−0.4%负结果|
|403–416：跨环境表|[L273](../overleaf/HiLTL-ISJ/manuscript.tex#L273)|[L272](../overleaf/HiLTL-PAKDD/manuscript.tex#L272)|Table 2/II；5行全部数据与平均值保持，单栏排版|
|352–361、418–420：轨迹|[L287](../overleaf/HiLTL-ISJ/manuscript.tex#L287)|[L284](../overleaf/HiLTL-PAKDD/manuscript.tex#L284)|Figure 4；恢复两幅原PNG全部8个子图，图文就近组织|
|485–498：任务步数与奖励|[L307](../overleaf/HiLTL-ISJ/manuscript.tex#L307)|[L304](../overleaf/HiLTL-PAKDD/manuscript.tex#L304)|Table 3/III；两版仅去掉主表已有的平均列，全部独立数值仍在|
|505–521：组件消融|[L322](../overleaf/HiLTL-ISJ/manuscript.tex#L322)|[L318](../overleaf/HiLTL-PAKDD/manuscript.tex#L318)|Table 4/IV；完整保留φ3的4行数值及pp单位|
|525–530、673–692：结论与未来方向|[L336](../overleaf/HiLTL-ISJ/manuscript.tex#L336)|[L333](../overleaf/HiLTL-PAKDD/manuscript.tex#L333)|讨论设计作用、组件边界和证据覆盖；未来工作合并，不新增结果|
|525–530：结论|[L343](../overleaf/HiLTL-ISJ/manuscript.tex#L343)|[L340](../overleaf/HiLTL-PAKDD/manuscript.tex#L340)|保留三项设计、+6.4%、跨环境、消融、多层池化的条件性|
|719–721、ref.bib：文献|[L349](../overleaf/HiLTL-ISJ/manuscript.tex#L349)|[L344](../overleaf/HiLTL-PAKDD/manuscript.tex#L344)|两版34篇实际引用；IEEE原条目，PAKDD只省略可选URL|

## 4. 保持不变的内容合同

1. **问题目标与训练代理分开。** LTL满足概率仍是任务目标，critic仍预测继承奖励的折扣回报；MC输出不是校准概率。
2. **接受仍定义在转移上。** `Q_F`只是接受转移目标集合，节点角色不替换Büchi接受。
3. **距离、不可达和分类完整。** 包含epsilon边的有向最短hop、`D≥1`、空集最大值约定、不可达`p=0`、epsilon-first、progress/remaining/epsilon及零skip槽均保留。
4. **图表示一致。** 节点4维、结构边6维、guard另编码；三层GATv2、每层64维、4头、残差与LayerNorm、attention pooling保留。MSGNN开关特指多层池化，不代表是否有基础语义图。
5. **两头输入一致。** 短头：环境、图汇总、当前节点；长头：环境、proximity、当前节点与可选历史。历史保留重复、随真实交互推进、回合结束重置。
6. **门控一致。** `β=σ(3(p−0.5))`，端点约0.1824/0.8176，不是可学习MLP，不假定进展单调。κ与奖励折扣γ区分。
7. **监督和训练一致。** collection-time固定一步TD；完整回合折扣MC；保留负奖励，不给未完成回合填0；回合可跨策略更新。辅助权重1和0.3；actor优势裁剪`[-1,1]`与PPO比率裁剪分开。
8. **实验协议和证据强度一致。** PPO/Adam、100万步、batch64、学习率3e−4、ZoneEnv折扣0.998、原seed/episode说明保留。7配置、2外部历史参考、全部负结果保留。三个有限任务、跨环境均值、单任务消融和有限窗口示例分别解释。
9. **核心结论一致。** `hv_track`聚合最优、相对baseline +6.4%；多层池化并非普遍增益；外部历史参考不包装成同协议重跑的SOTA结论；不增加安全或无限满足保证。

构建脚本逐一比对总表9行、跨环境5行、任务指标3行、消融4行，共 **21行**；另外比对 **7行配置开关**、性能图 **7个增益**、BibTeX及原始轨迹哈希。任务表去掉的平均步数/奖励仍完整存在于主表。

## 5. 官方格式要求与验证

|官方来源|要求|当前状态|
|---|---|---|
|[ISJ作者须知](https://ieeesystemscouncil.org/publication/ieee-systems-journal/instructions-for-authors)|Regular最多12页，最终前8页免超页费；IEEE双栏10pt；摘要约150–250词，至少5关键词；单盲|`IEEEtran[journal,10pt]`，按用户更严格的≤8页目标为6页；175词，6关键词；真实作者按用户要求暂留占位|
|[PAKDD作者指南](https://pakdd2027.org/pages/calls/authors-kit)、[Research CFP](https://pakdd2027.org/pages/calls/research)|Research≤12页含文献/附录；LNCS/LNAI；摘要≤200词；双盲|官方LLNCS 2.25（2026-09-03），12页；174词；作者、机构与PDF元数据匿名|
|[Springer作者入口](https://link.springer.com/series/558/information-for-authors-and-editors)|默认122×193mm正文区；图注在下、表题在上；线图分辨率及字体要求|模板与图表题位置保持；三组示意/性能图为矢量；原轨迹PNG的制作分辨率仍需处理，见第7节|

官网页面与Springer说明PDF的快照、URL、哈希见 [official-requirements.json](../results/submission/venue-versions-20261030/official-requirements.json)，官方模板文件哈希见 [template-provenance.json](../results/submission/venue-versions-20261030/template-provenance.json)。IEEE“8页”不是官网的12页硬上限；本轮未以版式违规方式硬压页。

|实际检查|IEEE|PAKDD|
|---|---|---|
|pdflatex → bibtex → pdflatex → pdflatex|全通过|全通过|
|页数 / 实际引用|6 / 34|12 / 34|
|未定义ref/cite、重复label、未使用bib|均为0|均为0|
|Overfull、LaTeX/package/pdfTeX警告|无|无|
|字体|全嵌入，无Type 3|全嵌入，无Type 3|
|数值、开关、绘图数据|21行 + 7行 + 7值通过|21行 + 7行 + 7值通过|
|自包含ZIP独立编译|通过|通过|
|逐页人工预览|6页检查|12页检查|

机器记录：[IEEE构建](../results/submission/venue-versions-20261030/isj-build.json)、[PAKDD构建](../results/submission/venue-versions-20261030/pakdd-build.json)、[独立ZIP编译](../results/submission/venue-versions-20261030/standalone-exports.json)、[逐页布局](../results/submission/venue-versions-20261030/layout-review.json)、[最终检查](../results/submission/venue-versions-20261030/final-checks.json)。所有13个长稿文件哈希保持不变，清单见 [long-paper-manifest.json](../results/submission/venue-versions-20261030/long-paper-manifest.json)。

## 6. 编译与继续维护

全部项目命令实际运行在远端 conda **wty_LTL**，未安装或升级依赖。从仓库根目录运行：

```powershell
cf.exe run -- /home/dell/anaconda3/bin/conda run --no-capture-output -n wty_LTL python scripts/build_paper_versions.py
cf.exe run -- /home/dell/anaconda3/bin/conda run --no-capture-output -n wty_LTL python scripts/build_paper_versions.py --check-exports
cf.exe run -- /home/dell/anaconda3/bin/conda run --no-capture-output -n wty_LTL python scripts/build_paper_versions.py --review-layout
```

可用 `--venue ISJ` 或 `--venue PAKDD` 只编译一版。页面预览和构建中间文件在忽略的 `experiments/venue-versions-20261030/`，不会混入源目录。分别导入ZIP到两个Overleaf项目，以 `manuscript.tex` 为主文件、pdfLaTeX为编译器。PAKDD已经用满12页，后续任何新增都必须重新计页；IEEE填写真实作者后也必须重新编译。

## 7. 投稿水平判断及未闭环事项

**就内容组织、贡献表达和当前PDF版式而言，两版已形成可交由作者审定的投稿稿件；不能据此承诺已达到录用水平或所有投稿条件均已满足。** 长稿的核心方法、结果与结论已保留，上一版的过度删引和IEEE浮动体堆积已处理。以下是实际仍存在的限制。

- **IEEE范围及作者信息：** 真实作者按用户要求留占位，提交前必填。ISJ的[范围说明](https://ieeesystemscouncil.org/publication/ieee-systems-journal)排除缺少互联系统贡献的单一控制系统；当前单agent实验的契合度风险不能靠措辞消除。本次没有为匹配期刊虚构系统之系统或多agent实验。
- **PAKDD生成式AI政策：** 官网规定“may only be employed for grammatical error correction”，并要求披露。本次包含结构改写和图形重排，不能失实声明为仅语法修正。需由作者如实核对适用性；未联系主办方，也未声称已获政策许可。
- **轨迹图制作规格：** 本轮按用户要求在PAKDD也恢复原始PNG，便于完整审阅行为证据。其源像素不变，实际印刷dpi见布局记录；约IEEE260 dpi、PAKDD386 dpi，仍低于Springer线图800 dpi门槛。需要从原始绘图源真实导出高分辨率或矢量文件。不能通过插值、换扩展名或自动描摹声称问题已解决，也不能说当前全部图片已满足制作规格。
- **历史实验口径：** 原seed角色、500 episodes的任务分配、Avg Steps/Reward分母和checkpoint/HOA来源沿用长稿，未自行编造解释。性能图只恢复可核对的聚合数据，不代表原图右panel批次关系已查清。当前代码的可运行检查不等于重新复现99.3% SR。
- **证据覆盖：** 未提供新误差条、显著性检验、大自动机实验或同协议外部baseline复测；文中因此保留描述性结论。若目标审稿人要求这些，必须用真实实验补足，不能由压缩稿代替。

两版是择一投稿的备选。PAKDD当前截止为2026-11-20 23:59 AoE，即北京时间2026-11-21 19:59；提交前再核对官网和系统。其他候选及长稿审查见 [投稿指南](SUBMISSION_GUIDE.md)。
