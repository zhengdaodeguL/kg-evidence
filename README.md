# 不完整知识图谱上的多跳问答与选择性拒答

给出一份有证据的名单，能否判断名单还缺人？本项目使用 MetaQA 的二跳、三跳英文电影问答，比较非空即答、按候选数量筛选和结合路径信息筛选。命令行返回关系、实体证据链和拒答决定。仅依赖 Python 3.10+ 标准库，实测环境为 Debian 13 / Python 3.13.5 与 Windows / Python 3.13.3。

## 运行

在项目根目录运行。首次下载需要访问 Hugging Face。Linux 上若没有 python 命令，可改用 python3。

~~~powershell
$ErrorActionPreference = 'Stop'
python fetch.py
python qa.py ask --hops 2 'which person directed the movies starred by [John Krasinski]'
python qa.py ask --hops 2 --drop 10 'which person directed the movies starred by [John Krasinski]'
python qa.py ask --hops 3 --drop 10 'who are the directors of films whose writers also wrote [People Like Us]'
python experiment.py
python qa.py report
~~~

默认种子为 17。第一题在原图上能查到 5 位导演。删边后剩下 3 位，估计完整性为 0.482，低于开发阈值 0.778，系统拒答。加上 --all 可以直接查看未筛选结果。第三题可沿编剧 Roberto Orci 查到 Marc Webb 与 Michael Bay。关系前的 ^ 代表逆向查找。程序默认原图有结果就回答，存在删边时才使用校准筛选。

问句须符合 MetaQA vanilla 模板，主题实体放在方括号内，跳数由使用者指定。可以在 data/2_test.txt 与 data/3_test.txt 中选取制表符前的问句。未知模板或无路径时返回拒答。

## 实验设计

- fetch.py 下载[数据镜像](https://huggingface.co/datasets/camazlucas/MetaQA/tree/f83854092893610686ab19f2038c039afa9bc643)并按 sha256.json 核验 7 个文件。原始数据不随仓库分发。[作者说明及使用条款](https://github.com/yuyuz/MetaQA)介绍了英文模板和划分。
- engine.py 将实体换成占位符，对每种模板取原文件中前 1、2 或 5 个训练问答，在完整图上枚举 21 种二跳或 15 种三跳关系序列。以平均集合 F1 最大的序列为规则，同分按候选顺序取第一条。仅在第二步排除原实体，以免把电影与同名人物混为一谈。
- 5 样本规则冻结后，以种子 17、43、97 对去重三元组做确定性散列删边，正反向同时移除。不同删除比例共享同一种子的嵌套掩码，保留完整图的标准答案。0% 仅计算一次。各跳数、删边率及种子分别在同一受损图上校准。开发集奇数行（从 1 数）估计非空答案的完整概率，偶数行设定阈值。测试答案仅用于评分。
- 校准从全体非空样本逐级细分，依次加入答案数区间、末关系、是否出现中断的分支、有无多条路径到达相同答案、首关系。每一级用 20 个等效样本向父组平滑，根层先验为 0.5。size 只用第一项，full 使用全部。按分数和问题散列组成的二元组从高到低排序，阈值取开发集偶数行非空记录排序后的中位边界。散列由模板、换行和主题实体的 UTF-8 字节计算 SHA-256，仅用于确定性打破平分。
- experiment.py 重建 results 下的所有 CSV。shots.csv 为完整图样本量对照。metrics.csv 为开发阈值的实际表现，threshold 与 cutoff_hash 共同确定分界。curve.csv 为离线等预算比较，每组仅保留非空题中排在前 fraction% 的问题，向下取整。rows2.csv 和 rows3.csv 是 10% 删边、种子 17 的逐题诊断，按原文件行号对应，本地生成。qa.py report 读取随仓库提供的 metrics.csv。

## 结果与适用范围

删边 10%，三次独立掩码的指标取算术平均。覆盖率为已答数除以总题数，条件 EM 为已答题中集合完全匹配的比例，总体 EM 将拒答计为未答对。F1 按题求均值。Brier 误差在所有非空题上计算，越低越好。

| 跳数 | 策略 | 覆盖率 | 条件 EM | 总体 EM |
|---|---|---:|---:|---:|
| 2 | 非空即答 | 89.28% | 67.91% | 60.63% |
| 2 | 数量校准 | 44.97% | 85.82% | 38.60% |
| 2 | 路径校准 | 45.15% | 89.17% | 40.26% |
| 3 | 非空即答 | 90.27% | 42.05% | 37.96% |
| 3 | 数量校准 | 44.50% | 65.72% | 29.25% |
| 3 | 路径校准 | 44.69% | 68.80% | 30.75% |

测试集二跳 14,872 题、三跳 14,274 题，去实体化模板全部见于训练集。在排查同名实体过滤错误后，5 样本规则可在完整图上复现全部测试答案。该对照是对模板执行的回查。实验仅考察已知模板、已标出实体和指定跳数下随机缺失事实的影响，无法据此推断自由语言理解、开放域问答或生成模型的幻觉率。恢复完整图不等同于恢复现实中所有电影事实。

## 数据引用

Zhang Y, Dai H, Kozareva Z, et al. [Variational Reasoning for Question Answering With Knowledge Graph](https://doi.org/10.1609/aaai.v32i1.12057). AAAI, 2018.
