# Study2新增分析脚本

这些脚本对应2026-09-18至20日新增分析。统计模型保持工作区版本，迁移仅调整路径；拟合指标脚本提取数值计算部分，不含修改TEX的操作。原有主分析脚本未替换。

## 目录
- `../study2_1/additional_analyses/`：困难国家普遍程度及第二张回归表的拟合指标。
- `../study2_3/additional_analyses/`：四项资源困难×努力回报信念。
- `../study2_4/additional_analyses/`：再分配×收入的ZSM、困难结果，以及SI的斜率对应、proxy验证和解释检验。
- 本目录：公共函数、依赖版本及外部数据匹配快照。

## 数据和运行约定
使用Python 3.12，依赖见requirements.txt（记录此次环境版本，并非声明其他版本不可用）。原始WVS仍从`codes/datasets/WVSdataset`下读取，原始数据不会被修改。每个脚本自动定位codes并将当前工作目录切换到所在additional_analyses文件夹，输出写入该文件夹的`output/`，不再依赖Documents/Paper review 2。

`inputs/wvs6_external_coverage.csv`是此前建立的国家/调查年匹配快照，包括GDP和SWIID等宏观指标；脚本不会在线重新下载。`inputs/country_rates.csv`是已验证的四项困难国家发生率快照，供2.4使用，因此无须先完整重跑2.1。若更换样本或重建2.1发生率，须核验后显式更新此快照，不能自动混用版本。`prevalence_coefficients_reference.csv`供拟合指标脚本核对模型复现。

建议PowerShell先设`$env:OPENBLAS_NUM_THREADS='1'`及`$env:PYTHONIOENCODING='utf-8'`。从任意目录运行脚本的绝对路径即可；也可在codes下使用各节README的相对命令。常规运行会覆盖该脚本自己的output结果；需要比较不同版本时请先另存结果。

## 解释和范围
2.3计算脚本保留“努力回报信念”方向，正向困难交互表示其与ZSM的负关联减弱；当前TEX统一为PEI，对应交互系数精确反号，SE/p不变。没有为迁移重估或改变统计模型。

2.4的`slope_coupling_step3.py`是分析流程的“步骤3”，不是计算模型Study3。`protection_vulnerability_logit.py`导入线性脚本时会先重跑线性主分析和其稳健性，再运行logit；这是已有执行流程，不是重复误操作。

本次仅归档目前正文及配套SI采用的新增分析。此前未纳入稿件的增长、流动性等探索及论文部署脚本未混入这些分析入口。老Study2.1权重纠正仍是单独待办；这些新增分析正确处理逗号小数权重。
