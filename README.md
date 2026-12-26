# Bridge · 中药处方 Top‑5 推荐

面向「中药处方推荐算法竞赛 2026」的推荐模型。针对每组症状，为 805 个候选药材编号打分并取前五。模型结合共现图与集合神经网络，按分布偏移程度调整笔画先验和大模型语义权重。

| 指标 | Bridge 主版 |
| --- | ---: |
| 平台宏平均 F1@5（参赛者记录） | **0.19656652551551534** |
| 本地连续四折 F1@5 | **0.23613078552300457** |
| 测试集输出 | 6,753 条记录，每条 5 个不同编号 |

对应提交文件的 SHA‑256 为 `6af3396f1430b5bbaab45375547e1262f5e85b7e2becf0aa58a1dafa2440a4c8`。本地开发指标和平台指标来自不同数据。前者用于比较模型，后者来自平台评分。

## 方法

1. 岭回归、EASE 药材共现图与集合神经网络预测每味药的预期命中收益。给定真实处方长度 K，每多命中一味对 F1@5 的贡献为 2/(5+K)。模型在训练阶段按这个收益加权。
2. 从训练标签的局部频率峰值估计笔画区间。根据训练与待预测批次的无标签症状估计偏移概率 g，降低高偏移记录对校正先验的影响。
3. 读取冻结的 DeepSeek 与千问标注。在训练支持度低时加入稀有组合补分，在偏移概率高且用语偏向现代文本时加强现代语义分。语义分可影响全部 805 个候选项。
4. 将校正分和原模型分按 1−g 与 g 混合，加入两项语义分，按得分排序后取前五。同一症状集合得到相同的排名。

[模型与实验细节](docs/method.md) · [四折结果](docs/validation.json) · [分布扰动结果](docs/stress.json)

## 复现

### 1. 准备环境

在 Windows 下运行。原版笔画顺序依赖 Windows 的 `zh-CN_stroke` 排序键。单环境可用 Python 3.12 安装依赖。

~~~powershell
python -m pip install -r requirements.txt
~~~

本项目的原始复现环境为 Python 3.13.5、NumPy 2.1.3、SciPy 1.15.3，神经网络在独立的 Python 3.9.23 环境中运行，使用 NumPy 2.0.2 与 PyTorch 2.7.1+cu126。已有两个环境时，用 `--torch-python` 指定神经网络环境的解释器。PyTorch 检测到可用的 CUDA 时使用 GPU，否则使用 CPU。不同硬件、Windows 排序实现或数值库可能使临界候选的顺序发生变化。

### 2. 准备官方数据与语义特征

- 从课程方获得官方包并解压。`--data-dir` 指向包含 `data/`、`features/`、`data.py`、`metrics.py` 和 `SHA256SUMS.txt` 的目录。程序按官方文件摘要核验数据和评测代码。
- 将本地冻结的 `llm_features.json`、`vocabulary.json` 和 `topics.json` 放入 `local/semantic/`，或者用 `--semantic-dir` 指向存有这三个文件的目录。[语义特征摘要](docs/semantic-assets.sha256)
- 本地交付目录已备齐冻结特征和原始提交。从原实验包恢复时，将 bridge_source.zip 中 bridge_model 下的 llm_features.json，以及 bridge_model/bridge 下的 vocabulary.json 和 topics.json 一并复制到 local/semantic/。装好依赖后，训练与推理无需联网和 API 密钥。

原实验以官方词表和无标签症状的聚合共现组作为语言标注输入，使用了大模型已有的语言知识。模型使用整批无标签测试症状估计分布，监督训练仅使用官方训练处方。实验适用于课程推荐评测。

### 3. 运行

PowerShell 中将路径替换为官方项目的实际位置。

~~~powershell
$courseData = 'D:\path\to\Herb_Recommendation_2026'

# 用全部训练标签生成比赛提交
python -B run_bridge.py --data-dir $courseData --test-only

# 四折验证、全量训练与分布扰动实验
python -B run_bridge.py --data-dir $courseData --stress

# 按官方规则检查本地参考文件，随后对照主版摘要
python -B run_bridge.py --data-dir $courseData --check local/submission_bridge.csv
~~~

默认不加模式参数时执行四折验证和全量训练。复跑会更新同一输出目录的同名结果，使用 `--output-dir` 可保存另一份独立结果。两种提交文件中，**`outputs/bridge/submission_bridge.csv` 对应本项目主版**。`submission_focus.csv` 是用于对照的保守版。以原环境复跑时，参考摘要可用于判断是否逐字节复现。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| `run_bridge.py` | 统一入口、环境配置、输入检查与摘要核对 |
| `bridge_model/network.py` | 集合神经网络及多种子融合 |
| `bridge_model/collaborative.py`、`mix.py` | 共现图、岭回归、近邻核和基础模型融合 |
| `bridge_model/bands.py`、`domain_gate.py`、`style.py` | 笔画先验、偏移估计与标签风格校正 |
| `bridge_model/bridge/` | 分布加权校正、语义重排、验证及导出 |
| `docs/` | 实验配置、汇总指标与复现摘要 |
| `local/`、`outputs/` | 本地特征、参考提交和生成结果，已由 Git 忽略 |

## 许可与致谢

原创代码及本仓库文档采用 [MIT License](LICENSE)。任务、官方输入、名称向量和评测程序由课程组提供，适用各自的使用条件。汇总评测结果随源码保留。参考 CSV 和冻结语义特征保存在 Git 忽略的本地目录。课程原始资料与逐条预测请按课程规则管理。
