# 基于脑电的疑似癫痫发作区间筛查智能体设计和云端实践

这是一个基于公开头皮脑电数据的课程实践 Demo。输入一段连续的多导联脑电，系统给出疑似发作的起止时刻、待复核区间和对应的信号证据。演示时，可以从时间线点开某个候选，查看波形幅度、频谱变化和导联间关系，再回到原始记录核对。

系统实现候选筛选、局部信号测量、证据绑定和判定校验。Qwen3-8B 根据工具计算出的测量值和候选前后的脑电变化，判断区间是否疑似发作。

| 版本范围 | 数据规模 | 可查看材料 |
| --- | --- | --- |
| GitHub 公开演示版 | CHB-MIT 的 3 名受试者、6 段记录，每段 20 分钟，共 2 小时 | AMD AUP 上的运行结果、区间图、候选证据卡和可回放 Notebook。该版本关闭知识库检索。 |
| 五小时扩展实验 | 12 名受试者、15 段记录，每段 20 分钟，共 5 小时 | R9700 与 RTX 4090 D 的同批对照，包含固定规则基线及知识库开关实验。[逐段证据与复算说明](evidence/five-hour/) |

## 目录

- [演示视频](#demo-video)
- [陌生环境实跑验证](#environment-validation)
- [系统架构](#architecture)
- [仓库结构](#repository)
- [安装](#installation)
- [怎么跑](#usage)
- [怎么看输出](#outputs)
- [效果如何](#evaluation)
- [已知问题与排错](#limitations)
- [数据与模型](#sources)
- [参考文献](#references)
- [License](#license)

<a name="demo-video"></a>

## 演示视频

[下载 SSH 全流程演示 MP4](docs/eeg-agent-4090d-ssh-demo.mp4?raw=true)（2 分 56 秒，中文字幕）

在 RTX 4090 D 上通过 SSH 连接服务器，从克隆仓库、安装依赖和准备 Qwen3-8B，到对一段 20 分钟的公开脑电执行推理、查看预测和事件评分。演示复用了服务器上同版本的模型权重，片尾说明如何换成自己的 EDF。

<a name="environment-validation"></a>

## 陌生环境实跑验证

在新建 AMD AUP ROCm 环境中完成从克隆仓库到真实脑电预测和评分的流程。[运行记录、原始计时与输出](evidence/external-validation/)。

<a name="architecture"></a>

## 系统架构

![脑电疑似发作区间筛查系统架构](docs/architecture.svg)

图中的知识检索路径对应**知识库开启的扩展实验**。公开课程 Demo 逐条处理候选，模型根据证据卡判读。边界复核复用已保存的局部测量，离线评分器按规则合并事件区间。

1. **数据准备。** 准备脚本下载固定版本的公开记录并校验文件哈希，裁出预先指定的时间片段。样本清单保存裁剪偏移、采样率、通道名和文件哈希，便于将输出对回原始脑电。选样时参考公开标注，以覆盖含发作和背景片段。推理阶段的模型上下文包含信号测量及与当前候选有关的状态，参考区间在预测落盘后进入评分。
2. **信号处理与证据。** 信号工具去除重复或反向重复的双极导联，从连续记录计算基础特征，并生成覆盖全段的十秒摘要。固定规则用相对幅度与线长的变化提出最多四个种子候选，Agent 可以根据摘要再补选两个。局部复核最多向候选前后各扩展六十秒，记录时域幅度、频带功率、主频、谱熵以及导联间相关性。相关性记录包含导联是否共享电极，供复查时判断其解释范围。
3. **智能体与判定。** 每个阶段提供当前可以调用的工具。Agent 将候选标记为疑似、排除或待复核，并给出引用的证据编号及文字理由。程序约束区间边界与证据编号，通过数值持续性和多导联支持的工程门槛检查疑似判断。证据支持弱的判断可进入待复核队列。第二次边界复核只读取已经保存的局部测量，并保留初次判断和另一次调用记录。
4. **评测、展示与核验。** 评分脚本按时间起点对齐预测与参考标注，汇总检出、误报、漏检及区间重叠指标。图表、Notebook 和逐候选证据卡便于人工回看。完整性脚本检查扫描范围、证据编号、原始数据清单和运行轨迹之间的对应关系。

<a name="repository"></a>

## 仓库结构

```text
EEG-Agent/
├── README.md                # 项目说明与运行入口
├── docs/architecture.svg     # 可编辑架构图
├── evidence/                 # 五小时逐段证据与陌生环境运行记录
├── eeg_demo/
│   ├── paths.py              # 共用路径、上游依赖定位和 JSON 读写
│   ├── preparation/          # 数据与环境准备
│   │   ├── bootstrap.py
│   │   └── prepare_v2.py
│   ├── signals/              # 扫描脑电、筛选候选、生成局部证据
│   │   └── evidence_tools.py
│   ├── agent/                # 智能体调度、判定和边界复核
│   │   ├── run_v2.py
│   │   ├── local_qwen.py
│   │   ├── schema_utils.py
│   │   ├── support_policy.py
│   │   └── refine_v2.py
│   └── evaluation/           # 评分、可视化、回放和核验
│       ├── score_v2.py
│       ├── render_v2.py
│       ├── summarize_v2.py
│       ├── build_notebook.py
│       ├── export_v2.py
│       ├── check_v2.py
│       ├── verify_v2.py
│       └── verify_five_hour.py
├── requirements.txt
├── model_source.json
├── demo_v2.html / demo_v2.ipynb
└── results/
    ├── manifest_v2.json
    ├── source_snapshots/     # 与历史运行记录中的 SHA-256 对应的源码副本
    ├── fixed/                # 证据门槛开启时的第一轮结果
    └── final/                # 复用保存证据完成边界复核后的结果
```

在仓库根目录使用 `python -m` 运行对应模块。`results/source_snapshots/` 保存核验历史结果所需的原始源码字节。`results/fixed/` 和 `results/final/` 保存随仓库发布的六例演示。新推理应使用独立的输出目录，所以每次运行都能保留自己的配置、耗时与判断。数据下载后放在 `data/`，上游代码由准备脚本放在 `vendor/`。公开版默认按准备脚本中的六例清单运行。做更大规模的开发评测时，应先固定新的样本清单、公开标注的选取方式和裁剪偏移，再开始推理。

<a name="installation"></a>

## 安装

### 快速访问保存结果

打开 [演示 Notebook][notebook] 或 [六段结果与证据卡][original-results] 即可查看保存输出。若要在本地核验，准备 Git 和 Python。CPU 核验在 Windows 和 Python 3.11.4 上通过，直接运行仓库核验脚本即可。

### 准备 GPU 推理环境

在 Linux GPU 环境中准备 Git、Python 和能访问 GitHub 与 Hugging Face 的网络。已实测的两套环境为 AMD AUP R9700 的 PyTorch 2.9.1／ROCm 7.13，以及 RTX 4090 D 的 PyTorch 2.9.1／CUDA 12.8。选择与服务器驱动兼容的 PyTorch。`requirements.txt` 安装脑电处理、模型接口和绘图依赖，PyTorch 由 GPU 平台环境提供。五小时实验记录的框架峰值分配约为 17 GiB，可据此估算当前 BF16 实现的显存需求。准备磁盘空间保存模型快照、原始及裁剪数据和运行产物。

```bash
git clone https://github.com/vicissitude18/EEG-Agent.git
cd EEG-Agent
git rev-parse HEAD
python --version
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.hip, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
python -m eeg_demo.preparation.bootstrap
```

GPU 检查应打印设备名称。上游准备脚本完成时打印 `UPSTREAM_READY`。即使使用 ROCm，PyTorch 也通过 `torch.cuda` 接口报告可用的设备。准备脚本获取固定版本的上游代码，并把提交号写入 `sources.json`，便于核对工具接口和事件评分口径。

Qwen3-8B 的仓库名和 revision 记录在 `model_source.json`。可以直接指定本机已有的同版本快照绝对路径。首次下载可运行下面的命令。模型加载器读取本地目录，建议保留完整快照。

```bash
MODEL_PATH="$(python -c 'import json; from pathlib import Path; from huggingface_hub import snapshot_download; spec = json.loads(Path("model_source.json").read_text()); print(snapshot_download(repo_id=spec["model"], revision=spec["revision"]))')"
test -d "$MODEL_PATH" && printf '%s\n' "$MODEL_PATH"
```

<a name="usage"></a>

## 怎么跑

### 示例一 · 用 GPU 跑一段真实脑电

从仓库目录执行以下命令。准备脚本会下载、校验并裁剪六例演示输入。`--limit 1` 将本次模型推理限制在第一段二十分钟记录。预检用替身模型验证工具流程、缓存与证据编号约束，正式推理才加载 Qwen3-8B。时间预算包含多少下载和初始化工作，取决于这台服务器已有的缓存与依赖。

```bash
python -m eeg_demo.preparation.prepare_v2
python -m eeg_demo.evaluation.check_v2
RUN_NAME="first-eeg-$(date +%Y%m%d-%H%M%S)"
python -m eeg_demo.agent.run_v2 --guarded --limit 1 --model-path "$MODEL_PATH" --output "$RUN_NAME"
python -c 'import json, sys; from pathlib import Path; p = Path("results") / sys.argv[1]; rows = json.loads((p / "runs.json").read_text()); assert len(rows) == 1 and rows[0]["status"] == "completed" and (p / "case_01/prediction.json").is_file(); print("REAL_EEG_COMPLETED", p)' "$RUN_NAME"
python -m eeg_demo.evaluation.score_v2 --output "$RUN_NAME"
```

`PREFLIGHT_PASS` 表示预检通过。`REAL_EEG_COMPLETED` 表示真实片段产生了预测文件。检查 `results/<本次目录>/case_01/prediction.json`、`trace.json` 和 `scan.json`，并在同次运行的 `score.json` 查看事件评测。即使疑似列表为空，也可以通过候选记录和完成状态确认实际执行。若 `runs.json` 中出现失败状态或预算耗尽，应优先查该段的工具调用轨迹。单段示例用来核验运行链路，完整公开演示的指标按六段合计。

### 示例二 · 用 CPU 核验仓库已有结果

在仓库目录运行下列命令。脚本核验第一轮与复核版各六段保存结果，打印 `passed` 并写入 `results/integrity_v2.json`。它适合检查提交材料的证据引用、覆盖范围和文件完整性。

```bash
python -X utf8 -m eeg_demo.evaluation.verify_v2
```

### 示例三 · 回放六段时间线和候选证据

打开 [保存输出的 Notebook][notebook]，从案例总览选择一个候选。也可在本地克隆目录打开 `demo_v2.html`，保持 `results/` 原有目录结构，页面才能加载时间线和候选图像。对照参考区间、疑似区间和待复核区间，并检查同一候选的三类局部测量。

要把公开演示从云端带回本机，在保留原版回放页面的仓库根目录运行下面的导出命令。`--clean` 选取公开的六例结果，`--compact` 保留最终回放所需的图片。若已为自己的运行重新生成页面，导出时去掉这两个选项，即可一同带走对应的结果和图片。下载生成的 `cloud_v2_export.txt`，在本机用 Python 解包。

```bash
# 云端
python -m eeg_demo.evaluation.export_v2 --compact --clean
# 本机，在下载文件所在目录运行
python -c 'import base64, io, zipfile; from pathlib import Path; z = zipfile.ZipFile(io.BytesIO(base64.decodebytes(Path("cloud_v2_export.txt").read_bytes()))); z.extractall("eeg-replay")'
cd eeg-replay
python -X utf8 -m eeg_demo.evaluation.verify_v2
```

### 复跑完整六段与边界复核

完成示例一的数据准备后，可用下面的命令跑完六段，并为本次结果生成评分与时间线。绘图命令会写入根目录的 `demo_v2.html`，建议在单独的复跑工作目录中执行。

```bash
RUN_NAME="six-eeg-$(date +%Y%m%d-%H%M%S)"
python -m eeg_demo.agent.run_v2 --guarded --limit 6 --model-path "$MODEL_PATH" --output "$RUN_NAME"
python -m eeg_demo.evaluation.score_v2 --output "$RUN_NAME"
python -m eeg_demo.evaluation.render_v2 --output "$RUN_NAME"
```

若还要运行 `eeg_demo/agent/refine_v2.py`，按当前实现，在仓库的相邻目录配置 `../eeg-agent-demo/results/qwen_download.json`。该 JSON 的 `snapshot_path` 字段填模型快照绝对路径。首次推理可显式传入 `--model-path`，边界复核从上述 JSON 读取快照。给复核版选择一个尚未使用的输出目录。

```bash
REVIEW_NAME="${RUN_NAME}-review"
python -m eeg_demo.agent.refine_v2 --source "$RUN_NAME" --output "$REVIEW_NAME"
python -m eeg_demo.evaluation.score_v2 --output "$REVIEW_NAME"
python -m eeg_demo.evaluation.render_v2 --output "$REVIEW_NAME"
```

<a name="outputs"></a>

## 怎么看输出

| 文件 | 复查时看什么 |
| --- | --- |
| `prediction.json` | 查疑似区间的起止时刻、候选编号，以及待复核队列。时间单位为秒，以当前输入片段的起点为零。 |
| `decisions.json` | 查某条候选属于疑似、排除或不确定，分别引用了什么测量，是否经过程序降级。 |
| `C*_evidence.json` 和证据卡 | 查候选前、中、后三段的测量。核对数值变化方向、时间跨度和导联名称。 |
| `trace.json` | 查工具按什么顺序执行、引用哪些证据、是否出现无效参数或提前结束。 |
| `score.json` | 查同次运行的事件指标、逐段匹配、候选覆盖情况及待复核队列的计数。 |
| `environment.json` 和 `runs.json` | 查已记录的模型版本、设备、预算、完成状态与耗时。 |

以公开版片段 03 的候选 C1 为例。先从 [预测文件][case-prediction] 找到 C1 的时间段 **195–235 秒**，再打开 [原始证据文件][case-evidence]。证据卡中的 `C1.temporal`、`C1.spectral` 和 `C1.cross_channel` 分别对应时域、频谱和跨导联测量。该段参考发作在 **417–532 秒**，因此 C1 被计为误报。C3–P3 导联的 δ 频带相对功率从 0.6137 降至 0.4785，谱熵从 0.6124 升至 0.7309，[模型判定记录][case-decisions] 却写反了这两个变化方向。核对证据编号可以找到原始测量，核对文字理由还需要比较实际数值。

<a name="evaluation"></a>

## 效果如何

**公开六段演示。** 边界复核版完成了六段记录。严格疑似口径下，检出两次、误报两次、漏检一次。事件精确率为 **50.0%**，召回率为 **66.7%**，事件 F1 为 **57.1%**。可查看仓库随附的 [六段评分文件][public-score]。

**五小时扩展实验。** 基线和各智能体方案使用同一批十五段记录，以七个参考发作为事件级统计对象。固定规则基线直接输出规则筛选的候选区间。下表的精确率和召回率都以事件为单位。阳性片段时间 Dice 衡量预测片段与参考发作在时间上的重叠程度。评分按 T5 实现匹配起止区间，参考区间的起点前容差为三十秒，终点后容差为六十秒。

| 方案 | 检出 / 误报 / 漏检 | 精确率 | 召回率 | 事件 F1 | 误报/小时 | 时间 Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定规则基线 | 6 / 29 / 1 | 17.1% | 85.7% | 28.6% | 5.80 | 0.311 |
| 智能体，无知识库，两个平台 | 4 / 4 / 3 | 50.0% | 57.1% | 53.3% | 0.80 | 0.340 |
| R9700 智能体，有知识库，含补跑 | 4 / 4 / 3 | 50.0% | 57.1% | 53.3% | 0.80 | 0.340 |
| RTX 4090 D 智能体，有知识库 | 4 / 4 / 3 | 50.0% | 57.1% | 53.3% | 0.80 | 0.340 |

表中五组的逐段预测、参考标注来源和 CPU 复算命令见[五小时逐段证据](evidence/five-hour/)。

在这批数据上，智能体减少了二十五次误报，同时比规则基线多漏检两次。知识库开关对照的最终事件计数相同。本批结果反映按公开标注选取的开发样本，适合观察候选筛查、证据判定与工具调用的行为。两个平台的五小时结果也记录了分析用时和框架显存分配。平台的硬件、驱动、存储与模型加载条件需要随记录一并核对。

<a name="limitations"></a>

## 已知问题与排错

- **漏检与复核负担。** 某些幅度较低或变化不明显的事件可能在候选阶段漏掉，也可能停在待复核队列。用 `score.json` 中的参考事件覆盖记录和 `decisions.json` 中的状态定位具体环节，再比较调整前后的召回率及每小时误报。扩大待复核范围时，也要记录多出的人工复查量。
- **区间边界与证据解释。** 事件匹配允许一定时间容差，适合评价事件是否被检出。若关注起止边界，应同时检查时间 Dice 和逐段时间线。共享电极的导联相关性、单条导联的高幅度和频谱突变都要结合前后背景解释。证据卡保留了支持复查的原值和模型解释。
- **工具输出中断。** 五小时 R9700 知识库实验曾有一个片段因生成上限触发工具调用截断，原配置首轮完成十四段。对失败部分补跑后，再汇总十五段事件指标。复查同类失败时可先查工具调用是否闭合、候选编号是否在当前轮次允许范围内，以及该轮的输入输出预算。
- **找不到依赖或模型。** 在仓库根目录执行 `python -m eeg_demo.preparation.bootstrap`，确认 `vendor/` 下的上游目录完整，并检查模型快照路径。若报 GPU 不可用，先在当前 Python 环境执行安装节里的 PyTorch 检查。预检依赖经过裁剪的输入清单，请先执行 `python -m eeg_demo.preparation.prepare_v2`，再运行 `python -m eeg_demo.evaluation.check_v2`。
- **旧产物与新产物混在一起。** 每次推理选新的输出目录。先核对 `runs.json` 中的完成状态和输入片段数，再读取评分。使用 HTML 回放时保持相对目录结构，或直接打开已有输出的 Notebook。

<a name="sources"></a>

## 数据与模型

- 数据来自 [PhysioNet CHB-MIT][chbmit]，裁剪和复现清单见 `eeg_demo/preparation/prepare_v2.py` 与 `results/manifest_v2.json`。
- 推理使用 [Qwen3-8B][qwen]，权重版本以 `model_source.json` 为准。

<a name="references"></a>

## 参考文献

1. [EEGAgent][upstream]，项目与源码。
2. [EEGAgentBench: Benchmarking LLM Agents on Short- and Long-Horizon EEG Analysis][benchmark-paper]，[项目与源码][benchmark]。

<a name="license"></a>

## License

本仓库的项目代码采用 [MIT License](LICENSE)。第三方代码、数据和模型权重遵循各自的发布条款。

[notebook]: https://github.com/vicissitude18/EEG-Agent/blob/04dff29ba64939493100fb259cb2376100fd140c/demo_v2.ipynb
[original-results]: https://github.com/vicissitude18/EEG-Agent/blob/04dff29ba64939493100fb259cb2376100fd140c/结果与当前问题.md
[case-prediction]: https://github.com/vicissitude18/EEG-Agent/blob/04dff29ba64939493100fb259cb2376100fd140c/results/final/case_03/prediction.json
[case-evidence]: https://github.com/vicissitude18/EEG-Agent/blob/04dff29ba64939493100fb259cb2376100fd140c/results/final/case_03/C1_evidence.json
[case-decisions]: https://github.com/vicissitude18/EEG-Agent/blob/04dff29ba64939493100fb259cb2376100fd140c/results/final/case_03/decisions.json
[public-score]: https://github.com/vicissitude18/EEG-Agent/blob/04dff29ba64939493100fb259cb2376100fd140c/results/final/score.json
[chbmit]: https://physionet.org/content/chbmit/1.0.0/
[upstream]: https://github.com/rebootingLine/EEGAgent
[benchmark]: https://github.com/528why/EEGAgentBenchmark
[benchmark-paper]: https://arxiv.org/abs/2609.31632
[qwen]: https://huggingface.co/Qwen/Qwen3-8B
