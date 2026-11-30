# 五小时逐段证据

这个目录对应课程报告表 1 和[仓库的五小时结果表](../../README.md#evaluation)。五个方案共用同一份[样本清单](manifest_v2.json)，覆盖 12 名受试者的 15 段公开 CHB-MIT 脑电，每段 20 分钟。实验按公开标注分层选取开发样本，共有 7 次参考发作。[数据来源](https://physionet.org/content/chbmit/1.0.0/)。

| 方案 | 逐段文件 | 汇总与逐段评分 |
| --- | --- | --- |
| 固定规则基线 | [rule-baseline](rule-baseline/) | [评分文件](rule-baseline/score.json) |
| R9700，无知识库 | [r9700-no-kb](r9700-no-kb/) | [评分文件](r9700-no-kb/score.json) |
| R9700，有知识库 | [r9700-with-kb](r9700-with-kb/) | [评分文件](r9700-with-kb/score.json) |
| RTX 4090 D，无知识库 | [4090d-no-kb](4090d-no-kb/) | [评分文件](4090d-no-kb/score.json) |
| RTX 4090 D，有知识库 | [4090d-with-kb](4090d-with-kb/) | [评分文件](4090d-with-kb/score.json) |

每组的 `case_01` 至 `case_15` 都有独立的预测和扫描结果。智能体各组还提供判读记录、候选证据和调用轨迹。无知识库的 R9700 组汇总前 6 段与后 9 段，原分组评分及环境文件在 [sessions](r9700-no-kb/sessions/) 下。片段 08 的 [R9700 首轮失败](r9700-with-kb/first-pass/case_08/)、[补跑结果](r9700-with-kb/retry/case_08/)及[补跑说明](r9700-with-kb/recovery.json)按阶段保存。[逐段配对结果](paired.json)。

## CPU 复算

准备 Python 3.10 或更新版本与 Git。从仓库根目录运行以下命令。上游准备已完成时，可以直接运行第二条。

```bash
python -m eeg_demo.preparation.bootstrap
python -X utf8 -m eeg_demo.evaluation.verify_five_hour
```

复算读取固定版本 EEGAgentBenchmark 的 T5 标注，按样本清单裁剪到每段时间轴，再从逐段 `prediction.json` 计算事件匹配、精确率、召回率、事件 F1、每小时误报和阳性片段时间 Dice。复算使用 CPU、保存的预测 JSON 与上游评分代码。通过时输出五组指标和 `Verified 75 case scores.`。上游评分版本见[版本锁定文件](../../sources.json)。
