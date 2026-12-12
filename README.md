# XLinear 油温预测复现与负载变量选择

本项目复现 AAAI 2026 论文表 2 中 ETTh1 的四个预测长度，并检验只用两个历史负载变量能否维持预测精度。[论文](https://doi.org/10.1609/aaai.v40i24.39121) · [作者实现](https://github.com/Zaiwen/XLinear/tree/8398e656e945da84a79e8b2f64af8f3f68842e19) · [数据及使用许可](https://github.com/zhouhaoyi/ETDataset/tree/1d16c8f4f943005d613b5bc962e9eeb06058cf07)

## 运行

在仓库根目录使用 Python 3.10。课程实验使用 Windows、PyTorch 2.10.0 CPU。requirements.txt 是原作者的依赖表，requirements-local.txt 锁定本地实验所用主要库版本。

```sh
python -m pip install torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-local.txt
python download_data.py
python run_etth1.py --output run_original
python verify_results.py dataset/ETTh1.csv run_original --output run_original/comparison.csv
python experiment.py --output runs_new --workers 3
python report_results.py runs_new --output runs_new/report
```

两个训练入口要求输出目录为新目录。减少 --workers 可降低峰值内存。run_etth1.py 读取原作者的 Bash 配置并运行 Python 训练入口。experiment.py 直接使用原模型与数据读取类，按验证集 MSE 保存权重，按验证集 MAE 排序输入组合。输出包含逐轮验证记录、模型权重、ranking.csv 和 test_results.csv。

## 结果与出处

论文与本地对照.csv 保存四组原文复现结果。evidence/ranking.csv 保存全部 15 个组合的验证排名，evidence/test_results.csv 保存 18 次独立测试的指标和实际窗口数。工作流见 WORKFLOW.md。作者模型、训练代码及 MIT 许可保留原始署名；新增部分包括跨平台启动、独立复算和受输入数量约束的比较实验。
