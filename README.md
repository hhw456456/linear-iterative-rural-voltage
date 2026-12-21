# Iterative Methods for Linear Systems and Rural Irrigation Feeder Voltage Calculation

线性方程组迭代法（Jacobi / Gauss-Seidel / SOR）及其在农网两园区 400 V 灌溉泵低压馈线电压计算中的实现与实验复现代码及数据集。

- **GitHub 仓库**：https://github.com/hhw456456/linear-iterative-rural-voltage

## 仓库结构

| 文件 / 目录 | 说明 |
|---|---|
| `solvers.py` | 自研核心求解器：Jacobi、Gauss-Seidel（GS）、逐次超松弛（SOR）、列主元 Gauss 消去法与迭代矩阵谱半径计算 |
| `problem_data.py` | 三类基准线性方程组（10 阶一般非对称阵、8 阶稠密对称正定阵、10 阶严格对角占优三对角阵）及参考解 |
| `experiments.py` | 102 组对照迭代实验（全零/全一初值、3 档容差、多候选松弛因子），自动导出结果 CSV 与半对数残差图 |
| `rural_voltage.py` | 两园区 400 V 串联低压灌溉馈线二阶对称正定压降方程求解、三工况位置对比及典型日 24 h 逐时核对 |
| `diagrams.py` | 课题研究总体框架图、双园区馈线拓扑等效模型图与迭代求解器算法流程图绘制 |
| `main.py` | 统一实验运行主入口，一键复现全部数值表与图表并打印汇总摘要 |
| `课题三参考数据/` | 农网两园区逐时输入数据集 `figS07-S10_hourly.csv`、园区设备配置 `config.py` 与支路解析压降公式 `voltage.py` |
| `结果CSV/` | 全部 9 份完整数值实验结果 CSV（直接法核验、102 组迭代总表、谱半径、迭代轨迹、农网三工况与 24 h 电压） |
| `实验曲线/` | 程序生成的全部 9 组科研级插图（320 dpi PNG 与矢量 PDF） |
| `requirements.txt` | Python 依赖包版本清单 |

## 快速复现

1. 安装依赖（推荐 Python 3.12）：
   ```bash
   pip install -r requirements.txt
   ```
2. 运行统一入口脚本：
   ```bash
   python main.py
   ```
   程序将自动完成三类方程组 102 组迭代对照实验以及农网三工况与典型日 24 h 节点电压核验，并将结果表和图表输出至 `结果CSV/` 与 `实验曲线/`。
