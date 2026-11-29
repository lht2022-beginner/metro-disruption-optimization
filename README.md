# 城市轨道交通中断下的列车调整与客流诱导

本仓库收录静态客流分配、列车开行调整、局部与分布式诱导方案对比，以及论文绘图代码。运行 notebook 需要自行准备对应的输入或实验结果。

## 启动环境

从仓库根目录运行：

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

优化求解需要可用的 Gurobi 许可。静态客流分配和已有结果绘图无需启动 Gurobi 求解器。

| 任务 | 入口 |
| --- | --- |
| 准备分布式与局部客流分配输入 | `模型口径静态客流分配.ipynb`、`局部模型口径静态客流分配.ipynb` |
| 求解协同调整与仅列车调整 | `方案求解与前沿对比.ipynb` |
| 求解仅诱导与局部诱导方案 | `仅诱导无调整.ipynb`、`仅诱导_基准运能R2.ipynb`、`局部诱导与前沿对比.ipynb` |
| 用已有实验结果复现论文图 | `画图_论文英文版.ipynb`、`边满载率可视化.ipynb` |

## 输入位置

- 主求解流程从根目录读取 `Line_info.csv`、`arcs_with_final_flow.csv` 和 `multi_path_allocation_results.csv`。
- 分布式静态分配的仿真输入目录在相应 notebook 的 `SIMULATION_DIR` 中配置。局部静态分配从 `simulation_inputs/` 读取，或用环境变量 `METRO_SIMULATION_DIR` 指向本地输入目录。
- 绘图需要匹配的 `comparison_results/` 实验快照。逐边热力图还需要 `node_position.csv`，并应把第一格的 `RUN` 指向对应实验。色标和满载率换算规则定义在 notebook 中。
