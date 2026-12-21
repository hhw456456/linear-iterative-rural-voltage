"""低压馈线电压安全校核（线 C：电气维度交叉比较）。

对应基线论文动机：农网低压台区在灌溉高峰/光伏倒送时的电压波动与低电压问题。
模型：线性化电压跌落（农网低压 380V 辐射状馈线，功率因数 0.85），
      V[n] = V0 - sum_{支路 upstream} (P_b·R_b + Q_b·X_b) / Vn
其中 P_b 为流经支路 b 的有功（kW），Q_b = P_b·tan(phi)。
输出各方法调度下的最低电压与越限小时数（< 0.95 p.u. 计为越限）。
升级路径：pandapower 精确潮流。
"""
from __future__ import annotations

import numpy as np

# 馈线参数：变电站(node0) -> park A(node1) -> park B(node2)，380V 三相
FEEDER = {
    "Vn": 400.0,           # V (线电压)
    "R01": 0.14, "X01": 0.05,   # ohm
    "R12": 0.10, "X12": 0.04,
    "pf": 0.85,            # 泵/负荷功率因数
    "v_min_pu": 0.95,
}


def _tan_phi(pf: float) -> float:
    return np.tan(np.arccos(pf))


def voltage_profile(net_power: np.ndarray) -> np.ndarray:
    """net_power: (P, T) 各园区连接点净吸取有功 kW（= 购电功率 g，见下）。

    返回 (2, T) 各园区节点电压标幺值。
    """
    f = FEEDER
    tp = _tan_phi(f["pf"])
    Vn2 = f["Vn"] ** 2
    pa, pb = net_power[0], net_power[1]          # (T,)
    # 支路 0-1 流过 A+B；支路 1-2 流过 B
    dv01 = (pa + pb) * f["R01"] + (pa + pb) * tp * f["X01"]
    dv12 = pb * f["R12"] + pb * tp * f["X12"]
    v1 = 1.0 - dv01 / Vn2 * 1000.0               # kW*ohm -> W*ohm/V^2 = p.u.
    v2 = v1 - dv12 / Vn2 * 1000.0
    return np.vstack([v1, v2])


def voltage_metrics(rec: dict) -> dict:
    """从评估记录计算电压指标。

    功率平衡 g-curt+esh=load+pump-pv 下，光伏在园区侧自消纳、无售电变量，
    g 本身就是连接点从馈线吸取的净有功（g>=0，不存在倒送）；此前
    “g-pv_used”的写法重复扣除已自消纳的光伏，会虚构倒送，2026-10-21 修正。
    """
    g = np.asarray(rec["g"])                     # (P,T) 连接点净吸取有功 kW
    v = voltage_profile(g)
    v_min = float(v.min())
    viol = int((v < FEEDER["v_min_pu"]).sum())
    return {"volt_min_pu": v_min, "volt_violation_cells": viol}
