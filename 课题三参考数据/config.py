"""全局配置：所有可调参数集中于此，保证实验可复现。"""
from dataclasses import dataclass, field


@dataclass
class ParkCfg:
    """单个农业园区参数。"""
    name: str = "park"
    pv_peak: float = 60.0        # 光伏峰值功率 kW
    pump_max: float = 10.0       # 抽水泵额定功率 kW（谷地水池 -> 园区水塔）
    eta_pump: float = 2.5        # 水泵能效 m3/kWh（电->水转换，对应论文"以电折水"）
    tank_max: float = 150.0      # 蓄水池（水塔）容量 m3 —— 双层优化上层决策变量
    h_init: float = 40.0         # 初始蓄水 m3
    d_req: float = 140.0         # 日灌溉需水 m3（由作物需水模型给出的基准值）
    load_base: float = 10.0      # 园区其他基础负荷 kW
    # ---- 茶叶初制所（采-制耦合负荷；非茶园区置 0 即退化为纯灌溉园区） ----
    harvest_base: float = 0.0    # 采茶季采日鲜叶量基准 kg/日
    e_proc: float = 0.0          # 全电制茶单位能耗 kWh/kg 鲜叶（文献 ~1.0-1.2,
                                 # 干燥占 60%+；非茶园区为 0）
    proc_cap: float = 0.0        # 初制所加工功率上限 kW（杀青机+烘干机群）


@dataclass
class Config:
    # ---- 时间 ----
    T: int = 24
    dt: float = 1.0                      # h
    # ---- 电价（分时 TOU, 元/kWh）：谷 0-6/23, 平 7/12-17/22, 峰 8-11/18-21 ----
    price_valley: float = 0.30
    price_flat: float = 0.60
    price_peak: float = 1.00
    # ---- 灌溉时窗（作物阶段决定；06:00-08:00 与 17:00-19:00）----
    windows: tuple = ((6, 9), (17, 20))  # [start, end) 小时
    w_min: float = 8.0                   # 时窗内最小放水 m3/h（作物时序硬偏好）
    w_max: float = 45.0                  # 时窗内最大放水 m3/h
    # ---- 电网/共享馈线 ----
    feeder_cap: float = 40.0             # kW，多园区耦合约束（紧约束以激活协同）
    # ---- 罚项 ----
    pen_water: float = 25.0              # 灌溉缺水罚 元/m3（保留风险权衡空间）
    pen_proc: float = 30.0               # 制茶延迟罚 元/kWh（鲜叶变质/外协代价）
    pen_elec: float = 50.0               # 电力不足罚 元/kWh
    pen_dev: float = 1.2                 # 泵计划偏差计价 元/kWh（高于峰价1.0、低于供电不足罚50，抑制经济性降载，仅容量短缺驱动）
    # ---- 不确定性 ----
    pv_sigma: float = 0.22               # 光伏对数正态噪声
    cloud_factor: float = 0.40           # 云事件时光伏折减系数
    cloud_prob: float = 0.45             # 云事件发生概率
    cloud_len: tuple = (2, 5)            # 云事件持续时长范围 h
    demand_sigma: float = 0.20           # 需水量噪声
    corr_cloud_demand: float = 0.5       # 云天(光伏少)与干旱(需水多)的相关性
    pv_band: float = 0.25                # 鲁棒优化不确定带 ±25%
    # ---- 场景 ----
    n_train: int = 60                    # 训练场景数
    n_test: int = 200                    # 测试场景数（out-of-sample）
    k_reduce: int = 24                   # KMeans 场景削减后场景数
    seed: int = 42
    # ---- 方法超参 ----
    cvar_alpha: float = 0.90
    cvar_beta: float = 1.00
    robust_gamma: int = 4                # 预算不确定集 Γ（小时数）
    ccg_max_iter: int = 8
    mpc_horizon: int = 12
    cem_pop: int = 60
    cem_elite: int = 12
    cem_iter: int = 25
    # ---- 双层容量配置（上层）----
    tank_capex: float = 3000.0           # 元/m3
    tank_life_years: float = 20.0        # 折旧年限（日均化）
    tank_grid: tuple = (80.0, 110.0, 140.0, 170.0, 200.0)
    # ---- 园区 ----
    parks: tuple = field(default_factory=lambda: (
        ParkCfg("park-A", pv_peak=60.0, pump_max=10.0, d_req=140.0, load_base=10.0),
        ParkCfg("park-B", pv_peak=80.0, pump_max=10.0, d_req=170.0, load_base=12.0),
    ))
    # ---- 茶叶"采-制-灌-储-光"模型 ----
    # 鲜叶保鲜时限：采摘后须在时限内完成杀青（茶叶加工学常识 4-8h，取 8h）；
    # 采摘多在上午完成 -> 加工窗 [10, 23)（杀青当日完成，干燥可至深夜）
    proc_window: tuple = (10, 23)
    pick_rain_thresh: float = 2.0   # 降雨 >= 该阈值(mm)当日不采（雨天不采茶）
    pick_prob: float = 0.72         # 合成场景采日概率（晴好日）
    harvest_sigma: float = 0.25     # 采日鲜叶量波动
    # ---- 电价体制 ----
    # classic   : 经典峰谷（晚峰 8-11/18-21，谷 23-7）——主实验默认
    # yunnan2025: 云南 2025 分时（峰 7-9/18-24，谷 2-6 与正午 12-16，
    #             正午谷段为高光伏渗透省份的消纳导向设计；峰平谷 1.5:1:0.5）
    # flat_agri : 云南农业排灌目录电价（不分时，1-10 kV 约 0.41 元/kWh；
    #             农业生产用电 0.4209 - 排灌优惠 0.02）
    price_mode: str = "classic"
    price_agri_flat: float = 0.41

    def daily_tank_amortized(self) -> float:
        """蓄水池容量日均化投资成本 元/(m3·日)。"""
        return self.tank_capex / (self.tank_life_years * 365.0)

    @staticmethod
    def quick(cfg: "Config") -> "Config":
        """缩小规模的快速模式（冒烟测试用）。"""
        cfg.n_train, cfg.n_test = 24, 60
        cfg.k_reduce = 12
        cfg.cem_pop, cfg.cem_iter = 40, 15
        return cfg

    @staticmethod
    def tea(cfg: "Config") -> "Config":
        """茶园区"采-制-灌-储-光"旗舰算例预设（云南高原茶区初制所）。

        参数锚点：全电制茶 ~1.0 kWh/kg 鲜叶（干燥占 60%+，鲜叶:干茶≈4.2:1）；
        初制所春茶季日收鲜叶 300-500 kg；杀青机群+烘干机 ~25-30 kW；
        电制茶政策见人民日报 2024-09（以电代柴，月均 300 万 kWh/省）。
        """
        cfg.parks = (
            ParkCfg("tea-A", pv_peak=60.0, pump_max=10.0, d_req=120.0,
                    load_base=8.0, harvest_base=300.0, e_proc=1.0,
                    proc_cap=30.0),
            ParkCfg("tea-B", pv_peak=80.0, pump_max=10.0, d_req=150.0,
                    load_base=10.0, harvest_base=450.0, e_proc=1.0,
                    proc_cap=45.0),
        )
        cfg.feeder_cap = 90.0     # 春茶季加工峰值(A30+B45)+灌溉泵+基荷共用馈线
        return cfg

    @staticmethod
    def multipark(cfg: "Config") -> "Config":
        """8 园区分布式接入预设（云南高原特色农业作物命名）。"""
        cfg.parks = (
            ParkCfg("tobacco",   pv_peak=80.0, pump_max=10.0, d_req=180.0, load_base=12.0),
            ParkCfg("vegetable", pv_peak=60.0, pump_max=8.0,  d_req=140.0, load_base=10.0),
            ParkCfg("flower",    pv_peak=50.0, pump_max=6.0,  d_req=110.0, load_base=10.0),
            ParkCfg("coffee",    pv_peak=70.0, pump_max=8.0,  d_req=150.0, load_base=10.0),
            ParkCfg("tea",       pv_peak=45.0, pump_max=6.0,  d_req=100.0, load_base=8.0),
            ParkCfg("fruit",     pv_peak=90.0, pump_max=12.0, d_req=200.0, load_base=14.0),
            ParkCfg("herb",      pv_peak=40.0, pump_max=5.0,  d_req=90.0,  load_base=6.0),
            ParkCfg("rice",      pv_peak=100.0, pump_max=15.0, d_req=240.0, load_base=16.0),
        )
        cfg.feeder_cap = 160.0          # 8 园区共享馈线（按规模放大）
        return cfg


def tou_price(cfg: Config):
    """分时电价曲线 (元/kWh)，按 price_mode 切换电价体制。"""
    p = []
    for t in range(cfg.T):
        if cfg.price_mode == "flat_agri":
            p.append(cfg.price_agri_flat)
        elif cfg.price_mode == "yunnan2025":
            # 峰 7-9/18-24，谷 2-6 与正午 12-16（消纳导向），其余平
            # 峰平谷比价 1.5:1:0.5，以农业平价为基准
            base = cfg.price_agri_flat
            if t in (7, 8, 18, 19, 20, 21, 22, 23):
                p.append(base * 1.5)
            elif t in (2, 3, 4, 5, 12, 13, 14, 15):
                p.append(base * 0.5)
            else:
                p.append(base)
        else:  # classic
            if t in (8, 9, 10, 18, 19, 20):
                p.append(cfg.price_peak)
            elif t in (0, 1, 2, 3, 4, 5, 6, 23):
                p.append(cfg.price_valley)
            else:
                p.append(cfg.price_flat)
    return p
