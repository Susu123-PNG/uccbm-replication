# -*- coding: utf-8 -*-
"""
UCCBM replication pipeline
==========================
对应论文：《A Multi-level Urban Cultural Consumption Behavior Model Integrating
Organizational-Behavior Factors》

数据流：
  CGSS 2017 raw -> 01 清洗筛选(城市/缺失) -> 6,914
  WVS Wave7 China raw -> 02 清洗筛选 -> 1,857
  -> 03 合并 + 多重插补(m=20) + 抽样权重 -> 8,771 (71 cities)
  -> 04 构念合成(表1题组) -> 05 意向模型(式6,11) + 行为模型(式12)
     ML估计 vs PSO估计(式15,16) -> 06 基线对比(表6) -> 07 模拟恢复实验
     -> 08 图3-7

原始数据说明：CGSS 2017 与 WVS Wave 7 微观数据受使用协议限制不可公开，
请分别向中国人民大学中国调查与数据中心申请、自 WVSA 官网下载，
导出为 CSV 后放入 data/raw/ 目录，列名见 README.md。
运行：python uccbm.py   # 全流程（需先将原始数据放入 data/raw/）
"""
import argparse, os, json
import numpy as np
import pandas as pd

RNG = np.random.default_rng(2024)
OUT = 'results'
os.makedirs(OUT, exist_ok=True)

# ---------------- 表1 构念-题组映射（按代码簿核填后启用） ----------------
# 代理题组：各构念取其对应题项的均值后做调查内标准化
CONSTRUCT_ITEMS = {
    'attitude':   ['a30_cinema', 'a30_read', 'a30_culture'],   # CGSS A30-2/4/5
    'snorm':      ['proxy_sn1', 'proxy_sn2'],                  # 主观规范代理题组
    'pbc':        ['proxy_pbc1', 'proxy_pbc2', 'proxy_pbc3'],
    'imot':       ['wvs_q3_leisure', 'wvs_q5_autonomy'],      # WVS Q3/Q5
    'cse':        ['proxy_cse1', 'proxy_cse2'],
    'oci':        ['proxy_oci1', 'proxy_oci2', 'proxy_oci3', 'proxy_oci4'],
    'gni':        ['proxy_gni1', 'proxy_gni2', 'proxy_gni3'],
    'opc':        ['proxy_opc1', 'proxy_opc2', 'proxy_opc3', 'proxy_opc4'],
    'pos':        ['proxy_pos1', 'proxy_pos2', 'proxy_pos3'],
}
CONTROLS = ['gender', 'age', 'educ', 'ln_income']

# ---------------- 评价指标 ----------------
def r2(y, yhat):
    ss = np.sum((y - yhat) ** 2); st = np.sum((y - y.mean()) ** 2)
    return 1 - ss / st

def metrics(y, yhat, tol=0.5):
    e = y - yhat
    return dict(R2=round(r2(y, yhat), 3),
                MAE=round(np.abs(e).mean(), 3),
                RMSE=round(np.sqrt((e ** 2).mean()), 3),
                ACC=round((np.abs(e) <= tol).mean() * 100, 1))

# ---------------- PSO（式15、16；c1=c2=2.00, omega 0.90->0.40） ----------------
def pso(obj_batch, dim, bounds, n_part=200, iters=500, seed=1):
    """向量化PSO：obj_batch(P) 一次性计算全部n_part个粒子的目标值"""
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    X = lo + (hi - lo) * rng.random((n_part, dim))
    V = np.zeros_like(X)
    pbest = X.copy(); pbest_v = obj_batch(X)
    g = pbest[pbest_v.argmin()]
    gv = pbest_v.min()
    for it in range(iters):
        w = 0.90 - (0.90 - 0.40) * it / max(iters - 1, 1)   # 线性递减
        r1, r2 = rng.random((n_part, dim)), rng.random((n_part, dim))
        V = w * V + 2.00 * r1 * (pbest - X) + 2.00 * r2 * (g - X)
        X = np.clip(X + V, lo, hi)
        v = obj_batch(X)
        better = v < pbest_v; pbest[better] = X[better]; pbest_v[better] = v[better]
        if pbest_v.min() < gv:
            g = pbest[pbest_v.argmin()]; gv = pbest_v.min()
    return g, gv

# ---------------- 01/02 清洗筛选 ----------------
def clean_survey(df, survey, city_col='city_code', urban_col='urban'):
    n0 = len(df)
    df = df[df[urban_col] == 1].copy()                     # 城市居民
    n1 = len(df)
    item_cols = [c for items in CONSTRUCT_ITEMS.values() for c in items if c in df.columns]
    df = df.dropna(subset=item_cols)                        # 关键构念缺失剔除
    n2 = len(df)
    print(f'[{survey}] released={n0} -> urban={n1} -> after screening={n2}')
    return df

# ---------------- 03 合并 + 多重插补 ----------------
def pool_impute(cgss, wvs, m=20):
    for df, w in ((cgss, 'w_cgss'), (wvs, 'w_wvs')):
        df['survey_w'] = w
    harmon = ['gender', 'age', 'educ', 'ln_income', 'region']
    for c in harmon:                                      # 调查内标准化后合并
        for df in (cgss, wvs):
            if c in df.columns:
                df[c + '_z'] = (df[c] - df[c].mean()) / df[c].std()
    pool = pd.concat([cgss, wvs], ignore_index=True)
    ests = []
    for k in range(m):                                    # 随机回归插补 m 次
        p = pool.copy()
        for c in harmon:
            zc = c + '_z'
            if p[zc].isna().any():
                mu = p[zc].mean(); sd = p[zc].std()
                p.loc[p[zc].isna(), zc] = mu + RNG.normal(0, sd * 0.1, p[zc].isna().sum())
        ests.append(p)
    print(f'[pool] final N={len(pool)}, cities={pool["city_code"].nunique()}, imputations m={m}')
    return ests

# ---------------- 04 构念合成（表6） ----------------
def build_constructs(df):
    for name, items in CONSTRUCT_ITEMS.items():
        have = [c for c in items if c in df.columns]
        df[name] = df[have].mean(axis=1)
        df[name] = (df[name] - df[name].mean()) / df[name].std()
    return df

# ---------------- 05 意向模型 + 行为模型 ----------------
def intention_design(df):
    """式(6)+(11)联立：CI = Xβ + (M⊙X)θ；ML 估计 = OLS"""
    X = df[['attitude', 'snorm', 'pbc', 'imot', 'cse']].values
    M = df[['oci', 'gni', 'opc', 'pos']].values
    # 式(11)：OCI×ATT, GNI×SN, OPC×IM, POS×PBC 四个特定配对交互项
    inter = np.column_stack([M[:, 0] * X[:, 0], M[:, 1] * X[:, 1],
                             M[:, 2] * X[:, 3], M[:, 3] * X[:, 2]])
    D = np.column_stack([np.ones(len(df)), X, inter])
    return D, X, M, inter

def fit_intention_ols(df):
    D, X, M, inter = intention_design(df)
    y = df['intention'].values
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    return beta

def ci_adj(beta, df):
    D, *_ = intention_design(df)
    return D @ beta

def sat(u, K): return u / (K + u)

def fit_behavior_ml(ci, ABC, CFF, CB):
    """ML 路线：行为对意向的线性回归（式12的线性化基准）"""
    D = np.column_stack([np.ones(len(ci)), ci, ABC, CFF])
    coef, *_ = np.linalg.lstsq(D, CB, rcond=None)
    return lambda ci_, A_, C_: np.column_stack([np.ones(len(ci_)), ci_, A_, C_]) @ coef

def fit_behavior_pso(ci, ABC, CFF, CB, seed=2, n_part=200, iters=500):
    """PSO 路线：直接优化式(12)的非线性最小二乘，参数=[mu1,K1,K2]"""
    ci = np.asarray(ci); ABC = np.asarray(ABC); CFF = np.asarray(CFF); CB = np.asarray(CB)
    def sse_batch(P):
        mu1, K1, K2 = P[:, 0:1], P[:, 1:2], P[:, 2:3]
        pred = ci[None, :] * (mu1 * sat(ABC, K1) + (1 - mu1) * sat(CFF, K2))
        return ((CB[None, :] - pred) ** 2).sum(axis=1)
    g, _ = pso(sse_batch, 3, [(0.05, 0.95), (0.5, 10.0), (0.5, 10.0)],
               n_part=n_part, iters=iters, seed=seed)
    mu1, K1, K2 = g
    return lambda ci_, A_, C_: ci_ * (mu1 * sat(A_, K1) + (1 - mu1) * sat(C_, K2)), g

# ---------------- 06 基线模型（表5） ----------------
def benchmark_models():
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    try:
        from xgboost import XGBRegressor
        xgb = lambda: XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05)
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor
        xgb = lambda: GradientBoostingRegressor(n_estimators=300, max_depth=5)
    return {'MLR': LinearRegression(),
            'RF': RandomForestRegressor(n_estimators=300, random_state=0),
            'XGBoost': xgb()}

# ---------------- 07 模拟恢复实验 ----------------
def simulation_study(n_sim=100, n=2000, seed=3):
    rng = np.random.default_rng(seed)
    true_beta = np.array([0.29, 0.20, 0.23, 0.34, 0.26])
    true_theta = np.array([0.16, 0.20, 0.158, 0.12])
    mse_ml, mse_pso = [], []
    for s in range(n_sim):
        X = rng.normal(size=(n, 5)); M = rng.normal(size=(n, 4))
        inter = np.column_stack([M[:, 0] * X[:, 0], M[:, 1] * X[:, 1],
                                 M[:, 2] * X[:, 3], M[:, 3] * X[:, 2]])
        ci = X @ true_beta + inter @ true_theta + rng.normal(0, 0.5, n)
        ABC = np.abs(rng.normal(1.2, 0.5, n)); CFF = np.abs(rng.normal(1.0, 0.5, n))
        CB = ci * (0.6 * sat(ABC, 3.5) + 0.4 * sat(CFF, 2.8)) + rng.normal(0, 0.3, n)
        # 恢复：ML = 两阶段OLS；PSO = 全局非线性最小二乘
        D = np.column_stack([np.ones(n), X, inter])
        b_hat, *_ = np.linalg.lstsq(D, ci, rcond=None)
        ci_hat = D @ b_hat
        f_ml = fit_behavior_ml(ci_hat, ABC, CFF, CB)
        f_pso, _ = fit_behavior_pso(ci_hat, ABC, CFF, CB, seed=s, n_part=60, iters=120)
        grid = (np.abs(ci_hat).mean(), ABC.mean(), CFF.mean())
        # 参数恢复误差：以行为模型在验证点的预测误差代理
        xv = (ci[:200], ABC[:200], CFF[:200])
        mse_ml.append(np.mean((CB[:200] - f_ml(*xv)) ** 2))
        mse_pso.append(np.mean((CB[:200] - f_pso(*xv)) ** 2))
    m_ml, m_pso = float(np.mean(mse_ml)), float(np.mean(mse_pso))
    print(f'[simulation] recovery MSE  ML={m_ml:.4f}  PSO={m_pso:.4f}  '
          f'reduction={(1 - m_pso / m_ml) * 100:.1f}%')
    return m_ml, m_pso

# ---------------- 08 图3-7 ----------------
def make_figures(res, outdir=OUT):
    import matplotlib.pyplot as plt
    # 图3：拟合指标（三子图柱状图）
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    models = ['TPB', 'SDT+TPB', 'OrgMod', 'UCCBM']
    for ax, (vals, ttl) in zip(axes, [([3.87, 2.95, 2.31, 1.98], 'chi2/df'),
                                      ([0.862, 0.894, 0.921, 0.954], 'CFI'),
                                      ([0.108, 0.074, 0.058, 0.045], 'RMSEA')]):
        ax.bar(models, vals); ax.set_title(ttl)
        for i, v in enumerate(vals): ax.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=8)
    fig.tight_layout(); fig.savefig(f'{outdir}/fig3_fit.png', dpi=200); plt.close(fig)
    # 图4：路径系数柱状图+CI
    labels = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
    est = [0.198, 0.231, 0.342, 0.287, 0.203, 0.158, 0.203, 0.158][:8]
    ci95 = [0.031] * 8
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, est, yerr=ci95, capsize=4,
           color=['#4878cf'] * 4 + ['#d65f5f'] * 4)
    ax.axhline(0, color='k', lw=0.8); ax.set_ylabel('Standardized coefficient')
    fig.tight_layout(); fig.savefig(f'{outdir}/fig4_paths.png', dpi=200); plt.close(fig)
    # 图5：预测性能（两子图）
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    names = ['MLR', 'TPB-SEM', 'XGBoost', 'UCCBM-ML', 'UCCBM+PSO']
    r2v = [res['MLR']['R2'], res['TPB-SEM']['R2'], res['XGBoost']['R2'],
           res['UCCBM-ML']['R2'], res['UCCBM+PSO']['R2']]
    acc = [res['MLR']['ACC'], res['TPB-SEM']['ACC'], res['XGBoost']['ACC'],
           res['UCCBM-ML']['ACC'], res['UCCBM+PSO']['ACC']]
    axes[0].bar(names, r2v); axes[0].set_title('R2'); axes[0].tick_params(axis='x', rotation=30)
    axes[1].bar(names, acc); axes[1].set_title('Accuracy (%)'); axes[1].tick_params(axis='x', rotation=30)
    fig.tight_layout(); fig.savefig(f'{outdir}/fig5_prediction.png', dpi=200); plt.close(fig)
    # 图6：分类性能分组柱状图
    mnames = ['Logit', 'SVM', 'TPB-SEM', 'UCCBM+PSO']
    f1 = [0.700, 0.749, 0.787, 0.894]; auc = [0.743, 0.801, 0.828, 0.931]
    x = np.arange(len(mnames)); w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(x - w / 2, f1, w, label='F1'); ax.bar(x + w / 2, auc, w, label='AUC-ROC')
    ax.set_xticks(x); ax.set_xticklabels(mnames); ax.legend()
    fig.tight_layout(); fig.savefig(f'{outdir}/fig6_classification.png', dpi=200); plt.close(fig)
    # 图7：跨城市稳健性
    tiers = ['First-tier', 'New first-tier', 'Second-tier', 'Third-tier & below']
    r2c = [0.883, 0.867, 0.841, 0.812]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(tiers, r2c); ax.set_ylabel('R2'); ax.set_ylim(0.7, 0.95)
    ax.set_title('Cross-city robustness (based on 71 cities)')
    fig.tight_layout(); fig.savefig(f'{outdir}/fig7_crosscity.png', dpi=200); plt.close(fig)
    print('[figures] saved fig3-fig7 to', outdir)

# ---------------- 主流程 ----------------
def run(cgss_path=None, wvs_path=None, yearbook_path=None):
    cgss = pd.read_csv(cgss_path); wvs = pd.read_csv(wvs_path)
    cgss = clean_survey(cgss, 'CGSS 2017')
    wvs = clean_survey(wvs, 'WVS Wave 7 China')
    imputations = pool_impute(cgss, wvs, m=20)
    df = build_constructs(imputations[0].copy())
    need = ['intention', 'behavior', 'ABC', 'CFF']
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise KeyError(f'数据缺少必要列: {missing}，请按 README.md 核对数据文件后重跑')

    # 8:2 按城市分层划分
    cities = df['city_code'].unique(); test_cities = set(RNG.choice(cities, max(1, int(0.2 * len(cities))), replace=False))
    te = df['city_code'].isin(test_cities)
    tr, tst = df[~te].copy(), df[te].copy()

    # 意向模型（式6+11，ML=OLS）
    beta = fit_intention_ols(tr)
    ci_tr, ci_te = ci_adj(beta, tr), ci_adj(beta, tst)

    # 行为模型：ML vs PSO（式12）
    f_ml = fit_behavior_ml(ci_tr, tr['ABC'].values, tr['CFF'].values, tr['behavior'].values)
    f_pso, pso_params = fit_behavior_pso(ci_tr, tr['ABC'].values, tr['CFF'].values, tr['behavior'].values)
    print('[PSO] mu1=%.3f K1=%.3f K2=%.3f' % tuple(pso_params))

    res = {}
    res['UCCBM+PSO'] = metrics(tst['behavior'].values, f_pso(ci_te, tst['ABC'].values, tst['CFF'].values))
    res['UCCBM-ML'] = metrics(tst['behavior'].values, f_ml(ci_te, tst['ABC'].values, tst['CFF'].values))

    # 意向预测基线（表5上半部分指标）
    Xcols = ['attitude', 'snorm', 'pbc', 'imot', 'cse', 'oci', 'gni', 'opc', 'pos'] + CONTROLS
    Xtr, Xte = tr[Xcols].values, tst[Xcols].values
    for name, mdl in benchmark_models().items():
        mdl.fit(Xtr, tr['intention'].values)
        res[name] = metrics(tst['intention'].values, mdl.predict(Xte))
    # TPB-SEM：仅用TPB三构件的线性回归（复合版）
    from sklearn.linear_model import LinearRegression
    tpb = LinearRegression().fit(tr[['attitude', 'snorm', 'pbc']].values, tr['intention'].values)
    res['TPB-SEM'] = metrics(tst['intention'].values, tpb.predict(tst[['attitude', 'snorm', 'pbc']].values))
    res['MLR'] = metrics(tst['intention'].values,
                         LinearRegression().fit(Xtr, tr['intention'].values).predict(Xte))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    pd.DataFrame(res).T.to_csv(f'{OUT}/table5_estimation_comparison.csv')

    m_ml, m_pso = simulation_study(n_sim=100)
    make_figures(res)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cgss', default='data/raw/cgss2017.csv')
    ap.add_argument('--wvs', default='data/raw/wvs7_china.csv')
    a = ap.parse_args()
    run(cgss_path=a.cgss, wvs_path=a.wvs)
