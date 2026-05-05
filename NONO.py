# -*- coding: utf-8 -*-
"""
PP-AFT 模拟研究 (Simulation Study)
包含：数据生成过程 (DGP)、Bootstrap/Score方差估计、Bias、ESD、平均SE与95% CI覆盖率评估
"""

import numpy as np
import pandas as pd
import xgboost as xgb
import warnings
from scipy.optimize import minimize
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter, LogNormalAFTFitter
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ==============================
# 1. 机器学习讨厌参数估计 (E[logT | X])
# ==============================
def train_predictor(X_tr, Y_tr, Delta_tr, model_type='xgb_normal'):
    """
    不依赖 G(Y|X) 的条件期望估计器。原生处理右删失数据。
    支持的 model_type:
      - 'xgb_normal'   : XGBoost AFT (假设正态误差)
      - 'xgb_logistic' : XGBoost AFT (假设逻辑斯蒂误差)
      - 'xgb_extreme'  : XGBoost AFT (假设极值误差 / Weibull)
      - 'lognormal'    : Lifelines 对数正态 AFT 模型 (纯线性参数化)
      - 'weibull'      : Lifelines Weibull AFT 模型 (纯线性参数化)
      - 'rsf'          : scikit-survival 随机生存森林 (如果环境支持)
    """
    model_type = model_type.lower()

    # ==========================================
    # 1. XGBoost AFT 家族 (基于梯度提升树)
    # ==========================================
    if model_type.startswith('xgb'):
        # 提取分布类型 (normal, logistic, extreme)
        dist = model_type.split('_')[1]

        y_lower = Y_tr.copy()
        y_upper = Y_tr.copy()
        y_upper[Delta_tr == 0] = np.inf  # 右删失样本上限为正无穷

        dtrain = xgb.DMatrix(X_tr)
        dtrain.set_float_info('label_lower_bound', y_lower)
        dtrain.set_float_info('label_upper_bound', y_upper)

        params = {
            'eta': 0.05,
            'objective': 'survival:aft',
            'eval_metric': 'aft-nloglik',
            'aft_loss_distribution': dist,  # 动态指定分布
            'tree_method': 'hist',
            'max_depth': 3
        }
        model = xgb.train(params, dtrain, num_boost_round=50, verbose_eval=False)
        return {'model': model, 'type': model_type}

    # ==========================================
    # 2. Lifelines AFT 家族 (参数化线性模型)
    # ==========================================
    elif model_type in ['lognormal', 'weibull']:
        # 构造 lifelines 需要的 DataFrame
        df_tr = pd.DataFrame(X_tr, columns=[f'X{i}' for i in range(X_tr.shape[1])])
        df_tr['Y'] = Y_tr
        df_tr['event'] = Delta_tr  # 这里 1 代表发生了真实事件，0 代表删失

        if model_type == 'lognormal':
            from lifelines import LogNormalAFTFitter
            fitter = LogNormalAFTFitter(penalizer=0.1)
        else:
            from lifelines import WeibullAFTFitter
            fitter = WeibullAFTFitter(penalizer=0.1)

        fitter.fit(df_tr, duration_col="Y", event_col="event")
        return {'model': fitter, 'type': model_type}

    # ==========================================
    # 3. Scikit-Survival 随机生存森林
    # ==========================================
    elif model_type == 'rsf':
        try:
            from sksurv.ensemble import RandomSurvivalForest
        except ImportError:
            print("⚠️ 警告: 未安装 scikit-survival，跳过 RSF 模型。请改用 'xgb_normal' 等其他类型。")
            return None

        y_tr_struct = np.array(
            [(bool(d), y) for d, y in zip(Delta_tr, Y_tr)],
            dtype=[('cens', bool), ('time', float)]  # cens=True代表事件发生
        )
        rsf = RandomSurvivalForest(n_estimators=50, min_samples_split=10, min_samples_leaf=5, n_jobs=-1,
                                   random_state=42)
        rsf.fit(X_tr, y_tr_struct)
        return {'model': rsf, 'type': model_type}

    else:
        raise ValueError(f"不支持的预测模型类型: {model_type}")


def predict_outcomes(X_te, model_dict):
    """
    预测 E[logT | X]
    """
    if model_dict is None:
        return np.zeros(X_te.shape[0])

    model = model_dict['model']
    m_type = model_dict['type']

    # 1. XGBoost 预测解析
    if m_type.startswith('xgb'):
        dmatrix = xgb.DMatrix(X_te)
        # XGBoost 的 survival:aft 返回的是 T 的期望尺度，需要取对数
        T_hat = model.predict(dmatrix)
        return np.log(T_hat + 1e-10)

    # 2. Lifelines 预测解析
    elif m_type in ['lognormal', 'weibull']:
        df_te = pd.DataFrame(X_te, columns=[f'X{i}' for i in range(X_te.shape[1])])
        # Lifelines 预测 T 的期望值
        T_hat = model.predict_expectation(df_te)
        return np.log(T_hat + 1e-10)

    # 3. RSF 预测解析
    elif m_type == 'rsf':
        # RSF 无法直接预测连续时间，通常通过计算风险分数或积分生存曲线求期望时间
        # 对于 sksurv 的 RSF，我们可以对其生存曲线进行粗略积分来近似 E[T]
        surv_funcs = model.predict_survival_function(X_te)
        T_hat = np.zeros(X_te.shape[0])
        for i, fn in enumerate(surv_funcs):
            # 对生存曲线下面积进行离散求和近似 E[T] = \int S(t) dt
            T_hat[i] = np.trapz(fn.y, fn.x)
        return np.log(T_hat + 1e-10)


def fit_and_predict_G(X_tr, Y_tr, Delta_tr, X_te, Y_te, model_type='cox'):
    """
    在训练集训练指定的生存/删失模型，并返回训练集和测试集上的预测未删失概率 G_hat。
    注意：由于我们是对“删失机制”建模，这里的事件是“被删失”(censored = 1 - Delta)。

    支持的 model_type: 'km', 'cox', 'weibull', 'lognormal', 'rsf'
    """
    # ==========================================
    # 1. 数据准备 (Lifelines 格式)
    # ==========================================
    df_tr = pd.DataFrame(X_tr, columns=[f'X{i}' for i in range(X_tr.shape[1])])
    df_tr['Y'] = Y_tr
    df_tr['censored'] = 1 - Delta_tr  # 删失事件指示器

    df_te = pd.DataFrame(X_te, columns=[f'X{i}' for i in range(X_te.shape[1])])

    # ==========================================
    # 内部提取函数：从 Lifelines 预测出的生存曲线矩阵中，提取特定时间点的概率
    # ==========================================
    def extract_lifelines_probs(model, df_features, target_times):
        surv_curves = model.predict_survival_function(df_features)
        times = surv_curves.index.values
        probs = np.zeros(len(target_times))
        for i in range(len(target_times)):
            idx = np.searchsorted(times, target_times[i], side='right') - 1
            # 如果目标时间早于记录的最小时间，生存概率视为 1.0
            probs[i] = surv_curves.iloc[idx, i] if idx >= 0 else 1.0
        return probs

    # ==========================================
    # 2. 根据 type 训练不同模型并预测
    # ==========================================
    model_type = model_type.lower()

    if model_type == 'km':
        # Kaplan-Meier (边际分布，不使用协变量 X)
        kmf = KaplanMeierFitter()
        kmf.fit(Y_tr, event_observed=df_tr['censored'])
        G_tr = np.array([kmf.predict(y) for y in Y_tr])
        G_te = np.array([kmf.predict(y) for y in Y_te])

    elif model_type == 'cox':
        # Cox 比例风险模型 (半参数)
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(df_tr, duration_col="Y", event_col="censored")
        G_tr = extract_lifelines_probs(cph, df_tr.drop(columns=['Y', 'censored']), Y_tr)
        G_te = extract_lifelines_probs(cph, df_te, Y_te)

    elif model_type == 'weibull':
        # Weibull AFT 模型 (参数化)
        weibull = WeibullAFTFitter(penalizer=0.1)
        weibull.fit(df_tr, duration_col="Y", event_col="censored")
        G_tr = extract_lifelines_probs(weibull, df_tr.drop(columns=['Y', 'censored']), Y_tr)
        G_te = extract_lifelines_probs(weibull, df_te, Y_te)

    elif model_type == 'lognormal':
        # Log-Normal AFT 模型 (参数化)
        lognorm = LogNormalAFTFitter(penalizer=0.1)
        lognorm.fit(df_tr, duration_col="Y", event_col="censored")
        G_tr = extract_lifelines_probs(lognorm, df_tr.drop(columns=['Y', 'censored']), Y_tr)
        G_te = extract_lifelines_probs(lognorm, df_te, Y_te)

    elif model_type == 'rsf':
        # 随机生存森林 (机器学习非参数法，需要依赖 scikit-survival)
        try:
            from sksurv.ensemble import RandomSurvivalForest
        except ImportError:
            raise ImportError("使用 'rsf' 需要安装 scikit-survival: pip install scikit-survival")

        # sksurv 要求标签为结构化数组 (structured array)
        y_tr_struct = np.array(
            [(bool(c), y) for c, y in zip(df_tr['censored'], Y_tr)],
            dtype=[('cens', bool), ('time', float)]
        )

        rsf = RandomSurvivalForest(n_estimators=50, min_samples_split=10, min_samples_leaf=5, n_jobs=-1,
                                   random_state=42)
        rsf.fit(X_tr, y_tr_struct)

        def extract_sksurv_probs(model, X_features, target_times):
            # predict_survival_function 返回一个包含阶跃函数的数组
            surv_funcs = model.predict_survival_function(X_features)
            probs = np.zeros(len(target_times))
            for i, fn in enumerate(surv_funcs):
                probs[i] = fn(target_times[i])
            return probs

        G_tr = extract_sksurv_probs(rsf, X_tr, Y_tr)
        G_te = extract_sksurv_probs(rsf, X_te, Y_te)

    else:
        raise ValueError(f"不支持的 model_type: {model_type}")

    # ==========================================
    # 3. 截断极小值，防止后续作为分母时引发数值不稳定
    # ==========================================
    return np.clip(G_tr, 0.05, 1.0), np.clip(G_te, 0.05, 1.0)


# ==============================
# 2. 目标参数估计器 (Score / Sandwich 方差)
# ==============================
def BJ_estimator(X, Y, Delta, log_T_hat, G):
    """
    目标参数估计器 (BJ Estimator)
    """
    # 【核心修复】：将所有输入强制转换为 numpy array，剥离 Pandas 属性
    X = np.asarray(X)
    Y = np.asarray(Y)
    Delta = np.asarray(Delta)
    log_T_hat = np.asarray(log_T_hat)
    G = np.asarray(G)

    log_Y = np.log(Y + 1e-10)
    weights_a = Delta / (G + 1e-8)
    p = X.shape[1]

    def objective(beta):
        loss = np.mean(weights_a * (log_Y - X @ beta) ** 2) + \
               (np.mean((log_T_hat - X @ beta) ** 2) - np.mean(weights_a * (log_T_hat - X @ beta) ** 2))
        return loss

    beta_init = np.zeros(p)
    res_opt = minimize(objective, beta_init, method='BFGS', options={'disp': False})
    beta_hat = res_opt.x

    # 此时 score 是纯 numpy 一维数组
    score = weights_a * (log_Y - X @ beta_hat) + log_T_hat - X @ beta_hat - weights_a * (log_T_hat - X @ beta_hat)

    # 纯 numpy 数组完美支持 [:, None] 增加维度的广播乘法
    res = score[:, None] * X
    M_inv = np.linalg.pinv((X.T @ X) / X.shape[0])
    var = res @ M_inv.T

    # 注意这里原代码是 var**2，对于矩阵乘法计算出的残差，应直接取其列方差或通过夹心估计量计算
    COV = np.mean(var ** 2, axis=0) / len(Y)

    return beta_hat, np.sqrt(COV)


# ==============================
# 3. 数据生成过程 (DGP)
# ==============================
def generate_data(n, true_beta):
    """
    生成 AFT 模型数据: log(T) = X * beta + error
    """
    p = len(true_beta)  # 协变量数量 (减去截距)

    # 1. 生成协变量 X (包含截距项)
    X_covars = np.random.uniform(0, 1, size=(n, p))
    X = X_covars

    # 2. 生成真实生存时间 T
    error = np.random.normal(0, 0.5, size=n)
    log_T = X @ true_beta + error
    T = np.exp(log_T)

    # 3. 生成删失时间 C (设计为与 X 相关，满足依协变量随机删失假设)
    log_C = np.cos(np.pi * 2 * X[:, 0]) + 1 / (1 + np.exp(-X[:, 1] - X[:, 2])) + X[:, 3] - 1.23 + np.random.normal(0, 2, size=n)
    C = np.exp(log_C)

    Y = np.minimum(T, C)
    Delta = (T <= C).astype(int)

    return X, Y, Delta


# ==============================
# 4. 蒙特卡洛模拟主循环
if __name__ == "__main__":
    np.random.seed(111)

    n_samples = 1000
    n_simulations = 200
    K_folds = 2
    true_beta = np.array([-0.5, 0.5, 0.5, -0.5])
    p = len(true_beta)

    models_G = ['km', 'cox', 'weibull', 'lognormal']
    models_f = ['xgb_normal', 'xgb_logistic', 'xgb_extreme', 'lognormal', 'weibull']

    # models_G = ['cox']
    # models_f = ['lognormal']

    # 用于存储所有模拟次数中，每种组合的估计结果
    # 结构: dict[(g_model, f_model)] -> list of dicts (记录每次sim的b_hat和se)
    sim_results = {(g, f): {'b_hat': [], 'se': []} for g in models_G for f in models_f}

    print(f"开始交叉拟合模拟... (共 {len(models_G) * len(models_f)} 种组合)")
    print("=" * 60)

    for sim in range(n_simulations):
        if (sim + 1) % 10 == 0:
            print(f"正在处理第 {sim + 1}/{n_simulations} 次模拟...")

        X, Y, Delta = generate_data(n_samples, true_beta)
        print(np.mean(Delta))
        kf = KFold(n_splits=K_folds, shuffle=True, random_state=sim)

        # 临时存储当前 sim 每一折的结果 (用于 DML1 平均)
        fold_results = {(g, f): {'b': [], 'se': []} for g in models_G for f in models_f}

        for train_idx, test_idx in kf.split(X):
            X_tr, Y_tr, Delta_tr = X[train_idx], Y[train_idx], Delta[train_idx]
            X_te, Y_te, Delta_te = X[test_idx], Y[test_idx], Delta[test_idx]

            # 批量预测当前折的 G
            pred_G = {}
            for g in models_G:
                _, G_te = fit_and_predict_G(X_tr, Y_tr, Delta_tr, X_te, Y_te, model_type=g)
                pred_G[g] = G_te

            # 批量预测当前折的 f
            pred_f = {}
            for f in models_f:
                m_dict = train_predictor(X_tr, Y_tr, Delta_tr, model_type=f)
                log_T_te = predict_outcomes(X_te, m_dict)
                pred_f[f] = log_T_te

            # 交叉组合进行目标参数估计
            for g in models_G:
                for f in models_f:
                    b_hat, se_b = BJ_estimator(X_te, Y_te, Delta_te, pred_f[f], pred_G[g])
                    fold_results[(g, f)]['b'].append(b_hat)
                    fold_results[(g, f)]['se'].append(se_b ** 2)

        # 对当前模拟的各折结果求平均 (DML1 逻辑)，存入总记录
        for g in models_G:
            for f in models_f:
                avg_b = np.mean(fold_results[(g, f)]['b'], axis=0)
                avg_se = np.mean(fold_results[(g, f)]['se'], axis=0) / 2
                sim_results[(g, f)]['b_hat'].append(avg_b)
                sim_results[(g, f)]['se'].append(np.sqrt(avg_se))

    # ==============================
    # 5. 汇总数据并导出为 CSV
    # ==============================
    records = []
    for g in models_G:
        for f in models_f:
            # 提取 50 次模拟的矩阵: shape (M, p)
            b_matrix = np.array(sim_results[(g, f)]['b_hat'])
            se_matrix = np.array(sim_results[(g, f)]['se'])

            est_beta = np.mean(b_matrix, axis=0)
            bias = est_beta - true_beta
            esd = np.std(b_matrix, axis=0, ddof=1)  # 经验标准差
            mean_se = np.mean(se_matrix, axis=0)  # 估计标准误的均值

            # 计算 95% 置信区间覆盖率 (Coverage Probability)
            lower_bound = b_matrix - 1.96 * se_matrix
            upper_bound = b_matrix + 1.96 * se_matrix
            cp = np.mean((true_beta >= lower_bound) & (true_beta <= upper_bound), axis=0)

            for i in range(p):
                records.append({
                    'G_Model': g,
                    'f_Model': f,
                    'Covariate': f'X{i}',
                    'True_Beta': true_beta[i],
                    'Est_Beta': est_beta[i],
                    'Bias': bias[i],
                    'ESD': esd[i],
                    'Mean_SE': mean_se[i],
                    'CP': cp[i]
                })

    df_final = pd.DataFrame(records)

    # 保存为 CSV
    csv_filename = "simulation_results-1000.csv"
    df_final.to_csv(csv_filename, index=False)

    print("=" * 60)
    print(f"所有组合模拟完成！结果已保存至当前目录下的: {csv_filename}")

    # 打印一小部分结果供预览 (以 X0 为例，展示 Bias 对比)
    print("\n[预览] X0 协变量在部分模型组合下的偏差 (Bias):")
    preview = df_final[df_final['Covariate'] == 'X0'][['G_Model', 'f_Model', 'Bias', 'CP']].head(10)
    print(preview.to_string(index=False))

# ==============================
# if __name__ == "__main__":
#     np.random.seed(42)
#
#     # --- 模拟参数设定 ---
#     n_samples = 1000
#     n_simulations = 200
#     K_folds = 2  # 3折交叉拟合
#
#     # 真实参数 (纯协变量，无截距)
#     true_beta = np.array([-0.5, 0.5, 0.5, -0.5])
#     p = len(true_beta)
#
#     results_beta = np.zeros((n_simulations, p))
#     results_se = np.zeros((n_simulations, p))
#     coverage = np.zeros((n_simulations, p))
#     censoring_rates = []
#
#     print(f"开始蒙特卡洛模拟 (引入 {K_folds} 折交叉拟合, 无截距)...")
#     print(f"样本量 (n) = {n_samples}, 模拟次数 (M) = {n_simulations}")
#     print(f"真实的 Beta = {true_beta}\n")
#
#     for sim in range(n_simulations):
#         if (sim + 1) % 50 == 0:
#             print(f"正在处理第 {sim + 1}/{n_simulations} 次模拟...")
#
#         X, Y, Delta = generate_data(n_samples, true_beta)
#         print(1 - np.mean(Delta))
#         censoring_rates.append(1 - np.mean(Delta))
#
#         kf = KFold(n_splits=K_folds, shuffle=True, random_state=sim)
#
#         b_hat_list = []
#         VAR_b_list = []
#
#         for train_idx, test_idx in kf.split(X):
#             # 获取当前折的 A 组 (对应原 tr) 和 B 组 (对应原 te)
#             X_A, Y_A, Delta_A = X[train_idx], Y[train_idx], Delta[train_idx]
#             X_B, Y_B, Delta_B = X[test_idx], Y[test_idx], Delta[test_idx]
#
#             type = 'cox'
#             model_type = 'xgb_logistic'
#             # ==============================================================
#             # 路径 1: 训练集为 A，测试集为 B (等同于您原来的逻辑)
#             # ==============================================================
#             # 步骤 A1: 在 A 上拟合删失机制 G，预测测试集 B (G_B_test用于后续估计)
#             G_A_train, G_B_test = fit_and_predict_G(X_A, Y_A, Delta_A, X_B, Y_B, type)
#             # 路径 2: 交换地位 —— 训练集为 B，测试集为 A
#             # ==============================================================
#             G_B_train, G_A_test = fit_and_predict_G(X_B, Y_B, Delta_B, X_A, Y_A, type)
#
#             model_f_A = train_predictor(X_A, Y_A, Delta_A, model_type)
#             log_T_B = predict_outcomes(X_B, model_f_A)
#             model_f_B = train_predictor(X_B, Y_B, Delta_B,model_type)
#             log_T_A = predict_outcomes(X_A, model_f_B)
#
#             # mis = np.zeros_like(G_B_test)
#
#             b_hat_B, se_b_B = BJ_estimator(X_B, Y_B, Delta_B, log_T_B, G_B_test)
#             b_hat_A, se_b_A = BJ_estimator(X_A, Y_A, Delta_A, log_T_A, G_A_test)
#
#             b_hat_list.append(b_hat_B)
#             VAR_b_list.append(se_b_B ** 2)
#             b_hat_list.append(b_hat_A)
#             VAR_b_list.append(se_b_A ** 2)
#
#         final_b_hat = np.mean(b_hat_list, axis=0)
#         final_VAR_b = np.mean(VAR_b_list, axis=0)
#
#         lower_bound = final_b_hat - 1.96 * np.sqrt(final_VAR_b / 2)
#         upper_bound = final_b_hat + 1.96 * np.sqrt(final_VAR_b / 2)
#         coverage[sim, :] = (true_beta >= lower_bound) & (true_beta <= upper_bound)
#
#         results_beta[sim, :] = final_b_hat
#         results_se[sim, :] = np.sqrt(final_VAR_b / 2)
#         # ==============================
#         # 5. 汇总结果
#         # ==============================
#     df_res = pd.DataFrame({
#         'True Beta': true_beta,
#         'Est Beta': np.mean(results_beta, axis=0),
#         'Bias': np.mean(results_beta, axis=0) - true_beta,
#         'ESD (True SD)': np.std(results_beta, axis=0, ddof=1),
#         'Mean SE (Est SD)': np.mean(results_se, axis=0),
#         'CP (95% CI)': np.mean(coverage, axis=0)
#     }, index=[f'X{i + 1}' for i in range(p)])
#
#     print("\n" + "=" * 60)
#     print(f"模拟结束! 平均删失率: {np.mean(censoring_rates):.2%}")
#     print("=" * 60)
#     print(df_res.round(4))
