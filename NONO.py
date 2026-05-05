import numpy as np
import pandas as pd
import xgboost as xgb
import warnings
from scipy.optimize import minimize
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter, LogNormalAFTFitter
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", category=RuntimeWarning)


def train_predictor(X_tr, Y_tr, Delta_tr, model_type='xgb_normal'):
    model_type = model_type.lower()

    if model_type.startswith('xgb'):
        dist = model_type.split('_')[1]

        y_lower = Y_tr.copy()
        y_upper = Y_tr.copy()
        y_upper[Delta_tr == 0] = np.inf  

        dtrain = xgb.DMatrix(X_tr)
        dtrain.set_float_info('label_lower_bound', y_lower)
        dtrain.set_float_info('label_upper_bound', y_upper)

        params = {
            'eta': 0.05,
            'objective': 'survival:aft',
            'eval_metric': 'aft-nloglik',
            'aft_loss_distribution': dist,  
            'tree_method': 'hist',
            'max_depth': 3
        }
        model = xgb.train(params, dtrain, num_boost_round=50, verbose_eval=False)
        return {'model': model, 'type': model_type}

    elif model_type in ['lognormal', 'weibull']:
        df_tr = pd.DataFrame(X_tr, columns=[f'X{i}' for i in range(X_tr.shape[1])])
        df_tr['Y'] = Y_tr
        df_tr['event'] = Delta_tr  
        if model_type == 'lognormal':
            from lifelines import LogNormalAFTFitter
            fitter = LogNormalAFTFitter(penalizer=0.1)
        else:
            from lifelines import WeibullAFTFitter
            fitter = WeibullAFTFitter(penalizer=0.1)

        fitter.fit(df_tr, duration_col="Y", event_col="event")
        return {'model': fitter, 'type': model_type}

    elif model_type == 'rsf':
        try:
            from sksurv.ensemble import RandomSurvivalForest
        except ImportError:
            return None

        y_tr_struct = np.array(
            [(bool(d), y) for d, y in zip(Delta_tr, Y_tr)],
            dtype=[('cens', bool), ('time', float)]  
        )
        rsf = RandomSurvivalForest(n_estimators=50, min_samples_split=10, min_samples_leaf=5, n_jobs=-1,
                                   random_state=42)
        rsf.fit(X_tr, y_tr_struct)
        return {'model': rsf, 'type': model_type)

def predict_outcomes(X_te, model_dict):
    if model_dict is None:
        return np.zeros(X_te.shape[0])

    model = model_dict['model']
    m_type = model_dict['type']

    if m_type.startswith('xgb'):
        dmatrix = xgb.DMatrix(X_te)
        T_hat = model.predict(dmatrix)
        return np.log(T_hat + 1e-10)

    elif m_type in ['lognormal', 'weibull']:
        df_te = pd.DataFrame(X_te, columns=[f'X{i}' for i in range(X_te.shape[1])])
        T_hat = model.predict_expectation(df_te)
        return np.log(T_hat + 1e-10)

    elif m_type == 'rsf':
        surv_funcs = model.predict_survival_function(X_te)
        T_hat = np.zeros(X_te.shape[0])
        for i, fn in enumerate(surv_funcs):
            T_hat[i] = np.trapz(fn.y, fn.x)
        return np.log(T_hat + 1e-10)


def fit_and_predict_G(X_tr, Y_tr, Delta_tr, X_te, Y_te, model_type='cox'):
    df_tr = pd.DataFrame(X_tr, columns=[f'X{i}' for i in range(X_tr.shape[1])])
    df_tr['Y'] = Y_tr
    df_tr['censored'] = 1 - Delta_tr 

    df_te = pd.DataFrame(X_te, columns=[f'X{i}' for i in range(X_te.shape[1])])
    def extract_lifelines_probs(model, df_features, target_times):
        surv_curves = model.predict_survival_function(df_features)
        times = surv_curves.index.values
        probs = np.zeros(len(target_times))
        for i in range(len(target_times)):
            idx = np.searchsorted(times, target_times[i], side='right') - 1
            probs[i] = surv_curves.iloc[idx, i] if idx >= 0 else 1.0
        return probs

    model_type = model_type.lower()

    if model_type == 'km':
        kmf = KaplanMeierFitter()
        kmf.fit(Y_tr, event_observed=df_tr['censored'])
        G_tr = np.array([kmf.predict(y) for y in Y_tr])
        G_te = np.array([kmf.predict(y) for y in Y_te])

    elif model_type == 'cox':
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(df_tr, duration_col="Y", event_col="censored")
        G_tr = extract_lifelines_probs(cph, df_tr.drop(columns=['Y', 'censored']), Y_tr)
        G_te = extract_lifelines_probs(cph, df_te, Y_te)

    elif model_type == 'weibull':
        weibull = WeibullAFTFitter(penalizer=0.1)
        weibull.fit(df_tr, duration_col="Y", event_col="censored")
        G_tr = extract_lifelines_probs(weibull, df_tr.drop(columns=['Y', 'censored']), Y_tr)
        G_te = extract_lifelines_probs(weibull, df_te, Y_te)

    elif model_type == 'lognormal':
        lognorm = LogNormalAFTFitter(penalizer=0.1)
        lognorm.fit(df_tr, duration_col="Y", event_col="censored")
        G_tr = extract_lifelines_probs(lognorm, df_tr.drop(columns=['Y', 'censored']), Y_tr)
        G_te = extract_lifelines_probs(lognorm, df_te, Y_te)

    elif model_type == 'rsf':
        try:
            from sksurv.ensemble import RandomSurvivalForest

        y_tr_struct = np.array(
            [(bool(c), y) for c, y in zip(df_tr['censored'], Y_tr)],
            dtype=[('cens', bool), ('time', float)]
        )

        rsf = RandomSurvivalForest(n_estimators=50, min_samples_split=10, min_samples_leaf=5, n_jobs=-1,
                                   random_state=42)
        rsf.fit(X_tr, y_tr_struct)

        def extract_sksurv_probs(model, X_features, target_times):
            surv_funcs = model.predict_survival_function(X_features)
            probs = np.zeros(len(target_times))
            for i, fn in enumerate(surv_funcs):
                probs[i] = fn(target_times[i])
            return probs

        G_tr = extract_sksurv_probs(rsf, X_tr, Y_tr)
        G_te = extract_sksurv_probs(rsf, X_te, Y_te)
    return np.clip(G_tr, 0.05, 1.0), np.clip(G_te, 0.05, 1.0)


def BJ_estimator(X, Y, Delta, log_T_hat, G):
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
    score = weights_a * (log_Y - X @ beta_hat) + log_T_hat - X @ beta_hat - weights_a * (log_T_hat - X @ beta_hat)

    res = score[:, None] * X
    M_inv = np.linalg.pinv((X.T @ X) / X.shape[0])
    var = res @ M_inv.T

    COV = np.mean(var ** 2, axis=0) / len(Y)
    return beta_hat, np.sqrt(COV)


def generate_data(n, true_beta):
    p = len(true_beta)  
    X_covars = np.random.uniform(0, 1, size=(n, p))
    X = X_covars

    error = np.random.normal(0, 0.5, size=n)
    log_T = X @ true_beta + error
    T = np.exp(log_T)

    log_C = np.cos(np.pi * 2 * X[:, 0]) + 1 / (1 + np.exp(-X[:, 1] - X[:, 2])) + X[:, 3] - 1.23 + np.random.normal(0, 2, size=n)
    C = np.exp(log_C)

    Y = np.minimum(T, C)
    Delta = (T <= C).astype(int)

    return X, Y, Delta

if __name__ == "__main__":
    np.random.seed(111)

    n_samples = 1000
    n_simulations = 200
    K_folds = 2
    true_beta = np.array([-0.5, 0.5, 0.5, -0.5])
    p = len(true_beta)

    models_G = ['km', 'cox', 'weibull', 'lognormal']
    models_f = ['xgb_normal', 'xgb_logistic', 'xgb_extreme', 'lognormal', 'weibull']
    sim_results = {(g, f): {'b_hat': [], 'se': []} for g in models_G for f in models_f}

    for sim in range(n_simulations):
        X, Y, Delta = generate_data(n_samples, true_beta)
        kf = KFold(n_splits=K_folds, shuffle=True, random_state=sim)
        fold_results = {(g, f): {'b': [], 'se': []} for g in models_G for f in models_f}

        for train_idx, test_idx in kf.split(X):
            X_tr, Y_tr, Delta_tr = X[train_idx], Y[train_idx], Delta[train_idx]
            X_te, Y_te, Delta_te = X[test_idx], Y[test_idx], Delta[test_idx]

            pred_G = {}
            for g in models_G:
                _, G_te = fit_and_predict_G(X_tr, Y_tr, Delta_tr, X_te, Y_te, model_type=g)
                pred_G[g] = G_te

            pred_f = {}
            for f in models_f:
                m_dict = train_predictor(X_tr, Y_tr, Delta_tr, model_type=f)
                log_T_te = predict_outcomes(X_te, m_dict)
                pred_f[f] = log_T_te

            for g in models_G:
                for f in models_f:
                    b_hat, se_b = BJ_estimator(X_te, Y_te, Delta_te, pred_f[f], pred_G[g])
                    fold_results[(g, f)]['b'].append(b_hat)
                    fold_results[(g, f)]['se'].append(se_b ** 2)

        for g in models_G:
            for f in models_f:
                avg_b = np.mean(fold_results[(g, f)]['b'], axis=0)
                avg_se = np.mean(fold_results[(g, f)]['se'], axis=0) / 2
                sim_results[(g, f)]['b_hat'].append(avg_b)
                sim_results[(g, f)]['se'].append(np.sqrt(avg_se))

    records = []
    for g in models_G:
        for f in models_f:
            b_matrix = np.array(sim_results[(g, f)]['b_hat'])
            se_matrix = np.array(sim_results[(g, f)]['se'])

            est_beta = np.mean(b_matrix, axis=0)
            bias = est_beta - true_beta
            esd = np.std(b_matrix, axis=0, ddof=1)  
            mean_se = np.mean(se_matrix, axis=0) 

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

    csv_filename = "simulation_results-1000.csv"
    df_final.to_csv(csv_filename, index=False)

