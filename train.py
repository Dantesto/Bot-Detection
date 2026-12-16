import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

from features import CAT_COLS, create_features, events_in_window
from graph_features import GraphFeatures
from metric import precision_at_recall, recall_at_fpr


DATA_DIR = Path('data')
ARTIFACTS_DIR = Path('artifacts')

SEEDS = [42, 100, 2026, 7, 123]
SPLITS = [
    ('2026-04-09', '2026-04-11'),
    ('2026-04-11', '2026-04-13'),
    ('2026-04-13', '2026-04-15'),
    ('2026-04-15', '2026-04-17'),
]
HOLDOUT_START = '2026-04-17'

CATBOOST_PARAMS = {
    'iterations': 2000,
    'learning_rate': 0.04,
    'depth': 6,
    'l2_leaf_reg': 6.0,
    'loss_function': 'Logloss',
    'eval_metric': 'PRAUC',
    'verbose': False,
}


def fit_predict_catboost(X_tr, y_tr, X_va, y_va=None, cat_cols=None, seeds=SEEDS, fixed_iterations=None):
    preds = []
    best_iters = []
    for s in seeds:
        params = {**CATBOOST_PARAMS, 'random_seed': s, 'cat_features': cat_cols}
        if y_va is None and fixed_iterations is not None:
            params['iterations'] = fixed_iterations

        model = CatBoostClassifier(**params)
        if y_va is not None:
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=120)
            best_iters.append(model.get_best_iteration() + 1)
        else:
            model.fit(X_tr, y_tr)
        preds.append(model.predict_proba(X_va)[:, 1])

    return np.mean(preds, axis=0), best_iters


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(
        DATA_DIR / 'train.csv',
        parse_dates=['cookie_created_at', 'window_start_ts', 'window_end_ts'],
    )
    events = pd.read_csv(DATA_DIR / 'events.csv.gz', parse_dates=['event_ts'])
    events = events.sort_values(by=['cookie_id', 'event_ts']).reset_index(drop=True)

    ev_tr = events_in_window(events, train)
    ev_tr_dedup = ev_tr.drop_duplicates()

    train_x = create_features(ev_tr, train)
    train_y = ev_tr.groupby('cookie_id')['target'].first().loc[train_x.index]
    window_start = train.set_index('cookie_id').loc[train_x.index, 'window_start_ts']
    cat_cols = [c for c in CAT_COLS if c in train_x.columns]

    print(f'Обучающая матрица (без графа): {train_x.shape}')

    cv_prs, cv_aps, cv_iters = [], [], []
    for start, end in SPLITS:
        is_tr = window_start.lt(start).values
        is_va = (window_start.ge(start) & window_start.lt(end)).values
        tr_ids, va_ids = train_x.index[is_tr], train_x.index[is_va]

        graph = GraphFeatures()
        g_tr = graph.fit_transform_lodo(ev_tr_dedup, tr_ids)
        g_va = graph.transform(ev_tr_dedup, va_ids)

        X_tr_f = pd.concat([train_x.loc[tr_ids], g_tr], axis=1)
        X_va_f = pd.concat([train_x.loc[va_ids], g_va], axis=1)
        y_tr_f, y_va_f = train_y.loc[tr_ids], train_y.loc[va_ids]

        p_va, iters = fit_predict_catboost(X_tr_f, y_tr_f, X_va_f, y_va_f, cat_cols=cat_cols)
        pr = precision_at_recall(y_va_f, p_va)
        ap = average_precision_score(y_va_f, p_va)
        cv_prs.append(pr)
        cv_aps.append(ap)
        cv_iters.extend(iters)
        print(f'{start}..{end} | P@R0.7: {pr:.4f} | PR-AUC: {ap:.4f} | median iter: {int(np.median(iters))}')

    cv_pr_mean = float(np.mean(cv_prs))
    cv_ap_mean = float(np.mean(cv_aps))
    final_iterations = max(int(round(np.median(cv_iters))), 250)
    print(f'CV среднее ({len(SEEDS)} seeds) | P@R0.7: {cv_pr_mean:.4f} | PR-AUC: {cv_ap_mean:.4f}')
    print(f'Число итераций для обучения без валидации: {final_iterations}')

    # проверка на отложенном holdout
    tr_mask = window_start.lt(HOLDOUT_START).values
    ho_mask = window_start.ge(HOLDOUT_START).values
    tr_ids_ho, ho_ids = train_x.index[tr_mask], train_x.index[ho_mask]

    graph_ho = GraphFeatures()
    g_tr_ho = graph_ho.fit_transform_lodo(ev_tr_dedup, tr_ids_ho)
    g_ho = graph_ho.transform(ev_tr_dedup, ho_ids)

    X_tr_ho = pd.concat([train_x.loc[tr_ids_ho], g_tr_ho], axis=1)
    X_ho = pd.concat([train_x.loc[ho_ids], g_ho], axis=1)
    y_ho = train_y.loc[ho_ids]

    p_ho, _ = fit_predict_catboost(
        X_tr_ho, train_y.loc[tr_ids_ho], X_ho, y_va=None,
        cat_cols=cat_cols, fixed_iterations=final_iterations,
    )
    ho_pr = precision_at_recall(y_ho, p_ho)
    ho_ap = float(average_precision_score(y_ho, p_ho))
    ho_r_fpr = recall_at_fpr(y_ho, p_ho, fpr=0.01)
    print(f'Holdout (>= {HOLDOUT_START}) | P@R0.7: {ho_pr:.4f} | PR-AUC: {ho_ap:.4f} | R@FPR0.01: {ho_r_fpr:.4f}')

    # финальное обучение на всем train и сохранение артефактов
    graph_full = GraphFeatures()
    g_full = graph_full.fit_transform_lodo(ev_tr_dedup, train_x.index)
    X_full = pd.concat([train_x, g_full], axis=1)

    model_files = []
    for s in SEEDS:
        params = {
            **CATBOOST_PARAMS,
            'iterations': final_iterations,
            'random_seed': s,
            'cat_features': cat_cols,
        }
        model = CatBoostClassifier(**params)
        model.fit(X_full, train_y)
        fname = f'catboost_seed_{s}.cbm'
        model.save_model(str(ARTIFACTS_DIR / fname))
        model_files.append(fname)

    graph_full.save(ARTIFACTS_DIR / 'graph_features.pkl')
    train[['cookie_id', 'cookie_created_at', 'window_end_ts']].to_csv(
        ARTIFACTS_DIR / 'train_meta.csv',
        index=False,
    )

    config = {
        'feature_cols': X_full.columns.tolist(),
        'cat_cols': cat_cols,
        'seeds': SEEDS,
        'model_files': model_files,
        'catboost_params': CATBOOST_PARAMS,
        'final_iterations': final_iterations,
        'cv_p_at_r07': round(cv_pr_mean, 4),
        'cv_pr_auc': round(cv_ap_mean, 4),
        'holdout_p_at_r07': round(ho_pr, 4),
        'holdout_pr_auc': round(ho_ap, 4),
    }
    with open(ARTIFACTS_DIR / 'model_config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f'Сохранено моделей: {len(model_files)} в {ARTIFACTS_DIR}/')


if __name__ == '__main__':
    main()
