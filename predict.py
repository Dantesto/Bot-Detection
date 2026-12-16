import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from features import create_features, events_in_window
from graph_features import GraphFeatures


DATA_DIR = Path('data')
ARTIFACTS_DIR = Path('artifacts')
OUTPUT_PATH = Path('submission.csv')


def main():
    with open(ARTIFACTS_DIR / 'model_config.json', 'r', encoding='utf-8') as f:
        config = json.load(f)

    graph = GraphFeatures.load(ARTIFACTS_DIR / 'graph_features.pkl')
    train_meta = pd.read_csv(
        ARTIFACTS_DIR / 'train_meta.csv',
        parse_dates=['cookie_created_at', 'window_end_ts'],
    )

    test = pd.read_csv(
        DATA_DIR / 'test.csv',
        parse_dates=['cookie_created_at', 'window_start_ts', 'window_end_ts'],
    )
    events = pd.read_csv(DATA_DIR / 'events.csv.gz', parse_dates=['event_ts'])
    events = events.sort_values(by=['cookie_id', 'event_ts']).reset_index(drop=True)

    ev_te = events_in_window(events, test)
    ev_te_dedup = ev_te.drop_duplicates()

    test_x = create_features(ev_te, test, history_meta=train_meta)
    g_test = graph.transform(ev_te_dedup, test_x.index)
    X_test = pd.concat([test_x, g_test], axis=1)

    feature_cols = config['feature_cols']
    X_test = X_test.reindex(columns=feature_cols)

    preds = []
    for fname in config['model_files']:
        model = CatBoostClassifier()
        model.load_model(str(ARTIFACTS_DIR / fname))
        preds.append(model.predict_proba(X_test)[:, 1])

    final_score = np.mean(preds, axis=0)

    submission = pd.DataFrame({
        'cookie_id': X_test.index,
        'score': final_score,
    })
    # возвращаем исходный порядок cookie_id из test.csv
    submission = test[['cookie_id']].merge(submission, on='cookie_id', how='left')

    assert len(submission) == len(test)
    assert submission['cookie_id'].is_unique
    assert submission['score'].notna().all()
    assert submission['score'].between(0, 1).all()

    submission.to_csv(OUTPUT_PATH, index=False)
    print(f'Сохранен файл {OUTPUT_PATH} ({len(submission)} строк)')
    print(submission.head())
    print(submission['score'].describe())


if __name__ == '__main__':
    main()
