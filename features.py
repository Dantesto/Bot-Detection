import re
import numpy as np
import pandas as pd


CAT_COLS = [
    'main_platform',
    'main_ua',
    'main_category',
    'first_event',
    'last_event',
    'ua_group',
    'ua_os',
]

EXPECTED_EVENTS = [
    'contact_chat_open',
    'contact_message_sent',
    'contact_phone_show',
    'favorite_add',
    'item_view',
    'login',
    'photo_swipe',
    'search_results_view',
    'seller_page_view',
]


def events_in_window(events_df, meta_df):
    ev = events_df.merge(meta_df, on='cookie_id', how='inner')
    return ev[(ev['window_start_ts'] <= ev['event_ts']) & (ev['event_ts'] < ev['window_end_ts'])]


def cnt_features(events_df):
    features = events_df.groupby('cookie_id').agg(
        total_events=('event_name', 'count'),
        unique_items=('item_id', 'nunique'),
        unique_categories=('item_category', 'nunique'),
        unique_locations=('item_location', 'nunique'),
    )
    features['unique_items_per_event'] = features['unique_items'] / features['total_events']
    features['unique_categories_per_event'] = features['unique_categories'] / features['total_events']
    features['unique_locations_per_event'] = features['unique_locations'] / features['total_events']
    return features


def entropy_features(events_df):
    cols = ['event_name', 'item_category', 'item_location', 'seller_type']
    features = pd.DataFrame(index=events_df['cookie_id'].unique())
    for col in cols:
        counts = events_df.loc[events_df[col].notna(), ['cookie_id', col]].groupby(['cookie_id', col]).size()
        p = counts / counts.groupby('cookie_id').transform('sum')
        entropy = -(p * np.log2(p)).groupby('cookie_id').sum().rename(f'{col}_entropy')
        features = features.join(entropy)
    return features


def search_features(events_df):
    search = events_df[events_df['event_name'] == 'search_results_view'].copy()
    if search.empty:
        cols = [
            'search_page_std', 'search_page_median', 'search_page_mean', 'search_page_max',
            'search_count', 'search_unique_queries', 'query_mode_ratio', 'unique_queries_per_search',
        ]
        return pd.DataFrame(index=events_df['cookie_id'].unique(), columns=cols, dtype=float)

    features = search.groupby('cookie_id').agg(
        search_page_std=('search_page', 'std'),
        search_page_median=('search_page', 'median'),
        search_page_mean=('search_page', 'mean'),
        search_page_max=('search_page', 'max'),
        search_count=('search_query', 'size'),
        search_unique_queries=('search_query', 'nunique'),
    )
    q_max = search.groupby(['cookie_id', 'search_query']).size().groupby('cookie_id').max()
    features['query_mode_ratio'] = q_max / features['search_count'].clip(lower=1)
    features['unique_queries_per_search'] = features['search_unique_queries'] / features['search_count'].clip(lower=1)
    return features


def event_name_features(events_df):
    ev = events_df.copy()
    event_cnt = pd.crosstab(ev['cookie_id'], ev['event_name']).reindex(columns=EXPECTED_EVENTS, fill_value=0)
    event_cnt = event_cnt.add_suffix('_cnt')
    event_ratio = event_cnt.div(event_cnt.sum(axis=1), axis=0).add_suffix('_ratio')
    return pd.concat([event_cnt, event_ratio], axis=1)


def time_features(events_df):
    ev = events_df.copy()
    ev['time_diff_sec'] = ev.groupby('cookie_id')['event_ts'].diff().dt.total_seconds()
    ev['is_night'] = ev['event_ts'].dt.hour.between(0, 5).astype(int)
    ev['cookie_age_days'] = (ev['window_start_ts'] - ev['cookie_created_at']).dt.total_seconds() / (24 * 3600)

    features = ev.groupby('cookie_id').agg(
        mean_time_diff=('time_diff_sec', 'mean'),
        std_time_diff=('time_diff_sec', 'std'),
        median_time_diff=('time_diff_sec', 'median'),
        min_time_diff=('time_diff_sec', 'min'),
        max_time_diff=('time_diff_sec', 'max'),
        time_diff_q10=('time_diff_sec', lambda x: x.quantile(0.10)),
        time_diff_q25=('time_diff_sec', lambda x: x.quantile(0.25)),
        time_diff_q75=('time_diff_sec', lambda x: x.quantile(0.75)),
        time_diff_q90=('time_diff_sec', lambda x: x.quantile(0.90)),
        session_start=('event_ts', 'min'),
        session_end=('event_ts', 'max'),
        night_ratio=('is_night', 'mean'),
        cookie_age_days=('cookie_age_days', 'first'),
    )
    features['zero_time_diff_count'] = ev['time_diff_sec'].eq(0).groupby(ev['cookie_id']).sum()
    for sec in [1, 2, 5, 10, 30, 60]:
        features[f'time_diff_le{sec}_ratio'] = (
            ev['time_diff_sec'].le(sec)
            .where(ev['time_diff_sec'].notna())
            .groupby(ev['cookie_id'])
            .mean()
            .astype(float)
        )
    features['time_diff_cv'] = features['std_time_diff'] / features['mean_time_diff'].clip(lower=1e-6)

    for sec in [60, 300]:
        bucket = ev['event_ts'].dt.floor(f'{sec}s')
        epb = ev.groupby(['cookie_id', bucket]).size()
        features[f'max_events_per_{sec}s'] = epb.groupby('cookie_id').max()
        features[f'mean_events_per_{sec}s'] = epb.groupby('cookie_id').mean()
        features[f'high_activity_per_{sec}s'] = epb.gt(3).groupby('cookie_id').sum()
        features[f'busiest_{sec}s_ratio'] = features[f'max_events_per_{sec}s'] / epb.groupby('cookie_id').sum()

    w_start = ev.groupby('cookie_id')['window_start_ts'].first()
    w_end = ev.groupby('cookie_id')['window_end_ts'].first()
    features['session_duration_sec'] = (features['session_end'] - features['session_start']).dt.total_seconds()
    features['first_event_offset'] = (features['session_start'] - w_start).dt.total_seconds()
    features['last_event_offset'] = (features['session_end'] - w_start).dt.total_seconds()
    features['last_event_offset_to_window_end'] = (w_end - features['session_end']).dt.total_seconds()

    total_ev = ev.groupby('cookie_id').size()
    features['events_per_second_on_session'] = total_ev / features['session_duration_sec'].clip(lower=1)
    features['events_per_hour_on_window'] = total_ev / ((w_end - w_start).dt.total_seconds() / 3600)
    return features.drop(columns=['session_start', 'session_end'])


def user_agent_and_platform_features(events_df):
    ev = events_df.copy()
    ev['ua_length'] = ev['user_agent'].str.len()
    features = ev.groupby('cookie_id').agg(
        ua_length_mean=('ua_length', 'mean'),
        ua_length_std=('ua_length', 'std'),
        ua_length_min=('ua_length', 'min'),
        ua_length_max=('ua_length', 'max'),
        ua_length_nunique=('ua_length', 'nunique'),
    )
    for sus in ['curl', 'scrapy', 'python', 'go-http', 'node', 'spider', 'headless']:
        features[f'ua_contains_{sus}'] = (
            ev.groupby('cookie_id')['user_agent']
            .apply(lambda x: x.str.contains(sus, case=False, na=False).any())
            .astype(int)
        )
    ev['platform_norm'] = ev['platform'].str.lower().replace('iphone', 'ios')
    features['platform_unique'] = ev.groupby('cookie_id')['platform_norm'].nunique()
    return features


def pointer_features(events_df):
    ev = events_df.copy()
    ev['has_pointer'] = ev['pointer_x'].notna().astype(int)
    features = ev.groupby('cookie_id').agg(
        pointer_count=('has_pointer', 'sum'),
        pointer_ratio=('has_pointer', 'mean'),
        std_pointer_x=('pointer_x', 'std'),
        std_pointer_y=('pointer_y', 'std'),
        pointer_nunique=('pointer_x', 'nunique'),
    )
    points = ev.loc[ev['pointer_x'].notna(), ['cookie_id', 'pointer_x', 'pointer_y']].copy()
    if points.empty:
        for col in [
            'pointer_move_mean', 'pointer_move_median', 'pointer_move_max',
            'pointer_move_std', 'pointer_total_distance',
        ]:
            features[col] = np.nan
        return features

    points['dx'] = points.groupby('cookie_id')['pointer_x'].diff()
    points['dy'] = points.groupby('cookie_id')['pointer_y'].diff()
    points['distance'] = np.sqrt(points['dx'].pow(2) + points['dy'].pow(2))
    move_features = points.groupby('cookie_id').agg(
        pointer_move_mean=('distance', 'mean'),
        pointer_move_median=('distance', 'median'),
        pointer_move_max=('distance', 'max'),
        pointer_move_std=('distance', 'std'),
        pointer_total_distance=('distance', 'sum'),
    )
    return features.join(move_features)


def dup_features(events_df):
    ev = events_df.copy()
    ev['is_duplicate'] = ev.duplicated(keep='first').astype(int)
    return ev.groupby('cookie_id').agg(dup_count=('is_duplicate', 'sum'))


def tech_features_v2(events_df):
    ev = events_df.copy()
    ev['plat_clean'] = ev['platform'].str.lower().replace({'desktop': 'web', 'iphone': 'ios'})
    ev['has_ptr'] = ev['pointer_x'].notna().astype(int)
    ev['ua_has_okhttp'] = ev['user_agent'].str.contains('okhttp', case=False, na=False).astype(int)

    f = ev.groupby('cookie_id').agg(
        ua_nunique=('user_agent', 'nunique'),
        platform_raw_nunique=('platform', 'nunique'),
        ua_has_okhttp=('ua_has_okhttp', 'max'),
        has_any_ptr=('has_ptr', 'max'),
    )
    f['main_platform'] = ev.groupby('cookie_id')['plat_clean'].agg(lambda x: x.mode().iloc[0])
    f['main_ua'] = ev.groupby('cookie_id')['user_agent'].agg(lambda x: x.mode().iloc[0])
    f['is_web'] = (f['main_platform'] == 'web').astype(int)
    f['is_android'] = (f['main_platform'] == 'android').astype(int)
    f['is_ios'] = (f['main_platform'] == 'ios').astype(int)
    f['is_web_no_ptr'] = ((f['is_web'] == 1) & (f['has_any_ptr'] == 0)).astype(int)

    iv = ev[ev['event_name'] == 'item_view']
    f['ptr_ratio_on_item_view'] = iv.groupby('cookie_id')['has_ptr'].mean()
    return f


def funnel_features_v2(events_df):
    ev = events_df.copy()
    cnt = pd.crosstab(ev['cookie_id'], ev['event_name']).reindex(columns=EXPECTED_EVENTS, fill_value=0)

    total = ev.groupby('cookie_id').size()
    f = pd.DataFrame(index=cnt.index)
    f['conv_swipe_per_view'] = cnt['photo_swipe'] / (cnt['item_view'] + 1)
    f['conv_fav_per_view'] = cnt['favorite_add'] / (cnt['item_view'] + 1)
    f['conv_phone_per_view'] = cnt['contact_phone_show'] / (cnt['item_view'] + 1)
    f['conv_view_per_search'] = cnt['item_view'] / (cnt['search_results_view'] + 1)
    f['conv_msg_per_chat'] = cnt['contact_message_sent'] / (cnt['contact_chat_open'] + 1)
    f['human_engagement_cnt'] = (
        cnt['photo_swipe'] + cnt['favorite_add'] + cnt['contact_chat_open'] + cnt['contact_message_sent']
    )
    f['human_engagement_ratio'] = f['human_engagement_cnt'] / total
    f['passive_browse_ratio'] = (cnt['item_view'] + cnt['search_results_view']) / total

    g = ev.groupby('cookie_id')
    f['first_event'] = g['event_name'].first().fillna('missing')
    f['last_event'] = g['event_name'].last().fillna('missing')
    f['main_category'] = (
        ev.dropna(subset=['item_category'])
        .groupby('cookie_id')['item_category']
        .agg(lambda x: x.mode().iloc[0])
        .reindex(f.index)
        .fillna('missing')
    )
    for col in ['item_category', 'item_location']:
        vc = ev.dropna(subset=[col]).groupby(['cookie_id', col]).size()
        f[f'{col}_mode_ratio'] = (vc.groupby('cookie_id').max() / vc.groupby('cookie_id').sum()).reindex(f.index)
    f['item_category_null_ratio'] = ev['item_category'].isna().groupby(ev['cookie_id']).mean()

    items = ev[ev['item_id'].notna()].copy()
    f['seller_pro_ratio'] = items['seller_type'].eq('pro').groupby(items['cookie_id']).mean().reindex(f.index)
    f['seller_private_ratio'] = items['seller_type'].eq('private').groupby(items['cookie_id']).mean().reindex(f.index)
    f['seller_null_ratio'] = items['seller_type'].isna().groupby(items['cookie_id']).mean().reindex(f.index)

    item_cnt = items.groupby('cookie_id')['item_id'].size()
    item_nunique = items.groupby('cookie_id')['item_id'].nunique()
    f['item_repeat_ratio'] = ((item_cnt - item_nunique) / item_cnt.clip(lower=1)).reindex(f.index)
    items['item_diff'] = items.groupby('cookie_id')['item_id'].diff()
    f['item_diff_pos_ratio'] = (
        items['item_diff'].gt(0).where(items['item_diff'].notna())
        .groupby(items['cookie_id']).mean().astype(float).reindex(f.index)
    )

    ev['is_new_run'] = (ev['event_name'] != ev.groupby('cookie_id')['event_name'].shift()).astype(int)
    ev['run_id'] = ev.groupby('cookie_id')['is_new_run'].cumsum()
    f['max_same_event_streak'] = ev.groupby(['cookie_id', 'run_id']).size().groupby('cookie_id').max()

    srch = ev[ev['event_name'] == 'search_results_view'].copy()
    if srch.empty:
        f['search_seq_page_ratio'] = np.nan
    else:
        srch['same_q'] = srch['search_query'].eq(srch.groupby('cookie_id')['search_query'].shift())
        srch['page_step1'] = srch['same_q'] & srch.groupby('cookie_id')['search_page'].diff().eq(1)
        f['search_seq_page_ratio'] = srch.groupby('cookie_id')['page_step1'].mean().reindex(f.index)
    return f


def session_features_v2(events_df):
    ev = events_df.copy()
    ev['dt'] = ev.groupby('cookie_id')['event_ts'].diff().dt.total_seconds()
    ev['new_sess'] = (ev['dt'].isna() | (ev['dt'] > 900)).astype(int)
    ev['sess_id'] = ev.groupby('cookie_id')['new_sess'].cumsum()

    sess = ev.groupby(['cookie_id', 'sess_id']).agg(
        s_events=('event_ts', 'size'),
        s_start=('event_ts', 'min'),
        s_end=('event_ts', 'max'),
    )
    sess['s_dur'] = (sess['s_end'] - sess['s_start']).dt.total_seconds()

    f = sess.groupby('cookie_id').agg(
        n_sessions=('s_events', 'size'),
        sess_events_mean=('s_events', 'mean'),
        sess_events_max=('s_events', 'max'),
        sess_dur_mean=('s_dur', 'mean'),
        sess_dur_max=('s_dur', 'max'),
        sess_dur_sum=('s_dur', 'sum'),
    )
    f['active_events_per_sec'] = ev.groupby('cookie_id').size() / f['sess_dur_sum'].clip(lower=1)

    in_s = ev[ev['dt'].notna() & (ev['dt'] <= 900)].copy()
    f_in = in_s.groupby('cookie_id').agg(
        in_sess_dt_mean=('dt', 'mean'),
        in_sess_dt_std=('dt', 'std'),
        in_sess_dt_median=('dt', 'median'),
        in_sess_dt_q10=('dt', lambda x: x.quantile(0.10)),
        in_sess_dt_q90=('dt', lambda x: x.quantile(0.90)),
    )
    f_in['in_sess_dt_cv'] = f_in['in_sess_dt_std'] / f_in['in_sess_dt_mean'].clip(lower=1e-6)
    dt_vc = in_s.groupby(['cookie_id', 'dt']).size()
    f_in['in_sess_dt_mode_ratio'] = dt_vc.groupby('cookie_id').max() / dt_vc.groupby('cookie_id').sum()

    ev['hour'] = ev['event_ts'].dt.hour
    h_vc = ev.groupby(['cookie_id', 'hour']).size()
    h_p = h_vc / h_vc.groupby('cookie_id').transform('sum')
    f['hour_entropy'] = -(h_p * np.log2(h_p)).groupby('cookie_id').sum()

    first_ts = ev.groupby('cookie_id')['event_ts'].min()
    created_ts = ev.groupby('cookie_id')['cookie_created_at'].first()
    f['hours_from_create_to_first_event'] = (first_ts - created_ts).dt.total_seconds() / 3600
    return f.join(f_in)


def pointer_features_v2(events_df):
    pts = events_df.loc[events_df['pointer_x'].notna(), ['cookie_id', 'event_ts', 'pointer_x', 'pointer_y']].copy()
    if pts.empty:
        cols = [
            'ptr_x_mean', 'ptr_y_mean', 'ptr_x_max', 'ptr_y_min', 'ptr_y_max',
            'ptr_x_range', 'ptr_y_range', 'ptr_bbox_area', 'ptr_std_ratio_xy',
            'ptr_x_min_cnt', 'ptr_x_max_cnt', 'ptr_x_min_ratio', 'ptr_x_max_ratio',
            'ptr_y_min_cnt', 'ptr_y_min_ratio', 'ptr_y_max_ratio',
            'ptr_x_zero_cnt', 'ptr_y_zero_cnt', 'ptr_zero_any_ratio',
            'ptr_unique_xy_ratio', 'ptr_axis_aligned_ratio',
            'ptr_speed_mean', 'ptr_speed_median', 'ptr_speed_max',
        ]
        return pd.DataFrame(index=events_df['cookie_id'].unique(), columns=cols, dtype=float)

    g = pts.groupby('cookie_id')
    f = g.agg(
        ptr_x_mean=('pointer_x', 'mean'),
        ptr_y_mean=('pointer_y', 'mean'),
        _ptr_x_min=('pointer_x', 'min'),
        ptr_x_max=('pointer_x', 'max'),
        ptr_y_min=('pointer_y', 'min'),
        ptr_y_max=('pointer_y', 'max'),
        _ptr_x_std=('pointer_x', 'std'),
        _ptr_y_std=('pointer_y', 'std'),
        _ptr_cnt=('pointer_x', 'size'),
    )
    f['ptr_x_range'] = f['ptr_x_max'] - f['_ptr_x_min']
    f['ptr_y_range'] = f['ptr_y_max'] - f['ptr_y_min']
    f['ptr_bbox_area'] = f['ptr_x_range'] * f['ptr_y_range']
    f['ptr_std_ratio_xy'] = f['_ptr_x_std'] / f['_ptr_y_std'].clip(lower=1e-3)

    for axis in ['x', 'y']:
        col = f'pointer_{axis}'
        c_min = g[col].transform('min')
        c_max = g[col].transform('max')
        min_cnt = (pts[col] == c_min).groupby(pts['cookie_id']).sum().astype(float)
        max_cnt = (pts[col] == c_max).groupby(pts['cookie_id']).sum().astype(float)
        f[f'ptr_{axis}_min_cnt'] = min_cnt
        if axis == 'x':
            f['ptr_x_max_cnt'] = max_cnt
        f[f'ptr_{axis}_min_ratio'] = min_cnt / f['_ptr_cnt']
        f[f'ptr_{axis}_max_ratio'] = max_cnt / f['_ptr_cnt']

    is_x0 = pts['pointer_x'] == 0
    is_y0 = pts['pointer_y'] == 0
    f['ptr_x_zero_cnt'] = is_x0.groupby(pts['cookie_id']).sum().astype(float)
    f['ptr_y_zero_cnt'] = is_y0.groupby(pts['cookie_id']).sum().astype(float)
    f['ptr_zero_any_ratio'] = (is_x0 | is_y0).groupby(pts['cookie_id']).mean().astype(float)

    pts['xy'] = pts['pointer_x'].astype(int).astype(str) + '_' + pts['pointer_y'].astype(int).astype(str)
    f['ptr_unique_xy_ratio'] = pts.groupby('cookie_id')['xy'].nunique() / f['_ptr_cnt']

    pts['dx'] = g['pointer_x'].diff()
    pts['dy'] = g['pointer_y'].diff()
    pts['dt'] = g['event_ts'].diff().dt.total_seconds()
    pts['dist'] = np.sqrt(pts['dx'].pow(2) + pts['dy'].pow(2))
    pts['speed'] = pts['dist'] / pts['dt'].clip(lower=1)

    valid_m = pts['dx'].notna()
    f['ptr_axis_aligned_ratio'] = ((pts['dx'] == 0) | (pts['dy'] == 0)).where(valid_m).groupby(pts['cookie_id']).mean().astype(float)
    f['ptr_speed_mean'] = pts.groupby('cookie_id')['speed'].mean()
    f['ptr_speed_median'] = pts.groupby('cookie_id')['speed'].median()
    f['ptr_speed_max'] = pts.groupby('cookie_id')['speed'].max()

    return f.drop(columns=['_ptr_x_min', '_ptr_x_std', '_ptr_y_std', '_ptr_cnt']).reindex(events_df['cookie_id'].unique())


def cohort_features_v2(events_df):
    ev = events_df.copy()
    ev['window_day'] = ev['window_start_ts'].dt.floor('D')
    c = ev.groupby('cookie_id').agg(
        window_day=('window_day', 'first'),
        created_at=('cookie_created_at', 'first'),
    )
    f = pd.DataFrame(index=c.index)

    c_sorted = c.sort_values(['window_day', 'created_at'])
    prev_diff = c_sorted.groupby('window_day')['created_at'].diff().dt.total_seconds()
    next_diff = -c_sorted.groupby('window_day')['created_at'].diff(-1).dt.total_seconds()
    f['nearest_created_sec'] = np.minimum(prev_diff.fillna(1e9), next_diff.fillna(1e9)).reindex(c.index)

    item_pop = (
        ev.dropna(subset=['item_id'])
        .groupby(['window_day', 'item_id'])['cookie_id']
        .nunique()
        .rename('item_day_cookies')
    )
    ev_pop = ev.dropna(subset=['item_id']).merge(item_pop, on=['window_day', 'item_id'], how='left')
    f['mean_item_popularity'] = ev_pop.groupby('cookie_id')['item_day_cookies'].mean()
    f['max_item_popularity'] = ev_pop.groupby('cookie_id')['item_day_cookies'].max()
    return f


def ua_contrast_features(events_df):
    ev = events_df.copy()

    def classify_ua(ua):
        u = str(ua).lower()
        if 'headlesschrome' in u:
            return 'headless'
        if 'okhttp' in u:
            return 'avito_okhttp'
        if any(k in u for k in ['scrapy', 'curl', 'node-fetch', 'python-', 'go-http', 'spider']):
            return 'script_http'
        if 'android' in u:
            return 'android_browser'
        if 'iphone' in u or 'ipad' in u or 'mobile safari' in u:
            return 'ios_browser'
        if 'yabrowser' in u:
            return 'desktop_yandex'
        if 'firefox' in u:
            return 'desktop_firefox'
        if 'chrome' in u:
            return 'desktop_chrome'
        return 'other'

    def extract_os(ua):
        u = str(ua).lower()
        if 'windows' in u:
            return 'windows'
        if 'mac os x' in u or 'macintosh' in u:
            return 'macos'
        if 'android' in u:
            return 'android'
        if 'iphone' in u or 'ipad' in u:
            return 'ios'
        if 'linux' in u or 'x11' in u:
            return 'linux'
        return 'other'

    def extract_major_ver(ua):
        m = re.search(r'(?:Chrome|HeadlessChrome|Firefox|Avito)/(\d+)', str(ua))
        return float(m.group(1)) if m else np.nan

    uniq_ua = pd.Series(ev['user_agent'].unique())
    ev['ua_group'] = ev['user_agent'].map(dict(zip(uniq_ua, uniq_ua.map(classify_ua))))
    ev['ua_os'] = ev['user_agent'].map(dict(zip(uniq_ua, uniq_ua.map(extract_os))))
    ev['ua_major_ver'] = ev['user_agent'].map(dict(zip(uniq_ua, uniq_ua.map(extract_major_ver))))
    ev['ua_is_sus_any'] = ev['ua_group'].isin(['headless', 'avito_okhttp', 'script_http']).astype(int)

    g = ev.groupby('cookie_id')
    f = pd.DataFrame(index=g.size().index)
    f['ua_group'] = g['ua_group'].agg(lambda x: x.mode().iloc[0])
    f['ua_os'] = g['ua_os'].agg(lambda x: x.mode().iloc[0])
    f['ua_os_nunique'] = g['ua_os'].nunique()
    f['ua_group_nunique'] = g['ua_group'].nunique()
    f['ua_major_ver_mean'] = g['ua_major_ver'].mean()
    f['ua_major_ver_min'] = g['ua_major_ver'].min()
    f['ua_is_sus_any'] = g['ua_is_sus_any'].max()
    f['ua_sus_ratio'] = g['ua_is_sus_any'].mean()

    f['loc_to_cat_nunique_ratio'] = g['item_location'].nunique() / (g['item_category'].nunique() + 0.5)
    for col in ['item_category', 'item_location']:
        vc = ev.dropna(subset=[col]).groupby(['cookie_id', col]).size()
        p = vc / vc.groupby('cookie_id').transform('sum')
        f[f'_{col}_ent'] = -(p * np.log2(p)).groupby('cookie_id').sum().reindex(f.index)
        f[f'_{col}_mode'] = (vc.groupby('cookie_id').max() / vc.groupby('cookie_id').sum()).reindex(f.index)

    f['loc_minus_cat_entropy'] = f['_item_location_ent'] - f['_item_category_ent']
    f['loc_div_cat_entropy'] = f['_item_location_ent'] / (f['_item_category_ent'] + 0.1)
    f['cat_minus_loc_mode_ratio'] = f['_item_category_mode'] - f['_item_location_mode']
    f = f.drop(columns=['_item_category_ent', '_item_location_ent', '_item_category_mode', '_item_location_mode'])

    for sec in [10, 30]:
        bucket = ev['event_ts'].dt.floor(f'{sec}s')
        epb = ev.groupby(['cookie_id', bucket]).size()
        f[f'max_events_per_{sec}s'] = epb.groupby('cookie_id').max()
        f[f'mean_events_per_{sec}s'] = epb.groupby('cookie_id').mean()
    return f


def global_wave_features(meta_df, history_meta=None):
    cols = ['cookie_id', 'cookie_created_at', 'window_end_ts']
    target_ids = meta_df['cookie_id'].drop_duplicates().values

    if history_meta is not None:
        m = pd.concat([history_meta[cols], meta_df[cols]], ignore_index=True).drop_duplicates('cookie_id', keep='last')
    else:
        m = meta_df[cols].drop_duplicates('cookie_id').copy()

    m['window_end_day'] = m['window_end_ts'].dt.floor('D')
    m['created_hour'] = m['cookie_created_at'].dt.floor('h')
    m['created_10min'] = m['cookie_created_at'].dt.floor('10min')
    m['created_day'] = m['cookie_created_at'].dt.floor('D')

    target_m = m[m['cookie_id'].isin(target_ids)]
    out = []
    for _, grp in target_m.groupby('window_end_day'):
        known = m[m['cookie_created_at'] <= grp['window_end_ts'].max()]
        h_cnt = known['created_hour'].value_counts()
        m10_cnt = known['created_10min'].value_counts()
        d_cnt = known['created_day'].value_counts()

        sub = pd.DataFrame(index=grp['cookie_id'])
        sub['global_created_hour_cnt'] = grp['created_hour'].map(h_cnt).values
        sub['global_created_10min_cnt'] = grp['created_10min'].map(m10_cnt).values
        sub['global_created_hour_share'] = (
            sub['global_created_hour_cnt'] / grp['created_day'].map(d_cnt).values.clip(min=1)
        )
        out.append(sub)
    return pd.concat(out)


def create_features(events_df, meta_df, history_meta=None):
    dup_f = dup_features(events_df)
    ev = events_df.drop_duplicates()

    feature_dfs = [
        dup_f,
        cnt_features(ev),
        entropy_features(ev),
        search_features(ev),
        event_name_features(ev),
        time_features(ev),
        user_agent_and_platform_features(ev),
        pointer_features(ev),
        tech_features_v2(ev),
        funnel_features_v2(ev),
        session_features_v2(ev),
        pointer_features_v2(ev),
        cohort_features_v2(ev),
        ua_contrast_features(ev),
    ]
    features = pd.concat(feature_dfs, axis=1)
    wave_f = global_wave_features(meta_df, history_meta=history_meta).reindex(features.index)
    features = pd.concat([features, wave_f], axis=1)
    return features.loc[:, ~features.columns.duplicated()]
