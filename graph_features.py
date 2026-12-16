import pickle
import numpy as np
import pandas as pd


class GraphFeatures:
    def __init__(self, m_item=5.0, m_ua=20.0, m_q=20.0):
        self.m_item = m_item
        self.m_ua = m_ua
        self.m_q = m_q
        self.prior_all = None
        self.entity_tot = {}

    def _agg_cookie_features(self, df, ids, col, m, is_item):
        df = df.copy()
        df['known'] = (df['ref_cnt'] > 0).astype(float)
        df['rate'] = np.where(
            df['ref_cnt'] > 0,
            (df['ref_sum'] + df['prior'] * m) / (df['ref_cnt'] + m),
            np.nan,
        )
        df['has_bot'] = (df['ref_sum'] > 0).astype(float)
        df['excess'] = df['ref_sum'] - df['prior'] * df['ref_cnt']

        g = df.groupby('cookie_id')
        out = pd.DataFrame(index=ids)
        if is_item:
            out['g_item_weighted_bot_rate'] = (
                (g['ref_sum'].sum() + m * g['prior'].first()) / (g['ref_cnt'].sum() + m)
            ).reindex(ids)
            out['g_item_excess_bots'] = g['excess'].sum().reindex(ids)
            out['g_bot_items_cnt'] = g['has_bot'].sum().reindex(ids).fillna(0)
            out['g_bot_items_ratio'] = g['has_bot'].mean().reindex(ids)
            out['g_item_known_ratio'] = g['known'].mean().reindex(ids)
            out['g_item_ref_cnt_mean'] = g['ref_cnt'].mean().reindex(ids)
        elif col == 'user_agent':
            out['g_ua_bot_rate_max'] = g['rate'].max().reindex(ids)
        else:
            out['g_q_bot_rate_mean'] = g['rate'].mean().reindex(ids)
        return out

    def fit(self, ev_df, tr_ids=None):
        ev = ev_df if tr_ids is None else ev_df[ev_df['cookie_id'].isin(tr_ids)]
        tr_cookies = ev.drop_duplicates('cookie_id')[['cookie_id', 'target']]
        self.prior_all = float(tr_cookies['target'].sum() / max(len(tr_cookies), 1))

        self.entity_tot = {}
        for col in ['item_id', 'user_agent', 'search_query']:
            tr_p = ev.dropna(subset=[col]).drop_duplicates(['cookie_id', col])[[col, 'target']]
            self.entity_tot[col] = tr_p.groupby(col)['target'].agg(t_sum='sum', t_cnt='count')
        return self

    def fit_transform_lodo(self, ev_df, tr_ids):
        ev = ev_df[ev_df['cookie_id'].isin(tr_ids)].copy()
        ev['window_day'] = ev['window_start_ts'].dt.floor('D')
        self.fit(ev)

        tr_cookies = ev.drop_duplicates('cookie_id')[['cookie_id', 'window_day', 'target']]
        tot_pos = tr_cookies['target'].sum()
        tot_n = len(tr_cookies)
        day_tot = tr_cookies.groupby('window_day')['target'].agg(d_pos='sum', d_n='count')
        day_prior = ((tot_pos - day_tot['d_pos']) / (tot_n - day_tot['d_n']).clip(lower=1)).to_dict()

        parts = []
        for col, m, is_item in [
            ('item_id', self.m_item, True),
            ('user_agent', self.m_ua, False),
            ('search_query', self.m_q, False),
        ]:
            tr_p = ev.dropna(subset=[col]).drop_duplicates(['cookie_id', col])[
                ['cookie_id', 'window_day', col, 'target']
            ]
            tot = self.entity_tot[col]
            day_agg = tr_p.groupby(['window_day', col])['target'].agg(d_sum='sum', d_cnt='count')

            # для каждой куки исключаем ее день целиком, чтобы не было утечки таргета
            tr_m = tr_p.merge(tot, on=col, how='left').merge(day_agg, on=['window_day', col], how='left')
            tr_m['ref_sum'] = tr_m['t_sum'] - tr_m['d_sum']
            tr_m['ref_cnt'] = tr_m['t_cnt'] - tr_m['d_cnt']
            tr_m['prior'] = tr_m['window_day'].map(day_prior)
            parts.append(self._agg_cookie_features(tr_m, tr_ids, col, m, is_item))

        return pd.concat(parts, axis=1)

    def transform(self, ev_df, cookie_ids):
        ev = ev_df[ev_df['cookie_id'].isin(cookie_ids)]
        parts = []
        for col, m, is_item in [
            ('item_id', self.m_item, True),
            ('user_agent', self.m_ua, False),
            ('search_query', self.m_q, False),
        ]:
            va_p = ev.dropna(subset=[col]).drop_duplicates(['cookie_id', col])[['cookie_id', col]]
            va_m = va_p.merge(self.entity_tot[col], on=col, how='left')
            va_m['ref_sum'] = va_m['t_sum'].fillna(0)
            va_m['ref_cnt'] = va_m['t_cnt'].fillna(0)
            va_m['prior'] = self.prior_all
            parts.append(self._agg_cookie_features(va_m, cookie_ids, col, m, is_item))

        return pd.concat(parts, axis=1)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return pickle.load(f)
