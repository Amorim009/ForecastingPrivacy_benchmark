import copy
import numpy as np
import pandas as pd
from typing import Dict, List, Union, Tuple
from itertools import combinations

from statsmodels.tsa.seasonal import STL
from scipy.stats import gaussian_kde

from metaforecast.synth.generators.base import SemiSyntheticGenerator

class GrasyndaUnified(SemiSyntheticGenerator):


    def __init__(self,
                 period: int,
                 n_quantiles: int = 25,

                 components_to_model: List[str] = None,
                 component_params: Dict[str, Dict] = None,

                 sampling_type: str = 'kde',
                 graph_type: str = 'quantile',
                 apply_differentiation: bool = False,
                 ensemble_transitions: bool = False,
                 ensemble_size: int = 5,
                 robust: bool = False):

        super().__init__(alias='GrasyndaUnified')

        self.period = period
        self.n_quantiles = n_quantiles


        self.components_to_model = components_to_model if components_to_model else ['remainder']
        self.component_params = component_params if component_params else {}


        self.global_settings = {
            'n_quantiles': n_quantiles,
            'sampling_type': sampling_type,
            'graph_type': graph_type,
            'apply_differentiation': apply_differentiation,
            'ensemble_transitions': ensemble_transitions,
            'ensemble_size': ensemble_size,
            'robust': robust,
        }


        self.transition_mats = {}
        self.ensemble_transition_mats = {}
        self.uid_pw_distance = {}

    @staticmethod
    def _build_safe_kde(vals: np.ndarray):

        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]

        if vals.size <= 1:
            return None
        if np.unique(vals).size <= 1:
            return None
        if np.allclose(vals, vals[0]):
            return None

        return gaussian_kde(vals)

    def _get_param(self, component: str, param: str):

        if component in self.component_params and param in self.component_params[component]:
            return self.component_params[component][param]
        return self.global_settings.get(param)

    def transform(self, df: pd.DataFrame, return_components: bool = False, **kwargs) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict]]:


        skip_decomposition = 'y' in self.components_to_model

        df_ = df.copy()

        if not skip_decomposition:
            df_ = self.decompose_tsd(
                df_,
                period=self.period,
                robust=bool(self.global_settings['robust']),
            )


        synth_components = {}


        for component in self.components_to_model:

            comp_df = df_.copy()


            is_diff = False
            if self._get_param(component, 'apply_differentiation'):
                comp_df = self._differentiate_component(comp_df, component)
                target_col = f'diff_{component}'
                is_diff = True
            else:
                target_col = component


            if target_col not in comp_df.columns:
                raise ValueError(f"Missing component: {target_col}")


            graph_type = self._get_param(component, 'graph_type')

            if graph_type == 'quantile':

                comp_df['Quantile'] = self._get_quantiles(comp_df, target_col, component=component)
                self._calc_transition_matrix(comp_df, component=component)

                if self._get_param(component, 'ensemble_transitions'):
                    self.ensemble_transition_mats[component] = self._get_ensemble_transition_mats(
                        component=component,
                        ensemble_size=self._get_param(component, 'ensemble_size')
                    )


                synth_dict = self._create_synthetic_ts_quantile(
                    comp_df, component, target_col,
                    sampling_type=self._get_param(component, 'sampling_type')
                )

            else:
                raise ValueError(f"Unknown graph_type: {graph_type}")


            if is_diff:
                synth_dict = self._integrate_component(comp_df, component, synth_dict)

            synth_components[component] = synth_dict


        synth_df = self._reconstruct(df_, synth_components, skip_decomposition)

        if return_components:
            return synth_df, synth_components

        return synth_df

    def _create_synthetic_ts(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:


        result = self.transform(df, **kwargs)
        if isinstance(result, tuple):
            result = result[0]
        return result


    @staticmethod
    def decompose_tsd(df: pd.DataFrame, period: int, robust: bool = False):
        seasonal_components = []
        trend_components = []
        remainder_components = []

        for unique_id, group in df.groupby('unique_id'):
            stl = STL(group['y'], period=period, robust=robust)
            result = stl.fit()

            seasonal_components.append(pd.DataFrame({
                'unique_id': unique_id, 'ds': group['ds'], 'seasonal': result.seasonal
            }))
            trend_components.append(pd.DataFrame({
                'unique_id': unique_id, 'ds': group['ds'], 'trend': result.trend
            }))
            remainder_components.append(pd.DataFrame({
                'unique_id': unique_id, 'ds': group['ds'], 'remainder': result.resid
            }))

        seasonal_df = pd.concat(seasonal_components)
        trend_df = pd.concat(trend_components)
        remainder_df = pd.concat(remainder_components)

        decomposed_df = pd.merge(seasonal_df, trend_df, on=['unique_id', 'ds'])
        decomposed_df = pd.merge(decomposed_df, remainder_df, on=['unique_id', 'ds'])

        if 'y' in df.columns:
             decomposed_df = pd.merge(decomposed_df, df[['unique_id', 'ds', 'y']], on=['unique_id', 'ds'])

        return decomposed_df

    def _reconstruct(self, df: pd.DataFrame, synth_components: Dict, skip_decomposition: bool):
        synth_list = []

        for uid, uid_df in df.groupby('unique_id'):
            row = uid_df.copy()


            for comp, synth_dict in synth_components.items():
                if uid in synth_dict:
                    row[comp] = synth_dict[uid].values


            if not skip_decomposition:


                trend = row['trend']
                seasonal = row['seasonal']
                remainder = row['remainder']
                row['y'] = trend + seasonal + remainder

            synth_list.append(row)

        synth_df = pd.concat(synth_list)


        cols_to_keep = ['ds', 'unique_id', 'y']
        synth_df = synth_df[cols_to_keep]


        synth_df['unique_id'] = synth_df['unique_id'].apply(lambda x: f'{self.alias}_{x}')

        return synth_df


    def _differentiate_component(self, df: pd.DataFrame, component: str) -> pd.DataFrame:

        diff_list = []
        for uid, group in df.groupby('unique_id'):
            series = group[component].values

            first_diff = series[1] - series[0] if len(series) > 1 else 0
            diff_series = np.diff(series, prepend=series[0] - first_diff)

            diff_list.append(pd.DataFrame({
                'unique_id': uid,
                'ds': group['ds'],
                f'diff_{component}': diff_series
            }))

        diff_df = pd.concat(diff_list)
        return pd.merge(df, diff_df, on=['unique_id', 'ds'])

    def _integrate_component(self, df: pd.DataFrame, component: str, synth_diff_dict: Dict) -> Dict:

        synth_integrated_dict = {}
        for uid, uid_df in df.groupby('unique_id'):
            synth_diff = synth_diff_dict[uid].values
            original_start = uid_df[component].values[0]

            synth_vals = original_start + np.cumsum(synth_diff)

            synth_integrated_dict[uid] = pd.Series(synth_vals, index=uid_df.index)
        return synth_integrated_dict


    def _get_quantiles(self, df: pd.DataFrame, target_col: str, component: str):
        n_q = self._get_param(component, 'n_quantiles')
        return df.groupby('unique_id')[target_col].transform(
            lambda x: pd.qcut(x, n_q, labels=False, duplicates='drop')
        ).fillna(0).astype(int)

    def _calc_transition_matrix(self, df: pd.DataFrame, component: str):
        if component not in self.transition_mats:
            self.transition_mats[component] = {}
        n_q = self._get_param(component, 'n_quantiles')
        for unique_id, group in df.groupby('unique_id'):
            quantiles = group['Quantile'].values
            t_count_matrix = np.zeros((n_q, n_q))

            for i in range(len(quantiles) - 1):
                t_count_matrix[quantiles[i], quantiles[i + 1]] += 1


            with np.errstate(divide='ignore', invalid='ignore'):
                t_prob_matrix = t_count_matrix / t_count_matrix.sum(axis=1, keepdims=True)
            t_prob_matrix = np.nan_to_num(t_prob_matrix)


            for row in range(n_q):
                if np.sum(t_prob_matrix[row]) == 0:
                    t_prob_matrix[row] = np.ones(n_q) / n_q

            self.transition_mats[component][unique_id] = t_prob_matrix

    def _get_ensemble_transition_mats(self, component: str, ensemble_size: int):
        mats = copy.deepcopy(self.transition_mats[component])
        uid_pairs = combinations([*mats], 2)


        for uid in mats: self.uid_pw_distance[(uid, uid)] = 0.0
        for uid1, uid2 in uid_pairs:
            dist = np.linalg.norm(mats[uid1] - mats[uid2])
            self.uid_pw_distance[(uid1, uid2)] = dist
            self.uid_pw_distance[(uid2, uid1)] = dist

        ensemble_mats = {}
        for uid in mats:
            uid_dists = pd.Series({other: self.uid_pw_distance[(uid, other)] for other in mats})
            uid_dists.loc[uid] = -1
            similar_uids = uid_dists.sort_values(kind="stable").head(ensemble_size).index.tolist()
            ensemble_mats[uid] = np.sum([mats[u] for u in similar_uids], axis=0) / len(similar_uids)

        return ensemble_mats

    def _generate_quantile_series(self, df: pd.DataFrame, component: str):
        quantile_series = {}
        uids = df['unique_id'].unique().tolist()

        for uid in uids:
            if component in self.ensemble_transition_mats and uid in self.ensemble_transition_mats[component]:
                mat = self.ensemble_transition_mats[component][uid]
            else:
                mat = self.transition_mats[component][uid]
            uid_df = df.loc[df.unique_id.eq(uid)]

            q_series = np.zeros(len(uid_df), dtype=int)
            states = np.unique(uid_df['Quantile'].to_numpy())
            q_series[0] = np.random.choice(states)

            for t in range(1, len(q_series)):
                weights = mat[q_series[t - 1], states]
                total = weights.sum()
                q_series[t] = np.random.choice(states, p=weights / total if total else None)

            quantile_series[uid] = q_series
        return quantile_series

    def _create_synthetic_ts_quantile(self, df: pd.DataFrame, component: str, target_col: str, sampling_type: str) -> Dict:
        quantile_series = self._generate_quantile_series(df, component)
        generated_ts = {}

        uids = df['unique_id'].unique().tolist()
        for uid in uids:
            uid_df = df.loc[df.unique_id.eq(uid)]
            uid_vals = uid_df[target_col]
            uid_quantiles = uid_df['Quantile']


            bin_props = {}
            n_q = self._get_param(component, 'n_quantiles')
            for q in range(n_q):
                vals = uid_vals[uid_quantiles == q].values
                if len(vals) > 0:
                    bin_props[q] = {
                        'vals': vals,
                        'kde': self._build_safe_kde(vals) if sampling_type == 'kde' else None
                    }

            synth_vals = np.zeros(len(uid_vals))

            for i in range(len(uid_vals)):
                q = quantile_series[uid][i]
                props = bin_props[q]

                if sampling_type == 'kde':
                    if props['kde']:
                        synth_vals[i] = props['kde'].resample(1)[0][0]
                    else:
                        synth_vals[i] = np.random.choice(props['vals'])
                else:
                    raise ValueError(f"Unknown sampling_type: {sampling_type}")

            generated_ts[uid] = pd.Series(synth_vals, index=uid_df.index)

        return generated_ts
