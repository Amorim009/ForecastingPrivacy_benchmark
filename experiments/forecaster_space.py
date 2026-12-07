import math
import random

from .common import DATASETS


def build_manifest():
    rng = random.Random(20261106)
    models = {}
    for model in ('NHITS', 'PatchTST'):
        entries = [{'name': 'reference', 'parameters': {}}]
        while len(entries) < 40:
            p = dict(learning_rate=10**rng.uniform(-4, math.log10(.003)),
                     scaler_type=rng.choice(['identity', 'standard', 'robust']))
            if model == 'NHITS':
                p.update(width=rng.choice([128, 256, 512]), blocks=rng.choice([1, 2]),
                         n_pool_kernel_size=rng.choice([[1,1,1], [2,2,1], [4,2,1]]),
                         frequency_policy=rng.choice(['flat', 'small', 'horizon']),
                         pooling_mode=rng.choice(['MaxPool1d', 'AvgPool1d']))
            else:
                p.update(hidden_size=rng.choice([32,64,128]), encoder_layers=rng.choice([1,2,3]),
                         n_heads=rng.choice([4,8]), patch_policy=rng.choice(['half', 'full']),
                         dropout=rng.choice([0.,.1,.2]), revin=rng.choice([True,False]))
            entries.append({'name': f'random_{len(entries):02d}', 'parameters': p})
        models[model] = entries
    return dict(schema='forecaster-validation-random-search-v1', seed=20261106,
                candidates=models, datasets=[list(d) for d in DATASETS], pruning=False,
                max_steps={'NHITS':1000, 'PatchTST':5000},
                source_minimum_length_filter=False, selection_data='Original validation only')


def settings_for(model, entry, lags, period, horizon):
    settings = dict(input_size=lags, max_steps=1000 if model == 'NHITS' else 5000,
                    learning_rate=.001, scaler_type='standard', random_seed=1,
                    early_stop_patience_steps=-1, val_check_steps=100,
                    batch_size=32, windows_batch_size=1024, num_lr_decays=-1,
                    start_padding_enabled=False)
    if model == 'NHITS':
        settings.update(stack_types=['identity']*3, n_blocks=[1]*3,
                        mlp_units=[[512,512]]*3, n_pool_kernel_size=[2,2,1],
                        n_freq_downsample=[4,2,1], pooling_mode='MaxPool1d',
                        interpolation_mode='linear', dropout_prob_theta=0., activation='ReLU')
    else:
        settings.update(hidden_size=32, n_heads=4, encoder_layers=2, linear_hidden_size=64,
                        patch_len=max(2,period//2), stride=max(1,period//4),
                        learning_rate=.0003, scaler_type='identity', revin=True,
                        revin_affine=False, revin_subtract_last=True,
                        dropout=.2, fc_dropout=.2, head_dropout=0., attn_dropout=0.)
    p = dict(entry['parameters'])
    if p and model == 'NHITS':
        width, blocks, policy = p.pop('width'), p.pop('blocks'), p.pop('frequency_policy')
        settings.update(mlp_units=[[width,width]]*3, n_blocks=[blocks]*3,
                        n_freq_downsample={'flat':[1,1,1], 'small':[4,2,1], 'horizon':[horizon,2,1]}[policy])
    elif p:
        policy = p.pop('patch_policy')
        patch = min(lags, max(2, period//2) if policy == 'half' else period)
        settings.update(patch_len=patch, stride=max(1,patch//2), linear_hidden_size=2*p['hidden_size'])
    settings.update(p)
    return settings


def task(index, manifest):
    if not 0 <= index < 560:
        raise ValueError('Task index must be 0..559')
    mi, remainder = divmod(index,280)
    ci, di = divmod(remainder,7)
    model = ('NHITS','PatchTST')[mi]
    return model, manifest['candidates'][model][ci], DATASETS[di]
