"""Dataset adapters and label-free, strictly preceding-row history features."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BAF_FILES = ['Base.csv'] + [f'Variant {v}.csv' for v in ['I', 'II', 'III', 'IV', 'V']]
FILES = {
    'ieee': ['train_transaction.csv', 'train_identity.csv', 'test_identity.csv', 'sample_submission.csv'],
    'sparkov': ['fraudTrain.csv', 'fraudTest.csv'],
    'paysim': ['PS_20174392719_1491204439457_log.csv'],
    'baf': BAF_FILES,
}
SPECS = {
    'ieee': ('train_transaction.csv', 'isFraud', 'TransactionDT', 'card1', 'TransactionAmt', 'ProductCD'),
    'sparkov': ('fraudTrain.csv', 'is_fraud', 'trans_date_trans_time', 'cc_num', 'amt', 'category'),
    'paysim': (FILES['paysim'][0], 'isFraud', 'step', 'nameOrig', 'amount', 'type'),
    # BAF has no persistent customer ID or transaction amount. Do not invent them.
    'baf': ('Base.csv', 'fraud_bool', 'month', None, None, 'payment_type'),
}


def inventory(data_dir=ROOT / 'datasets'):
    return {name: {f: (Path(data_dir) / f).is_file() for f in files} for name, files in FILES.items()}


def load_dataset(name='ieee', data_dir=None, sample_size=None, variant='Base.csv', split='train'):
    if name not in SPECS:
        raise ValueError(f'Unknown dataset: {name}')
    if sample_size is not None and sample_size <= 0:
        raise ValueError('sample_size must be positive')
    directory = Path(data_dir) if data_dir else ROOT / 'datasets'
    filename, label, clock, entity, amount, product = SPECS[name]
    if split not in ('train', 'test') or (split == 'test' and name != 'sparkov'):
        raise ValueError('Separate test file is supported only for Sparkov')
    if name == 'sparkov' and split == 'test':
        filename = 'fraudTest.csv'
    if name == 'baf':
        if variant not in BAF_FILES:
            raise ValueError(f'BAF variant must be one of {BAF_FILES}')
        filename = variant
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Download and extract the files listed in README.md.')
    native = pd.read_csv(path, nrows=sample_size, low_memory=False)
    required = [label, clock, product] + ([entity] if entity else []) + ([amount] if amount else [])
    missing = set(required) - set(native.columns)
    if missing:
        raise ValueError(f'{filename}: missing columns {sorted(missing)}')
    if native.empty or not native[label].isin([0, 1]).all():
        raise ValueError(f'{filename}: expected nonempty data and binary labels')
    native = native.copy()
    native['_source_row'] = np.arange(len(native))
    if name == 'ieee' and (directory / 'train_identity.csv').is_file():
        ids = set(native.TransactionID)
        parts = [c[c.TransactionID.isin(ids)] for c in pd.read_csv(directory / 'train_identity.csv', chunksize=50000)]
        identity = pd.concat(parts, ignore_index=True)
        native = native.merge(identity, on='TransactionID', how='left', validate='one_to_one')
    # A capped read is a prefix, not a representative random sample.
    if name == 'sparkov':
        native[clock] = pd.to_datetime(native[clock], errors='raise')
    if native[clock].isna().any():
        raise ValueError(f'{filename}: missing chronology field {clock}')
    native = native.sort_values([clock, '_source_row'], kind='stable').reset_index(drop=True)
    frame = native.copy()
    frame['isFraud'] = native[label].astype(int)
    frame['TransactionID'] = native['TransactionID'] if name == 'ieee' else native['_source_row']
    frame['TransactionAmt'] = pd.to_numeric(native[amount], errors='coerce') if amount else 0.0
    frame['ProductCD'] = native[product].fillna('unknown').astype(str)
    frame['card1'] = native[entity].fillna('__missing__').astype(str) if entity else '__unavailable__'
    # Legacy demo fields: unavailable values are explicit; paper views below omit them.
    frame['P_emaildomain'] = native['P_emaildomain'].fillna('unknown') if 'P_emaildomain' in native else 'unknown'
    frame['addr1'] = native['addr1'].fillna(0) if 'addr1' in native else 0
    frame['dist1'] = native['dist1'].fillna(0) if 'dist1' in native else 0
    frame['dataset'] = name
    frame['source_file'] = filename
    frame['source_row'] = native['_source_row']
    frame['time_order'] = native[clock].astype(str)
    frame['history_count'] = 0
    frame['history_mean_amount'] = np.nan
    frame['history_device_count'] = 0
    if entity:
        valid = native[entity].notna()
        groups = frame.loc[valid].groupby('card1', sort=False)
        count = groups.cumcount()
        frame.loc[valid, 'history_count'] = count
        values = frame.loc[valid, 'TransactionAmt'].fillna(0)
        previous_sum = values.groupby(frame.loc[valid, 'card1']).cumsum() - values
        frame.loc[valid, 'history_mean_amount'] = previous_sum.div(count.replace(0, np.nan))
        if 'DeviceInfo' in native:
            seen = {}
            counts = []
            for key, device in zip(frame.card1, native.DeviceInfo):
                devices = seen.setdefault(key, set())
                counts.append(len(devices))
                if pd.notna(device) and key != '__missing__':
                    devices.add(str(device))
            frame['history_device_count'] = counts
    # Label-free historical amount-deviation proxy, explicitly not a fraud probability.
    mean = frame.history_mean_amount.replace(0, np.nan)
    frame['graph_risk_score'] = ((frame.TransactionAmt / mean - 1).clip(0, 4) / 4).fillna(0)
    frame['graph_fraud_rate'] = frame.graph_risk_score  # legacy agent interface only
    frame['card_txn_count'] = frame.history_count
    frame['card_device_count'] = frame.history_device_count
    frame.attrs.update(dataset=name, source=str(path), clock=clock, entity=entity, amount=amount)
    return frame


def clean_record(record):
    return {k: (None if pd.isna(v) else v.item() if isinstance(v, np.generic) else str(v) if isinstance(v, pd.Timestamp) else v)
            for k, v in record.items()}


def views(row, dataset):
    """Whitelists keep targets, IDs and post-outcome fields out of LLM evidence."""
    transaction = {
        'ieee': ['TransactionAmt', 'ProductCD', 'dist1', 'dist2'],
        'sparkov': ['amt', 'category', 'merchant', 'lat', 'long', 'merch_lat', 'merch_long'],
        'paysim': ['amount', 'type', 'oldbalanceOrg', 'oldbalanceDest'],
        'baf': ['income', 'proposed_credit_limit', 'payment_type', 'foreign_request'],
    }[dataset]
    identity = {
        'ieee': ['DeviceType', 'DeviceInfo', 'P_emaildomain', 'R_emaildomain', 'addr1', 'addr2'],
        'sparkov': ['city_pop', 'job', 'gender'],
        'paysim': [],
        'baf': ['name_email_similarity', 'customer_age', 'email_is_free', 'phone_home_valid', 'phone_mobile_valid', 'device_os', 'source', 'session_length_in_minutes'],
    }[dataset]
    def pick(keys):
        return clean_record({k: row[k] for k in keys if k in row and pd.notna(row[k])})
    has_history = dataset != 'baf' and row.get('card1') != '__missing__' and row.history_count > 0
    return {
        'Sentinel': pick(transaction),
        'NetworkAnalyzer': pick(['history_count', 'history_device_count']) if has_history else {},
        'BehaviorAnalyst': pick(['history_count', 'history_mean_amount', 'TransactionAmt']) if has_history else {},
        'ComplianceOfficer': pick(identity),
    }


class FraudDataset:
    def __init__(self, data_dir=None, dataset='ieee', variant='Base.csv'):
        self.data_dir, self.dataset, self.variant = data_dir, dataset, variant
        self.merged = None

    def load(self, sample_size=None):
        self.merged = load_dataset(self.dataset, self.data_dir, sample_size, self.variant)
        return self.merged

    def get_transaction(self, idx):
        if self.merged is None:
            raise RuntimeError('Call load before get_transaction')
        return clean_record(self.merged.iloc[idx].to_dict())
