"""Preprocessing for raw CAN-bus CSV logs — same steps as in CAN_IDS_preprocessing_EDA_models.ipynb."""
import numpy as np
import pandas as pd

BYTE_COLS = [f'D{i}' for i in range(8)]
RAW_COLS = ['Timestamp', 'ID', 'DLC'] + BYTE_COLS + ['Label']
FEATURES = ['ID', 'DLC'] + BYTE_COLS + ['dt_prev', 'dt_same_id', 'byte_sum', 'nonzero_bytes']

HEX_BYTE = {**{f'{i:02x}': i for i in range(256)}, **{f'{i:02X}': i for i in range(256)},
            **{f'{i:x}': i for i in range(16)}}
HEX_ID = {**{f'{i:04x}': i for i in range(4096)}, **{f'{i:04X}': i for i in range(4096)}}


def read_raw(source, skip=0, nrows=None):
    """Read a raw CAN CSV (path or file-like) as strings. `skip` = data rows to skip after the header."""
    skiprows = range(1, skip + 1) if skip else None
    df = pd.read_csv(source, header=None, dtype=str, keep_default_na=False, skiprows=skiprows, nrows=nrows)
    if str(df.iloc[0, 0]).strip().lower() == 'timestamp':      # header row present
        df = df.iloc[1:]
    df = df.iloc[:, :12]
    for c in range(df.shape[1], 12):                          # pad short files
        df[c] = ''
    df.columns = RAW_COLS
    return df.reset_index(drop=True)


def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw string frame -> numeric features (+ 'true_attack' if R/T labels exist)."""
    dlc = pd.to_numeric(raw['DLC'], errors='coerce')
    ts = pd.to_numeric(raw['Timestamp'], errors='coerce')
    ok = dlc.between(0, 8) & ts.notna()
    raw, dlc, ts = raw[ok].reset_index(drop=True), dlc[ok].astype(int).to_numpy(), ts[ok].to_numpy()

    tail = raw[BYTE_COLS + ['Label']].to_numpy()
    label = tail[np.arange(len(tail)), dlc]                    # attack files: label shifted to position DLC
    padded = ~np.isin(label, ['R', 'T'])                       # normal_run file: zero-padded, label stays last
    label[padded] = tail[padded, 8]

    bytes_ = np.zeros((len(raw), 8), dtype=np.uint8)
    for i in range(8):
        v = pd.Series(tail[:, i]).map(HEX_BYTE)
        v[i >= dlc] = 0
        bytes_[:, i] = v.fillna(0).astype(np.uint8).to_numpy()

    ids = raw['ID'].map(HEX_ID)
    miss = ids.isna()
    if miss.any():
        ids[miss] = raw.loc[miss, 'ID'].map(lambda x: int(x, 16) if x else 0)

    df = pd.DataFrame(bytes_, columns=BYTE_COLS)
    df.insert(0, 'DLC', dlc.astype(np.uint8))
    df.insert(0, 'ID', ids.astype(np.uint16).to_numpy())
    df.insert(0, 'Timestamp', ts)
    df['dt_prev'] = np.r_[0.0, np.diff(ts)].astype(np.float32)
    df['dt_same_id'] = (df['Timestamp'] - df.groupby('ID')['Timestamp'].shift(1)).fillna(0).astype(np.float32)
    df['byte_sum'] = bytes_.sum(axis=1, dtype=np.uint16)
    df['nonzero_bytes'] = (bytes_ > 0).sum(axis=1).astype(np.uint8)
    if np.isin(label, ['R', 'T']).mean() > 0.99:
        df['true_attack'] = (label == 'T').astype(int)
    return df
