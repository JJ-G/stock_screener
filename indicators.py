import pandas as pd
import numpy as np


def compute_rsi(close, period=6):
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period, min_periods=1).mean()
    avg_loss = loss.rolling(window=period, min_periods=1).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd = (dif - dea) * 2
    return dif, dea, macd


def add_indicators(df, ema_periods=None):
    if ema_periods is None:
        ema_periods = [12, 20, 30, 50, 70]

    if len(df) == 0:
        return df

    g = df.groupby('ts_code', group_keys=False)

    for p in ema_periods:
        df[f'ema{p}'] = g['close'].transform(lambda x: x.ewm(span=p, adjust=False).mean())

    df['ma5'] = g['close'].transform(lambda x: x.rolling(5, min_periods=1).mean())
    df['ma10'] = g['close'].transform(lambda x: x.rolling(10, min_periods=1).mean())
    df['ma20'] = g['close'].transform(lambda x: x.rolling(20, min_periods=1).mean())
    df['ma60'] = g['close'].transform(lambda x: x.rolling(60, min_periods=1).mean())

    df['vol_ma5'] = g['vol'].transform(lambda x: x.rolling(5, min_periods=1).mean())
    df['vol_ma10'] = g['vol'].transform(lambda x: x.rolling(10, min_periods=1).mean())
    df['vol_ma20'] = g['vol'].transform(lambda x: x.rolling(20, min_periods=1).mean())
    df['vol_ratio_5'] = df['vol'] / df['vol_ma5']
    df['vol_ratio_10'] = df['vol'] / df['vol_ma10']

    df['rsi6'] = g['close'].transform(lambda x: compute_rsi(x, 6))
    df['rsi12'] = g['close'].transform(lambda x: compute_rsi(x, 12))
    df['rsi24'] = g['close'].transform(lambda x: compute_rsi(x, 24))

    def add_macd_group(group):
        dif, dea, macd = compute_macd(group['close'])
        return pd.DataFrame({'dif': dif, 'dea': dea, 'macd': macd}, index=group.index)

    macd_result = g.apply(add_macd_group)
    if isinstance(macd_result.index, pd.MultiIndex):
        macd_result = macd_result.reset_index(level=0, drop=True)
    df['dif'] = macd_result['dif']
    df['dea'] = macd_result['dea']
    df['macd'] = macd_result['macd']

    df['high_20'] = g['high'].transform(lambda x: x.rolling(20, min_periods=1).max())
    df['low_20'] = g['low'].transform(lambda x: x.rolling(20, min_periods=1).min())
    df['position_20d'] = np.where(df['high_20'] != df['low_20'],
                                   (df['close'] - df['low_20']) / (df['high_20'] - df['low_20']) * 100, 50)
    df['position_20d'] = df['position_20d'].fillna(50).replace([np.inf, -np.inf], 50)
    df['amp_20d'] = np.where(df['low_20'] > 0, (df['high_20'] / df['low_20'] - 1) * 100, 0)
    df['amp_20d'] = df['amp_20d'].fillna(0).replace([np.inf, -np.inf], 0)

    df['high_40'] = g['high'].transform(lambda x: x.rolling(40, min_periods=1).max())
    df['low_40'] = g['low'].transform(lambda x: x.rolling(40, min_periods=1).min())
    df['amp_40d'] = np.where(df['low_40'] > 0, (df['high_40'] / df['low_40'] - 1) * 100, 0)
    df['amp_40d'] = df['amp_40d'].fillna(0).replace([np.inf, -np.inf], 0)

    df['pct_5d'] = g['pct_chg'].transform(lambda x: x.rolling(5, min_periods=1).sum())
    df['pct_10d'] = g['pct_chg'].transform(lambda x: x.rolling(10, min_periods=1).sum())
    df['pct_20d'] = g['pct_chg'].transform(lambda x: x.rolling(20, min_periods=1).sum())
    df['pct_40d'] = g['pct_chg'].transform(lambda x: x.rolling(40, min_periods=1).sum())

    df['is_limit_up'] = (df['pct_chg'] >= 9.5).astype(int)
    df['limit_count_60d'] = g['is_limit_up'].transform(lambda x: x.rolling(60, min_periods=1).sum())

    df['is_limit_down'] = (df['pct_chg'] <= -9.5).astype(int)

    def add_stop_drop_signals(group):
        result = pd.DataFrame(index=group.index)
        result['down_streak'] = 0
        result['up_streak'] = 0

        down_streak = 0
        up_streak = 0
        for i in range(len(group)):
            pct = group.iloc[i]['pct_chg']
            if pct < 0:
                down_streak += 1
                up_streak = 0
            elif pct > 0:
                up_streak += 1
                down_streak = 0
            else:
                down_streak = 0
                up_streak = 0
            result.iloc[i, result.columns.get_loc('down_streak')] = down_streak
            result.iloc[i, result.columns.get_loc('up_streak')] = up_streak

        close = group['close']
        high = group['high']
        low = group['low']
        open_ = group['open']
        body = abs(close - open_)
        upper_shadow = high - pd.concat([open_, close], axis=1).max(axis=1)
        lower_shadow = pd.concat([open_, close], axis=1).min(axis=1) - low
        total_range = high - low

        safe_range = total_range.replace(0, np.nan)
        result['body_ratio'] = (body / safe_range * 100).fillna(0).replace([np.inf, -np.inf], 0)
        result['lower_shadow_ratio'] = (lower_shadow / safe_range * 100).fillna(0).replace([np.inf, -np.inf], 0)
        result['upper_shadow_ratio'] = (upper_shadow / safe_range * 100).fillna(0).replace([np.inf, -np.inf], 0)

        amp_pct = (total_range / group['pre_close'] * 100).fillna(0).replace([np.inf, -np.inf], 0)
        result['is_hammer'] = ((result['lower_shadow_ratio'] >= 40) & 
                               (result['body_ratio'] <= 35) & 
                               (result['upper_shadow_ratio'] <= 20) &
                               (amp_pct >= 2))

        result['is_small_line'] = (abs(group['pct_chg']) <= 2) & (abs(group['pct_chg']) >= 0.1)

        vol_ma10 = group['vol'].rolling(10, min_periods=1).mean()
        safe_vol_ma10 = vol_ma10.replace(0, np.nan)
        result['vol_min_10d_ratio'] = (group['vol'] / safe_vol_ma10).fillna(1).replace([np.inf, -np.inf], 1)

        return result

    sd_result = g.apply(add_stop_drop_signals)
    if isinstance(sd_result.index, pd.MultiIndex):
        sd_result = sd_result.reset_index(level=0, drop=True)
    df['down_streak'] = sd_result['down_streak']
    df['up_streak'] = sd_result['up_streak']
    df['body_ratio'] = sd_result['body_ratio']
    df['lower_shadow_ratio'] = sd_result['lower_shadow_ratio']
    df['upper_shadow_ratio'] = sd_result['upper_shadow_ratio']
    df['is_hammer'] = sd_result['is_hammer']
    df['is_small_line'] = sd_result['is_small_line']
    df['vol_min_10d_ratio'] = sd_result['vol_min_10d_ratio']

    return df


def get_latest_snapshot(df):
    if len(df) == 0:
        return df
    latest_date = df['trade_date'].max()
    return df[df['trade_date'] == latest_date].copy()
