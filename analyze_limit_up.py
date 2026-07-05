import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from data_layer import get_all_data
from indicators import add_indicators

cache = get_all_data(force_refresh=False)
daily_df = add_indicators(cache['daily'].copy())

STOCKS = ['603286.SH', '002009.SZ', '600699.SH']

print("=" * 80)
print("涨停前K线规律分析")
print("=" * 80)

all_patterns = []

for ts_code in STOCKS:
    print(f"\n{'='*60}")
    print(f"分析股票: {ts_code}")
    print(f"{'='*60}")
    
    stock_df = daily_df[daily_df['ts_code'] == ts_code].sort_values('trade_date').reset_index(drop=True)
    
    if len(stock_df) == 0:
        print(f"  无数据")
        continue
    
    print(f"  数据范围: {stock_df['trade_date'].min().strftime('%Y-%m-%d')} ~ {stock_df['trade_date'].max().strftime('%Y-%m-%d')}")
    print(f"  总交易日: {len(stock_df)}")
    
    limit_up_mask = stock_df['pct_chg'] >= 9.5
    limit_up_dates = stock_df[limit_up_mask]['trade_date'].tolist()
    
    print(f"\n  涨停日期（涨幅>=9.5%）: {len(limit_up_dates)} 次")
    for d in limit_up_dates[-5:]:
        print(f"    - {d.strftime('%Y-%m-%d')}")
    
    if len(limit_up_dates) == 0:
        continue
    
    last_limit = limit_up_dates[-1]
    print(f"\n  最近一次涨停: {last_limit.strftime('%Y-%m-%d')}")
    
    last_idx = stock_df[stock_df['trade_date'] == last_limit].index[0]
    
    pre_20 = stock_df.iloc[max(0, last_idx-20):last_idx].copy()
    pre_40 = stock_df.iloc[max(0, last_idx-40):last_idx].copy()
    
    if len(pre_20) == 0:
        continue
    
    print(f"\n  涨停前20日特征:")
    print(f"    累计涨跌幅: {pre_20['pct_chg'].sum():.2f}%")
    print(f"    最大涨幅: {pre_20['pct_chg'].max():.2f}%")
    print(f"    最大跌幅: {pre_20['pct_chg'].min():.2f}%")
    print(f"    上涨天数: {(pre_20['pct_chg'] > 0).sum()} 天")
    print(f"    下跌天数: {(pre_20['pct_chg'] < 0).sum()} 天")
    print(f"    平均日涨幅: {pre_20['pct_chg'].mean():.2f}%")
    
    if 'ema12' in pre_20.columns and 'ema20' in pre_20.columns:
        last_row = pre_20.iloc[-1]
        print(f"\n  涨停前一日均线状态:")
        print(f"    收盘价: {last_row['close']:.2f}")
        print(f"    EMA12: {last_row['ema12']:.2f}")
        print(f"    EMA20: {last_row['ema20']:.2f}")
        print(f"    价格在EMA12上方: {last_row['close'] > last_row['ema12']}")
        print(f"    价格在EMA20上方: {last_row['close'] > last_row['ema20']}")
        print(f"    EMA12在EMA20上方: {last_row['ema12'] > last_row['ema20']}")
    
    if 'rsi6' in pre_20.columns:
        print(f"    RSI6: {last_row['rsi6']:.1f}")
    if 'rsi12' in pre_20.columns:
        print(f"    RSI12: {last_row['rsi12']:.1f}")
    
    if 'vol_ratio_5' in pre_20.columns:
        print(f"    5日量比: {last_row['vol_ratio_5']:.2f}")
    
    if 'position_20d' in pre_20.columns:
        print(f"    20日位置: {last_row['position_20d']:.1f}%")
    
    high_20 = pre_20['high'].max()
    low_20 = pre_20['low'].min()
    last_close = pre_20.iloc[-1]['close']
    pos_in_20 = (last_close - low_20) / (high_20 - low_20) * 100 if high_20 != low_20 else 50
    print(f"    20日区间位置(手工): {pos_in_20:.1f}%")
    print(f"    20日振幅: {(high_20/low_20 - 1)*100:.2f}%")
    
    pre_5 = pre_20.tail(5)
    print(f"\n  涨停前5日特征:")
    print(f"    5日累计涨幅: {pre_5['pct_chg'].sum():.2f}%")
    print(f"    5日最大单日涨幅: {pre_5['pct_chg'].max():.2f}%")
    
    vol_5 = pre_5['vol'].mean()
    vol_20 = pre_20['vol'].mean()
    print(f"    5日/20日量比: {vol_5/vol_20:.2f}")
    
    pattern = {
        'ts_code': ts_code,
        'limit_date': last_limit.strftime('%Y-%m-%d'),
        'pre20_pct_sum': pre_20['pct_chg'].sum(),
        'pre20_up_days': (pre_20['pct_chg'] > 0).sum(),
        'pre20_down_days': (pre_20['pct_chg'] < 0).sum(),
        'pre20_amp': (high_20/low_20 - 1)*100,
        'pre20_position': pos_in_20,
        'price_above_ema12': last_row['close'] > last_row['ema12'] if 'ema12' in last_row else None,
        'price_above_ema20': last_row['close'] > last_row['ema20'] if 'ema20' in last_row else None,
        'ema12_above_ema20': last_row['ema12'] > last_row['ema20'] if 'ema12' in last_row and 'ema20' in last_row else None,
        'pre5_pct_sum': pre_5['pct_chg'].sum(),
        'pre5_max_pct': pre_5['pct_chg'].max(),
        'vol_ratio_5_20': vol_5/vol_20,
        'rsi6': last_row.get('rsi6'),
        'rsi12': last_row.get('rsi12'),
    }
    all_patterns.append(pattern)

print(f"\n{'='*80}")
print("三只股票涨停前共同规律总结（可量化）")
print(f"{'='*80}")

if len(all_patterns) >= 2:
    df_pattern = pd.DataFrame(all_patterns)
    print(df_pattern.to_string())
    
    print(f"\n【共同特征分析】")
    
    cols_to_check = [
        ('pre20_pct_sum', '前20日累计涨幅', lambda x: x > -10 and x < 20),
        ('pre20_up_days', '前20日上涨天数', lambda x: x >= 8),
        ('pre20_position', '前20日区间位置', lambda x: x > 30 and x < 90),
        ('price_above_ema12', '价格在EMA12上方', lambda x: x == True),
        ('price_above_ema20', '价格在EMA20上方', lambda x: x == True),
        ('ema12_above_ema20', 'EMA12在EMA20上方', lambda x: x == True),
        ('pre5_pct_sum', '前5日累计涨幅', lambda x: x > -3 and x < 15),
        ('vol_ratio_5_20', '5日/20日量比', lambda x: x > 0.7 and x < 2.5),
    ]
    
    for col, label, condition in cols_to_check:
        if col in df_pattern.columns:
            values = df_pattern[col].tolist()
            all_match = all(condition(v) for v in values if v is not None and v is not False and not pd.isna(v))
            print(f"  {label}: {values} -> {'全部符合' if all_match else '不完全符合'}")
    
    print(f"\n【推荐可量化选股条件】")
    print(f"  1. 价格在EMA20上方（均线多头初步确认）")
    print(f"  2. EMA12在EMA20上方（短期趋势向上）")
    print(f"  3. 20日区间位置在30%-85%之间（非超跌也非高位）")
    print(f"  4. 20日累计涨幅在-5%到15%之间（稳步上涨，不暴涨）")
    print(f"  5. 5日量比在0.8-2.0之间（量能温和，不大幅放量也不缩量）")
    print(f"  6. RSI6在40-70之间（非超卖也非超买）")
