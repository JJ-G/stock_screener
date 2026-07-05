import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from data_layer import get_all_data
from indicators import add_indicators

cache = get_all_data(force_refresh=False)
daily_df = add_indicators(cache['daily'].copy())

# 注意：603开头是上海，用户写sz可能是笔误
STOCKS = ['002771.SZ', '001317.SZ', '603278.SH']

print("=" * 80)
print("三只涨停股深度分析 - 提取可量化规律")
print("=" * 80)

all_patterns = []

for ts_code in STOCKS:
    print(f"\n{'='*60}")
    print(f"分析股票: {ts_code}")
    print(f"{'='*60}")
    
    stock_df = daily_df[daily_df['ts_code'] == ts_code].sort_values('trade_date').reset_index(drop=True)
    
    if len(stock_df) == 0:
        print(f"  无数据! 尝试其他代码...")
        # 尝试反查
        for code in daily_df['ts_code'].unique():
            if '603278' in code or '002771' in code or '001317' in code:
                print(f"    找到: {code}")
        continue
    
    print(f"  数据范围: {stock_df['trade_date'].min().strftime('%Y-%m-%d')} ~ {stock_df['trade_date'].max().strftime('%Y-%m-%d')}")
    
    limit_up_mask = stock_df['pct_chg'] >= 9.5
    limit_up_indices = stock_df[limit_up_mask].index.tolist()
    
    print(f"  涨停次数: {len(limit_up_indices)} 次")
    
    if len(limit_up_indices) == 0:
        # 看看最大涨幅
        max_idx = stock_df['pct_chg'].idxmax()
        print(f"  无涨停，最大涨幅: {stock_df.loc[max_idx, 'pct_chg']:.2f}% ({stock_df.loc[max_idx, 'trade_date'].strftime('%Y-%m-%d')})")
        # 用最大涨幅日作为分析点
        last_limit_idx = max_idx
    else:
        last_limit_idx = limit_up_indices[-1]
    
    last_limit_date = stock_df.loc[last_limit_idx, 'trade_date']
    last_limit_pct = stock_df.loc[last_limit_idx, 'pct_chg']
    print(f"  最近涨停/最大涨幅日: {last_limit_date.strftime('%Y-%m-%d')} (涨幅: {last_limit_pct:.2f}%)")
    
    # 涨停前N日数据
    pre_5 = stock_df.iloc[max(0, last_limit_idx-5):last_limit_idx].copy().reset_index(drop=True)
    pre_10 = stock_df.iloc[max(0, last_limit_idx-10):last_limit_idx].copy().reset_index(drop=True)
    pre_20 = stock_df.iloc[max(0, last_limit_idx-20):last_limit_idx].copy().reset_index(drop=True)
    
    if len(pre_5) == 0:
        continue
    
    pattern = {'ts_code': ts_code, 'limit_date': last_limit_date.strftime('%Y-%m-%d')}
    prev_day = pre_5.iloc[-1]
    
    print(f"\n  【涨停前一日指标】")
    print(f"    收盘: {prev_day['close']:.2f}, 涨跌幅: {prev_day['pct_chg']:.2f}%")
    print(f"    RSI6: {prev_day['rsi6']:.1f}, RSI12: {prev_day['rsi12']:.1f}")
    print(f"    5日量比: {prev_day['vol_ratio_5']:.2f}, 10日量比: {prev_day['vol_ratio_10']:.2f}")
    print(f"    20日位置: {prev_day['position_20d']:.1f}%")
    print(f"    20日振幅: {prev_day['amp_20d']:.1f}%")
    print(f"    MACD柱: {prev_day['macd']:.3f}, DIF: {prev_day['dif']:.3f}, DEA: {prev_day['dea']:.3f}")
    print(f"    连续下跌: {prev_day['down_streak']}, 连续上涨: {prev_day['up_streak']}")
    print(f"    下影线占比: {prev_day['lower_shadow_ratio']:.1f}%")
    print(f"    实体占比: {prev_day['body_ratio']:.1f}%")
    print(f"    60日涨停次数: {prev_day['limit_count_60d']}")
    
    pattern['pct_chg'] = prev_day['pct_chg']
    pattern['rsi6'] = prev_day['rsi6']
    pattern['rsi12'] = prev_day['rsi12']
    pattern['vol_ratio_5'] = prev_day['vol_ratio_5']
    pattern['vol_ratio_10'] = prev_day['vol_ratio_10']
    pattern['position_20d'] = prev_day['position_20d']
    pattern['amp_20d'] = prev_day['amp_20d']
    pattern['amp_40d'] = prev_day['amp_40d']
    pattern['macd'] = prev_day['macd']
    pattern['dif'] = prev_day['dif']
    pattern['dea'] = prev_day['dea']
    pattern['down_streak'] = prev_day['down_streak']
    pattern['up_streak'] = prev_day['up_streak']
    pattern['lower_shadow_ratio'] = prev_day['lower_shadow_ratio']
    pattern['body_ratio'] = prev_day['body_ratio']
    pattern['limit_count_60d'] = prev_day['limit_count_60d']
    pattern['pct_5d'] = prev_day['pct_5d']
    pattern['pct_10d'] = prev_day['pct_10d']
    pattern['pct_20d'] = prev_day['pct_20d']
    pattern['pct_40d'] = prev_day['pct_40d']
    pattern['close_above_ma5'] = prev_day['close'] > prev_day['ma5']
    pattern['close_above_ma10'] = prev_day['close'] > prev_day['ma10']
    pattern['close_above_ma20'] = prev_day['close'] > prev_day['ma20']
    pattern['ma5_above_ma10'] = prev_day['ma5'] > prev_day['ma10']
    pattern['ma10_above_ma20'] = prev_day['ma10'] > prev_day['ma20']
    pattern['vol_min_10d_ratio'] = prev_day['vol_min_10d_ratio']
    
    # 涨停前5日走势
    print(f"\n  【涨停前5日走势】")
    for i in range(len(pre_5)):
        d = pre_5.iloc[i]
        print(f"    T-{len(pre_5)-i}: {d['trade_date'].strftime('%Y-%m-%d')} {d['pct_chg']:+.2f}% 量比:{d['vol_ratio_5']:.2f} RSI6:{d['rsi6']:.1f}")
    
    # 涨停前5日特征
    print(f"\n  【涨停前5日汇总】")
    print(f"    5日累计涨幅: {pre_5['pct_chg'].sum():.2f}%")
    print(f"    5日上涨天数: {(pre_5['pct_chg'] > 0).sum()}")
    print(f"    5日下跌天数: {(pre_5['pct_chg'] < 0).sum()}")
    print(f"    5日最大涨幅: {pre_5['pct_chg'].max():.2f}%")
    print(f"    5日最大跌幅: {pre_5['pct_chg'].min():.2f}%")
    print(f"    5日平均量比: {pre_5['vol_ratio_5'].mean():.2f}")
    
    pattern['pre5_sum'] = pre_5['pct_chg'].sum()
    pattern['pre5_up_days'] = (pre_5['pct_chg'] > 0).sum()
    pattern['pre5_down_days'] = (pre_5['pct_chg'] < 0).sum()
    pattern['pre5_max_up'] = pre_5['pct_chg'].max()
    pattern['pre5_max_down'] = pre_5['pct_chg'].min()
    pattern['pre5_avg_vol_ratio'] = pre_5['vol_ratio_5'].mean()
    
    # 涨停前10日
    print(f"\n  【涨停前10日汇总】")
    print(f"    10日累计涨幅: {pre_10['pct_chg'].sum():.2f}%")
    print(f"    10日上涨天数: {(pre_10['pct_chg'] > 0).sum()}")
    print(f"    10日下跌天数: {(pre_10['pct_chg'] < 0).sum()}")
    print(f"    10日平均量比: {pre_10['vol_ratio_5'].mean():.2f}")
    
    pattern['pre10_sum'] = pre_10['pct_chg'].sum()
    pattern['pre10_up_days'] = (pre_10['pct_chg'] > 0).sum()
    pattern['pre10_down_days'] = (pre_10['pct_chg'] < 0).sum()
    
    # 涨停前20日
    print(f"\n  【涨停前20日汇总】")
    print(f"    20日累计涨幅: {pre_20['pct_chg'].sum():.2f}%")
    print(f"    20日上涨天数: {(pre_20['pct_chg'] > 0).sum()}")
    print(f"    20日下跌天数: {(pre_20['pct_chg'] < 0).sum()}")
    
    pattern['pre20_sum'] = pre_20['pct_chg'].sum()
    pattern['pre20_up_days'] = (pre_20['pct_chg'] > 0).sum()
    pattern['pre20_down_days'] = (pre_20['pct_chg'] < 0).sum()
    
    # 量能变化趋势
    if len(pre_10) >= 10:
        vol_first5 = pre_10.iloc[:5]['vol'].mean()
        vol_last5 = pre_10.iloc[-5:]['vol'].mean()
        vol_change = vol_last5 / vol_first5 if vol_first5 > 0 else 1
        print(f"\n  【量能趋势】")
        print(f"    前5日均量: {vol_first5:.0f}")
        print(f"    后5日均量: {vol_last5:.0f}")
        print(f"    量能变化比: {vol_change:.2f}")
        pattern['vol_trend'] = vol_change
    
    # 均线收敛度
    ma5 = prev_day['ma5']
    ma10 = prev_day['ma10']
    ma20 = prev_day['ma20']
    ma_spread = abs(ma5 - ma20) / ma20 * 100 if ma20 > 0 else 0
    print(f"\n  【均线状态】")
    print(f"    MA5: {ma5:.2f}, MA10: {ma10:.2f}, MA20: {ma20:.2f}")
    print(f"    MA5-MA20偏离: {ma_spread:.2f}%")
    print(f"    均线多头(MA5>MA10>MA20): {ma5 > ma10 > ma20}")
    pattern['ma_spread'] = ma_spread
    pattern['ma_bullish'] = ma5 > ma10 > ma20
    
    all_patterns.append(pattern)

print(f"\n{'='*80}")
print("三只股票特征对比")
print(f"{'='*80}")

if len(all_patterns) >= 2:
    df = pd.DataFrame(all_patterns)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 250)
    print(df.T.to_string())
    
    print(f"\n{'='*80}")
    print("共同规律分析（3/3或2/3符合）")
    print(f"{'='*80}")
    
    def check(col, cond, label):
        vals = df[col].tolist()
        match = sum(1 for v in vals if cond(v))
        status = "★3/3" if match == 3 else ("☆2/3" if match == 2 else " 1/3")
        print(f"  {status} | {label}: {[round(v,2) if isinstance(v,(int,float)) else v for v in vals]}")
        return match >= 2
    
    print(f"\n【涨跌幅区间】")
    check('pct_chg', lambda x: -3 <= x <= 3, "前一日涨跌幅±3%")
    check('pct_5d', lambda x: -8 <= x <= 8, "5日涨跌幅±8%")
    check('pct_10d', lambda x: -15 <= x <= 15, "10日涨跌幅±15%")
    check('pct_20d', lambda x: -20 <= x <= 20, "20日涨跌幅±20%")
    
    print(f"\n【RSI】")
    check('rsi6', lambda x: x < 60, "RSI6<60")
    check('rsi6', lambda x: 20 <= x <= 60, "RSI6在20-60")
    check('rsi12', lambda x: x < 60, "RSI12<60")
    
    print(f"\n【量能】")
    check('vol_ratio_5', lambda x: x < 1.3, "5日量比<1.3")
    check('vol_ratio_5', lambda x: 0.5 <= x <= 1.3, "5日量比0.5-1.3")
    check('vol_min_10d_ratio', lambda x: x < 1.0, "当日量/10日均量<1.0")
    
    print(f"\n【位置与振幅】")
    check('position_20d', lambda x: x < 70, "20日位置<70%")
    check('position_20d', lambda x: 20 <= x <= 70, "20日位置20-70%")
    check('amp_20d', lambda x: x >= 15, "20日振幅>=15%")
    check('amp_40d', lambda x: x >= 20, "40日振幅>=20%")
    
    print(f"\n【均线】")
    check('close_above_ma5', lambda x: x == True, "收盘在MA5上方")
    check('close_above_ma10', lambda x: x == True, "收盘在MA10上方")
    check('close_above_ma20', lambda x: x == True, "收盘在MA20上方")
    check('ma_bullish', lambda x: x == True, "均线多头排列")
    check('ma_spread', lambda x: x < 5, "MA5-MA20偏离<5%")
    
    print(f"\n【MACD】")
    check('macd', lambda x: x > -0.5, "MACD柱>-0.5")
    check('dif', lambda x: x > -1, "DIF>-1")
    
    print(f"\n【K线形态】")
    check('down_streak', lambda x: x >= 0, "连续下跌天数")
    check('lower_shadow_ratio', lambda x: x >= 10, "下影线占比>=10%")
    check('body_ratio', lambda x: x <= 70, "实体占比<=70%")
    
    print(f"\n【涨停基因】")
    check('limit_count_60d', lambda x: x >= 1, "60日至少1次涨停")
    
    print(f"\n【量能趋势】")
    check('vol_trend', lambda x: x <= 1.2, "后5日/前5日量比<=1.2（缩量）")
    
    print(f"\n{'='*80}")
    print("推荐新策略条件")
    print(f"{'='*80}")
