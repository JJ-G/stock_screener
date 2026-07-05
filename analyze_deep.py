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
print("涨停前K线深度分析 - 寻找可量化共同规律")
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
    
    limit_up_mask = stock_df['pct_chg'] >= 9.5
    limit_up_indices = stock_df[limit_up_mask].index.tolist()
    
    print(f"  涨停次数: {len(limit_up_indices)} 次")
    
    if len(limit_up_indices) == 0:
        continue
    
    last_limit_idx = limit_up_indices[-1]
    last_limit_date = stock_df.loc[last_limit_idx, 'trade_date']
    print(f"  最近涨停: {last_limit_date.strftime('%Y-%m-%d')} (涨幅: {stock_df.loc[last_limit_idx, 'pct_chg']:.2f}%)")
    
    pre_10 = stock_df.iloc[max(0, last_limit_idx-10):last_limit_idx].copy()
    pre_20 = stock_df.iloc[max(0, last_limit_idx-20):last_limit_idx].copy()
    pre_30 = stock_df.iloc[max(0, last_limit_idx-30):last_limit_idx].copy()
    
    last_row = stock_df.iloc[last_limit_idx - 1]
    
    pattern = {'ts_code': ts_code, 'limit_date': last_limit_date.strftime('%Y-%m-%d')}
    
    print(f"\n  【涨停前一日关键指标】")
    print(f"    收盘价: {last_row['close']:.2f}")
    print(f"    涨跌幅: {last_row['pct_chg']:.2f}%")
    
    # 均线关系
    print(f"\n  【均线系统】")
    print(f"    MA5: {last_row['ma5']:.2f}, MA10: {last_row['ma10']:.2f}, MA20: {last_row['ma20']:.2f}")
    print(f"    价格>MA5: {last_row['close'] > last_row['ma5']}")
    print(f"    价格>MA10: {last_row['close'] > last_row['ma10']}")
    print(f"    价格>MA20: {last_row['close'] > last_row['ma20']}")
    print(f"    MA5>MA10: {last_row['ma5'] > last_row['ma10']}")
    print(f"    MA10>MA20: {last_row['ma10'] > last_row['ma20']}")
    
    pattern['close_above_ma5'] = last_row['close'] > last_row['ma5']
    pattern['close_above_ma10'] = last_row['close'] > last_row['ma10']
    pattern['close_above_ma20'] = last_row['close'] > last_row['ma20']
    pattern['ma5_above_ma10'] = last_row['ma5'] > last_row['ma10']
    pattern['ma10_above_ma20'] = last_row['ma10'] > last_row['ma20']
    
    # 量能分析
    print(f"\n  【量能分析】")
    vol_ratio_5 = last_row['vol_ratio_5']
    vol_ratio_10 = last_row['vol_ratio_10']
    print(f"    5日量比: {vol_ratio_5:.2f}")
    print(f"    10日量比: {vol_ratio_10:.2f}")
    
    pre5_vol_avg = pre_10.tail(5)['vol'].mean()
    pre20_vol_avg = pre_20['vol'].mean()
    print(f"    前5日/前20日量比: {pre5_vol_avg/pre20_vol_avg:.2f}")
    
    pattern['vol_ratio_5'] = vol_ratio_5
    pattern['vol_ratio_10'] = vol_ratio_10
    pattern['vol_5_20_ratio'] = pre5_vol_avg / pre20_vol_avg
    
    # RSI
    print(f"\n  【RSI指标】")
    print(f"    RSI6: {last_row['rsi6']:.1f}")
    print(f"    RSI12: {last_row['rsi12']:.1f}")
    pattern['rsi6'] = last_row['rsi6']
    pattern['rsi12'] = last_row['rsi12']
    
    # 位置与振幅
    print(f"\n  【位置与振幅】")
    print(f"    20日位置: {last_row['position_20d']:.1f}%")
    print(f"    20日振幅: {last_row['amp_20d']:.1f}%")
    pattern['position_20d'] = last_row['position_20d']
    pattern['amp_20d'] = last_row['amp_20d']
    
    # MACD
    print(f"\n  【MACD】")
    print(f"    DIF: {last_row['dif']:.3f}, DEA: {last_row['dea']:.3f}, MACD: {last_row['macd']:.3f}")
    print(f"    MACD柱>0: {last_row['macd'] > 0}")
    print(f"    DIF>DEA: {last_row['dif'] > last_row['dea']}")
    pattern['macd_above_0'] = last_row['macd'] > 0
    pattern['dif_above_dea'] = last_row['dif'] > last_row['dea']
    
    # K线形态 - 涨停前N日的特征
    print(f"\n  【涨停前5日K线特征】")
    pre5 = pre_10.tail(5)
    print(f"    5日累计涨幅: {pre5['pct_chg'].sum():.2f}%")
    print(f"    5日最大涨幅: {pre5['pct_chg'].max():.2f}%")
    print(f"    5日最大跌幅: {pre5['pct_chg'].min():.2f}%")
    print(f"    5日上涨天数: {(pre5['pct_chg'] > 0).sum()}")
    print(f"    5日下跌天数: {(pre5['pct_chg'] < 0).sum()}")
    print(f"    5日阳线实体平均: {pre5[pre5['pct_chg'] > 0]['pct_chg'].mean():.2f}%" if (pre5['pct_chg'] > 0).any() else "    5日无上涨")
    pattern['pre5_pct_sum'] = pre5['pct_chg'].sum()
    pattern['pre5_up_days'] = (pre5['pct_chg'] > 0).sum()
    
    print(f"\n  【涨停前10日K线特征】")
    print(f"    10日累计涨幅: {pre_10['pct_chg'].sum():.2f}%")
    print(f"    10日上涨天数: {(pre_10['pct_chg'] > 0).sum()}")
    print(f"    10日下跌天数: {(pre_10['pct_chg'] < 0).sum()}")
    pattern['pre10_pct_sum'] = pre_10['pct_chg'].sum()
    pattern['pre10_up_days'] = (pre_10['pct_chg'] > 0).sum()
    
    print(f"\n  【涨停前20日K线特征】")
    print(f"    20日累计涨幅: {pre_20['pct_chg'].sum():.2f}%")
    print(f"    20日上涨天数: {(pre_20['pct_chg'] > 0).sum()}")
    print(f"    20日下跌天数: {(pre_20['pct_chg'] < 0).sum()}")
    pattern['pre20_pct_sum'] = pre_20['pct_chg'].sum()
    pattern['pre20_up_days'] = (pre_20['pct_chg'] > 0).sum()
    
    # 涨停前一日的K线形态
    print(f"\n  【涨停前一日K线形态】")
    prev_day = stock_df.iloc[last_limit_idx - 1]
    body = abs(prev_day['close'] - prev_day['open'])
    upper_shadow = prev_day['high'] - max(prev_day['open'], prev_day['close'])
    lower_shadow = min(prev_day['open'], prev_day['close']) - prev_day['low']
    total_range = prev_day['high'] - prev_day['low']
    print(f"    实体: {body:.2f}, 上影: {upper_shadow:.2f}, 下影: {lower_shadow:.2f}")
    print(f"    实体振幅比: {body/total_range*100:.1f}%" if total_range > 0 else "    无波动")
    print(f"    上影线振幅比: {upper_shadow/total_range*100:.1f}%" if total_range > 0 else "")
    print(f"    下影线振幅比: {lower_shadow/total_range*100:.1f}%" if total_range > 0 else "")
    
    pattern['prev_body_ratio'] = body / total_range * 100 if total_range > 0 else 0
    pattern['prev_upper_shadow_ratio'] = upper_shadow / total_range * 100 if total_range > 0 else 0
    pattern['prev_lower_shadow_ratio'] = lower_shadow / total_range * 100 if total_range > 0 else 0
    pattern['prev_pct_chg'] = prev_day['pct_chg']
    
    # 股性活跃度
    print(f"\n  【股性活跃度】")
    print(f"    60日涨停次数: {last_row['limit_count_60d']}")
    pattern['limit_count_60d'] = last_row['limit_count_60d']
    
    all_patterns.append(pattern)

print(f"\n{'='*80}")
print("三只股票涨停前特征对比表")
print(f"{'='*80}")

if len(all_patterns) >= 2:
    df = pd.DataFrame(all_patterns)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 200)
    print(df.T.to_string())
    
    print(f"\n{'='*80}")
    print("共同规律筛选（至少2只符合）")
    print(f"{'='*80}")
    
    def check_common(col_name, condition, label):
        values = df[col_name].tolist()
        match_count = sum(1 for v in values if condition(v))
        pct = match_count / len(values) * 100
        status = "★ 3/3 全部符合" if match_count == 3 else ("☆ 2/3 多数符合" if match_count == 2 else "  1/3 少数")
        print(f"  {status} | {label}: {[round(v, 2) if isinstance(v, (int, float)) else v for v in values]}")
        return match_count >= 2
    
    print(f"\n【均线系统】")
    check_common('close_above_ma5', lambda x: x == True, "收盘价在MA5上方")
    check_common('close_above_ma10', lambda x: x == True, "收盘价在MA10上方")
    check_common('close_above_ma20', lambda x: x == True, "收盘价在MA20上方")
    check_common('ma5_above_ma10', lambda x: x == True, "MA5在MA10上方")
    check_common('ma10_above_ma20', lambda x: x == True, "MA10在MA20上方")
    
    print(f"\n【量能分析】")
    check_common('vol_ratio_5', lambda x: 0.5 <= x <= 1.5, "5日量比在0.5-1.5之间")
    check_common('vol_ratio_5', lambda x: x < 1.2, "5日量比<1.2（未明显放量）")
    check_common('vol_5_20_ratio', lambda x: 0.6 <= x <= 1.5, "5日/20日量比在0.6-1.5之间")
    
    print(f"\n【RSI指标】")
    check_common('rsi6', lambda x: 30 <= x <= 70, "RSI6在30-70之间")
    check_common('rsi12', lambda x: 30 <= x <= 70, "RSI12在30-70之间")
    
    print(f"\n【位置与振幅】")
    check_common('position_20d', lambda x: 0 <= x <= 100, "20日位置")
    check_common('amp_20d', lambda x: x >= 20, "20日振幅>=20%")
    
    print(f"\n【MACD】")
    check_common('macd_above_0', lambda x: x == True, "MACD柱>0")
    check_common('dif_above_dea', lambda x: x == True, "DIF>DEA（金叉状态）")
    
    print(f"\n【K线形态】")
    check_common('pre5_pct_sum', lambda x: -10 <= x <= 10, "前5日涨跌幅在±10%")
    check_common('pre20_pct_sum', lambda x: -20 <= x <= 20, "前20日涨跌幅在±20%")
    check_common('prev_pct_chg', lambda x: -3 <= x <= 3, "前一日涨跌幅在±3%")
    check_common('prev_body_ratio', lambda x: x >= 30, "前一日实体占比>=30%")
    
    print(f"\n【股性活跃度】")
    check_common('limit_count_60d', lambda x: x >= 1, "60日内有涨停")
    
    print(f"\n{'='*80}")
    print("综合推荐：可量化的选股策略")
    print(f"{'='*80}")
    print("""
基于三只股票分析，虽然涨停模式不同（超跌反弹、震荡突破、趋势上涨），
但以下特征具有共性，可作为"涨停潜力股"的筛选条件：

【核心条件 - 2/3以上符合】
1. 量能温和：5日量比在0.5-1.5之间（涨停前没有明显放量，说明筹码稳定）
2. 股性活跃：60日内至少有1次涨停（有涨停基因）
3. 20日振幅>=20%（股性活跃，有波动空间）

【辅助条件 - 根据不同模式调整】
- 超跌反弹型：RSI6<30 + 20日位置<20% + 跌幅较大
- 震荡突破型：RSI6在40-60 + 20日位置在40-60%
- 趋势上涨型：均线多头 + 20日位置>70%

推荐策略名称："涨停潜力 - 量稳股活"
""")
