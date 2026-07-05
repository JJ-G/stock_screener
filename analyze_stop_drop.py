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
print("涨停前止跌信号深度分析")
print("=" * 80)

all_patterns = []

for ts_code in STOCKS:
    print(f"\n{'='*60}")
    print(f"分析股票: {ts_code}")
    print(f"{'='*60}")
    
    stock_df = daily_df[daily_df['ts_code'] == ts_code].sort_values('trade_date').reset_index(drop=True)
    
    if len(stock_df) == 0:
        continue
    
    limit_up_mask = stock_df['pct_chg'] >= 9.5
    limit_up_indices = stock_df[limit_up_mask].index.tolist()
    
    if len(limit_up_indices) == 0:
        continue
    
    last_limit_idx = limit_up_indices[-1]
    last_limit_date = stock_df.loc[last_limit_idx, 'trade_date']
    
    print(f"  涨停日: {last_limit_date.strftime('%Y-%m-%d')}")
    
    # 取涨停前30日数据
    pre_30 = stock_df.iloc[max(0, last_limit_idx-30):last_limit_idx].copy().reset_index(drop=True)
    pre_10 = stock_df.iloc[max(0, last_limit_idx-10):last_limit_idx].copy().reset_index(drop=True)
    pre_5 = stock_df.iloc[max(0, last_limit_idx-5):last_limit_idx].copy().reset_index(drop=True)
    
    pattern = {'ts_code': ts_code}
    
    # 1. 下跌趋势分析
    print(f"\n  【下跌趋势分析】")
    if len(pre_30) >= 20:
        # 找涨停前的最低点
        min_idx = pre_30['low'].idxmin()
        min_date = pre_30.loc[min_idx, 'trade_date']
        min_price = pre_30.loc[min_idx, 'low']
        days_from_min_to_limit = len(pre_30) - 1 - min_idx
        
        print(f"    涨停前30日最低点: {min_price:.2f} ({min_date.strftime('%Y-%m-%d')})")
        print(f"    最低点距涨停日: {days_from_min_to_limit} 个交易日")
        
        # 最低点到涨停日的涨幅
        if min_idx < len(pre_30) - 1:
            rally_from_min = (pre_30.iloc[-1]['close'] / min_price - 1) * 100
            print(f"    最低点到涨停前一日涨幅: {rally_from_min:.2f}%")
        
        pattern['min_to_limit_days'] = days_from_min_to_limit
        pattern['rally_from_min'] = rally_from_min if min_idx < len(pre_30) - 1 else None
    
    # 2. 止跌信号分析 - 涨停前5日
    print(f"\n  【涨停前5日止跌信号】")
    
    # 连续下跌后的止跌
    pre10_pct = pre_10['pct_chg'].tolist()
    down_streak_before_limit = 0
    for i in range(len(pre10_pct)-1, -1, -1):
        if pre10_pct[i] < 0:
            down_streak_before_limit += 1
        else:
            break
    
    print(f"    涨停前连续下跌天数: {down_streak_before_limit} 天")
    pattern['down_streak_before'] = down_streak_before_limit
    
    # 涨停前一日的K线形态（止跌K线特征）
    prev_day = pre_5.iloc[-1]
    body = abs(prev_day['close'] - prev_day['open'])
    upper_shadow = prev_day['high'] - max(prev_day['open'], prev_day['close'])
    lower_shadow = min(prev_day['open'], prev_day['close']) - prev_day['low']
    total_range = prev_day['high'] - prev_day['low']
    
    print(f"\n  【涨停前一日K线形态（止跌K线）】")
    print(f"    涨跌幅: {prev_day['pct_chg']:.2f}%")
    print(f"    实体: {body:.2f} ({body/total_range*100:.1f}%)" if total_range > 0 else "    实体: N/A")
    print(f"    上影线: {upper_shadow:.2f} ({upper_shadow/total_range*100:.1f}%)" if total_range > 0 else "")
    print(f"    下影线: {lower_shadow:.2f} ({lower_shadow/total_range*100:.1f}%)" if total_range > 0 else "")
    print(f"    振幅: {total_range/prev_day['pre_close']*100:.2f}%")
    
    # 止跌K线判断
    is_hammer = lower_shadow > body * 2 and upper_shadow < body * 0.5 and prev_day['pct_chg'] > 0
    is_doji = body / total_range < 0.1 if total_range > 0 else False
    is_bullish_engulfing = False
    if len(pre_5) >= 2:
        prev2 = pre_5.iloc[-2]
        is_bullish_engulfing = (prev2['close'] < prev2['open'] and 
                                prev_day['close'] > prev_day['open'] and
                                prev_day['open'] < prev2['close'] and
                                prev_day['close'] > prev2['open'])
    
    print(f"\n    锤子线形态: {is_hammer}")
    print(f"    十字星形态: {is_doji}")
    print(f"    看涨吞没形态: {is_bullish_engulfing}")
    
    pattern['prev_lower_shadow_ratio'] = lower_shadow / total_range * 100 if total_range > 0 else 0
    pattern['prev_body_ratio'] = body / total_range * 100 if total_range > 0 else 0
    pattern['prev_is_hammer'] = is_hammer
    pattern['prev_is_doji'] = is_doji
    pattern['prev_is_engulfing'] = is_bullish_engulfing
    pattern['prev_pct_chg'] = prev_day['pct_chg']
    
    # 3. 量能止跌信号
    print(f"\n  【量能止跌信号】")
    if len(pre_10) >= 5:
        vol_first5 = pre_10.iloc[:5]['vol'].mean()
        vol_last5 = pre_10.iloc[-5:]['vol'].mean()
        vol_ratio = vol_last5 / vol_first5 if vol_first5 > 0 else 1
        print(f"    前10日前5日量均: {vol_first5:.0f}")
        print(f"    前10日后5日量均: {vol_last5:.0f}")
        print(f"    量比(后5/前5): {vol_ratio:.2f}")
        pattern['vol_decrease_ratio'] = vol_ratio
    
    # 地量止跌：涨停前几日是否出现阶段地量
    if len(pre_10) >= 3:
        min_vol_10 = pre_10['vol'].min()
        avg_vol_10 = pre_10['vol'].mean()
        vol_min_ratio = min_vol_10 / avg_vol_10 if avg_vol_10 > 0 else 1
        print(f"    10日地量/均量比: {vol_min_ratio:.2f}")
        pattern['vol_min_ratio'] = vol_min_ratio
    
    # 4. 均线止跌信号
    print(f"\n  【均线止跌信号】")
    if len(pre_5) >= 2:
        # 检查是否在重要均线处获得支撑
        last_close = pre_5.iloc[-1]['close']
        ma5 = pre_5.iloc[-1]['ma5']
        ma10 = pre_5.iloc[-1]['ma10']
        ma20 = pre_5.iloc[-1]['ma20']
        
        # 价格偏离均线的程度
        dev_ma5 = (last_close / ma5 - 1) * 100 if ma5 > 0 else 0
        dev_ma10 = (last_close / ma10 - 1) * 100 if ma10 > 0 else 0
        dev_ma20 = (last_close / ma20 - 1) * 100 if ma20 > 0 else 0
        
        print(f"    价格偏离MA5: {dev_ma5:.2f}%")
        print(f"    价格偏离MA10: {dev_ma10:.2f}%")
        print(f"    价格偏离MA20: {dev_ma20:.2f}%")
        
        pattern['dev_ma5'] = dev_ma5
        pattern['dev_ma10'] = dev_ma10
        pattern['dev_ma20'] = dev_ma20
    
    # 5. RSI止跌信号（底背离或超卖反弹）
    print(f"\n  【RSI止跌信号】")
    print(f"    RSI6: {prev_day['rsi6']:.1f}")
    print(f"    RSI12: {prev_day['rsi12']:.1f}")
    print(f"    RSI6 < 30 (超卖): {prev_day['rsi6'] < 30}")
    print(f"    RSI6 20-40 (弱势区): {20 <= prev_day['rsi6'] < 40}")
    
    pattern['rsi6'] = prev_day['rsi6']
    pattern['rsi12'] = prev_day['rsi12']
    pattern['rsi6_oversold'] = prev_day['rsi6'] < 30
    
    # 6. MACD止跌信号
    print(f"\n  【MACD止跌信号】")
    print(f"    DIF: {prev_day['dif']:.3f}, DEA: {prev_day['dea']:.3f}, MACD柱: {prev_day['macd']:.3f}")
    print(f"    MACD柱在缩短: ", end="")
    
    if len(pre_5) >= 3:
        macd_vals = [pre_5.iloc[i]['macd'] for i in range(len(pre_5))]
        # 检查绿柱是否在缩短（止跌信号）
        if macd_vals[-1] < 0 and macd_vals[-2] < 0 and macd_vals[-3] < 0:
            green_shrinking = abs(macd_vals[-1]) < abs(macd_vals[-2]) < abs(macd_vals[-3])
            print(green_shrinking)
            pattern['macd_green_shrinking'] = green_shrinking
        else:
            print(False)
            pattern['macd_green_shrinking'] = False
    else:
        print("N/A")
        pattern['macd_green_shrinking'] = False
    
    # 7. 涨停前3日走势形态
    print(f"\n  【涨停前3日走势】")
    for i in range(max(0, len(pre_5)-3), len(pre_5)):
        d = pre_5.iloc[i]
        print(f"    T-{len(pre_5)-i}: {d['trade_date'].strftime('%Y-%m-%d')} 涨跌幅: {d['pct_chg']:+.2f}% 量比: {d['vol_ratio_5']:.2f}")
    
    all_patterns.append(pattern)

print(f"\n{'='*80}")
print("止跌信号汇总对比")
print(f"{'='*80}")

if len(all_patterns) >= 2:
    df = pd.DataFrame(all_patterns)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 200)
    print(df.T.to_string())
    
    print(f"\n{'='*80}")
    print("可量化止跌信号筛选（2/3以上符合）")
    print(f"{'='*80}")
    
    def check_common(col_name, condition, label):
        values = df[col_name].tolist()
        match_count = sum(1 for v in values if condition(v))
        pct = match_count / len(values) * 100
        status = "★ 3/3" if match_count == 3 else ("☆ 2/3" if match_count == 2 else "  1/3")
        print(f"  {status} | {label}: {[round(v, 2) if isinstance(v, (int, float)) else v for v in values]}")
        return match_count >= 2
    
    print(f"\n【K线形态止跌】")
    check_common('prev_lower_shadow_ratio', lambda x: x >= 20, "下影线占比>=20%")
    check_common('prev_is_hammer', lambda x: x == True, "锤子线形态")
    check_common('prev_pct_chg', lambda x: x >= -2, "前一日跌幅<=2%（止跌）")
    check_common('prev_pct_chg', lambda x: x > 0, "前一日上涨（小阳线止跌）")
    
    print(f"\n【量能止跌】")
    check_common('vol_min_ratio', lambda x: x <= 0.7, "10日地量/均量<=0.7（地量）")
    check_common('vol_decrease_ratio', lambda x: x <= 1.0, "后5日/前5日量比<=1（缩量止跌）")
    
    print(f"\n【RSI止跌】")
    check_common('rsi6', lambda x: x < 50, "RSI6<50（弱势区反弹）")
    check_common('rsi6_oversold', lambda x: x == True, "RSI6<30（超卖反弹）")
    
    print(f"\n【时间周期】")
    check_common('min_to_limit_days', lambda x: 1 <= x <= 10, "最低点后1-10天内涨停")
    check_common('down_streak_before', lambda x: x >= 1, "涨停前至少连续跌1天")
    
    print(f"\n{'='*80}")
    print("推荐止跌信号组合（可量化）")
    print(f"{'='*80}")
    print("""
核心止跌信号（2个以上同时出现更可靠）：
1. 缩量止跌：10日地量/均量比 <= 0.7（地量见地价）
2. 下影线止跌：涨停前一日下影线占比 >= 20%（支撑显现）
3. 小阳止跌：涨停前一日收阳线（多方开始反击）
4. RSI超卖：RSI6 < 30 或在20-40弱势区（空方衰竭）
5. 绿柱缩短：MACD绿柱连续缩短（下跌动能减弱）
6. 止跌后1-5日内涨停（下跌后快速反弹）
""")
