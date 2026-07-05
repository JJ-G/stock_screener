import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from data_layer import get_all_data
from chart_generator import generate_stock_charts
from indicators import add_indicators

cache = get_all_data(force_refresh=False)
daily_df = add_indicators(cache['daily'].copy())
weekly_df = add_indicators(cache['weekly'].copy())
monthly_df = add_indicators(cache['monthly'].copy())

test_code = '603286.SH'

print("=" * 60)
print(f"{test_code} 月线数据详细检查")
print("=" * 60)

charts = generate_stock_charts(daily_df, weekly_df, monthly_df, test_code, n_months=40)
monthly_data = charts['monthly']

print(f"\n图表月线数据点数: {len(monthly_data['x'])}")
print(f"起始日期: {monthly_data['x'][0]}")
print(f"结束日期: {monthly_data['x'][-1]}")

print(f"\n最近6个月:")
for i in range(max(0, len(monthly_data['x'])-6), len(monthly_data['x'])):
    print(f"  {monthly_data['x'][i]}: 开{monthly_data['open'][i]:.2f} 高{monthly_data['high'][i]:.2f} 低{monthly_data['low'][i]:.2f} 收{monthly_data['close'][i]:.2f}")

print(f"\n数据层数:")
print(f"  EMA周期: {list(monthly_data['emas'].keys())}")
for period, values in monthly_data['emas'].items():
    valid = sum(1 for v in values if pd.notna(v))
    print(f"  EMA{period}: {valid}个有效值")
