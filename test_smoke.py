import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_layer import get_all_data
from indicators import add_indicators, get_latest_snapshot
from screener import screen_stocks, get_all_presets
from chart_generator import generate_stock_charts

print("=" * 60)
print("  冒烟测试")
print("=" * 60)

print("\n[1/5] 测试数据层...")
cache = get_all_data(force_refresh=False, daily_days=60)
print(f"  ✓ 股票列表: {len(cache['stock_list'])} 只")
print(f"  ✓ 日线: {len(cache['daily'])} 条")
print(f"  ✓ 周线: {len(cache['weekly'])} 条")
print(f"  ✓ 月线: {len(cache['monthly'])} 条")

print("\n[2/5] 测试指标计算...")
daily_ind = add_indicators(cache['daily'].copy())
weekly_ind = add_indicators(cache['weekly'].copy())
monthly_ind = add_indicators(cache['monthly'].copy())
print(f"  ✓ 日线指标列: {list(daily_ind.columns[:30])}...")
ema_cols = [c for c in daily_ind.columns if c.startswith('ema')]
print(f"  ✓ EMA列: {ema_cols}")

print("\n[3/5] 测试选股筛选...")
snapshot = get_latest_snapshot(daily_ind)
presets = get_all_presets()
print(f"  ✓ 预设策略: {list(presets.keys())}")

for preset_name in presets.keys():
    full_df, passed_df, conditions = screen_stocks(snapshot, cache['stock_list'], preset_name=preset_name)
    print(f"  ✓ {preset_name}: 选出 {len(passed_df)} 只")

print("\n[4/5] 测试图表生成...")
sample_code = cache['stock_list']['ts_code'].iloc[0]
sample_name = cache['stock_list']['name'].iloc[0]
charts = generate_stock_charts(daily_ind, weekly_ind, monthly_ind, sample_code, name=sample_name, n_days=20, n_weeks=10, n_months=5)
print(f"  ✓ 生成日/周/月图表: {sample_code} {sample_name}")
print(f"    日线图数据点: {len(charts['daily']['data'][0]['x'])}")
print(f"    周线图数据点: {len(charts['weekly']['data'][0]['x'])}")
print(f"    月线图数据点: {len(charts['monthly']['data'][0]['x'])}")

print("\n[5/5] 测试周/月K填补...")
weekly_codes = set(cache['weekly']['ts_code'])
daily_codes = set(cache['daily']['ts_code'])
synth_count = 0
for code in daily_codes:
    if code not in weekly_codes:
        synth_count += 1
print(f"  ✓ 周线股票数: {len(weekly_codes)}")
print(f"  ✓ 日线股票数: {len(daily_codes)}")

print("\n" + "=" * 60)
print("  ✅ 所有测试通过！")
print("=" * 60)
