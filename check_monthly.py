import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from data_layer import get_all_data

cache = get_all_data(force_refresh=False)

print("=" * 60)
print("月线数据检查")
print("=" * 60)

test_code = '603286.SH'

monthly = cache['monthly']
stock_monthly = monthly[monthly['ts_code'] == test_code].sort_values('trade_date')
print(f"\n{test_code} 月线数据: {len(stock_monthly)} 条")
print(stock_monthly[['trade_date', 'open', 'high', 'low', 'close', 'pct_chg']].tail(10).to_string())

daily = cache['daily']
stock_daily = daily[daily['ts_code'] == test_code].sort_values('trade_date')
print(f"\n{test_code} 日线数据: {len(stock_daily)} 条")
print(f"日线日期范围: {stock_daily['trade_date'].min()} ~ {stock_daily['trade_date'].max()}")

print(f"\n最新月份的日线数据:")
last_date = stock_daily['trade_date'].max()
last_month = last_date.to_period('M')
last_month_daily = stock_daily[stock_daily['trade_date'].dt.to_period('M') == last_month]
print(f"  月份: {last_month}")
print(f"  交易日数: {len(last_month_daily)}")
if len(last_month_daily) > 0:
    print(f"  开盘: {last_month_daily.iloc[0]['open']}")
    print(f"  最高: {last_month_daily['high'].max()}")
    print(f"  最低: {last_month_daily['low'].min()}")
    print(f"  收盘: {last_month_daily.iloc[-1]['close']}")

weekly = cache['weekly']
stock_weekly = weekly[weekly['ts_code'] == test_code].sort_values('trade_date')
print(f"\n{test_code} 周线数据: {len(stock_weekly)} 条")
print(stock_weekly[['trade_date', 'open', 'high', 'low', 'close', 'pct_chg']].tail(10).to_string())

print("\n" + "=" * 60)
print("问题分析")
print("=" * 60)
print("查看月线最新日期是否和日线最新日期在同一个月")
if len(stock_monthly) > 0:
    last_monthly_date = stock_monthly['trade_date'].max()
    print(f"月线最新日期: {last_monthly_date}")
    print(f"日线最新日期: {last_date}")
    print(f"月线月份: {last_monthly_date.to_period('M')}")
    print(f"日线月份: {last_date.to_period('M')}")
    print(f"是否同月: {last_monthly_date.to_period('M') == last_date.to_period('M')}")
