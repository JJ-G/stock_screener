import tushare as ts
import pandas as pd
import numpy as np
import os
import time
import pickle
from datetime import datetime, timedelta

API_KEY = "06fef587850e78e30aa233297ce5674a1fff006887427ad0"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CACHE_FILE = os.path.join(DATA_DIR, "stock_data_cache.pkl")
STOCK_LIST_FILE = os.path.join(DATA_DIR, "stock_list.csv")

ts.set_token(API_KEY)
pro = ts.pro_api()
pro._DataApi__http_url = "https://teajoin.com"


def ensure_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def is_st_name(name):
    if pd.isna(name):
        return False
    name_str = str(name)
    return 'ST' in name_str or '退' in name_str


def is_main_or_sme(ts_code):
    if pd.isna(ts_code):
        return False
    code = str(ts_code)
    if code.startswith('600') or code.startswith('601') or code.startswith('603') or code.startswith('605'):
        return True
    if code.startswith('000') or code.startswith('001') or code.startswith('002') or code.startswith('003'):
        return True
    return False


def get_stock_list(force_refresh=False):
    ensure_dir()
    if os.path.exists(STOCK_LIST_FILE) and not force_refresh:
        df = pd.read_csv(STOCK_LIST_FILE, dtype={'symbol': str})
        return df

    print("[数据层] 获取股票列表...")
    df = pro.stock_basic(exchange='', list_status='L',
                         fields='ts_code,symbol,name,area,industry,list_date,market')
    df['is_st'] = df['name'].apply(is_st_name)
    df = df[~df['is_st']].copy()
    df['is_main_sme'] = df['ts_code'].apply(is_main_or_sme)
    df = df[df['is_main_sme']].copy()
    df = df.reset_index(drop=True)
    df.to_csv(STOCK_LIST_FILE, index=False, encoding='utf-8-sig')
    print(f"[数据层] 沪深主板+中小板非ST股票: {len(df)} 只")
    return df


def get_trade_dates(end_date, days=200):
    start_date = (datetime.strptime(end_date, "%Y%m%d") - timedelta(days=days * 2)).strftime("%Y%m%d")
    df = pro.trade_cal(exchange='SSE', start_date=start_date, end_date=end_date)
    df = df[df['is_open'] == 1].sort_values('cal_date').reset_index(drop=True)
    return df['cal_date'].tolist()


def fetch_daily_batch(trade_dates):
    print(f"[数据层] 批量获取 {len(trade_dates)} 天日线数据...")
    all_data = []
    t0 = time.time()
    for i, trade_date in enumerate(trade_dates):
        try:
            df = pro.daily(trade_date=trade_date)
            if df is not None and len(df) > 0:
                all_data.append(df)
            if (i + 1) % 20 == 0:
                elapsed = time.time() - t0
                print(f"  已获取 {i+1}/{len(trade_dates)} 天, 累计 {sum(len(d) for d in all_data)} 条")
            time.sleep(0.01)
        except Exception as e:
            print(f"  ⚠️ {trade_date} 获取失败: {e}")
    if not all_data:
        return pd.DataFrame()
    result = pd.concat(all_data, ignore_index=True)
    result['trade_date'] = pd.to_datetime(result['trade_date'])
    for col in ['open', 'high', 'low', 'close', 'pre_close', 'change', 'pct_chg', 'vol', 'amount']:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors='coerce')
    result = result.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    elapsed = time.time() - t0
    print(f"[数据层] 日线获取完成: {len(result)} 条, 耗时 {elapsed:.1f}s")
    return result


def fetch_weekly_batch(weekly_dates):
    print(f"[数据层] 批量获取 {len(weekly_dates)} 周周线数据...")
    all_data = []
    t0 = time.time()
    for i, trade_date in enumerate(weekly_dates):
        try:
            df = pro.weekly(trade_date=trade_date)
            if df is not None and len(df) > 0:
                all_data.append(df)
            if (i + 1) % 10 == 0:
                elapsed = time.time() - t0
                print(f"  已获取 {i+1}/{len(weekly_dates)} 周, 累计 {sum(len(d) for d in all_data)} 条")
            time.sleep(0.01)
        except Exception as e:
            print(f"  ⚠️ 周线 {trade_date} 获取失败: {e}")
    if not all_data:
        return pd.DataFrame()
    result = pd.concat(all_data, ignore_index=True)
    result['trade_date'] = pd.to_datetime(result['trade_date'])
    for col in ['open', 'high', 'low', 'close', 'pre_close', 'change', 'pct_chg', 'vol', 'amount']:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors='coerce')
    result = result.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    elapsed = time.time() - t0
    print(f"[数据层] 周线获取完成: {len(result)} 条, 耗时 {elapsed:.1f}s")
    return result


def fetch_monthly_batch(monthly_dates):
    print(f"[数据层] 批量获取 {len(monthly_dates)} 月月线数据...")
    all_data = []
    t0 = time.time()
    for i, trade_date in enumerate(monthly_dates):
        try:
            df = pro.monthly(trade_date=trade_date)
            if df is not None and len(df) > 0:
                all_data.append(df)
            if (i + 1) % 10 == 0:
                elapsed = time.time() - t0
                print(f"  已获取 {i+1}/{len(monthly_dates)} 月, 累计 {sum(len(d) for d in all_data)} 条")
            time.sleep(0.01)
        except Exception as e:
            print(f"  ⚠️ 月线 {trade_date} 获取失败: {e}")
    if not all_data:
        return pd.DataFrame()
    result = pd.concat(all_data, ignore_index=True)
    result['trade_date'] = pd.to_datetime(result['trade_date'])
    for col in ['open', 'high', 'low', 'close', 'pre_close', 'change', 'pct_chg', 'vol', 'amount']:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors='coerce')
    result = result.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    elapsed = time.time() - t0
    print(f"[数据层] 月线获取完成: {len(result)} 条, 耗时 {elapsed:.1f}s")
    return result


def derive_period_dates(trade_dates, period='W'):
    dates_dt = pd.to_datetime(trade_dates, format='%Y%m%d')
    df = pd.DataFrame({'date': dates_dt})
    if period == 'W':
        df['key'] = df['date'].dt.isocalendar().year.astype(str) + '-' + df['date'].dt.isocalendar().week.astype(str)
    else:
        df['key'] = df['date'].dt.year.astype(str) + '-' + df['date'].dt.month.astype(str)
    end_dates = df.groupby('key')['date'].max().sort_values()
    end_date_strs = [d.strftime('%Y%m%d') for d in end_dates]
    return end_date_strs


def build_period_from_daily(daily_df, period='W'):
    """从日线合成当前未完结的周/月数据"""
    df = daily_df.copy()
    if period == 'W':
        df['year'] = df['trade_date'].dt.isocalendar().year.astype(int)
        df['period'] = df['trade_date'].dt.isocalendar().week.astype(int)
    else:
        df['year'] = df['trade_date'].dt.year
        df['period'] = df['trade_date'].dt.month

    result = df.groupby(['ts_code', 'year', 'period']).agg(
        open=('open', 'first'),
        high=('high', 'max'),
        low=('low', 'min'),
        close=('close', 'last'),
        vol=('vol', 'sum'),
        amount=('amount', 'sum'),
        trade_date=('trade_date', 'max'),
    ).reset_index()

    result = result.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    result['pre_close'] = result.groupby('ts_code')['close'].shift(1)
    result['pct_chg'] = (result['close'] / result['pre_close'] - 1) * 100
    result['change'] = result['close'] - result['pre_close']

    result = result[['ts_code', 'trade_date', 'open', 'high', 'low', 'close',
                     'pre_close', 'change', 'pct_chg', 'vol', 'amount']]
    return result


def merge_api_and_synthetic(api_df, synth_df, target_codes):
    """合并API拉取的已完结周期数据和日线合成的未完结周期数据"""
    cols = ['ts_code', 'trade_date', 'open', 'high', 'low', 'close',
            'pre_close', 'change', 'pct_chg', 'vol', 'amount']

    parts = []
    if api_df is not None and len(api_df) > 0:
        api_df = api_df[api_df['ts_code'].isin(target_codes)].copy()
        # 确保change列存在
        if 'change' not in api_df.columns:
            api_df['change'] = api_df['close'] - api_df['pre_close']
        api_df = api_df[[c for c in cols if c in api_df.columns]]
        parts.append(api_df)
        api_dates = set(api_df['trade_date'].astype(str))
    else:
        api_dates = set()

    if synth_df is not None and len(synth_df) > 0:
        synth_df = synth_df[synth_df['ts_code'].isin(target_codes)].copy()
        # 只保留API没有的（未完结周期）
        synth_df = synth_df[~synth_df['trade_date'].astype(str).isin(api_dates)]
        synth_df = synth_df[[c for c in cols if c in synth_df.columns]]
        parts.append(synth_df)

    if not parts:
        return pd.DataFrame(columns=cols)

    merged = pd.concat(parts, ignore_index=True)
    merged = merged.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
    return merged


def load_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'rb') as f:
                cache = pickle.load(f)
            print(f"[数据层] 从缓存加载数据")
            return cache
        except Exception as e:
            print(f"[数据层] 缓存加载失败: {e}")
    return None


def save_cache(cache):
    ensure_dir()
    try:
        with open(CACHE_FILE, 'wb') as f:
            pickle.dump(cache, f)
        print(f"[数据层] 数据已缓存到 {CACHE_FILE}")
    except Exception as e:
        print(f"[数据层] 缓存保存失败: {e}")


def get_all_data(force_refresh=False, daily_days=120):
    cache = None
    if not force_refresh:
        cache = load_cache()

    if cache is not None and not force_refresh:
        return cache

    print("=" * 60)
    print("[数据层] 开始全量数据拉取")
    print("=" * 60)

    stock_list = get_stock_list(force_refresh=force_refresh)
    ts_codes = stock_list['ts_code'].tolist()

    today = datetime.now().strftime("%Y%m%d")
    # 需要40个月的交易日历，约900个交易日
    trade_dates = get_trade_dates(today, days=900)
    last_date = trade_dates[-1]
    daily_dates = trade_dates[-daily_days:]

    daily_df = fetch_daily_batch(daily_dates)

    target_codes = set(stock_list['ts_code'].tolist())
    daily_df = daily_df[daily_df['ts_code'].isin(target_codes)].copy().reset_index(drop=True)
    print(f"[数据层] 过滤后目标股票: {daily_df['ts_code'].nunique()} 只, {len(daily_df)} 条日线")

    # 周线：API拉取已完结的周 + 日线合成当前未完结的周
    all_weekly_end_dates = derive_period_dates(trade_dates, period='W')
    # 已完结周（排除最后一个可能未完结的周）
    completed_weekly_dates = all_weekly_end_dates[:-1][-40:]
    weekly_api_df = fetch_weekly_batch(completed_weekly_dates)
    # 日线合成所有周（含当前未完结）
    weekly_synth_df = build_period_from_daily(daily_df, period='W')
    weekly_df = merge_api_and_synthetic(weekly_api_df, weekly_synth_df, target_codes)
    # 每只股票只保留最近40周
    weekly_df = weekly_df.groupby('ts_code').tail(40).reset_index(drop=True)
    print(f"[数据层] 周线(API+合成): {weekly_df['ts_code'].nunique()} 只, {len(weekly_df)} 条")

    # 月线：API拉取已完结的月 + 日线合成当前未完结的月
    all_monthly_end_dates = derive_period_dates(trade_dates, period='M')
    completed_monthly_dates = all_monthly_end_dates[:-1][-40:]
    monthly_api_df = fetch_monthly_batch(completed_monthly_dates)
    monthly_synth_df = build_period_from_daily(daily_df, period='M')
    monthly_df = merge_api_and_synthetic(monthly_api_df, monthly_synth_df, target_codes)
    # 每只股票只保留最近40月
    monthly_df = monthly_df.groupby('ts_code').tail(40).reset_index(drop=True)
    print(f"[数据层] 月线(API+合成): {monthly_df['ts_code'].nunique()} 只, {len(monthly_df)} 条")

    cache = {
        'stock_list': stock_list,
        'daily': daily_df,
        'weekly': weekly_df,
        'monthly': monthly_df,
        'last_update': datetime.now(),
        'trade_dates': trade_dates,
    }

    save_cache(cache)
    print("=" * 60)
    print(f"[数据层] 数据拉取完成")
    print(f"  股票数: {len(stock_list)}")
    print(f"  日线: {len(daily_df)} 条")
    print(f"  周线: {len(weekly_df)} 条")
    print(f"  月线: {len(monthly_df)} 条")
    print("=" * 60)

    return cache


if __name__ == "__main__":
    cache = get_all_data(force_refresh=False)
