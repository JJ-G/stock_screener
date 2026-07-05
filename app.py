import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template, request, jsonify
import time
from datetime import datetime

from data_layer import get_all_data, get_stock_list
from indicators import add_indicators, get_latest_snapshot
from screener import screen_stocks, get_all_presets, parse_natural_language
from chart_generator import generate_stock_charts, get_stock_info_row
from ai_analyzer import analyze_top_stocks
from llm_analyzer import call_llm
import numpy as np
import json

app = Flask(__name__, template_folder='templates', static_folder='static')

_data_cache = None
_daily_with_indicators = None
_weekly_with_indicators = None
_monthly_with_indicators = None


def clean_json_data(obj):
    if isinstance(obj, dict):
        return {k: clean_json_data(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_json_data(item) for item in obj]
    elif isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj) or np.isneginf(obj):
            return 0
        return round(obj, 4)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        if np.isnan(obj) or np.isinf(obj):
            return 0
        return round(float(obj), 4)
    return obj


def safe_jsonify(data):
    return app.response_class(
        response=json.dumps(clean_json_data(data), ensure_ascii=False),
        status=200,
        mimetype='application/json'
    )


def ensure_data(force_refresh=False):
    global _data_cache, _daily_with_indicators, _weekly_with_indicators, _monthly_with_indicators

    if _data_cache is None or force_refresh:
        _data_cache = get_all_data(force_refresh=force_refresh, daily_days=120)

        print("[服务层] 计算日线指标...")
        _daily_with_indicators = add_indicators(_data_cache['daily'].copy())

        print("[服务层] 计算周线指标...")
        _weekly_with_indicators = add_indicators(_data_cache['weekly'].copy())

        print("[服务层] 计算月线指标...")
        _monthly_with_indicators = add_indicators(_data_cache['monthly'].copy())

    return _data_cache


@app.route('/')
def index():
    ensure_data()
    presets = get_all_presets()
    stock_list = _data_cache['stock_list']
    industries = sorted(stock_list['industry'].dropna().unique().tolist())

    latest_date = _daily_with_indicators['trade_date'].max().strftime('%Y-%m-%d')
    total_stocks = len(stock_list)

    return render_template('index.html',
                           presets=presets,
                           industries=industries,
                           latest_date=latest_date,
                           total_stocks=total_stocks)


@app.route('/api/screen', methods=['POST'])
def api_screen():
    ensure_data()

    data = request.get_json() or {}
    preset_name = data.get('preset', '')
    natural_query = data.get('query', '')
    industry_filter = data.get('industry', '')
    sort_by = data.get('sort_by', 'rsi6')
    sort_order = data.get('sort_order', 'asc')

    page = int(data.get('page', 1))
    page_size = int(data.get('page_size', 20))

    snapshot = get_latest_snapshot(_daily_with_indicators)
    stock_info = _data_cache['stock_list']

    if natural_query:
        detected_preset, _ = parse_natural_language(natural_query)
        if detected_preset:
            preset_name = detected_preset

    full_df, passed_df, conditions = screen_stocks(
        snapshot, stock_info, preset_name=preset_name
    )

    if industry_filter and industry_filter != '全部':
        passed_df = passed_df[passed_df['industry'] == industry_filter].copy()

    if len(passed_df) > 0 and sort_by in passed_df.columns:
        ascending = sort_order == 'asc'
        passed_df = passed_df.sort_values(sort_by, ascending=ascending).reset_index(drop=True)

    total = len(passed_df)
    total_pages = (total + page_size - 1) // page_size

    start = (page - 1) * page_size
    end = start + page_size
    paginated_df = passed_df.iloc[start:end]

    results = []
    for _, row in paginated_df.iterrows():
        info = get_stock_info_row(
            _daily_with_indicators,
            _weekly_with_indicators,
            _monthly_with_indicators,
            row['ts_code'],
            name=row.get('name', ''),
            industry=row.get('industry', ''),
        )
        results.append(info)

    return safe_jsonify({
        'success': True,
        'total': total,
        'total_pages': total_pages,
        'page': page,
        'page_size': page_size,
        'shown': len(results),
        'conditions': conditions,
        'preset': preset_name,
        'results': results,
    })


@app.route('/api/ai_top', methods=['POST'])
def api_ai_top():
    """AI智能分析：对筛选结果进行多因子评分，挑选潜力Top6并生成总结"""
    ensure_data()

    data = request.get_json() or {}
    preset_name = data.get('preset', '')
    natural_query = data.get('query', '')
    industry_filter = data.get('industry', '')
    sort_by = data.get('sort_by', 'rsi6')
    sort_order = data.get('sort_order', 'asc')

    snapshot = get_latest_snapshot(_daily_with_indicators)
    stock_info = _data_cache['stock_list']

    if natural_query:
        detected_preset, _ = parse_natural_language(natural_query)
        if detected_preset:
            preset_name = detected_preset

    full_df, passed_df, conditions = screen_stocks(
        snapshot, stock_info, preset_name=preset_name
    )

    if industry_filter and industry_filter != '全部':
        passed_df = passed_df[passed_df['industry'] == industry_filter].copy()

    if len(passed_df) > 0 and sort_by in passed_df.columns:
        ascending = sort_order == 'asc'
        passed_df = passed_df.sort_values(sort_by, ascending=ascending).reset_index(drop=True)

    # 取全部通过筛选的股票用于AI分析（而非仅前50）
    results = []
    for _, row in passed_df.iterrows():
        info = get_stock_info_row(
            _daily_with_indicators,
            _weekly_with_indicators,
            _monthly_with_indicators,
            row['ts_code'],
            name=row.get('name', ''),
            industry=row.get('industry', ''),
        )
        results.append(info)

    analysis = analyze_top_stocks(results, top_n=6)

    # 如果传入了大模型配置，则调用大模型进行更智能的分析
    use_llm = data.get('use_llm', False)
    if use_llm:
        api_key = data.get('api_key', '').strip()
        base_url = data.get('base_url', '').strip()
        model = data.get('model', '').strip()

        if not api_key:
            return safe_jsonify({
                'success': False,
                'error': '请先配置 API Key',
            })

        try:
            # 限制发送给大模型的股票数量，避免token过多（取前30只做二次筛选）
            llm_input = results[:30] if len(results) > 30 else results
            llm_result = call_llm(
                api_key=api_key,
                base_url=base_url,
                model=model or 'deepseek-chat',
                stock_data=llm_input,
                preset_name=preset_name,
                conditions=conditions,
                timeout=90,
            )

            # 把大模型结果和本地评分结合，用大模型挑选的Top6为主
            top_stocks = []
            llm_picks = llm_result.get('top_stocks', [])
            ts_code_to_stock = {s['ts_code']: s for s in results}

            for pick in llm_picks:
                code = pick.get('ts_code', '')
                if code in ts_code_to_stock:
                    s = ts_code_to_stock[code].copy()
                    s['ai_score'] = f"大模型推荐 #{pick.get('rank', '?')}"
                    s['ai_reasons'] = [pick.get('reason', '')]
                    s['ai_breakdown'] = {'大模型分析': 100}
                    s['llm_reason'] = pick.get('reason', '')
                    top_stocks.append(s)

            # 如果大模型返回不足6只，用本地评分补齐
            if len(top_stocks) < 6:
                local_top = analysis['top_stocks']
                picked_codes = {s['ts_code'] for s in top_stocks}
                for s in local_top:
                    if s['ts_code'] not in picked_codes:
                        top_stocks.append(s)
                        picked_codes.add(s['ts_code'])
                        if len(top_stocks) >= 6:
                            break

            analysis['top_stocks'] = top_stocks[:6]
            analysis['llm_summary'] = llm_result.get('summary', '')
            analysis['llm_highlights'] = llm_result.get('highlights', [])
            analysis['use_llm'] = True
            analysis['model'] = model or 'deepseek-chat'

        except Exception as e:
            return safe_jsonify({
                'success': False,
                'error': f'大模型调用失败: {str(e)}',
            })

    return safe_jsonify({
        'success': True,
        'total': len(results),
        'conditions': conditions,
        'preset': preset_name,
        'analysis': analysis,
    })


@app.route('/api/stock/<ts_code>')
def api_stock_detail(ts_code):
    ensure_data()

    stock_info = _data_cache['stock_list']
    stock_row = stock_info[stock_info['ts_code'] == ts_code]
    name = stock_row['name'].iloc[0] if len(stock_row) > 0 else ''
    industry = stock_row['industry'].iloc[0] if len(stock_row) > 0 else ''

    charts = generate_stock_charts(
        _daily_with_indicators,
        _weekly_with_indicators,
        _monthly_with_indicators,
        ts_code,
        name=name,
        n_days=40,
        n_weeks=40,
        n_months=40,
    )

    info = get_stock_info_row(
        _daily_with_indicators,
        _weekly_with_indicators,
        _monthly_with_indicators,
        ts_code,
        name=name,
        industry=industry,
    )

    return safe_jsonify({
        'success': True,
        'info': info,
        'charts': charts,
    })


@app.route('/api/refresh', methods=['POST'])
def api_refresh():
    ensure_data(force_refresh=True)
    return safe_jsonify({
        'success': True,
        'message': '数据刷新成功',
        'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    })


@app.route('/api/presets')
def api_presets():
    presets = get_all_presets()
    return safe_jsonify(presets)


if __name__ == '__main__':
    print("=" * 60)
    print("  选股系统启动中...")
    print("=" * 60)
    ensure_data()
    print("\n服务启动: http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)
