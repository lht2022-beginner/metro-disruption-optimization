"""用途：正式C/T方案对比的运行封装，供方案求解与前沿对比.ipynb调用。
统一输入和参数；C使用原软拟合MIQCP，T分派到behavioral_train的严格Logit均衡。
负责独立预算、缓存、完整快照、实际成本前沿和指定方案满载率提琴图。
这是最终方案入口的依赖，不是参数敏感性扫描脚本。
"""
from pathlib import Path
from datetime import datetime
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import types
import ast

import numpy as np
import pandas as pd
import comparison_workflow as workflow

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = dict(ALPHA=20., BETA=20., THETA=1e-5, W_UTILITY=100., W_FIT=100.,
                PENALTY_CAP=.1, PEAK_CAPACITY_FACTOR=1.2, TARGET_SOLUTIONS=6,
                MAX_EXTRA_POINTS=4, TIME_LIMIT=60., REL_GAP=1e-5)
SCENARIOS = [('coordinated', 'C', '协同优化.ipynb'),
             ('train_only', 'T', '仅调整无诱导.ipynb')]


def checked_replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'公共算法已变化，无法可靠应用实验配置：{old[:90]}')
    return text.replace(old, new)


def assignment(text, name, value, required=True):
    pattern = rf'^{re.escape(name)}\s*=\s*[^#\n]+'
    text, count = re.subn(pattern, lambda _: f'{name} = {value!r} ', text, flags=re.M)
    if required and count != 1:
        raise RuntimeError(f'{name} 应有且只有一个配置位置，实际为 {count}')
    return text


def validate(config, budgets=None):
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'未知参数：{unknown}')
    config = dict(DEFAULTS, **config)
    for key, value in config.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError(f'{key} 必须是有限数值')
    for key in ['THETA', 'W_UTILITY', 'PEAK_CAPACITY_FACTOR', 'TIME_LIMIT']:
        if config[key] <= 0:
            raise ValueError(f'{key} 必须大于0')
    for key in ['ALPHA', 'BETA', 'W_FIT', 'PENALTY_CAP', 'REL_GAP']:
        if config[key] < 0:
            raise ValueError(f'{key} 不能小于0')
    for key, low in [('TARGET_SOLUTIONS', 2), ('MAX_EXTRA_POINTS', 0)]:
        if int(config[key]) != config[key] or config[key] < low:
            raise ValueError(f'{key} 必须是大于等于{low}的整数')
        config[key] = int(config[key])
    if budgets is not None:
        budgets = [float(x) for x in budgets]
        if len(budgets) < 2 or any(not math.isfinite(x) or x <= 0 for x in budgets):
            raise ValueError('手动预算至少填两个正有限数')
        if any(b <= a for a, b in zip(budgets, budgets[1:])):
            raise ValueError('手动预算必须严格递增')
    return config, budgets


def configured_sources(config, inputs):
    result = {}
    for scenario, _, name in SCENARIOS:
        if scenario == 'train_only':
            # 新T不再构建可控P的Gurobi模型；公共入口分派到严格行为分配。
            search_config = None
            train_nb = json.loads((ROOT/name).read_text(encoding='utf-8'))
            for cell in train_nb['cells']:
                if cell['cell_type']!='code':
                    continue
                for node in ast.parse(''.join(cell['source'])).body:
                    if isinstance(node,ast.Assign) and any(
                        isinstance(t,ast.Name) and t.id=='SEARCH_CONFIG' for t in node.targets):
                        search_config=ast.literal_eval(node.value)
            result[scenario] = '\n'.join([
                'BEHAVIORAL_TRAIN_ONLY = True', 'ALPHA = 0.0',
                f'PARAMS = {config!r}', f'INPUT_DIRECTORY = {str(inputs)!r}',
                f'SEARCH_CONFIG = {search_config!r}',
                *[f'{key} = {value!r}' for key,value in config.items() if key!='ALPHA']])
            continue
        combined = '\n'.join(workflow.model_sources()[name])
        for key in ['ALPHA', 'BETA', 'THETA', 'PEAK_CAPACITY_FACTOR',
                    'W_UTILITY', 'W_FIT', 'PENALTY_CAP']:
            if key == 'ALPHA' and scenario == 'train_only':
                continue
            combined = assignment(combined, key, config[key])
        for key, filename in [('FILE_OD_PATHS', workflow.INPUTS[2]),
                              ('FILE_LINES', workflow.INPUTS[0]),
                              ('FILE_ARCS', workflow.INPUTS[1])]:
            combined = assignment(combined, key, str(inputs / filename))
        result[scenario] = combined
    return result


def experimental_workflow(run, config, budgets):
    code = (ROOT / 'comparison_workflow.py').read_text(encoding='utf-8')
    pattern = r"    ns\['PENALTY_CAP'\], ns\['W_UTILITY'\], ns\['W_FIT'\] = [^\n]+"
    code, count = re.subn(pattern,
        "    ns['PENALTY_CAP'], ns['W_UTILITY'], ns['W_FIT'] = "
        f"{config['PENALTY_CAP']!r}, {config['W_UTILITY']!r}, {config['W_FIT']!r}", code)
    if count != 1:
        raise RuntimeError('无法定位公共求解器权重设置')
    for filename in ['pareto_convex_reformulation.py', 'pareto_scan_compact.py']:
        code = checked_replace(code, f"(ROOT/'{filename}').read_text(encoding='utf-8')",
            f"Path({str(run / 'source' / filename)!r}).read_text(encoding='utf-8')")
    (run/'source/executed_workflow.py.txt').write_text(code, encoding='utf-8')
    module = types.ModuleType('strategy_comparison_workflow')
    module.__file__ = str(ROOT/'comparison_workflow.py')
    exec(compile(code, str(run/'source/executed_workflow.py.txt'), 'exec'), module.__dict__)
    return module


def run_experiment(config, budgets=None, force_new=False):
    """相同输入、源码及配置复用完整实验；失败后保留逐点快照，重跑新建目录。"""
    config, budgets = validate(config, budgets)
    tracked = workflow.INPUTS + ['协同优化.ipynb', '仅调整无诱导.ipynb',
        'comparison_workflow.py', 'pareto_convex_reformulation.py', 'pareto_scan_compact.py',
        'analysis_tools/strategy_runner.py', 'analysis_tools/behavioral_train.py',
        'analysis_tools/runtime_support.py']
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in tracked}
    signature = dict(config=config, budgets=budgets, sha256=hashes,
                     budget_mode='independent' if budgets is None else 'explicit_common_grid',
                     budget_interval_modes=(dict(coordinated='frequency_bounds', train_only='frequency_bounds')
                                            if budgets is None else dict(coordinated='explicit', train_only='explicit')),
                     utility_definition=workflow.UTILITY_DEFINITION)
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    parent = ROOT/'comparison_results/strategy_runs'
    parent.mkdir(exist_ok=True)
    if not force_new:
        for previous in sorted(parent.glob('trial_*'), reverse=True):
            if (previous/'completion.json').exists():
                status = json.loads((previous/'completion.json').read_text(encoding='utf-8'))
                if status.get('completed') and status.get('fingerprint') == fingerprint:
                    print('参数和输入未变，复用：', previous)
                    return previous
    run = parent/('trial_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    for folder in ['inputs', 'source', 'figures']:
        (run/folder).mkdir(parents=True, exist_ok=True)
    workflow.write_json(run/'experiment.json', dict(signature, fingerprint=fingerprint,
        train_only_alpha=0, reporting_capacity_factor=1., probability_reference='输入P0、V0不修改'))
    for name in workflow.INPUTS:
        shutil.copy2(ROOT/name, run/'inputs'/name)
    for name in tracked[len(workflow.INPUTS):]:
        target = run/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, target)
    notebook = ROOT/'方案求解与前沿对比.ipynb'
    if notebook.exists():
        shutil.copy2(notebook, run/'source'/notebook.name)
    scanner = (ROOT/'pareto_scan_compact.py').read_text(encoding='utf-8')
    for key in ['TARGET_SOLUTIONS', 'MAX_EXTRA_POINTS', 'TIME_LIMIT', 'REL_GAP']:
        scanner = assignment(scanner, key, config[key])
    (run/'source/pareto_scan_compact.py').write_text(scanner, encoding='utf-8')
    sources = configured_sources(config, run/'inputs')
    for scenario, source in sources.items():
        (run/'source'/f'{scenario}_executed.py.txt').write_text(source, encoding='utf-8')
    module = experimental_workflow(run, config, budgets)
    from analysis_tools.runtime_support import Tee
    old_cwd = Path.cwd()
    try:
        os.chdir(ROOT)  # Gurobi Windows写.sol需使用ASCII相对路径。
        with (run/'run.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(Tee(log)):
            for scenario, _, _ in SCENARIOS:
                print('\n开始：', workflow.LABELS[scenario], '参数：', config, flush=True)
                ns = {}
                try:
                    exec(compile(sources[scenario], scenario, 'exec'), ns)
                    ns['ALPHA'] = config['ALPHA'] if scenario == 'coordinated' else 0.
                    if budgets is not None:
                        ns['PARETO_BUDGETS'] = budgets
                    for key in ['BETA', 'THETA', 'W_FIT', 'PENALTY_CAP', 'W_UTILITY']:
                        assert ns[key] == config[key], key
                    module.solve_scope(ns, scenario, run)
                finally:
                    if 'model' in ns:
                        ns['model'].dispose()
        workflow.write_json(run/'completion.json', dict(completed=True, fingerprint=fingerprint,
            counts={s: len(workflow.load_front(run, s)) for s, _, _ in SCENARIOS}))
    except Exception as error:
        workflow.write_json(run/'failure.json', dict(error=repr(error), intermediate_data_preserved=True))
        print('求解未完成；日志和已获得的点保存在：', run)
        raise
    finally:
        os.chdir(old_cwd)
    print('\n实验完成：', run)
    return run


def front_table(run):
    run = Path(run)
    rows = []
    for scenario, prefix, _ in SCENARIOS:
        parameters = json.loads((run/scenario/'parameters.json').read_text(encoding='utf-8'))
        for plan in workflow.load_front(run, scenario):
            paths = pd.read_csv(run/plan['snapshot_directory']/'paths.csv')
            demand = paths.groupby('q_id').original_flow.first().sum()
            if not np.allclose(paths.groupby('q_id').P.sum(), 1., atol=1e-6):
                raise ValueError('路径概率归一化检查未通过')
            reward = parameters['ALPHA']*float((paths.original_flow*paths.P*paths.y).sum())
            costs = workflow.cost_components(plan, parameters['THETA'], reward)
            rows.append(dict(scenario=scenario, plan=f'{prefix}{plan["plan_id"]}',
                operating_cost=plan['cost'], mean_cost_with_reward=costs['with_reward']/demand,
                mean_cost_excluding_reward=costs['excluding_reward']/demand,
                capacity_slack=plan['cap_penalty'],
                fit_l1_per_od=(None if plan.get('method')=='outer_train_search_inner_exact_logit_fixed_point'
                               else plan['fit_error_actual']/paths.q_id.nunique()),
                probability_fixed_point_error=plan.get('probability_fixed_point_error'),
                status=plan['status'], gap=plan['mip_gap'], snapshot_directory=plan['snapshot_directory']))
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError('没有可绘制的前沿结果')
    table.to_csv(run/'front_comparison.csv', index=False, encoding='utf-8-sig')
    return table


def plotting():
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    return plt


def save(fig, run, stem):
    plt = plotting()
    target = Path(run)/'figures'
    target.mkdir(exist_ok=True)
    fig.tight_layout()
    for ext in ['png', 'svg']:
        fig.savefig(target/f'{stem}.{ext}', dpi=240, bbox_inches='tight')
    plt.close(fig)
    return target/f'{stem}.png'


def plot_fronts(run):
    """实际成本为主图；含奖励选择效用仅作为同批方案的辅助投影。"""
    table = front_table(run)
    plt = plotting()
    images = []
    for column, caption in [('mean_cost_excluding_reward', '剔除诱导奖励'),
                            ('mean_cost_with_reward', '含诱导奖励')]:
        fig, ax = plt.subplots(figsize=(9.5, 5.6))
        for scenario, label, marker, color, style, offset in [
            ('coordinated', '协同优化方案', 'o', '#4A90E2', '-', (0, -14)),
            ('train_only', '仅列车调整方案', '^', '#50C878', '--', (7, 7))]:
            group = table[table.scenario == scenario].sort_values('operating_cost')
            ax.plot(group.operating_cost, group[column], linestyle=style, color='#94a3b8', lw=1.6)
            ax.scatter(group.operating_cost, group[column], marker=marker, color=color,
                       edgecolor='#475569', s=55, label=label, zorder=3)
            for row in group.to_dict('records'):
                ax.annotate(row['plan'], (row['operating_cost'], row[column]), xytext=offset,
                            textcoords='offset points', fontsize=9)
        ax.set_xlabel('列车总开行成本（元）')
        ax.set_ylabel(f'人均广义成本（秒/人，{caption}）')
        ax.set_title('实际出行成本（求解与前沿筛选目标）'
                     if column == 'mean_cost_excluding_reward' else
                     '含奖励选择效用参考（不用于求解目标及前沿筛选）', fontsize=11)
        ax.ticklabel_format(style='plain', axis='both', useOffset=False)
        ax.grid(linestyle='--', alpha=.3);ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend();ax.margins(x=.08, y=.16)
        images.append(save(fig, run, f'仅列车调整与协同优化前沿_{caption}'))
    return table, images


def plot_selected(run, train_plan='T3', coordinated_plan='C3', capacity_factor=1.2):
    """只读指定方案；绘图容量默认n×原定员C×1.2，不修改求解容量。"""
    capacity_factor = float(capacity_factor)
    if not np.isfinite(capacity_factor) or capacity_factor <= 0:
        raise ValueError('绘图运力系数必须为正有限数')
    run = Path(run)
    selections = [('train_only', 'T', str(train_plan).strip().upper()),
                  ('coordinated', 'C', str(coordinated_plan).strip().upper())]
    resolved = []
    for scenario, prefix, requested in selections:
        requested = prefix+requested if requested.isdigit() else requested
        plans = {f'{prefix}{p["plan_id"]}': p for p in workflow.load_front(run, scenario)}
        if requested not in plans:
            raise ValueError(f'方案 {requested} 不存在，可选：{", ".join(plans)}')
        resolved.append((scenario, requested, plans[requested]))
    lines = pd.read_csv(run/'inputs/Line_info.csv').set_index('Line')
    rows, stats, values, labels = [], [], [], []
    for scenario, name, plan in resolved:
        edge = pd.read_csv(run/plan['snapshot_directory']/'edges.csv')
        edge['original_C'] = edge.line.map(lines.C)
        edge['original_capacity'] = edge.n*edge.original_C
        edge['reporting_capacity_factor'] = capacity_factor
        edge['evaluation_capacity'] = edge.original_capacity*capacity_factor
        if edge.evaluation_capacity.isna().any() or (edge.evaluation_capacity <= 0).any():
            raise ValueError('无法匹配原始列车定员C')
        edge['original_capacity_load_rate'] = edge.total_flow/edge.original_capacity
        edge['evaluation_load_rate'] = edge.total_flow/edge.evaluation_capacity
        edge['plan'] = name
        rows.append(edge)
        v = edge.evaluation_load_rate.to_numpy()
        values.append(v)
        labels.append(('仅列车调整 ' if scenario == 'train_only' else '协同优化 ')+name)
        stats.append(dict(plan=name, operating_cost=plan['cost'], reporting_capacity_factor=capacity_factor,
            mean=v.mean(), median=np.median(v),
            q25=np.quantile(v,.25), q75=np.quantile(v,.75), minimum=v.min(), maximum=v.max(),
            overloaded_count=int((v>1+1e-6).sum()), edge_count=len(v)))
    capacity_tag = f'capacity{capacity_factor*100:g}pct'
    stem = f'{resolved[0][1]}_与_{resolved[1][1]}_区间满载率提琴图_{capacity_tag}'
    detail = run/'selected_comparisons'/f'{resolved[0][1]}_{resolved[1][1]}_{capacity_tag}'
    detail.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(detail/'section_loads.csv', index=False, encoding='utf-8-sig')
    statistics = pd.DataFrame(stats)
    statistics.to_csv(detail/'statistics.csv', index=False, encoding='utf-8-sig')
    workflow.write_json(detail/'selection.json', dict(train_plan=resolved[0][1],
        coordinated_plan=resolved[1][1], load_formula='total_flow/(actual_n * original_input_C * reporting_capacity_factor)',
        capacity_factor=capacity_factor, source_run=str(run)))
    plt = plotting()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    violin = ax.violinplot(values, positions=[1,2], showextrema=False, widths=.8)
    for body, color in zip(violin['bodies'], ['#4A90E2', '#F5B84B']):
        body.set_facecolor(color);body.set_edgecolor('#475569');body.set_alpha(.8)
    for position, v in enumerate(values, 1):
        mean, median = np.mean(v), np.median(v)
        ax.hlines(mean,position-.15,position+.15,color='#ef4444',lw=1.8)
        ax.hlines(median,position-.15,position+.15,color='#334155',lw=1.8,linestyle='--')
        for q in np.quantile(v,[.25,.75]):
            ax.hlines(q,position-.2,position+.2,color='#64748b',linestyle=':')
    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0],color='#e11d48',ls='--',label='100% 满载警戒线'),
               Line2D([0],[0],color='#ef4444',label='均值 (Mean)'),
               Line2D([0],[0],color='#334155',ls='--',label='中位数 (Median)'),
               Line2D([0],[0],color='#64748b',ls=':',label='四分位数 (25% / 75%)')]
    ax.axhline(1, color='#e11d48', linestyle='--', lw=1.2)
    ax.set_xticks([1,2], labels)
    ax.set_ylabel(f'区间满载率（运力按{capacity_factor:g}×原定员C）')
    ax.set_ylim(0,max(1.15,max(max(v) for v in values)*1.12))
    ax.grid(axis='y', linestyle='--', alpha=.3);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(handles=handles, loc='upper right', fontsize=9)
    image = save(fig, run, stem)
    print('满载率数据：', detail)
    return statistics, image
