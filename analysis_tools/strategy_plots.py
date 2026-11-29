"""只读已保存C/T/R1及独立R2，绘制前沿、四/五策略频次热力图和满载率提琴图。
供画图.ipynb调用，不调用求解器，不依赖局部L是否已完成。
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import comparison_workflow as workflow
from analysis_tools.baseline_induction import comparison_directory, load_r2

ROOT = Path(__file__).resolve().parent.parent
LINE_NAMES = {3: '3号线', 4: '4号线', 10: '10号线', 12: '12号线', 18: '18号线',
              81: '8号线交路1', 82: '8号线交路2'}


def _plan(run, scenario, prefix, requested):
    requested = str(requested).strip().upper()
    if requested.isdigit():
        requested = prefix+requested
    plans = {f'{prefix}{p["plan_id"]}': p for p in workflow.load_front(run, scenario)}
    if requested not in plans:
        raise ValueError(f'{scenario}中没有{requested}；可选：{", ".join(plans) or "无，请先求解"}')
    return requested, plans[requested]


def plot_four_strategies(run=None, coordinated_plan='C3', train_plan='T4',
                         routing_plan='R1', output_dir=None, include_r2=False, r2_run=None,
                         capacity_factor=1.2):
    """兼容原四策略；include_r2=True增加基准频次R2，绘图函数不求解。"""
    capacity_factor = float(capacity_factor)
    if not np.isfinite(capacity_factor) or capacity_factor <= 0:
        raise ValueError('绘图运力系数必须为正有限数')
    if run is None:
        pointer = ROOT/'comparison_results/extension_index.json'
        if not pointer.exists():
            raise FileNotFoundError('缺少extension_index.json；请先生成同参数R，再运行绘图')
        run = ROOT/json.loads(pointer.read_text(encoding='utf-8'))['comparison_run']
    run = Path(run).resolve()
    chosen = [
        ('coordinated', *_plan(run, 'coordinated', 'C', coordinated_plan), run),
        ('train_only', *_plan(run, 'train_only', 'T', train_plan), run),
        ('routing_only', *_plan(run, 'routing_only', 'R', routing_plan), run),
    ]
    if include_r2:
        r2_source, r2_plan = load_r2(run, r2_run)
        chosen.append(('routing_baseline', 'R2', r2_plan, r2_source))
    lines = pd.read_csv(run/'inputs/Line_info.csv').set_index('Line')
    raw_arcs = pd.read_csv(run/'inputs/arcs_with_final_flow.csv')
    arcs = raw_arcs.loc[raw_arcs.line.astype(str).str.fullmatch(r'\d+')].copy()
    arcs['line'] = arcs.line.astype(int)
    if arcs['index'].duplicated().any():
        raise ValueError('基准区间编号重复')
    if lines.index.duplicated().any() or (lines[['N', 'C']] <= 0).any().any():
        raise ValueError('线路编号须唯一，基准频次与原定员须为正数')
    config = json.loads((run/'experiment.json').read_text(encoding='utf-8'))['config']
    line_order = [l for l in LINE_NAMES if l in lines.index]+[l for l in lines.index if l not in LINE_NAMES]
    labels = ['无调整无诱导', f'协同调整\n{chosen[0][1]}',
              f'仅列车调整\n{chosen[1][1]}', f'仅诱导（最大频次）\n{chosen[2][1]}']
    if include_r2:
        labels.append('仅诱导（基准频次）\nR2')
    ids = ['baseline']+[name for _, name, _, _ in chosen]
    count = len(ids)
    strategy_caption = '五策略' if include_r2 else '四策略'
    frequency = pd.DataFrame({'line': line_order,
        'line_name': [LINE_NAMES.get(l, f'{l}号线') for l in line_order],
        'baseline': [int(lines.loc[l, 'N']) for l in line_order]})
    baseline = pd.DataFrame(dict(edge_id=arcs['index'].to_numpy(), line=arcs.line.to_numpy(),
        sta1=arcs.sta1.to_numpy(), sta2=arcs.sta2.to_numpy(),
        total_flow=arcs.base_flow.to_numpy(), n=arcs.line.map(lines.N).to_numpy()))
    frames = [baseline]
    quality = [dict(plan='baseline', operating_cost=float((2*lines.N*lines.cost).sum()),
                    status='INPUT_BASELINE', gap=None)]
    for scenario, name, plan, source_run in chosen:
        params = json.loads((source_run/scenario/'parameters.json').read_text(encoding='utf-8'))
        keys = ['BETA', 'THETA', 'W_UTILITY', 'PENALTY_CAP', 'PEAK_CAPACITY_FACTOR']
        if scenario != 'train_only':
            keys += ['ALPHA', 'W_FIT']
        for key in keys:
            if not np.isclose(params[key], config[key], rtol=0, atol=1e-12):
                raise ValueError(f'{name}参数{key}与实验配置不一致')
        if set(plan['n_dict']) != set(lines.index):
            raise ValueError(f'{name}线路集合与输入不一致')
        frequency[name] = [int(plan['n_dict'][l]) for l in line_order]
        frame = pd.read_csv(source_run/plan['snapshot_directory']/'edges.csv')
        if frame.edge_id.duplicated().any() or set(frame.edge_id) != set(arcs['index']):
            raise ValueError(f'{name}区间集合与基准不一致，不能直接比较')
        frame = frame.set_index('edge_id').loc[arcs['index']].reset_index()
        if not np.array_equal(frame.line.to_numpy(), arcs.line.to_numpy()):
            raise ValueError(f'{name}区间所属线路与基准不一致')
        if not np.allclose(frame.n, frame.line.map(plan['n_dict']), rtol=0, atol=1e-6):
            raise ValueError(f'{name}区间频次与方案频次不一致')
        if not np.allclose(frame.background_flow, arcs.p_origin.to_numpy(), rtol=0, atol=1e-5):
            raise ValueError(f'{name}背景流与基准不一致')
        if scenario == 'routing_only' and any(plan['n_dict'][l] != lines.loc[l, 'N_max'] for l in lines.index):
            raise ValueError('仅客流诱导方案没有固定各线N_max')
        if scenario == 'routing_baseline' and any(plan['n_dict'][l] != lines.loc[l, 'N'] for l in lines.index):
            raise ValueError('R2方案没有固定各线基准N')
        frames.append(frame)
        quality.append(dict(plan=name, operating_cost=plan['cost'], status=plan['status'],
                            gap=plan['mip_gap'], source_run=str(source_run), snapshot_directory=plan['snapshot_directory']))
    details, stats, values = [], [], []
    for name, label, frame in zip(ids, labels, frames):
        frame = frame[['edge_id', 'line', 'sta1', 'sta2', 'total_flow', 'n']].copy()
        frame.insert(0, 'plan', name)
        frame['strategy'] = label.replace('\n', ' ')
        frame['original_C'] = frame.line.map(lines.C)
        frame['original_capacity'] = frame.n*frame.original_C
        frame['capacity_factor'] = capacity_factor
        frame['evaluation_capacity'] = frame.original_capacity*capacity_factor
        if not np.isfinite(frame[['total_flow', 'evaluation_capacity']]).all().all() or (
                frame.evaluation_capacity <= 0).any() or (frame.total_flow < 0).any():
            raise ValueError(f'{name}流量或原运力无效')
        frame['load_rate'] = frame.total_flow/frame.evaluation_capacity
        frame['original_capacity_load_rate'] = frame.total_flow/frame.original_capacity
        v = frame.load_rate.to_numpy()
        details.append(frame)
        values.append(v)
        stats.append(dict(plan=name, strategy=label.replace('\n', ' '), edge_count=len(v), capacity_factor=capacity_factor,
            mean=float(v.mean()), median=float(np.median(v)), q25=float(np.quantile(v, .25)),
            q75=float(np.quantile(v, .75)), minimum=float(v.min()), maximum=float(v.max()),
            overloaded_count=int((v > 1+1e-6).sum()), overloaded_share=float((v > 1+1e-6).mean())))
    prefix = 'five_strategies_' if include_r2 else 'four_strategies_'
    capacity_tag = f'capacity{capacity_factor*100:g}pct'
    output = (run/'selected_comparisons'/(prefix+'_'.join(ids[1:])+'_'+capacity_tag)) if output_dir is None else Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    statistics = pd.DataFrame(stats).merge(pd.DataFrame(quality)[['plan', 'operating_cost', 'status', 'gap']], on='plan')
    frequency.to_csv(output/'frequency_heatmap_data.csv', index=False, encoding='utf-8-sig')
    pd.concat(details, ignore_index=True).to_csv(output/'section_load_rates.csv', index=False, encoding='utf-8-sig')
    statistics.to_csv(output/'violin_statistics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(quality).to_csv(output/'selected_plan_quality.csv', index=False, encoding='utf-8-sig')
    workflow.write_json(output/'selection.json', dict(source_run=str(run), order=ids,
        coordinated_plan=chosen[0][1], train_plan=chosen[1][1], routing_plan=chosen[2][1],
        baseline_frequency='N', routing_frequency='N_max', r2_frequency='N' if include_r2 else None,
        r2_source_run=str(r2_source) if include_r2 else None,
        load_formula='total_flow/(actual_n * original_input_C * reporting_capacity_factor)',
        reporting_capacity_factor=capacity_factor, section_count=len(arcs),
        statistics_weighting='各有向区间等权，不按客流加权'))

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    images = []

    def save(fig, stem):
        for extension in ['png', 'svg']:
            fig.savefig(output/f'{stem}.{extension}', dpi=260, bbox_inches='tight')
        plt.close(fig)
        images.append(output/f'{stem}.png')

    matrix = frequency[ids].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(11 if include_r2 else 9, 5.4), dpi=160)
    heat = ax.imshow(matrix, cmap='OrRd', aspect='auto', vmin=int(matrix.min()), vmax=int(matrix.max()))
    ax.set_xticks(range(count), labels, fontsize=10)
    ax.set_yticks(range(len(line_order)), frequency.line_name, fontsize=10)
    ax.set_ylabel('线路名称', fontsize=12)
    for row in range(len(line_order)):
        for col in range(count):
            color = 'white' if heat.norm(matrix[row, col]) > .65 else '#49321e'
            ax.text(col, row, str(matrix[row, col]), ha='center', va='center', color=color, fontsize=11)
    ax.set_xticks(np.arange(-.5, count, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(line_order), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=2)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(heat, ax=ax, pad=.04, shrink=.92)
    bar.set_label('发车数')
    bar.set_ticks(sorted(set(range(int(matrix.min()), int(matrix.max())+1, 2)) | {int(matrix.max())}))
    fig.tight_layout()
    save(fig, strategy_caption+'列车开行频次热力图')

    fig, ax = plt.subplots(figsize=(13 if include_r2 else 11, 6.5), dpi=160)
    colors = ['#81909f', '#4A90E2', '#50C878', '#F5B642', '#A78BFA']
    for pos, v, color in zip(range(1, count+1), values, colors):
        # 全部区间值相等时KDE奇异，显示水平线而不伪造分布宽度。
        if len(v) > 1 and np.ptp(v) > 1e-12:
            violin = ax.violinplot([v], positions=[pos], widths=.72, points=200,
                showmeans=False, showmedians=False, showextrema=False, bw_method='scott')
            for body in violin['bodies']:
                body.set_facecolor(color)
                body.set_edgecolor('#475569')
                body.set_linewidth(1.5)
                body.set_alpha(.82)
        else:
            ax.hlines(v[0], pos-.3, pos+.3, color=color, linewidth=5)
        ax.hlines(v.mean(), pos-.14, pos+.14, color='#ef4444', linewidth=2, zorder=5)
        ax.hlines(np.median(v), pos-.14, pos+.14, color='#334155', linestyle='--', linewidth=2, zorder=6)
        ax.hlines(np.quantile(v, [.25, .75]), pos-.16, pos+.16,
                  color='#64748b', linestyle=':', linewidth=1.5, zorder=4)
    ax.axhline(1, color='#e11d48', linestyle='--', linewidth=1.5, zorder=0)
    ax.set_xticks(range(1, count+1), labels, fontsize=11, fontweight='bold')
    ax.set_ylabel(f'区间满载率（运力按{capacity_factor:g}×原定员C）', fontsize=13)
    ax.set_ylim(0, max(1.15, max(v.max() for v in values)*1.12))
    ax.set_xlim(.5, count+.5)
    ax.grid(axis='y', linestyle='--', alpha=.3)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#94a3b8')
    handles = [Line2D([0], [0], color='#e11d48', ls='--', label='100% 满载警戒线'),
               Line2D([0], [0], color='#ef4444', lw=2, label='均值 (Mean)'),
               Line2D([0], [0], color='#334155', ls='--', lw=2, label='中位数 (Median)'),
               Line2D([0], [0], color='#64748b', ls=':', label='四分位数 (25% / 75%)')]
    ax.legend(handles=handles, loc='upper right', fontsize=10)
    fig.tight_layout()
    save(fig, strategy_caption+'区间满载率提琴图')
    return dict(frequency=frequency, statistics=statistics, images=images, output_directory=output)


def plot_five_strategies(run=None, coordinated_plan='C3', train_plan='T4', r2_run=None, output_dir=None,
                         capacity_factor=1.2):
    """基准、指定C、指定T、R1(N_max)、R2(N)。"""
    return plot_four_strategies(run, coordinated_plan, train_plan, 'R1', output_dir,
                                include_r2=True, r2_run=r2_run, capacity_factor=capacity_factor)


def plot_fronts_with_routing(run=None, r2_run=None):
    """显示C/T前沿和R1/R2两个独立点；不把固定运能点连接成可优化前沿。"""
    run = comparison_directory(run)
    r2_source, r2_plan = load_r2(run, r2_run)
    config = json.loads((run/'experiment.json').read_text(encoding='utf-8'))['config']
    sources = [
        ('coordinated', 'C', '协同优化', run, workflow.load_front(run, 'coordinated')),
        ('train_only', 'T', '仅列车调整', run, workflow.load_front(run, 'train_only')),
        ('routing_only', 'R', '仅诱导R1（最大频次）', run, workflow.load_front(run, 'routing_only')),
        ('routing_baseline', 'R', '仅诱导R2（基准频次）', r2_source, [r2_plan]),
    ]
    if workflow.load_front(run, 'localized'):
        sources.append(('localized', 'L', '局部诱导与调整', run, workflow.load_front(run, 'localized')))
    rows = []
    for scenario, prefix, label, source_run, plans in sources:
        if not plans:
            raise ValueError(f'缺少{scenario}结果，请先完成相应求解')
        parameters = json.loads((source_run/scenario/'parameters.json').read_text(encoding='utf-8'))
        keys = ['BETA', 'THETA', 'W_UTILITY', 'PENALTY_CAP', 'PEAK_CAPACITY_FACTOR']
        if scenario != 'train_only':
            keys += ['ALPHA', 'W_FIT']
        if any(not np.isclose(parameters[k], config[k], rtol=0, atol=1e-12) for k in keys):
            raise ValueError(f'{scenario}实际参数与比较实验配置不一致')
        for plan in plans:
            paths = pd.read_csv(source_run/plan['snapshot_directory']/'paths.csv')
            demand = float(paths.groupby(['origin', 'destination']).original_flow.first().sum())
            reward = parameters['ALPHA']*float((paths.original_flow*paths.P*paths.y).sum())
            costs = workflow.cost_components(plan, parameters['THETA'], reward)
            name = 'R2' if scenario == 'routing_baseline' else f'{prefix}{plan["plan_id"]}'
            rows.append(dict(scenario=scenario, plan=name, label=label, operating_cost=plan['cost'],
                mean_cost_excluding_reward=costs['excluding_reward']/demand,
                mean_cost_with_reward=costs['with_reward']/demand, demand=demand,
                status=plan['status'], gap=plan['mip_gap'], source_run=str(source_run),
                snapshot_directory=plan['snapshot_directory']))
    table = pd.DataFrame(rows)
    table.to_csv(run/'front_comparison_with_R1_R2.csv', index=False, encoding='utf-8-sig')
    import matplotlib.pyplot as plt
    from analysis_tools.strategy_runner import plotting
    plotting()
    output = run/'figures'
    output.mkdir(exist_ok=True)
    images = []
    for metric, caption in [('mean_cost_excluding_reward', '剔除奖励'), ('mean_cost_with_reward', '含奖励辅助投影')]:
        fig, ax = plt.subplots(figsize=(10, 6))
        for scenario, color, marker in [('coordinated', '#4A90E2', 'o'), ('train_only', '#50C878', '^'),
                                         ('routing_only', '#F5B642', 's'), ('routing_baseline', '#A78BFA', 'D')]:
            group = table[table.scenario == scenario].sort_values('operating_cost')
            ax.plot(group.operating_cost, group[metric], color=color, marker=marker,
                linestyle='-' if scenario in ['coordinated', 'train_only'] else 'None', label=group.label.iloc[0])
            for row in group.to_dict('records'):
                offset = (-23, -16) if scenario == 'coordinated' else (5, 7)
                ax.annotate(row['plan'], (row['operating_cost'], row[metric]),
                            xytext=offset, textcoords='offset points')
        ax.set_xlabel('列车总开行成本（元）')
        ax.set_ylabel(f'人均广义成本（秒/人，{caption}）')
        ax.ticklabel_format(style='plain', axis='both', useOffset=False)
        ax.grid(alpha=.3, linestyle='--')
        ax.margins(x=.08, y=.14)
        ax.legend()
        fig.tight_layout()
        stem = f'C_T_R1_R2前沿对比_{caption}'
        for extension in ['png', 'svg']:
            fig.savefig(output/f'{stem}.{extension}', dpi=260, bbox_inches='tight')
        plt.close(fig)
        images.append(output/f'{stem}.png')
    # 保留可选C/L比较，明确不同客流口径；不重复输出缺少R2的旧C/T/R图。
    if 'localized' in table.scenario.values:
        fig, ax = plt.subplots(figsize=(10, 6))
        for scenario in ['coordinated', 'localized']:
            group = table[table.scenario == scenario].sort_values('operating_cost')
            ax.plot(group.operating_cost, group.mean_cost_excluding_reward, marker='o', label=group.label.iloc[0])
            for row in group.to_dict('records'):
                ax.annotate(row['plan'], (row['operating_cost'], row['mean_cost_excluding_reward']),
                            xytext=(4, 5), textcoords='offset points')
        ax.set_xlabel('列车总开行成本（元）')
        ax.set_ylabel('人均实际广义成本（秒/人，剔除奖励）')
        ax.grid(alpha=.3, linestyle='--')
        ax.legend()
        ax.margins(.08, .14)
        fig.text(.07, .015, '局部与分布式OD及背景流不同；人均化不能消除客流口径差异。', fontsize=9)
        fig.tight_layout(rect=(0, .04, 1, 1))
        for extension in ['png', 'svg']:
            fig.savefig(output/f'局部与分布式诱导实际成本对比.{extension}', dpi=260, bbox_inches='tight')
        plt.close(fig)
        images.append(output/'局部与分布式诱导实际成本对比.png')
    return table, images
