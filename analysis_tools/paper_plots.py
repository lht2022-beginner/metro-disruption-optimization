"""论文绘图：只读原实验，支持中英文标注，无标题/备注，不依赖R2。
背景基础/拥挤成本由p_origin逐边汇总，不计背景候车；全体人数由仿真统计提供。
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator
import comparison_workflow as workflow

ROOT = Path(__file__).resolve().parent.parent
LINE_NAMES = {3: 'Line 3', 4: 'Line 4', 10: 'Line 10', 12: 'Line 12', 18: 'Line 18',
              81: 'Line 8, branch 1', 82: 'Line 8, branch 2'}
CHINESE_LINE_NAMES = {3: '3号线', 4: '4号线', 10: '10号线', 12: '12号线', 18: '18号线',
                      81: '8号线交路1', 82: '8号线交路2'}
PLOT_TEXT = {
    'en': dict(directory='paper_figures', train='Train adjustment only',
        coordinated='Coordinated adjustment', distributed='Distributed guidance',
        localized='Localized guidance', operating_cost='Train operating cost (CNY)',
        mean_cost='Mean passenger generalized cost',
        strategies=['Baseline', 'Coordinated\nadjustment', 'Train adjustment\nonly', 'Passenger guidance\nonly'],
        rail_line='Rail line', frequency='Train frequency', load='Section load factor',
        threshold='Capacity threshold', mean='Mean', median='Median',
        quartiles='Quartiles (25% / 75%)'),
    'zh': dict(directory='paper_figures_zh', train='仅列车调整',
        coordinated='协同优化', distributed='分布式诱导', localized='局部诱导',
        operating_cost='列车开行成本（元）', mean_cost='人均广义出行成本（秒/人）',
        strategies=['无调整无诱导', '协同优化', '仅列车调整', '仅客流诱导'],
        rail_line='线路', frequency='列车开行频次', load='区间满载率',
        threshold='运能阈值', mean='均值', median='中位数',
        quartiles='四分位数（25% / 75%）'),
}


def _plot_text(language):
    if language not in PLOT_TEXT:
        raise ValueError("language must be 'en' or 'zh'")
    return PLOT_TEXT[language]


def resolve_run(run=None):
    if run is None:
        pointer = json.loads((ROOT/'comparison_results/extension_index.json').read_text(encoding='utf-8'))
        run = ROOT/pointer['comparison_run']
    return Path(run).resolve()


def style(language='en'):
    _plot_text(language)
    fonts = ['Times New Roman', 'DejaVu Serif']
    family = 'serif'
    if language == 'zh':
        candidates = ['SimSun', 'Microsoft YaHei', 'Noto Serif CJK SC', 'SimHei']
        installed = {font.name for font in font_manager.fontManager.ttflist}
        chinese_fonts = [name for name in candidates if name in installed]
        if not chinese_fonts:
            raise RuntimeError('未找到中文字体，请安装宋体、微软雅黑、思源宋体或黑体后重启绘图内核。')
        fonts = ['Times New Roman', *chinese_fonts, 'DejaVu Serif']
        # Generic "serif" resolves to one font; an explicit family list enables
        # per-glyph fallback from Times New Roman to an installed Chinese font.
        family = fonts
    plt.rcParams.update({'font.family': family, 'font.serif': fonts,
        'font.size': 11, 'axes.labelsize': 12, 'legend.fontsize': 10,
        'xtick.labelsize': 10, 'ytick.labelsize': 10, 'axes.unicode_minus': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 600})


def save(fig, output, stem):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(output/f'{stem}.{extension}', bbox_inches='tight', dpi=600)
    plt.close(fig)
    return output/f'{stem}.png'


def population_mean(controlled_total_cost, controlled_demand, total_passengers, background_total_cost):
    """返回同一总体下的全体人均成本；background_total_cost单位为人·秒。"""
    if total_passengers is None or background_total_cost is None:
        raise ValueError('请先设置全体乘客数TOTAL_PASSENGERS；不能将各边p_origin之和当作独立乘客人数。可单独先运行热力图/提琴图。')
    values = np.asarray([controlled_total_cost, controlled_demand, total_passengers, background_total_cost], dtype=float)
    if not np.isfinite(values).all() or controlled_demand <= 0 or total_passengers <= 0 or background_total_cost < 0:
        raise ValueError('全体平均成本所需人数/成本必须有限且有效')
    if controlled_demand > total_passengers+1e-6:
        raise ValueError('全体乘客数小于模型内乘客数，统计总体不匹配')
    if abs(controlled_demand-total_passengers) <= 1e-6 and background_total_cost > 1e-6:
        raise ValueError('模型内已包含全体乘客，不能再重复增加模型外乘客成本')
    return (controlled_total_cost+background_total_cost)/total_passengers


def background_cost(arcs, crowding):
    """行驶/换乘Σb_e*length_e，拥挤Σ物理边b_e*h_e；按用户要求不计背景候车。"""
    arcs = arcs.copy()
    background = arcs.p_origin.to_numpy(dtype=float)
    length = arcs.length.to_numpy(dtype=float)
    if not np.isfinite([background, length]).all() or (background < 0).any() or (length < 0).any():
        raise ValueError('Invalid background flows or arc lengths')
    physical = arcs.line.astype(str).str.fullmatch(r'\d+')
    rail = arcs.loc[physical]
    if set(crowding.index) != set(rail['index']):
        raise ValueError('Background cost requires the same physical sections as the saved model')
    h = rail['index'].map(crowding).to_numpy(dtype=float)
    if not np.isfinite(h).all() or (h < -1e-6).any():
        raise ValueError('Invalid saved crowding costs')
    edge_detail = pd.DataFrame(dict(edge_id=arcs['index'], background_flow=background,
        base_unit_cost=length, base_total_cost=background*length))
    edge_detail['crowding_unit_cost'] = 0.
    edge_detail.loc[physical.to_numpy(), 'crowding_unit_cost'] = h
    edge_detail['crowding_total_cost'] = edge_detail.background_flow*edge_detail.crowding_unit_cost
    base = float(edge_detail.base_total_cost.sum())
    crowd = float(edge_detail.crowding_total_cost.sum())
    return dict(base_cost=base, crowding_cost=crowd, waiting_cost=0.,
        total_cost=base+crowd, edge_detail=edge_detail)


def _front(run, scenario, prefix):
    plans = workflow.load_front(run, scenario)
    if not plans:
        raise ValueError(f'No saved {scenario} results in {run}')
    parameters = json.loads((run/scenario/'parameters.json').read_text(encoding='utf-8'))
    inputs = run/'inputs/localized' if scenario == 'localized' else run/'inputs'
    arcs = pd.read_csv(inputs/'arcs_with_final_flow.csv')
    rows = []
    edge_details = []
    for plan in plans:
        paths = pd.read_csv(run/plan['snapshot_directory']/'paths.csv')
        groups = paths.groupby(['origin', 'destination'])
        if not np.allclose(groups.P.sum(), 1, atol=1e-6, rtol=0):
            raise ValueError('Saved path probabilities are not normalized')
        demand = float(groups.original_flow.first().sum())
        reward = parameters['ALPHA']*float((paths.original_flow*paths.P*paths.y).sum())
        total = workflow.cost_components(plan, parameters['THETA'], reward)['excluding_reward']
        edges = pd.read_csv(run/plan['snapshot_directory']/'edges.csv').set_index('edge_id')
        rail = arcs.loc[arcs.line.astype(str).str.fullmatch(r'\d+')].set_index('index')
        if not np.allclose(edges.loc[rail.index, 'background_flow'], rail.p_origin, atol=1e-5, rtol=0):
            raise ValueError('Saved p_origin differs from model input')
        other = background_cost(arcs, edges.crowding)
        name = f'{prefix}{plan["plan_id"]}'
        detail = other['edge_detail']
        detail.insert(0, 'plan', name)
        detail.insert(0, 'scenario', scenario)
        edge_details.append(detail)
        rows.append(dict(scenario=scenario, plan=f'{prefix}{plan["plan_id"]}',
            operating_cost=plan['cost'], controlled_total_cost=total, controlled_demand=demand,
            controlled_mean_cost=total/demand, status=plan['status'], gap=plan['mip_gap'],
            background_base_cost=other['base_cost'], background_crowding_cost=other['crowding_cost'],
            background_waiting_cost=other['waiting_cost'], background_total_cost=other['total_cost'],
            source_run=str(run), snapshot_directory=plan['snapshot_directory']))
    return pd.DataFrame(rows), parameters, pd.concat(edge_details, ignore_index=True)


def plot_fronts(run=None, localized_run=None, total_passengers=None, output_dir=None, language='en'):
    """两幅前沿T/C、分布式C/局部L；背景成本按各方案的模型成本汇总。"""
    text = _plot_text(language)
    run = resolve_run(run)
    local = run if localized_run is None else resolve_run(localized_run)
    output = run/text['directory'] if output_dir is None else Path(output_dir)
    if total_passengers is None:
        raise ValueError('请设置全体乘客总人数TOTAL_PASSENGERS；p_origin是边流量，不是独立乘客数')
    c, cp, ce = _front(run, 'coordinated', 'C')
    t, tp, te = _front(run, 'train_only', 'T')
    l, lp, le = _front(local, 'localized', 'L')
    for parameters, keys in [(tp, ['BETA', 'THETA', 'W_UTILITY', 'PENALTY_CAP', 'PEAK_CAPACITY_FACTOR']),
                             (lp, ['BETA', 'THETA', 'W_UTILITY', 'W_FIT', 'ALPHA', 'PENALTY_CAP', 'PEAK_CAPACITY_FACTOR'])]:
        if any(not np.isclose(parameters[k], cp[k], rtol=0, atol=1e-12) for k in keys):
            raise ValueError('The selected experiments use different model parameters')
    for table in [c, t, l]:
        table['total_passengers'] = total_passengers
        table['all_passenger_mean_cost'] = [population_mean(row.controlled_total_cost,
            row.controlled_demand, total_passengers, row.background_total_cost) for row in table.itertuples()]
    if not np.allclose(c.controlled_demand, c.controlled_demand.iloc[0]) or not np.allclose(t.controlled_demand, c.controlled_demand.iloc[0]):
        raise ValueError('C/T must use the same passenger population')
    # 输入一致性检查，不改变原数据来源或重新筛选前沿。
    if local != run:
        if (local/'inputs/Line_info.csv').read_bytes() != (run/'inputs/Line_info.csv').read_bytes():
            raise ValueError('Distributed/localized line inputs differ')
    style(language)
    images = []
    # English paper figures display costs at 10^3 times the calculated values;
    # retain the original cost units in exported statistics and Chinese figures.
    y_scale = 1e3 if language == 'en' else 1.0
    comparisons = [(t, c, text['train'], text['coordinated'], 'pareto_train_vs_coordinated'),
                   (c, l, text['distributed'], text['localized'], 'pareto_distributed_vs_localized')]
    for first, second, first_label, second_label, stem in comparisons:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for table, label, color, marker, linestyle, offset in [
            (first, first_label, '#0072B2', '^', '--', (4, 5)),
            (second, second_label, '#D55E00', 'o', '-', (4, -12))]:
            points = table.sort_values('operating_cost')
            ax.plot(points.operating_cost, points.all_passenger_mean_cost*y_scale, color=color,
                    marker=marker, linestyle=linestyle, markersize=5, linewidth=1.4, label=label)
            for row in points.itertuples():
                ax.annotate(row.plan, (row.operating_cost, row.all_passenger_mean_cost*y_scale),
                            xytext=offset, textcoords='offset points', fontsize=9)
        ax.set_xlabel(text['operating_cost'])
        ax.set_ylabel(text['mean_cost'])
        ax.ticklabel_format(style='plain', axis='both', useOffset=False)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='both', linestyle=':', linewidth=.6, alpha=.35)
        ax.margins(x=.09, y=.18)
        ax.legend(frameon=False)
        images.append(save(fig, output, stem))
    table = pd.concat([c, t, l], ignore_index=True)
    table.to_csv(output/'pareto_all_passenger_costs.csv', index=False, encoding='utf-8-sig')
    pd.concat([ce, te, le], ignore_index=True).to_csv(output/'background_edge_costs.csv', index=False, encoding='utf-8-sig')
    workflow.write_json(output/'passenger_cost_definition.json', dict(total_passengers=total_passengers,
        background_waiting_included=False,
        definition='(controlled_passenger_total_cost + sum(p_origin*arc_length) + sum(p_origin*saved_crowding)) / total_passengers',
        cost_unit='passenger-second', reward_excluded=True, source_run=str(run), localized_run=str(local)))
    return table, images


def _select(run, scenario, prefix, requested):
    requested = str(requested).strip().upper()
    if requested.isdigit():
        requested = prefix+requested
    plans = {f'{prefix}{p["plan_id"]}': p for p in workflow.load_front(run, scenario)}
    if requested not in plans:
        raise ValueError(f'{requested} is unavailable; choices: {list(plans)}')
    return requested, plans[requested]


def plot_operating_comparison(run=None, coordinated_plan='C3', train_plan='T4',
                              capacity_factor=1.2, distribution='violin', output_dir=None, language='en'):
    """四组：Baseline/C/T/R1；distribution可选box或violin。"""
    text = _plot_text(language)
    run = resolve_run(run)
    factor = float(capacity_factor)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Reporting capacity factor must be positive and finite')
    if distribution not in ['box', 'violin']:
        raise ValueError('distribution must be box or violin')
    chosen = [('coordinated', *_select(run, 'coordinated', 'C', coordinated_plan)),
              ('train_only', *_select(run, 'train_only', 'T', train_plan)),
              ('routing_only', *_select(run, 'routing_only', 'R', 'R1'))]
    lines = pd.read_csv(run/'inputs/Line_info.csv').set_index('Line')
    arcs = pd.read_csv(run/'inputs/arcs_with_final_flow.csv')
    arcs = arcs.loc[arcs.line.astype(str).str.fullmatch(r'\d+')].copy()
    arcs['line'] = arcs.line.astype(int)
    order = [l for l in LINE_NAMES if l in lines.index]+[l for l in lines.index if l not in LINE_NAMES]
    labels = text['strategies']
    line_names = LINE_NAMES if language == 'en' else CHINESE_LINE_NAMES
    ids = ['baseline']+[name for _, name, _ in chosen]
    frequency = pd.DataFrame({'line': order, 'line_label': [line_names.get(l, f'Line {l}' if language == 'en' else f'{l}号线') for l in order],
                              'baseline': [lines.loc[l, 'N'] for l in order]})
    baseline = pd.DataFrame(dict(edge_id=arcs['index'].to_numpy(), line=arcs.line.to_numpy(),
        total_flow=arcs.base_flow.to_numpy(), n=arcs.line.map(lines.N).to_numpy()))
    frames = [baseline]
    for scenario, name, plan in chosen:
        frequency[name] = [plan['n_dict'][l] for l in order]
        edges = pd.read_csv(run/plan['snapshot_directory']/'edges.csv')
        if edges.edge_id.duplicated().any() or set(edges.edge_id) != set(arcs['index']):
            raise ValueError('Section sets differ between strategies')
        edges = edges.set_index('edge_id').loc[arcs['index']].reset_index()
        if not np.array_equal(edges.line.to_numpy(), arcs.line.to_numpy()):
            raise ValueError('Section line identities differ')
        if not np.allclose(edges.background_flow, arcs.p_origin.to_numpy(), atol=1e-5, rtol=0):
            raise ValueError('Background flows differ between strategies')
        if not np.allclose(edges.n, edges.line.map(plan['n_dict']), atol=1e-6, rtol=0):
            raise ValueError('Snapshot frequencies differ from the selected plan')
        if scenario == 'routing_only' and any(plan['n_dict'][l] != lines.loc[l, 'N_max'] for l in lines.index):
            raise ValueError('R1 must use N_max')
        frames.append(edges)
    stats, details, values = [], [], []
    for name, frame in zip(ids, frames):
        frame = frame[['edge_id', 'line', 'n', 'total_flow']].copy()
        frame.insert(0, 'plan', name)
        frame['evaluation_capacity'] = frame.n*frame.line.map(lines.C)*factor
        if not np.isfinite(frame[['total_flow', 'evaluation_capacity']]).all().all() or (frame.evaluation_capacity <= 0).any():
            raise ValueError('Invalid flow/capacity data')
        frame['load_factor'] = frame.total_flow/frame.evaluation_capacity
        v = frame.load_factor.to_numpy()
        values.append(v)
        details.append(frame)
        stats.append(dict(plan=name, mean=float(v.mean()), median=float(np.median(v)),
            q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)),
            minimum=float(v.min()), maximum=float(v.max()), overloaded_sections=int((v > 1+1e-6).sum()),
            reporting_capacity_factor=factor))
    output = (run/text['directory']/('_'.join(ids[1:])+f'_capacity{factor*100:g}pct')) if output_dir is None else Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    style(language)
    matrix = frequency[ids].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    heat = ax.imshow(matrix, cmap='OrRd', aspect='auto', vmin=int(matrix.min()), vmax=int(matrix.max()))
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(len(order)), frequency.line_label)
    ax.set_ylabel(text['rail_line'])
    for row in range(len(order)):
        for col in range(4):
            ax.text(col, row, str(matrix[row, col]), ha='center', va='center', fontsize=10,
                    color='white' if heat.norm(matrix[row, col]) > .65 else '#292929')
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(order), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(heat, ax=ax, pad=.035, shrink=.95)
    bar.set_label(text['frequency'])
    bar.locator = MaxNLocator(integer=True)
    bar.update_ticks()
    images = [save(fig, output, 'train_frequency_heatmap')]
    colors = ['#8B98A5', '#56B4E9', '#009E73', '#E69F00']
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    if distribution == 'box':
        boxes = ax.boxplot(values, positions=range(1, 5), widths=.55, patch_artist=True,
            showmeans=True, meanline=True, showfliers=True,
            meanprops=dict(color='#D55E00', linewidth=1.5),
            medianprops=dict(color='#222222', linestyle='--', linewidth=1.4),
            flierprops=dict(marker='o', markersize=3, markerfacecolor='none', markeredgecolor='#555555'))
        for box, color in zip(boxes['boxes'], colors):
            box.set_facecolor(color)
            box.set_alpha(.75)
    else:
        for position, v, color in zip(range(1, 5), values, colors):
            if len(v) > 1 and np.ptp(v) > 1e-12:
                body = ax.violinplot([v], positions=[position], widths=.7, showextrema=False)['bodies'][0]
                body.set_facecolor(color)
                body.set_edgecolor('#444444')
                body.set_alpha(.75)
            else:
                ax.hlines(v[0], position-.25, position+.25, color=color, linewidth=4)
            ax.hlines(v.mean(), position-.13, position+.13, color='#D55E00', linewidth=1.5)
            ax.hlines(np.median(v), position-.13, position+.13, color='#222222', linestyle='--', linewidth=1.4)
            ax.hlines(np.quantile(v, [.25, .75]), position-.16, position+.16, color='#555555', linestyle=':')
    ax.axhline(1, color='#CC3311', linestyle='--', linewidth=1.2, zorder=0)
    ax.set_xticks(range(1, 5), labels)
    ax.set_ylabel(text['load'])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylim(0, max(1.15, max(v.max() for v in values)*1.12))
    ax.set_xlim(.5, 4.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', linestyle=':', linewidth=.6, alpha=.35)
    ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([0], [0], color='#CC3311', ls='--', label=text['threshold']),
        Line2D([0], [0], color='#D55E00', label=text['mean']),
        Line2D([0], [0], color='#222222', ls='--', label=text['median']),
        Line2D([0], [0], color='#555555', ls=':', label=text['quartiles'])]
        if distribution == 'violin' else [
        Line2D([0], [0], color='#CC3311', ls='--', label=text['threshold']),
        Line2D([0], [0], color='#D55E00', label=text['mean']),
        Line2D([0], [0], color='#222222', ls='--', label=text['median'])], frameon=False)
    images.append(save(fig, output, 'section_load_'+distribution+'plot'))
    statistics = pd.DataFrame(stats)
    frequency.to_csv(output/'train_frequencies.csv', index=False, encoding='utf-8-sig')
    pd.concat(details, ignore_index=True).to_csv(output/'section_load_factors.csv', index=False, encoding='utf-8-sig')
    statistics.to_csv(output/'section_load_statistics.csv', index=False, encoding='utf-8-sig')
    workflow.write_json(output/'selection.json', dict(source_run=str(run), plans=ids,
        reporting_capacity_factor=factor, load_definition='total_flow/(actual_n * original_C * reporting_capacity_factor)',
        distribution=distribution, section_weighting='equal directed-section weights'))
    return dict(frequency=frequency, statistics=statistics, images=images, output_directory=output)
