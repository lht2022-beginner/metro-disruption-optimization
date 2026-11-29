"""用途：三种策略的公共结果管理、协同/仅诱导求解入口及快照导出。
仅列车调整遇到BEHAVIORAL_TRAIN_ONLY标记时，转交严格Logit外层频次搜索。
协同/仅诱导仍使用凸MIQCP与原软泰勒概率拟合；目标效用不含推荐奖励。
最终已保存结果从comparison_results/final_index.json定位；本模块active_run用于独立求解入口。
"""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib
import json
import shutil
import time

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'comparison_results'
FIGURES = ROOT / 'figures'
INPUTS = ['Line_info.csv', 'arcs_with_final_flow.csv', 'multi_path_allocation_results.csv']
LABELS = {'coordinated': '协同优化', 'train_only': '仅列车调整', 'routing_only': '仅路径诱导',
          'localized': '局部诱导与列车调整'}
UTILITY_DEFINITION = 'physical_cost_excluding_guidance_reward'

def cost_components(plan, theta, reward_seconds):
    """兼容历史含奖励目标与新版实际成本目标，防止奖励被重复加回。"""
    stored = -plan['utility']/theta
    physical = plan.get('utility_definition') == UTILITY_DEFINITION
    return dict(with_reward=stored-reward_seconds if physical else stored,
                excluding_reward=stored if physical else stored+reward_seconds)

def json_default(value):
    if hasattr(value, 'item'):
        return value.item()
    raise TypeError(type(value).__name__)

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=json_default), encoding='utf-8')

def model_sources():
    sources = {}
    for name in ['协同优化.ipynb', '仅调整无诱导.ipynb', '仅诱导无调整.ipynb']:
        nb = json.loads((ROOT / name).read_text(encoding='utf-8'))
        code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        sources[name] = code[:2] if name == '协同优化.ipynb' else code[:1]
    return sources

def ensure_run(new=False):
    RESULTS.mkdir(exist_ok=True)
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in INPUTS}
    sources = model_sources()
    signature = dict(inputs=hashes, model_sources=sources,
                     algorithms={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                 for name in ['comparison_workflow.py', 'pareto_convex_reformulation.py', 'pareto_scan_compact.py']})
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    active = RESULTS/'active_run.json'
    if active.exists() and not new:
        pointer = json.loads(active.read_text(encoding='utf-8'))
        existing = RESULTS/pointer['directory']
        if pointer['fingerprint'] == fingerprint and existing.is_dir():
            return existing
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    run = RESULTS/f'run_{stamp}'
    (run/'inputs').mkdir(parents=True)
    for name in INPUTS:
        shutil.copy2(ROOT/name, run/'inputs'/name)
    write_json(run/'manifest.json', dict(fingerprint=fingerprint, created_at_shanghai=stamp,
               input_sha256=hashes, model_sources=sources,
                     common_settings=dict(W_UTILITY=100, W_FIT=100, PENALTY_CAP=.1,
                                    ALPHA_guidance=20, BETA=20, THETA=.00001,
                                    PEAK_CAPACITY_FACTOR=1.2, target_solutions=6,
                                    routing_frequency='N_max', evaluation_capacity_factor=1.0,
                                    utility_definition=UTILITY_DEFINITION)))
    write_json(active, dict(directory=run.name, fingerprint=fingerprint))
    return run

def scalar(result):
    return {key: value for key, value in result.items() if not key.endswith('_dict')}

def encode_plan(result):
    out = scalar(result)
    out['variables'] = {}
    for name, values in result.items():
        if name.endswith('_dict'):
            out['variables'][name[:-5]] = [dict(index=list(key) if isinstance(key, tuple) else [key], value=value)
                                           for key, value in values.items()]
    return out

def decode_plan(result):
    out = {k:v for k,v in result.items() if k != 'variables'}
    for name, values in result['variables'].items():
        out[name+'_dict'] = {(tuple(r['index']) if len(r['index']) > 1 else r['index'][0]): r['value'] for r in values}
    return out

def load_front(run, scenario):
    path = run/scenario/'front_plans.json'
    return [decode_plan(r) for r in json.loads(path.read_text(encoding='utf-8'))] if path.exists() else []

def export_details(ns, result, directory):
    import pandas as pd
    directory.mkdir(exist_ok=True)
    lines = []
    for line, data in ns['line_attrs'].items():
        frequency = result['n_dict'][line]
        lines.append(dict(line=line, n=frequency, n_base=data['N'], n_min=data['N_min'],
                          n_max=data['N_max'], capacity_per_train=data['C'],
                          line_capacity=frequency*data['C'], operating_cost=2*frequency*data['cost']))
    pd.DataFrame(lines).to_csv(directory/'lines.csv', index=False, encoding='utf-8-sig')
    edges = []
    for edge in ns['target_edges']:
        info = ns['arc_attrs'][edge]
        line = int(info['line'])
        frequency = result['n_dict'][line]
        capacity = frequency*ns['line_attrs'][line]['C']
        total = result['f_dict'][edge]+info['p_origin']
        edges.append(dict(edge_id=edge, line=line, sta1=info['sta1'], sta2=info['sta2'],
                          induced_flow=result['f_dict'][edge], background_flow=info['p_origin'],
                          total_flow=total, n=frequency, capacity=capacity,
                          load_rate=total/capacity if capacity else 0,
                          crowding=result['h_dict'][edge], capacity_slack=result['sigma_dict'][edge]))
    pd.DataFrame(edges).to_csv(directory/'edges.csv', index=False, encoding='utf-8-sig')
    rows = []
    for _, row in ns['df_od_paths'].iterrows():
        q = ns['od_to_id_map'][(row['origin'], row['destination'])]
        key = (q, row['path_index'])
        record = row.to_dict()
        record.update(q_id=q, P=result['P_dict'][key], W=result['W_dict'][key],
                      V=result['V_dict'][key], y=result['y_dict'].get(key, 0),
                      Taylor_Val=result['Taylor_Val_dict'][key], deviation=result['deviation_dict'][key],
                      choice_generalized_cost=-result['V_dict'][key]/ns['THETA'],
                      generalized_cost=-result['V_dict'][key]/ns['THETA']
                          + ns.get('ALPHA', 0.)*result['y_dict'].get(key, 0.))
        rows.append(record)
    pd.DataFrame(rows).to_csv(directory/'paths.csv', index=False, encoding='utf-8-sig')

def solve_scope(ns, scenario, run):
    if scenario == 'train_only' and ns.get('BEHAVIORAL_TRAIN_ONLY'):
        from analysis_tools.behavioral_train import search_into
        parameters = ns.get('PARAMS') or {key:ns[key] for key in
            ['BETA','THETA','W_UTILITY','PENALTY_CAP','PEAK_CAPACITY_FACTOR']}
        parameters = dict(parameters, TARGET_SOLUTIONS=parameters.get('TARGET_SOLUTIONS',6))
        return search_into(run, parameters, budgets=ns.get('PARETO_BUDGETS'),
                           search_settings=ns.get('SEARCH_CONFIG'),
                           input_directory=ns.get('INPUT_DIRECTORY'))
    import pandas as pd
    import numpy as np
    import gurobipy as gp
    from gurobipy import GRB
    folder = run/scenario
    folder.mkdir(exist_ok=True)
    ns['ALPHA'] = ns.get('ALPHA', 0.)
    ns['y'] = ns.get('y', {})
    # 用户暂时关闭概率拟合硬上限，恢复只使用W_FIT软罚分；None表示未设置上限。
    ns['PROBABILITY_FIT_MAX_ERROR'] = None
    # 如需重新启用，取消以下注释（原约束已有deviation >= |P - Taylor_Val|）。
    # ns['PROBABILITY_FIT_MAX_ERROR'] = 0.02
    # for variable in ns['deviation'].values():
    #     variable.UB = min(variable.UB, ns['PROBABILITY_FIT_MAX_ERROR'])
    # ns['model'].update()
    # 仅诱导固定为各线路频次上限；保留原n变量，让候车/容量/拥挤约束同步生效。
    if scenario == 'routing_only':
        if 'n' not in ns:
            raise RuntimeError('仅诱导建模格需先定义n并用于候车、容量和拥挤约束；请从新版notebook头部运行。')
        for line, variable in ns['n'].items():
            variable.LB = variable.UB = ns['line_attrs'][line]['N_max']
        ns['model'].update()
    ns['obj_cost'] = gp.quicksum(2*ns['n'][l]*ns['line_attrs'][l]['cost'] for l in ns['n'])
    # V仍用于含奖励的乘客选择；目标效用扣除其中的奖励，等于负的实际出行成本。
    ns['obj_choice_utility'] = gp.quicksum(
        ns['path_details'][key]['Z_q']*ns['P'][key]*ns['V'][key] for key in ns['Y_indices'])
    ns['obj_utility'] = gp.quicksum(
        ns['path_details'][key]['Z_q']*ns['P'][key]
        *(ns['V'][key]-ns['THETA']*ns['ALPHA']*ns['y'].get(key, 0.))
        for key in ns['Y_indices'])
    ns['obj_cap_penalty'] = gp.quicksum(ns['sigma'].values())
    ns['obj_fit_penalty'] = gp.quicksum(ns['deviation'].values())
    ns['PENALTY_CAP'], ns['W_UTILITY'], ns['W_FIT'] = .1, 100., 100.
    # 新入口显式传入统一配置；保留旧独立入口的默认值以兼容历史流程。
    if 'PARAMS' in ns:
        for key in ['PENALTY_CAP', 'W_UTILITY', 'W_FIT']:
            ns[key] = ns['PARAMS'][key]
    exec((ROOT/'pareto_convex_reformulation.py').read_text(encoding='utf-8'), ns)

    def checkpoint(result, record):
        result['candidate_id'] = len(ns['pareto_results'])
        result['scenario'], result['theta'] = scenario, float(ns['THETA'])
        result['generalized_cost'] = -result['utility']/ns['THETA']
        result['utility_definition'] = UTILITY_DEFINITION
        result['choice_utility'] = float(ns['obj_choice_utility'].getValue())
        result['guidance_reward_seconds'] = sum(
            ns['ALPHA']*ns['path_details'][key]['Z_q']*result['P_dict'][key]
            *result['y_dict'].get(key, 0.) for key in ns['Y_indices'])
        for name in ['h', 'sigma', 'Taylor_Val', 'deviation']:
            result[name+'_dict'] = {key: float(var.X) for key,var in ns[name].items()}
        result['fit_error_actual'] = sum(abs(result['P_dict'][key]-result['Taylor_Val_dict'][key]) for key in ns['Y_indices'])
        result['fit_max_error_actual'] = max(abs(result['P_dict'][key]-result['Taylor_Val_dict'][key]) for key in ns['Y_indices'])
        result['probability_fit_max_error_limit'] = ns['PROBABILITY_FIT_MAX_ERROR']
        point = folder/f"candidate_{result['candidate_id']:03d}"
        point.mkdir(exist_ok=True)
        result['snapshot_directory'] = str(point.relative_to(run))
        write_json(point/'solution.json', encode_plan(result))
        export_details(ns, result, point)
        # Gurobi 的 Windows 文件接口不接受中文绝对路径；工作目录内用 ASCII 相对路径。
        ns['model'].write(str((point/'solver.sol').relative_to(ROOT)))

    ns['PARETO_CHECKPOINT'] = checkpoint
    source = (ROOT/'pareto_scan_compact.py').read_text(encoding='utf-8')
    source = source.replace("OUTPUT_PREFIX = 'pareto_compact'", f"OUTPUT_PREFIX = {str(folder/'pareto')!r}")
    # 默认由各模型自己的端点确定预算；仅调用方显式设置时使用PARETO_BUDGETS。
    if scenario == 'routing_only':
        # 固定发车数，只有一个成本档位；不伪造多点前沿。
        exec(source.split('\nlow = solve(', 1)[0], ns)
        objective = (ns['W_UTILITY']*ns['obj_utility_convex']-ns['W_FIT']*ns['obj_fit_penalty']-ns['PENALTY_CAP']*ns['obj_cap_penalty']-1e-5*ns['obj_cost'])
        result = ns['solve']('固定各线频次上限的仅诱导方案', objective, GRB.MAXIMIZE)
        if result is None:
            raise RuntimeError('仅诱导未找到可行解。')
        ns['unique_results'] = [result]
        ns['all_front_results'] = [result]
    else:
        exec(source, ns)

    if scenario != 'routing_only':
        write_json(folder/'budget_grid.json', [float(value) for value in ns['budget_grid']])

    # 完成后分别保存全部候选、全部非支配解和六个展示解的完整 JSON 快照。
    for name, plans in [('all_candidates', ns['pareto_results']), ('front_plans', ns['unique_results'])]:
        write_json(folder/f'{name}.json', [encode_plan(r) for r in plans])
    pd.DataFrame([scalar(r) for r in ns['unique_results']]).to_csv(folder/'front.csv', index=False, encoding='utf-8-sig')
    write_json(folder/'parameters.json', {name:ns[name] for name in
        ['ALPHA','BETA','THETA','PEAK_CAPACITY_FACTOR','W_UTILITY','W_FIT','PENALTY_CAP','REL_GAP','TIME_LIMIT']})
    parameters = json.loads((folder/'parameters.json').read_text(encoding='utf-8'))
    write_json(folder/'parameters.json', dict(parameters, utility_definition=UTILITY_DEFINITION,
        PROBABILITY_FIT_MAX_ERROR=ns['PROBABILITY_FIT_MAX_ERROR']))
    ns['model'].write(str((folder/'solver_parameters.prm').relative_to(ROOT)))
    # 绘图与导出直接读取运行目录，不再生成根目录的兼容副本。
    for duplicate in ['pareto_front.csv', 'pareto_all_front.csv']:
        (folder/duplicate).unlink(missing_ok=True)
    return ns['unique_results']

def ensure_coordinated(run):
    cached = load_front(run, 'coordinated')
    if cached:
        return cached
    ns = {}
    nb = json.loads((ROOT/'协同优化.ipynb').read_text(encoding='utf-8'))
    for c in [c for c in nb['cells'] if c['cell_type'] == 'code'][:2]:
        exec(''.join(c['source']), ns)
    return solve_scope(ns, 'coordinated', run)

def run_scenario(ns, scenario, force=False):
    run = ensure_run(new=force)
    plans = load_front(run, scenario)
    if plans:
        print(f'{LABELS[scenario]}：输入与算法未变，复用已保存结果。')
    else:
        plans = solve_scope(ns, scenario, run)
    ns['unique_results'] = plans
    ns['comparison_run_dir'] = run
    ns['pareto_results'] = [decode_plan(r) for r in json.loads((run/scenario/'all_candidates.json').read_text(encoding='utf-8'))]
    print(f'完整中间数据已保存：{run/scenario}')
    plot_comparison(run)
    return plans

def plot_comparison(run=None):
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    run = Path(run) if run is not None else ensure_run()
    coord, train, routing = [load_front(run, name) for name in ['coordinated','train_only','routing_only']]
    if not coord or not train:
        print('两种策略均完成后即可生成双前沿图；当前策略结果已独立保存。')
        return []
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    combined = []
    for name, plans in [('coordinated',coord),('train_only',train),('routing_only',routing)]:
        for r in plans:
            combined.append(dict(scenario=name, label=LABELS[name], plan_id=r['plan_id'],
                                 cost=r['cost'], utility=r['utility'], theta=r['theta'],
                                 generalized_cost=-r['utility']/r['theta'], epsilon=r['epsilon'],
                                 mip_gap=r['mip_gap'], snapshot_directory=r['snapshot_directory']))
    pd.DataFrame(combined).to_csv(run/'comparison_plot_data.csv', index=False, encoding='utf-8-sig')
    FIGURES.mkdir(exist_ok=True)
    files = []
    for include_routing in ([False, True] if routing else [False]):
        fig, ax = plt.subplots(figsize=(10,6), dpi=180)
        for plans, marker, color, style, prefix, label, offset in [
            (coord,'o','#4A90E2','-','C','协同诱导方案 (Coordinated)',(0,-9)),
            (train,'^','#50C878','--','T','仅列车调整 (Train Only)',(7,7))]:
            x = [r['cost'] for r in plans]
            values = [-r['utility']/r['theta'] for r in plans]
            ax.plot(x,values,color='#708090',linewidth=2,linestyle=style,alpha=.75,zorder=1)
            ax.scatter(x,values,color=color,marker=marker,s=85,edgecolor='#2C3E50',linewidth=.8,zorder=3,label=label)
            for r in plans:
                ax.annotate(f"{prefix}{r['plan_id']}",(r['cost'],-r['utility']/r['theta']),
                            xytext=offset,textcoords='offset points',ha='left' if prefix=='T' else 'center',
                            va='bottom' if prefix=='T' else 'top',fontsize=9,
                            color='#145A32' if prefix=='T' else '#2C3E50',fontweight='bold')
        if include_routing:
            r = routing[0]
            ax.scatter([r['cost']],[-r['utility']/r['theta']],marker='D',color='#E6A23C',
                       edgecolor='#2C3E50',s=85,zorder=4,label='仅路径诱导 (Routing Only)')
            ax.annotate('R1',(r['cost'],-r['utility']/r['theta']),xytext=(8,0),
                        textcoords='offset points',va='center',fontsize=9,color='#92400e')
        ax.set_xlabel('列车总开行成本（元）',fontsize=13)
        ax.set_ylabel('诱导乘客总广义成本（秒）',fontsize=13)
        ax.grid(True,linestyle='--',alpha=.45,color='#BDC3C7')
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#708090')
        ax.legend(loc='upper right' if include_routing else 'lower left',frameon=True,edgecolor='#BDC3C7',fontsize=10)
        # 当前数据的成本已是元，不沿用参考旧图的 1e7 数量级。
        ax.ticklabel_format(style='plain',axis='x',useOffset=False)
        formatter=ScalarFormatter(useMathText=False)
        formatter.set_powerlimits((0,0)); ax.yaxis.set_major_formatter(formatter)
        ax.margins(x=.07,y=.12)
        fig.tight_layout()
        filename = '三策略优化方案对比.png' if include_routing else '单独列车运行调整与协同优化的帕累托解对比.png'
        target=FIGURES/filename
        fig.savefig(target,dpi=240,bbox_inches='tight')
        fig.savefig(target.with_suffix('.svg'),bbox_inches='tight')
        files.append(target)
        # notebook 中显示，批处理运行时避免非交互后端的 show 警告。
        if 'agg' not in plt.get_backend().lower():
            plt.show()
        plt.close(fig)
    write_json(run/'summary.json',dict(front_counts=dict(coordinated=len(coord),train_only=len(train),routing_only=len(routing)),
               images=[p.relative_to(ROOT).as_posix() for p in files],plot_data='comparison_plot_data.csv'))
    print('对比图已保存：'+'；'.join(p.name for p in files))
    return files

def export_selected(run, scenario, plan_id=1):
    run = Path(run)
    result = next((r for r in load_front(run,scenario) if r['plan_id']==plan_id),None)
    if result is None:
        raise ValueError(f'未找到展示方案 {plan_id}')
    source = run/result['snapshot_directory']
    destination = run/scenario/f'selected_plan_{plan_id}'
    destination.mkdir(exist_ok=True)
    for filename in ['lines.csv','edges.csv','paths.csv','solution.json']:
        shutil.copy2(source/filename,destination/filename)
    for filename in ['solver.sol','behavior_solution.npz','solver_info.json']:
        if (source/filename).exists():
            shutil.copy2(source/filename,destination/filename)
    print(f'已从磁盘快照导出展示方案 #{plan_id}：{destination}')
    return destination
