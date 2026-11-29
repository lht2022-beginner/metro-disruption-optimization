"""当前参数下R/L扩展：复用正式C/T，独立生成局部基准，保存完整求解快照。
R固定各线N_max；L沿用C软泰勒MIQCP但使用局部仿真客流，频次可调整。
不覆盖final_index、active_run或根目录输入；由三个中文notebook调用。
"""
from pathlib import Path
from datetime import datetime
import ast
import contextlib
import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd
import comparison_workflow as workflow
from analysis_tools import strategy_runner as lab
from analysis_tools import model_consistent_assignment as assignment
from analysis_tools.runtime_support import Tee

ROOT = Path(__file__).resolve().parent.parent
MODEL_NOTEBOOK = ROOT/'方案求解与前沿对比.ipynb'
SIMULATION_DIR = Path(os.environ.get('METRO_SIMULATION_DIR', ROOT / 'simulation_inputs'))
LOCAL_INDEX = ROOT/'assignment_results/localized_index.json'
EXTENSION_INDEX = ROOT/'comparison_results/extension_index.json'
LOCAL_COMPARISON_INDEX = ROOT/'comparison_results/localized_comparison_index.json'
SCENARIOS = {'routing_only': ('R', '仅诱导（固定N_max）'),
             'localized': ('L', '局部诱导与列车调整')}


def read_config(notebook=MODEL_NOTEBOOK):
    configs = []
    for cell in json.loads(Path(notebook).read_text(encoding='utf-8'))['cells']:
        if cell['cell_type'] == 'code':
            for node in ast.parse(''.join(cell['source'])).body:
                if isinstance(node, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == 'PARAMS' for t in node.targets):
                    configs.append(ast.literal_eval(node.value))
    if len(configs) != 1:
        raise ValueError('主入口必须只有一个PARAMS字典')
    return lab.validate(configs[0])[0]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def solver_source_hash():
    # 绘图样式调整不应触发优化重算；完整文件仍按原样保存源码快照与哈希。
    tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.FunctionDef) and node.name == 'plot_fronts')]
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def baseline_check(inputs, config):
    """按同一N/C/β/θ重算V0、Logit概率和流量，拒绝不配套的输入。"""
    inputs = Path(inputs)
    arcs = pd.read_csv(inputs/workflow.INPUTS[1]).set_index('index')
    paths = pd.read_csv(inputs/workflow.INPUTS[2])
    lines = pd.read_csv(inputs/workflow.INPUTS[0]).set_index('Line')
    if not np.isfinite(paths[['probability', 'base_utility', 'original_flow', 'base_length']]).all().all():
        raise ValueError('基准路径输入含非有限值')
    if (paths.probability < 0).any() or (paths.probability > 1).any() or (paths.original_flow <= 0).any():
        raise ValueError('基准概率须在[0,1]内，需求须为正数')
    physical = arcs.line.astype(str).str.fullmatch(r'\d+')
    edges = arcs.index[physical]
    flow = pd.Series(0., index=arcs.index)
    utilities = []
    for row in paths.itertuples():
        ids = ast.literal_eval(str(row.edge_indices))
        for edge in ids:
            flow.loc[edge] += row.original_flow*row.probability
        used = [int(x) for x in str(row.lines_used).split(';') if x and x != 'nan']
        wait = sum(1800./lines.loc[l, 'N'] for l in used)
        crowd = 0.
        for edge in ids:
            if edge in edges:
                l = int(arcs.loc[edge, 'line'])
                capacity = lines.loc[l, 'N']*int(lines.loc[l, 'C']*config['PEAK_CAPACITY_FACTOR'])
                crowd += config['BETA']*arcs.loc[edge, 'base_flow']/capacity
        utilities.append(-config['THETA']*(row.base_length+wait+crowd))
    utilities = np.asarray(utilities)
    expected = np.zeros(len(paths))
    for indices in paths.groupby(['origin', 'destination'], sort=False).indices.values():
        weights = np.exp(utilities[indices]-utilities[indices].max())
        expected[indices] = weights/weights.sum()
    checks = dict(max_utility_error=float(abs(utilities-paths.base_utility.to_numpy()).max()),
                  max_probability_error=float(abs(expected-paths.probability.to_numpy()).max()),
                  max_flow_error=float(abs(arcs.base_flow-arcs.p_origin-flow).max()),
                  od_count=int(paths.groupby(['origin', 'destination']).ngroups),
                  path_count=len(paths),
                  demand=float(paths.groupby(['origin', 'destination']).original_flow.first().sum()))
    if checks['max_utility_error'] > 1e-7 or checks['max_probability_error'] > 1e-8 or checks['max_flow_error'] > 1e-5:
        raise ValueError(f'基准与当前参数不配套，请重做静态分配：{checks}')
    return checks


def prepare_localized(simulation_dir=SIMULATION_DIR, config=None):
    config = read_config() if config is None else lab.validate(config)[0]
    simulation_dir = Path(simulation_dir)
    result = assignment.run(simulation_dir/'arcs_processed_localized.csv',
        simulation_dir/'Valid_Reroute_ODs_localized.csv', ROOT/'Line_info.csv',
        {k: config[k] for k in ['BETA', 'THETA', 'PEAK_CAPACITY_FACTOR']},
        suffix='_localized', model_notebook=MODEL_NOTEBOOK)
    # 求解入口使用本轮同一对文件；线路表也从分配快照获取，禁止混用。
    inputs = result/'optimization_inputs'
    inputs.mkdir()
    shutil.copy2(result/'inputs/Line_info.csv', inputs/'Line_info.csv')
    for name in workflow.INPUTS[1:]:
        shutil.copy2(result/(Path(name).stem+'_localized.csv'), inputs/name)
    checks = baseline_check(inputs, config)
    workflow.write_json(result/'optimization_input_validation.json', checks)
    workflow.write_json(LOCAL_INDEX, dict(assignment_run=str(result.relative_to(ROOT)),
        input_directory=str(inputs.relative_to(ROOT)), settings={k: config[k] for k in
        ['BETA', 'THETA', 'PEAK_CAPACITY_FACTOR']},
        input_sha256={name: sha(inputs/name) for name in workflow.INPUTS}))
    return result


def build_model(config, inputs, scenario):
    """共享C的建模方程，避免R/L保留一份会漂移的旧模型。"""
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    source = '\n'.join(workflow.model_sources()['协同优化.ipynb'])
    for key in ['ALPHA', 'BETA', 'THETA', 'PEAK_CAPACITY_FACTOR', 'W_UTILITY', 'W_FIT', 'PENALTY_CAP']:
        source = lab.assignment(source, key, config[key])
    for key, filename in [('FILE_LINES', workflow.INPUTS[0]), ('FILE_ARCS', workflow.INPUTS[1]),
                          ('FILE_OD_PATHS', workflow.INPUTS[2])]:
        source = lab.assignment(source, key, str(Path(inputs)/filename))
    # 旧建模段的提示文案不应把当前容量系数1描述为扩容20%。
    source = source.replace('print(f"  - 已加载并全局上浮 20% 高峰运力！")',
                            'print(f"  - 模型容量系数：{PEAK_CAPACITY_FACTOR:g}")')
    source += f'\nPARAMS = {config!r}\n'
    if scenario == 'routing_only':
        source += '\nfor l in n:\n    n[l].LB = n[l].UB = line_attrs[l]["N_max"]\nmodel.update()\n'
    return source


def run_extensions(scenarios=('routing_only', 'localized'), base_run=None, force_new=False):
    scenarios = tuple(scenarios)
    if not scenarios or set(scenarios)-SCENARIOS.keys():
        raise ValueError('scenarios只允许routing_only、localized')
    config = read_config()
    local_only = set(scenarios) == {'localized'}
    # C/L比较仅需已完成C，不检查、复制或求解T，也不顺带求R1。
    base_scenarios = ['coordinated'] if local_only else ['coordinated', 'train_only']
    if base_run is None:
        index = json.loads((ROOT/'comparison_results/final_index.json').read_text(encoding='utf-8'))
        base_run = ROOT/index['comparison_run']
    base_run = Path(base_run).resolve()
    saved = json.loads((base_run/'experiment.json').read_text(encoding='utf-8'))
    if saved['config'] != config:
        raise ValueError('主入口参数与所选对照实验不同；请显式选择同参数base_run')
    for scenario in base_scenarios:
        if not workflow.load_front(base_run, scenario):
            raise ValueError(f'所需对照未完成：{scenario}')
    checks = {'distributed': baseline_check(base_run/'inputs', config)}
    local = None
    if LOCAL_INDEX.exists():
        local = json.loads(LOCAL_INDEX.read_text(encoding='utf-8'))
        for name, digest in local['input_sha256'].items():
            if sha(ROOT/local['input_directory']/name) != digest:
                raise ValueError('局部输入已改变，请重新生成局部基准')
        if sha(ROOT/local['input_directory']/'Line_info.csv') != sha(base_run/'inputs/Line_info.csv'):
            raise ValueError('局部与正式C/T线路表不同')
        checks['localized'] = baseline_check(ROOT/local['input_directory'], config)
    if 'localized' in scenarios and local is None:
        raise ValueError('请先运行局部模型口径静态客流分配.ipynb')
    tracked = ['analysis_tools/induction_extensions.py', 'analysis_tools/strategy_runner.py',
               'analysis_tools/model_consistent_assignment.py', 'analysis_tools/runtime_support.py',
               'comparison_workflow.py', 'pareto_scan_compact.py', 'pareto_convex_reformulation.py',
               '协同优化.ipynb', '方案求解与前沿对比.ipynb']
    signature = dict(config=config, base_run=str(base_run),
        base_input_sha256={n: sha(base_run/'inputs'/n) for n in workflow.INPUTS},
        base_front_sha256={s: sha(base_run/s/'front_plans.json') for s in base_scenarios},
        comparison_scope='C_L_only' if local_only else 'C_T_R_extensions',
        local=local, source_sha256={n: sha(ROOT/n) for n in tracked})
    fingerprint_payload = dict(signature, source_sha256=dict(signature['source_sha256']))
    fingerprint_payload['source_sha256']['analysis_tools/induction_extensions.py'] = solver_source_hash()
    fingerprint = hashlib.sha256(json.dumps(fingerprint_payload, sort_keys=True).encode()).hexdigest()
    parent = ROOT/'comparison_results/induction_runs'
    parent.mkdir(exist_ok=True)
    run = None
    if not force_new:
        for previous in sorted(parent.glob('trial_*'), reverse=True):
            # 失败或被中断的候选快照保留原样，重试新建目录，禁止覆盖中间结果。
            if (previous/'failure.json').exists() or any(
                    (previous/s).exists() and not (previous/s/'front_plans.json').exists() for s in SCENARIOS):
                continue
            if (previous/'experiment.json').exists() and json.loads(
                    (previous/'experiment.json').read_text(encoding='utf-8')).get('fingerprint') == fingerprint:
                run = previous
                break
    if run is None:
        run = parent/('trial_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        run.mkdir()
        (run/'inputs').mkdir()
        for name in workflow.INPUTS:
            shutil.copy2(base_run/'inputs'/name, run/'inputs'/name)
        for scenario in base_scenarios:
            shutil.copytree(base_run/scenario, run/scenario)
        if local:
            shutil.copytree(ROOT/local['input_directory'], run/'inputs/localized')
        for name in tracked:
            target = run/'source'/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/name, target)
        workflow.write_json(run/'experiment.json', dict(signature, fingerprint=fingerprint,
            baseline_checks=checks, budget_mode='independent',
            budget_interval_modes=dict(localized='frequency_bounds',
                                       routing_only='not_used' if local_only else 'fixed_N_max',
                                       coordinated='reused_base_run',
                                       train_only='not_used' if local_only else 'reused_base_run'),
            local_definition='与C相同模型，局部仿真需求/背景流，频次可调整',
            routing_frequency='N_max', utility_definition=workflow.UTILITY_DEFINITION,
            cohort_warning='局部与分布式的OD及背景客流可能不同；曲线差异不能全归因于诱导机制'))
    old_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        with (run/'run.log').open('a', encoding='utf-8') as log, contextlib.redirect_stdout(Tee(log)):
            for scenario in scenarios:
                if workflow.load_front(run, scenario):
                    print('复用已保存结果：', scenario)
                    continue
                inputs = run/'inputs/localized' if scenario == 'localized' else run/'inputs'
                source = build_model(config, inputs, scenario)
                (run/'source'/f'{scenario}_executed.py.txt').write_text(source, encoding='utf-8')
                ns = {}
                try:
                    exec(compile(source, scenario, 'exec'), ns)
                    workflow.solve_scope(ns, scenario, run)
                finally:
                    if 'model' in ns:
                        ns['model'].dispose()
        complete = {s: len(workflow.load_front(run, s)) for s in SCENARIOS}
        workflow.write_json(run/'completion.json', dict(completed=all(complete[s] for s in scenarios),
            requested_scenarios=list(scenarios), counts=complete))
        # C/L结果不覆盖五策略绘图使用的C/T/R主扩展索引。
        pointer = LOCAL_COMPARISON_INDEX if local_only else EXTENSION_INDEX
        workflow.write_json(pointer, dict(comparison_run=str(run.relative_to(ROOT)),
            base_run=str(base_run), config=config, counts=complete))
    except Exception as error:
        workflow.write_json(run/'failure.json', dict(error=repr(error), intermediate_data_preserved=True))
        raise
    finally:
        os.chdir(old_cwd)
    print('扩展结果：', run)
    return run


def plot_fronts(run=None):
    """只读保存方案，按各自需求计算人均实际成本；同时导出客流口径表。"""
    if run is None:
        run = ROOT/json.loads(EXTENSION_INDEX.read_text(encoding='utf-8'))['comparison_run']
    run = Path(run)
    scenarios = {'coordinated': ('C', '分布式协同'), 'train_only': ('T', '仅列车调整'), **SCENARIOS}
    rows, cohorts = [], []
    for scenario, (prefix, label) in scenarios.items():
        plans = workflow.load_front(run, scenario)
        if not plans:
            continue
        inputs = run/'inputs/localized' if scenario == 'localized' else run/'inputs'
        raw = pd.read_csv(inputs/workflow.INPUTS[2])
        ods = raw.groupby(['origin', 'destination']).original_flow.first()
        demand = float(ods.sum())
        cohorts.append(dict(scenario=scenario, od_count=len(ods), path_count=len(raw), demand=demand))
        parameters = json.loads((run/scenario/'parameters.json').read_text(encoding='utf-8'))
        for p in plans:
            paths = pd.read_csv(run/p['snapshot_directory']/'paths.csv')
            reward = float((paths.original_flow*paths.P*paths.y).sum())*parameters['ALPHA']
            costs = workflow.cost_components(p, parameters['THETA'], reward)
            rows.append(dict(scenario=scenario, plan=f'{prefix}{p["plan_id"]}', label=label,
                operating_cost=p['cost'], mean_cost_excluding_reward=costs['excluding_reward']/demand,
                mean_cost_with_reward=costs['with_reward']/demand, demand=demand,
                status=p['status'], gap=p['mip_gap'], capacity_slack=p['cap_penalty'],
                snapshot_directory=p['snapshot_directory']))
    table = pd.DataFrame(rows)
    table.to_csv(run/'front_comparison.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(cohorts).to_csv(run/'cohort_comparison.csv', index=False, encoding='utf-8-sig')
    plt = lab.plotting()
    images = []
    for keys, stem in [(['coordinated', 'train_only', 'routing_only'], 'C_T_R实际成本对比'),
                       (['coordinated', 'localized'], '局部与分布式诱导实际成本对比')]:
        if not all(key in table.scenario.values for key in keys):
            continue
        fig, ax = plt.subplots(figsize=(10, 6))
        for key in keys:
            group = table[table.scenario == key].sort_values('operating_cost')
            ax.plot(group.operating_cost, group.mean_cost_excluding_reward,
                    marker='s' if key == 'routing_only' else 'o', label=scenarios[key][1])
            for r in group.to_dict('records'):
                offset = (-28, -16) if key == 'coordinated' else ((4, 7) if key == 'routing_only' else (4, 5))
                ax.annotate(r['plan'], (r['operating_cost'], r['mean_cost_excluding_reward']),
                            xytext=offset, textcoords='offset points')
        ax.set_xlabel('列车总开行成本（元）')
        ax.set_ylabel('人均实际广义成本（秒/人，剔除奖励）')
        ax.ticklabel_format(style='plain', axis='both', useOffset=False)
        ax.grid(alpha=.3, linestyle='--')
        ax.legend()
        ax.margins(x=.08, y=.14)
        if 'localized' in keys:
            fig.text(.08, .015, '各场景按自身需求人均化；OD及背景流不同，差距不能全部归因于诱导机制。', fontsize=9)
        fig.tight_layout(rect=(0, .04, 1, 1))
        images.append(lab.save(fig, run, stem))
    return table, images
