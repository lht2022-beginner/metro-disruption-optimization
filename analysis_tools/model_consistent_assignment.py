"""用途：从仿真背景客流、OD需求与候选路径生成优化所需的两份配套CSV。
在基准n=N、无推荐奖励条件下求静态Logit固定点，统一概率、效用及区间流量。
THETA、BETA、容量系数从选定求解notebook读取；旧输入不自动覆盖。
由模型口径静态客流分配.ipynb调用，分配过程不使用Gurobi。
"""
from pathlib import Path
from datetime import datetime
import ast
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
from scipy.optimize import root, least_squares

ROOT = Path(__file__).resolve().parent.parent


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def model_settings(notebook):
    """只解析配置，不执行求解notebook；同名ALPHA不带入基准分配。"""
    nb = json.loads(Path(notebook).read_text(encoding='utf-8'))
    values = {}
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        tree = ast.parse(''.join(cell['source']))
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    continue
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                if target.id == 'PARAMS' and isinstance(value, dict):
                    values.update(value)
                elif target.id in ['BETA', 'THETA', 'PEAK_CAPACITY_FACTOR']:
                    values[target.id] = value
    result = {key: float(values[key]) for key in ['BETA', 'THETA', 'PEAK_CAPACITY_FACTOR']}
    if result['BETA'] < 0 or result['THETA'] <= 0 or result['PEAK_CAPACITY_FACTOR'] <= 0:
        raise ValueError('BETA须非负，THETA和容量系数须为正数')
    if not all(np.isfinite(x) for x in result.values()):
        raise ValueError('配置包含非有限数')
    return result


def prepare_network(arcs_file, ods_file, lines_file):
    arcs = pd.read_csv(arcs_file)
    ods = pd.read_csv(ods_file)
    lines = pd.read_csv(lines_file)
    for table, required, label in [
        (arcs, ['index', 'sta1', 'sta2', 'length', 'line', 'p_origin', 'capacity'], '边表'),
        (ods, ['Pax_Count', 'Available_Paths_Num', 'Path_Details'], 'OD表'),
        (lines, ['Line', 'N', 'C'], '线路表')]:
        missing = set(required)-set(table.columns)
        if missing:
            raise ValueError(f'{label}缺列：{missing}')
    origin_column = 'O_id' if 'O_id' in ods else 'Location'
    if origin_column not in ods or 'Destination' not in ods:
        raise ValueError('OD表须有O_id或Location，以及Destination列')
    if arcs['index'].duplicated().any() or arcs.duplicated(['sta1', 'sta2']).any():
        raise ValueError('边编号或端点对不唯一，须先消除网络映射歧义')
    if lines.Line.duplicated().any() or (lines.N <= 0).any() or (lines.C <= 0).any():
        raise ValueError('线路编号须唯一，N和C须为正数')
    for column in ['length', 'p_origin']:
        if not np.isfinite(arcs[column]).all() or (arcs[column] < 0).any():
            raise ValueError(f'边表{column}须非负且有限')
    if not np.isfinite(ods.Pax_Count).all() or (ods.Pax_Count < 0).any():
        raise ValueError('OD需求须非负且有限')
    lines = lines.set_index('Line')
    arcs = arcs.copy()
    arcs['line'] = arcs.line.astype(str).str.strip()
    arcs['row'] = np.arange(len(arcs))
    physical = arcs.line.str.fullmatch(r'\d+')
    rail_rows = np.flatnonzero(physical.to_numpy())
    rail_lines = arcs.loc[physical, 'line'].astype(int).to_numpy()
    unknown = set(rail_lines)-set(lines.index)
    if unknown:
        raise ValueError(f'线路表缺少物理线路：{unknown}')
    edge_map = {(int(r.sta1), int(r.sta2)): r for r in arcs.itertuples(index=False)}
    eligible = ods.loc[ods.Available_Paths_Num >= 2].copy()
    if eligible.duplicated([origin_column, 'Destination']).any():
        raise ValueError('多路径OD存在重复，请先合并需求')
    records, groups, demand, issues = [], [], [], []
    for row in eligible.to_dict('records'):
        origin, destination = int(row[origin_column]), int(row['Destination'])
        z = float(row['Pax_Count'])
        if z == 0:
            continue
        try:
            routes = ast.literal_eval(str(row['Path_Details']))
            if not isinstance(routes, list) or len(routes) < 2:
                raise ValueError('标为多路径但实际路径不足2条')
            parsed = []
            seen = set()
            for route in routes:
                nodes = tuple(int(x) for x in route)
                if len(nodes) < 2 or nodes[0] != origin or nodes[-1] != destination:
                    raise ValueError('路径端点与OD不一致')
                if nodes in seen:
                    raise ValueError('存在重复候选路径，可能人为放大该路线份额')
                seen.add(nodes)
                edges = [edge_map[(u, v)] for u, v in zip(nodes, nodes[1:])]
                used_lines = sorted({int(e.line) for e in edges if str(e.line).isdigit()})
                transfer_nodes = sorted({s for e in edges if e.line == 't' for s in [e.sta1, e.sta2]})
                parsed.append(dict(nodes=nodes, edges=edges, used_lines=used_lines,
                                   transfer_nodes=transfer_nodes))
            start = len(records)
            for i, item in enumerate(parsed, 1):
                records.append(dict(OD_ID=f'OD_{origin}_{destination}', origin=origin,
                    destination=destination, original_flow=z, path_index=i,
                    path='->'.join(map(str, item['nodes'])),
                    base_length=sum(float(e.length) for e in item['edges']),
                    lines_used=';'.join(map(str, item['used_lines'])),
                    transfer_sta=';'.join(map(str, item['transfer_nodes'])),
                    edge_indices=json.dumps([int(e.index) for e in item['edges']]),
                    _edge_rows=[int(e.row) for e in item['edges']],
                    baseline_waiting=sum(1800./float(lines.loc[l, 'N']) for l in item['used_lines'])))
            groups.append(slice(start, len(records)))
            demand.append(z)
        except (ValueError, TypeError, KeyError, SyntaxError) as error:
            issues.append(dict(origin=origin, destination=destination, error=str(error)))
    if issues:
        raise ValueError('发现无效OD/路径，未静默丢弃需求；示例：'+json.dumps(issues[:8], ensure_ascii=False))
    if not records:
        raise ValueError('没有有效的正需求多路径OD')
    all_incidence = np.zeros((len(arcs), len(records)))
    for j, record in enumerate(records):
        for i in record.pop('_edge_rows'):
            all_incidence[i, j] += 1  # 与优化模型按经过次数累计区间客流一致。
    paths = pd.DataFrame(records)
    return arcs, paths, lines, groups, np.asarray(demand), all_incidence, rail_rows, rail_lines


def solve_assignment(arcs, paths, lines, groups, demand, incidence, rail_rows, rail_lines,
                     settings, flow_tolerance=1e-5, probability_tolerance=1e-9, max_evaluations=500):
    beta, theta, factor = [settings[k] for k in ['BETA', 'THETA', 'PEAK_CAPACITY_FACTOR']]
    if beta < 0 or theta <= 0 or factor <= 0 or not np.isfinite([beta, theta, factor]).all():
        raise ValueError('参数须有限；BETA非负，THETA和容量系数为正数')
    # 精确匹配优化模型：每列车模型定员先int(C*factor)，再乘基准N。
    effective_C = np.asarray([int(float(lines.loc[l, 'C'])*factor) for l in rail_lines])
    frequencies = np.asarray([float(lines.loc[l, 'N']) for l in rail_lines])
    capacities = frequencies*effective_C
    if (capacities <= 0).any():
        raise ValueError('容量系数导致模型定员为0')
    A = incidence[rail_rows]
    background = arcs.p_origin.to_numpy(dtype=float)[rail_rows]
    slope = beta/capacities
    base = (paths.base_length+paths.baseline_waiting).to_numpy()
    z_path = paths.original_flow.to_numpy()
    scale = max(float(demand.sum()), 1.)
    history = []

    def probabilities(flow):
        h = np.maximum(slope*(background+flow), 0.)
        utility = -theta*(base+A.T@h)
        p = np.empty(len(paths))
        for group in groups:
            u = utility[group]
            weights = np.exp(u-u.max())
            p[group] = weights/weights.sum()
        return p, utility, h

    def residual(scaled):
        flow = scaled*scale
        p, _, _ = probabilities(flow)
        difference = flow-A@(z_path*p)
        history.append(dict(evaluation=len(history)+1, max_flow_residual=float(abs(difference).max()),
                            residual_l2=float(np.linalg.norm(difference))))
        return difference/scale

    def jacobian(scaled):
        flow = scaled*scale
        p, _, _ = probabilities(flow)
        covariance = (A*(z_path*p))@A.T
        for group, z in zip(groups, demand):
            mean_incidence = A[:, group]@p[group]
            covariance -= z*np.outer(mean_incidence, mean_incidence)
        derivative = slope*((background+flow) > 0)
        return np.eye(len(rail_rows))+theta*covariance*derivative[np.newaxis, :]

    initial_p, _, _ = probabilities(np.zeros(len(rail_rows)))
    initial = (A@(z_path*initial_p))/scale
    result = root(residual, initial, jac=jacobian, method='hybr',
                  options=dict(xtol=1e-11, maxfev=int(max_evaluations)))
    solver = 'scipy.root(hybr)'
    if np.max(np.abs(residual(result.x)))*scale > flow_tolerance:
        result = least_squares(residual, np.maximum(result.x, 0), jac=jacobian,
                               bounds=(0, np.inf), xtol=1e-13, ftol=1e-13, gtol=1e-13,
                               max_nfev=int(max_evaluations))
        solver = 'scipy.least_squares(analytic_jacobian)'
    p, _, _ = probabilities(result.x*scale)
    allocated = z_path*p
    total_flows = arcs.p_origin.to_numpy(dtype=float)+incidence@allocated
    # 导出流量严格由导出概率生成；V0再由同一导出流量计算，复核Logit闭合误差。
    actual_induced = (incidence@allocated)[rail_rows]
    p_check, utility, h = probabilities(actual_induced)
    probability_error = float(np.max(abs(p-p_check)))
    flow_error = float(np.max(abs(actual_induced-A@(z_path*p_check))))
    if probability_error > probability_tolerance or flow_error > flow_tolerance:
        raise RuntimeError(f'固定点未收敛：最大概率误差={probability_error:g}，区间流量误差={flow_error:g}；未导出模型输入')
    paths = paths.copy()
    paths['baseline_crowding'] = A.T@h
    paths['final_congested_cost'] = base+paths.baseline_crowding
    paths['base_utility'] = utility
    paths['probability'] = p
    paths['allocated_flow'] = allocated
    paths['logit_probability_check'] = p_check
    arcs = arcs.copy().drop(columns='row')
    arcs['simulation_capacity'] = arcs.capacity
    arcs.loc[arcs.index[rail_rows], 'capacity'] = capacities
    arcs['base_flow'] = total_flows
    arcs['flow'] = total_flows
    arcs['induced_flow'] = incidence@allocated
    arcs['penalty'] = 0.
    arcs['baseline_crowding'] = 0.
    arcs['original_capacity'] = np.nan
    arcs['original_load_rate'] = np.nan
    arcs.loc[arcs.index[rail_rows], 'penalty'] = total_flows[rail_rows]/capacities
    arcs.loc[arcs.index[rail_rows], 'baseline_crowding'] = h
    original_cap = frequencies*np.asarray([float(lines.loc[l, 'C']) for l in rail_lines])
    arcs.loc[arcs.index[rail_rows], 'original_capacity'] = original_cap
    arcs.loc[arcs.index[rail_rows], 'original_load_rate'] = total_flows[rail_rows]/original_cap
    paths['shortest_base_length'] = paths.groupby(['origin', 'destination']).base_length.transform('min')
    paths['is_shortest'] = np.isclose(paths.base_length, paths.shortest_base_length)
    total_demand = float(demand.sum())
    shortest_share = float(paths.loc[paths.is_shortest, 'allocated_flow'].sum()/total_demand)
    weighted = lambda column: float((paths.allocated_flow*paths[column]).sum()/total_demand)
    summary = dict(converged=True, solver=solver, scipy_success=bool(result.success),
        solver_message=str(result.message), evaluations=len(history),
        od_count=len(groups), path_count=len(paths), total_demand=total_demand,
        max_probability_fixed_point_error=probability_error, max_flow_fixed_point_error=flow_error,
        max_od_probability_sum_error=float(max(abs(p[g].sum()-1) for g in groups)),
        shortest_path_demand_share=shortest_share,
        mean_cost_seconds_per_person=weighted('final_congested_cost'),
        mean_base_cost=weighted('base_length'), mean_waiting_cost=weighted('baseline_waiting'),
        mean_crowding_cost=weighted('baseline_crowding'),
        max_original_load_rate=float(arcs.original_load_rate.max()),
        overloaded_original_sections=int((arcs.original_load_rate>1).sum()),
        source_background_flow_unchanged=True, hard_capacity_enforced=False,
        flow_tolerance=flow_tolerance, probability_tolerance=probability_tolerance)
    return arcs, paths, summary, pd.DataFrame(history)


def run(arcs_file, ods_file, lines_file, settings, output_root=None, suffix='', model_notebook=None):
    """快照输入后计算，成功才生成两个正式格式CSV；失败保留诊断。"""
    if suffix not in ['', '_localized']:
        raise ValueError('suffix只支持空字符串或_localized')
    output_root = ROOT/'assignment_results' if output_root is None else Path(output_root)
    target = output_root/('assignment'+suffix+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    (target/'inputs').mkdir(parents=True)
    (target/'source').mkdir()
    filenames = dict(arcs=Path(arcs_file), ods=Path(ods_file), lines=Path(lines_file))
    manifest = dict(settings=settings, scenario='localized' if suffix else 'distributed',
        cost_formula='base_length + sum_unique_lines(1800/N) + sum_edges(BETA*total_flow/(N*int(C*factor)))',
        reference_frequency='input N', guidance_reward=0., transfer_penalty_added=0.,
        background_definition='p_origin含已固定的单路径客流；本程序只新增多路径OD分配客流',
        utility_definition='physical_cost_excluding_guidance_reward', inputs={})
    for key, p in filenames.items():
        shutil.copy2(p, target/'inputs'/p.name)
        manifest['inputs'][key] = dict(path=str(p.resolve()), snapshot=p.name,
                                      sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    shutil.copy2(__file__, target/'source'/Path(__file__).name)
    if model_notebook:
        shutil.copy2(model_notebook, target/'source'/Path(model_notebook).name)
    notebook = ROOT/'模型口径静态客流分配.ipynb'
    if notebook.exists():
        shutil.copy2(notebook, target/'source'/notebook.name)
    write_json(target/'manifest.json', manifest)
    try:
        args = prepare_network(*(target/'inputs'/filenames[k].name for k in ['arcs', 'ods', 'lines']))
        arcs, paths, summary, history = solve_assignment(*args, settings)
        history.to_csv(target/'iteration_history.csv', index=False, encoding='utf-8-sig')
        write_json(target/'validation.json', summary)
        paths.to_csv(target/f'multi_path_allocation_results{suffix}.csv', index=False, encoding='utf-8-sig')
        arcs.to_csv(target/f'arcs_with_final_flow{suffix}.csv', index=False, encoding='utf-8-sig')
        per_od = paths.groupby(['origin', 'destination']).agg(
            demand=('original_flow', 'first'), path_count=('path_index', 'count'),
            probability_sum=('probability', 'sum'), allocated_flow=('allocated_flow', 'sum'))
        per_od.to_csv(target/'OD_checks.csv', encoding='utf-8-sig')
        readme = ['# 静态分配结果', '', '本次为无诱导、固定基准频次N的静态随机选择固定点。',
            '没有BPR增量分配、没有额外换乘罚分、没有推荐奖励；不强制消除超载。',
            '输入p_origin视为已固定背景客流，未重复分配原单路径需求。',
            'capacity为N×int(C×容量系数)；original_load_rate按N×原定员C计算。',
            '', '## 与优化模型配套使用', '',
            f'使用本目录两个{suffix or "非局部"}CSV，并保持同一Line_info、THETA、BETA、容量系数。',
            '改变这些参数后请重新生成基准；不能只修改求解参数后仍宣称完全同口径。',
            '此目录未替换项目根目录原输入。作为新输入前，请先核对仿真数据版本及参数。',
            '', '## 一致性检查', '', json.dumps(summary, ensure_ascii=False, indent=2)]
        (target/'结果说明.md').write_text('\n'.join(readme), encoding='utf-8')
        print('分配完成：', target)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except Exception as error:
        write_json(target/'failure.json', dict(error=repr(error), completed=False))
        raise
    return target
