"""只读核对R/L全部候选的模型方程、客流和参数，保存validation.json；不运行优化。"""
from pathlib import Path
import ast
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from analysis_tools import induction_extensions as ext
import comparison_workflow as workflow


def validate(run=None):
    if run is None:
        run = ROOT/json.loads(ext.EXTENSION_INDEX.read_text(encoding='utf-8'))['comparison_run']
    run = Path(run)
    config = json.loads((run/'experiment.json').read_text(encoding='utf-8'))['config']
    records = []
    for scenario in ext.SCENARIOS:
        inputs = run/'inputs/localized' if scenario == 'localized' else run/'inputs'
        if not workflow.load_front(run, scenario):
            raise ValueError(f'{scenario}未完成')
        ext.baseline_check(inputs, config)
        arcs = pd.read_csv(inputs/'arcs_with_final_flow.csv').set_index('index')
        lines = pd.read_csv(inputs/'Line_info.csv').set_index('Line')
        params = json.loads((run/scenario/'parameters.json').read_text(encoding='utf-8'))
        for key in params.keys() & config.keys():
            assert params[key] == config[key], (scenario, key)
        for record in json.loads((run/scenario/'all_candidates.json').read_text(encoding='utf-8')):
            plan = workflow.decode_plan(record)
            paths = pd.read_csv(run/plan['snapshot_directory']/'paths.csv')
            edges = pd.read_csv(run/plan['snapshot_directory']/'edges.csv').set_index('edge_id')
            flow = pd.Series(0., index=edges.index)
            errors = dict(probability_sum=float(abs(paths.groupby('q_id').P.sum()-1).max()),
                          recommendation_sum=float(abs(paths.groupby('q_id').y.sum()-1).max()))
            assert paths.P.min() > -1e-6 and paths.P.max() < 1+1e-6
            predicted_v = []
            for row in paths.itertuples():
                ids = ast.literal_eval(str(row.edge_indices))
                used = [int(x) for x in str(row.lines_used).split(';') if x and x != 'nan']
                waiting = sum(3600/lines.loc[l, 'N']-1800*plan['n_dict'][l]/lines.loc[l, 'N']**2 for l in used)
                assert abs(waiting-row.W) < 1e-5
                crowd = 0.
                for edge in ids:
                    if edge not in edges.index:
                        continue
                    flow.loc[edge] += row.original_flow*row.P
                    l = int(edges.loc[edge, 'line'])
                    n, n0 = plan['n_dict'][l], lines.loc[l, 'N']
                    c = int(lines.loc[l, 'C']*config['PEAK_CAPACITY_FACTOR'])
                    h = max(config['BETA']*edges.loc[edge, 'total_flow']/(n0*c)
                            - config['BETA']*arcs.loc[edge, 'base_flow']*(n-n0)/(n0**2*c), 0)
                    assert abs(edges.loc[edge, 'crowding']-h) < 1e-5
                    crowd += h
                predicted_v.append(-config['THETA']*(row.base_length+waiting+crowd-config['ALPHA']*row.y))
            errors['flow'] = float(abs(flow-edges.induced_flow).max())
            errors['utility'] = float(abs(np.asarray(predicted_v)-paths.V).max())
            errors['cost'] = float(abs((paths.original_flow*paths.P*paths.generalized_cost).sum()
                                      + plan['utility']/config['THETA']))
            errors['capacity_violation_after_slack'] = float((edges.total_flow-edges.capacity-edges.capacity_slack).max())
            fit_error = 0.
            for _, group in paths.groupby('q_id'):
                p0 = group.probability.to_numpy()
                du = (group.V-group.base_utility).to_numpy()
                expected = p0+p0*(du-np.dot(p0, du))
                fit_error = max(fit_error, float(abs(expected-group.Taylor_Val).max()))
            errors['taylor_equation'] = fit_error
            assert errors['probability_sum'] < 1e-6 and errors['recommendation_sum'] < 1e-6
            assert errors['flow'] < 1e-4 and errors['utility'] < 1e-6 and errors['cost'] < 1e-3
            assert errors['capacity_violation_after_slack'] < 1e-4 and fit_error < 1e-6
            assert (paths.deviation+1e-6 >= abs(paths.P-paths.Taylor_Val)).all()
            if scenario == 'routing_only':
                assert all(n == lines.loc[l, 'N_max'] for l, n in plan['n_dict'].items())
            assert abs(sum(2*n*lines.loc[l, 'cost'] for l, n in plan['n_dict'].items())-plan['cost']) < 1e-5
            records.append(dict(scenario=scenario, candidate_id=plan['candidate_id'],
                                status=plan['status'], gap=plan['mip_gap'], errors=errors))
    index = json.loads((ROOT/'comparison_results/final_index.json').read_text(encoding='utf-8'))
    unchanged = all(ext.sha(ROOT/name) == digest for name, digest in index['input_sha256'].items())
    workflow.write_json(run/'validation.json', dict(passed=True, candidate_checks=records,
        original_inputs_match_final_index=unchanged,
        scope='R/L全部候选的模型方程与数据一致性；软泰勒拟合不等同于严格Logit，有限时限方案按真实状态及Gap报告'))
    print(f'R/L核对通过：{len(records)}个候选；输出：{run / "validation.json"}')
    return records


if __name__ == '__main__':
    validate(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
