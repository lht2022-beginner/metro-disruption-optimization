"""用途：协同模型的预算扫描、逐点快照、候选非支配筛选及六个展示点选择。
默认覆盖各线路频次边界对应的完整成本范围；保留拟合与容量罚分。
由comparison_workflow执行，不可直接独立运行，也不负责新版严格行为T的外层搜索。
"""
import time
import numpy as np
import pandas as pd

TARGET_SOLUTIONS = 6
MAX_EXTRA_POINTS = 4
TIME_LIMIT = 60
REL_GAP = 1e-5
# R/L及统一入口传入的配置优先，避免扫描片段覆盖实际实验设置。
for _setting in ['TARGET_SOLUTIONS', 'MAX_EXTRA_POINTS', 'TIME_LIMIT', 'REL_GAP']:
    if _setting in globals().get('PARAMS', {}):
        globals()[_setting] = PARAMS[_setting]
COST_TOL = 1e-4
UTILITY_TOL = 1e-4
OUTPUT_PREFIX = 'pareto_compact'
model.Params.OutputFlag = 0
model.Params.NonConvex = 0
model.Params.MIPGap = REL_GAP
model.Params.MIPGapAbs = 0.01
model.Params.TimeLimit = TIME_LIMIT
model.update()
previous = model.getConstrByName('Compact_Cost_Limit')
if previous is not None:
    model.remove(previous)
model.update()
pareto_results, efficiency_records = [], []
start_scan = time.perf_counter()
snapshot_keys = ('n', 'f', 'y', 'P', 'W', 'V')

def nondominated(results):
    # 成本参考端点没有拟合惩罚，只定位预算下界；不与统一服务目标的方案混作展示前沿。
    results = [r for r in results if r['source'] != '成本参考端点']
    grouped = []
    for r in sorted(results, key=lambda r: (r['cost'], -r['utility'])):
        if grouped and abs(r['cost'] - grouped[-1]['cost']) <= COST_TOL:
            if r['utility'] > grouped[-1]['utility']:
                grouped[-1] = r
        else:
            grouped.append(r)
    front, best = [], -float('inf')
    for r in grouped:
        if r['utility'] > best + UTILITY_TOL:
            front.append(r)
            best = r['utility']
    return front

def scalar(r):
    return {key: value for key, value in r.items() if not key.endswith('_dict')}

def solve(label, objective, sense, budget=None):
    model.setObjective(objective, sense)
    warm_start = globals().get('PARETO_WARM_START')
    if warm_start is not None:
        warm_start(label, budget)
    model.optimize()
    record = dict(step=label, status=int(model.Status), single_time=model.Runtime,
                  cum_time=time.perf_counter()-start_scan)
    result = None
    if model.SolCount:
        actual = float(obj_utility.getValue())
        reformed = float(obj_utility_convex.getValue())
        result = dict(plan_id=len(pareto_results)+1, source=label,
                      epsilon=float(budget) if budget is not None else float(obj_cost.getValue()),
                      cost=float(obj_cost.getValue()), utility=actual,
                      fit_penalty=float(obj_fit_penalty.getValue()),
                      cap_penalty=float(obj_cap_penalty.getValue()),
                      status=int(model.Status), mip_gap=float(model.MIPGap),
                      objective=float(model.ObjVal), objective_bound=float(model.ObjBound),
                      utility_reformulation=reformed, utility_residual=actual-reformed)
        for name in snapshot_keys:
            variables = globals()[name]
            result[name+'_dict'] = {key: (int(round(v.X)) if name == 'n' else float(v.X))
                                    for key, v in variables.items()}
        pareto_results.append(result)
        record.update(scalar(result))
        checkpoint = globals().get('PARETO_CHECKPOINT')
        if checkpoint is not None:
            checkpoint(result, record)
        print(f"{label}: 成本={result['cost']:,.2f}, 效用={actual:,.5f}, "
              f"Gap={model.MIPGap:.3%}, 状态={model.Status}, {model.Runtime:.2f}s", flush=True)
    else:
        print(f'{label}: 无可行解，状态={model.Status}', flush=True)
    efficiency_records.append(record)
    pd.DataFrame([scalar(r) for r in pareto_results]).to_csv(
        f'{OUTPUT_PREFIX}_candidates.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(efficiency_records).to_csv(
        f'{OUTPUT_PREFIX}_efficiency.csv', index=False, encoding='utf-8-sig')
    return result

low = solve('成本参考端点', obj_cost + PENALTY_CAP*obj_cap_penalty
            - 1e-4*W_UTILITY*obj_utility_convex, GRB.MINIMIZE)
score = (W_UTILITY*obj_utility_convex - W_FIT*obj_fit_penalty
         - PENALTY_CAP*obj_cap_penalty - 1e-5*obj_cost)
high = solve('服务参考端点', score, GRB.MAXIMIZE)
if low is None or high is None:
    raise RuntimeError('端点未找到可行解，请增加 TIME_LIMIT。')
# 容量罚分会使“成本参考端点”增加发车数，不能把它当作最小可搜索成本。
# 每个模型独立从自己的频次边界生成完整成本区间。
lower = sum(2*n[l].LB*line_attrs[l].get('cost', 0) for l in n)
upper = sum(2*n[l].UB*line_attrs[l].get('cost', 0) for l in n)
budget_limit = model.addConstr(obj_cost <= upper+COST_TOL, name='Compact_Cost_Limit')
model.update()
attempted = []
def budget_solve(value, label):
    attempted.append(float(value))
    budget_limit.RHS = float(value)+COST_TOL
    # 正开行成本下，最低成本预算等价于所有n取下限；显式收紧可改善数值稳定性。
    tighten_minimum = abs(float(value)-lower) <= COST_TOL and all(
        line_attrs[l].get('cost', 0) > 0 for l in n)
    previous_upper = {l: n[l].UB for l in n} if tighten_minimum else {}
    if tighten_minimum:
        for l in n:
            n[l].UB = n[l].LB
        model.update()
    try:
        return solve(label, score, GRB.MAXIMIZE, float(value))
    finally:
        for l, bound in previous_upper.items():
            n[l].UB = bound
        if previous_upper:
            model.update()

# 六档预算含两端；服务端点仅在预算不同的情况下重算。
budget_grid = globals().get('PARETO_BUDGETS', np.linspace(lower, upper, TARGET_SOLUTIONS))
for idx, budget in enumerate(budget_grid, 1):
    if (abs(budget-high['cost']) <= COST_TOL
            and high['status'] == 2 and high['mip_gap'] <= REL_GAP):
        attempted.append(float(budget))
        continue
    budget_solve(budget, f'预算{idx:02d}')

# 仅当前沿数量不足时补点，而非进行固定的密集扫描。
for idx in range(MAX_EXTRA_POINTS):
    front = nondominated(pareto_results)
    if len(front) >= TARGET_SOLUTIONS:
        break
    intervals = []
    for left, right in zip(sorted(set(attempted)), sorted(set(attempted))[1:]):
        middle = (left+right)/2
        if right-left > 2*COST_TOL:
            intervals.append((right-left, middle))
    if not intervals:
        break
    budget_solve(max(intervals)[1], f'补点{idx+1:02d}')

all_front_results = nondominated(pareto_results)
# 若端点或补点产生多余候选，用归一化弧长选展示点，保留两端。
def representative(front, count):
    if len(front) <= count:
        return list(front)
    xy = np.array([[r['cost'], r['utility']] for r in front])
    xy = (xy-xy.min(axis=0))/np.maximum(np.ptp(xy, axis=0), 1e-12)
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    selected = {0, len(front)-1}
    for target in np.linspace(0, distance[-1], count)[1:-1]:
        candidates = [i for i in range(1, len(front)-1) if i not in selected]
        selected.add(min(candidates, key=lambda i: abs(distance[i]-target)))
    return [front[i] for i in sorted(selected)]

unique_results = representative(all_front_results, TARGET_SOLUTIONS)
for idx, r in enumerate(unique_results, 1):
    r['plan_id'] = idx
pd.DataFrame([scalar(r) for r in all_front_results]).to_csv(
    f'{OUTPUT_PREFIX}_all_front.csv', index=False, encoding='utf-8-sig')
pd.DataFrame([scalar(r) for r in unique_results]).to_csv(
    f'{OUTPUT_PREFIX}_front.csv', index=False, encoding='utf-8-sig')
print(f'完成：{len(all_front_results)} 个候选非支配方案，展示 {len(unique_results)} 个，'
      f'总耗时 {time.perf_counter()-start_scan:.2f}s。')
print('非支配判断针对已搜索候选；目标继续保留原有拟合与容量罚分。')
