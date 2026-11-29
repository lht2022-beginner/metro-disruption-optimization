"""用途：协同和仅诱导模型的凸MIQCP重构片段，由comparison_workflow在模型命名空间内exec。
目标为不含推荐奖励的负实际成本；保留原乘客选择约束。
不是独立脚本，不用于新版严格行为T。
"""
import math
from collections import Counter

model.update()
if model.getVarByName('cu_crowd[0]') is not None:
    raise RuntimeError('重构单元请仅运行一次；需要重跑时从建模单元开始。')
if THETA <= 0 or BETA < 0:
    raise ValueError('凸重构要求 THETA > 0、BETA >= 0。')

# 发车数二进制展开，所有 n*x 乘积均通过有界连续变量与二元变量精确线性化。
bits = {}
lower_n = {}
for l in n:
    lower_n[l] = math.ceil(n[l].LB)
    width = math.floor(n[l].UB) - lower_n[l]
    bits[l] = [(2**k, model.addVar(vtype=GRB.BINARY, name=f'cu_bit_{l}_{k}'))
               for k in range(width.bit_length())]
    model.addConstr(n[l] == lower_n[l] + gp.quicksum(w*b for w, b in bits[l]),
                    name=f'cu_n_{l}')

def integer_times_flow(l, x, upper, label):
    result = lower_n[l] * x
    for k, (weight, bit) in enumerate(bits[l]):
        product = model.addVar(lb=0, ub=upper, name=f'cu_product_{label}_{k}')
        model.addConstr(product <= x)
        model.addConstr(product <= upper * bit)
        model.addConstr(product >= x - upper * (1 - bit))
        result += weight * product
    return result

travel = gp.quicksum(d['Z_q'] * d['T'] * P[key] for key, d in path_details.items())
waiting = gp.LinExpr()
for l in n:
    counts = {key: Counter(d['lines'])[l] for key, d in path_details.items()}
    counts = {key: count for key, count in counts.items() if count}
    upper = sum(path_details[key]['Z_q'] * count for key, count in counts.items())
    flow = model.addVar(lb=0, ub=upper, name=f'cu_wait_flow_{l}')
    model.addConstr(flow == gp.quicksum(path_details[key]['Z_q'] * count * P[key]
                                       for key, count in counts.items()))
    nf = integer_times_flow(l, flow, upper, f'wait_{l}')
    n0 = line_attrs[l]['N']
    waiting += (3600.0/n0)*flow - (1800.0/n0**2)*nf

crowd_terms = {}
for j, edge in enumerate(target_edges):
    info = arc_attrs[edge]
    l = int(info['line'])
    n0, capacity = line_attrs[l]['N'], line_attrs[l]['C']
    if n0 <= 0 or capacity <= 0:
        raise ValueError('线路基准发车数与容量必须为正。')
    upper = min(f[edge].UB, sum(z for _, _, z in edge_to_path_usage[edge]))
    f[edge].UB = upper
    nf = integer_times_flow(l, f[edge], upper, f'edge_{edge}')
    a = BETA / (n0 * capacity)
    b = -BETA * info['base_flow'] / (n0**2 * capacity)
    crowd = model.addVar(lb=0, name=f'cu_crowd[{j}]')
    model.addQConstr(crowd >= a*f[edge]*f[edge]
                     + (a*info['p_origin'] - b*n0)*f[edge] + b*nf,
                     name=f'cu_crowd_epigraph_{edge}')
    crowd_terms[edge] = crowd

obj_utility_convex = -THETA * (travel + waiting
                                + gp.quicksum(crowd_terms.values()))
# 与obj_utility对应：两者均为不含推荐奖励的负实际成本。
# 含奖励V及其概率拟合约束不变；y仅通过选择机制影响目标。
model.setObjective(obj_utility_convex, GRB.MAXIMIZE)
model.Params.NonConvex = 0
model.update()
print(f'已构建凸 MIQCP：{len(target_edges)} 个凸二次约束，替代 {len(Y_indices)} 个 P×V 目标乘积。')
