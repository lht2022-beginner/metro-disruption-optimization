"""用途：最终仅列车调整方法；外层只搜索整数频次，内层求无奖励精确Logit固定点。
P不作为系统目标的自由决策变量，不使用W_FIT软拟合罚分。
默认有限邻域搜索，输出已搜索候选前沿；只有完整枚举才可声明全局枚举保证。
保存所有频次评价CSV/NPZ和候选方案完整CSV/JSON；不生成Gurobi.sol。
"""
from pathlib import Path
from datetime import datetime
import ast
import csv
import hashlib
import itertools
import json
import shutil
import time

import numpy as np
import pandas as pd
from scipy.optimize import root, least_squares

import comparison_workflow as workflow

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEARCH = dict(MODE='adaptive', MAX_EVALUATIONS=1200, MAX_SECONDS=180.,
                      MAX_PASSES=12, FLOW_TOLERANCE=1e-5, PROBABILITY_TOLERANCE=1e-9)
METHOD = 'outer_train_search_inner_exact_logit_fixed_point'


class BehaviorModel:
    def __init__(self, inputs, parameters, search):
        self.parameters, self.search = parameters, search
        self.paths = pd.read_csv(Path(inputs)/'multi_path_allocation_results.csv')
        self.arcs = pd.read_csv(Path(inputs)/'arcs_with_final_flow.csv')
        self.lines = pd.read_csv(Path(inputs)/'Line_info.csv').set_index('Line')
        # 保留原OD出现顺序；每个OD路径排列连续，便于稳定的向量化softmax。
        groups = list(self.paths.groupby(['origin','destination'], sort=False))
        self.paths = self.paths.loc[np.concatenate([g.index for _,g in groups])].reset_index(drop=True)
        sizes = np.array([len(g) for _,g in groups])
        self.starts = np.r_[0, np.cumsum(sizes)[:-1]]
        self.q = np.repeat(np.arange(len(groups)), sizes)
        self.demand = self.paths.original_flow.to_numpy(float)[self.starts]
        self.z = self.paths.original_flow.to_numpy(float)
        if (self.demand<=0).any() or not np.isfinite(self.demand).all():
            raise ValueError('行为分配要求OD需求为正且有限')
        for start,size in zip(self.starts,sizes):
            if not np.allclose(self.z[start:start+size],self.z[start]):
                raise ValueError('同一OD的路径需求不一致')
        self.total_demand = float(self.demand.sum())
        self.line_ids = list(self.lines.index)
        self.line_position = {int(l):i for i,l in enumerate(self.line_ids)}
        self.n0 = self.lines.N.to_numpy(float)
        self.lower = self.lines.N_min.to_numpy(int)
        self.upper = self.lines.N_max.to_numpy(int)
        self.cost_per_frequency = 2*self.lines.cost.to_numpy(float)
        self.C = (self.lines.C.to_numpy(float)*parameters['PEAK_CAPACITY_FACTOR']).astype(int)
        if (self.C<=0).any() or (self.n0<=0).any() or (self.lower>self.upper).any():
            raise ValueError('N、模型定员及频次边界无效')
        self.rail = self.arcs.line.astype(str).str.fullmatch(r'\d+').to_numpy()
        self.edges = self.arcs.loc[self.rail].copy().reset_index(drop=True)
        self.edge_position = {int(e):i for i,e in enumerate(self.edges['index'])}
        self.edge_line = np.array([self.line_position[int(l)] for l in self.edges.line])
        self.A = np.zeros((len(self.edges),len(self.paths)))
        self.L = np.zeros((len(self.lines),len(self.paths)))
        self.keys = []
        for j,p in enumerate(self.paths.itertuples(index=False)):
            self.keys.append((int(self.q[j]),int(p.path_index)))
            for e in ast.literal_eval(str(p.edge_indices)):
                if int(e) in self.edge_position:
                    self.A[self.edge_position[int(e)],j] += 1
            for line in str(p.lines_used).split(';'):
                if line and line.lower()!='nan':
                    self.L[self.line_position[int(line)],j] += 1
        self.T = self.paths.base_length.to_numpy(float)
        self.P0 = self.paths.probability.to_numpy(float)
        self.V0 = self.paths.base_utility.to_numpy(float)
        self.background = self.edges.p_origin.to_numpy(float)
        self.base_flow = self.edges.base_flow.to_numpy(float)
        beta = parameters['BETA']
        n0 = self.n0[self.edge_line]
        c = self.C[self.edge_line]
        self.a = beta/(n0*c)
        self.b = -beta*self.base_flow/(n0*n0*c)
        self.last_flow = self.A@(self.z*self.P0)

    def response(self, n):
        """给定n，只求乘客行为固定点；保持优化模型在任意n下的线性化成本。"""
        n = np.asarray(n,dtype=int)
        waiting_line = 3600/self.n0-1800*n/self.n0**2
        if waiting_line.min() < -1e-9:
            raise ValueError('该n使原模型候车线性近似为负；需收紧频次范围或修订两端模型')
        waiting = self.L.T@waiting_line
        offset = self.b*(n[self.edge_line]-self.n0[self.edge_line])
        theta = self.parameters['THETA']
        def compute(flow):
            raw = self.a*(flow+self.background)+offset
            h = np.maximum(raw,0.)
            utility = -theta*(self.T+waiting+self.A.T@h)
            exponential = np.exp(utility-np.maximum.reduceat(utility,self.starts)[self.q])
            p = exponential/np.add.reduceat(exponential,self.starts)[self.q]
            return p,utility,h,raw
        scale = max(self.total_demand,1.)
        def residual(x):
            p,_,_,_ = compute(x*scale)
            return x-self.A@(self.z*p)/scale
        def jacobian(x):
            p,_,_,raw = compute(x*scale)
            od_mean = np.add.reduceat(self.A*p,self.starts,axis=1)
            covariance = (self.A*(self.z*p))@self.A.T-(od_mean*self.demand)@od_mean.T
            slope = self.a*(raw>0)
            return np.eye(len(self.edges))+theta*covariance*slope[np.newaxis,:]
        result = root(residual,self.last_flow/scale,jac=jacobian,method='hybr',
                      options=dict(xtol=1e-10,maxfev=150))
        if abs(residual(result.x)).max()*scale>self.search['FLOW_TOLERANCE']:
            result = least_squares(residual,np.maximum(result.x,0),jac=jacobian,bounds=(0,np.inf),
                                   ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=200)
        p,_,_,_ = compute(result.x*scale)
        flow = self.A@(self.z*p)
        check,utility,h,_ = compute(flow)
        prob_error = float(abs(p-check).max())
        flow_error = float(abs(flow-self.A@(self.z*check)).max())
        if prob_error>self.search['PROBABILITY_TOLERANCE'] or flow_error>self.search['FLOW_TOLERANCE']:
            raise RuntimeError(f'内层未收敛，n={n.tolist()}，概率误差{prob_error:g}，客流误差{flow_error:g}')
        self.last_flow = flow
        total_flow = flow+self.background
        capacity = n[self.edge_line]*self.C[self.edge_line]
        sigma = np.maximum(total_flow-capacity,0.)
        physical = float(np.dot(self.z*p,-utility/theta))
        cost = float(np.dot(n,self.cost_per_frequency))
        score = -self.parameters['W_UTILITY']*theta*physical-self.parameters['PENALTY_CAP']*sigma.sum()-1e-5*cost
        # 原泰勒值只作诊断，不用于约束P，也不进入搜索目标。
        delta = utility-self.V0
        average = np.add.reduceat(self.P0*delta,self.starts)
        taylor = self.P0+self.P0*(delta-average[self.q])
        return dict(n=n,P=p,V=utility,W=waiting,h=h,f=flow,total_flow=total_flow,sigma=sigma,
                    taylor=taylor,physical=physical,cost=cost,score=float(score),
                    probability_error=prob_error,flow_error=flow_error)


def normalize(parameters, search):
    p = {key:float(parameters[key]) for key in
         ['BETA','THETA','W_UTILITY','PENALTY_CAP','PEAK_CAPACITY_FACTOR']}
    p['TARGET_SOLUTIONS'] = int(parameters.get('TARGET_SOLUTIONS',6))
    if not np.isfinite(list(p.values())).all() or p['BETA']<0 or p['PENALTY_CAP']<0:
        raise ValueError('参数须有限，BETA和容量罚分非负')
    if min(p[k] for k in ['THETA','W_UTILITY','PEAK_CAPACITY_FACTOR'])<=0 or p['TARGET_SOLUTIONS']<2:
        raise ValueError('THETA、效用权重、容量系数须为正，展示点数至少2')
    s = dict(DEFAULT_SEARCH,**(search or {}))
    if s['MODE'] not in ['adaptive','exhaustive'] or s['MAX_EVALUATIONS']<2 or s['MAX_SECONDS']<=0:
        raise ValueError('搜索模式、评价次数或时限无效')
    return p,s


def search_into(run, parameters, budgets=None, search_settings=None, input_directory=None):
    run = Path(run).resolve()
    p,s = normalize(parameters,search_settings)
    inputs = Path(input_directory) if input_directory else run/'inputs'
    folder = run/'train_only'
    if (folder/'front_plans.json').exists():
        existing = json.loads((folder/'parameters.json').read_text(encoding='utf-8'))
        if existing.get('method')!=METHOD:
            raise RuntimeError('目录已有旧全局分配T，不能覆盖；请新建实验')
        return workflow.load_front(run,'train_only')
    (folder/'evaluations').mkdir(parents=True,exist_ok=True)
    model = BehaviorModel(inputs,p,s)
    minimum = float(model.cost_per_frequency@model.lower)
    maximum = float(model.cost_per_frequency@model.upper)
    grid = np.linspace(minimum,maximum,p['TARGET_SOLUTIONS']) if budgets is None else np.array(budgets,float)
    if len(grid)<2 or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0):
        raise ValueError('预算须是至少两档、严格递增的有限数')
    workflow.write_json(folder/'budget_grid.json',grid.tolist())
    workflow.write_json(folder/'parameters.json',dict(p,ALPHA=0.,W_FIT=0.,
        utility_definition=workflow.UTILITY_DEFINITION,method=METHOD,
        probability_model='exact_logit_fixed_point',search_settings=s,
        outer_global_optimality_guaranteed=False,fit_penalty_used=False))
    cache,records = {},[]
    started = time.perf_counter()
    csvfile = (folder/'evaluation_history.csv').open('w',encoding='utf-8-sig',newline='')
    writer = None
    def evaluate(n):
        nonlocal writer
        key = tuple(int(x) for x in n)
        if key in cache:
            return cache[key]
        value = model.response(key)
        index = len(cache)+1
        storage = folder/'evaluations'/f'evaluation_{index:06d}.npz'
        np.savez_compressed(storage,**{k:value[k] for k in
                            ['n','P','V','W','h','f','total_flow','sigma','taylor']})
        record = dict(evaluation_id=index,n=json.dumps(key),cost=value['cost'],
                      actual_total_cost=value['physical'],mean_actual_cost=value['physical']/model.total_demand,
                      score=value['score'],capacity_slack=float(value['sigma'].sum()),
                      probability_error=value['probability_error'],flow_error=value['flow_error'],
                      elapsed_seconds=time.perf_counter()-started,arrays=str(storage.relative_to(run)))
        if writer is None:
            writer=csv.DictWriter(csvfile,fieldnames=list(record));writer.writeheader()
        writer.writerow(record);csvfile.flush()
        records.append(record);cache[key]=record
        return record
    def room():
        return len(cache)<s['MAX_EVALUATIONS'] and time.perf_counter()-started<s['MAX_SECONDS']
    try:
        # 独立的边界起点确保两端均得到行为评价。
        evaluate(model.lower);evaluate(model.upper)
        budget_best=[]
        if s['MODE']=='exhaustive':
            for n in itertools.product(*(range(a,b+1) for a,b in zip(model.lower,model.upper))):
                if not room():break
                evaluate(n)
        else:
            previous=model.lower.copy()
            quota=max(1,(s['MAX_EVALUATIONS']-2)//len(grid))
            for budget_index,budget in enumerate(grid):
                before=len(cache)
                fraction=np.clip((budget-minimum)/max(maximum-minimum,1e-12),0,1)
                balanced=np.floor(model.lower+fraction*(model.upper-model.lower)).astype(int)
                seeds=[previous,balanced,model.lower]
                if maximum<=budget+1e-4:seeds.insert(0,model.upper)
                for seed in seeds:
                    if model.cost_per_frequency@seed>budget+1e-4:continue
                    current=np.array(seed,int)
                    for _ in range(int(s['MAX_PASSES'])):
                        incumbent=evaluate(current)
                        best,best_n=incumbent,current
                        moves=[]
                        for i in range(len(current)):
                            for sign in [-1,1]:
                                q=current.copy();q[i]+=sign;moves.append(q)
                        # 交换频次能在接近预算上限时重新配置运力，而非只单向加车。
                        for i in range(len(current)):
                            for j in range(len(current)):
                                if i!=j:
                                    q=current.copy();q[i]+=1;q[j]-=1;moves.append(q)
                        for q in moves:
                            if np.any(q<model.lower) or np.any(q>model.upper):continue
                            if model.cost_per_frequency@q>budget+1e-4:continue
                            if tuple(q) not in cache and (not room() or len(cache)-before>=quota):break
                            candidate=evaluate(q)
                            if candidate['score']>best['score']+1e-6:
                                best,best_n=candidate,q
                        if np.array_equal(current,best_n):break
                        current=best_n
                    if not room() or len(cache)-before>=quota:break
                eligible=[x for x in records if x['cost']<=budget+1e-4]
                if eligible:
                    chosen=max(eligible,key=lambda x:x['score'])
                    previous=np.array(json.loads(chosen['n']),int)
                    budget_best.append(dict(budget=float(budget),evaluation_id=chosen['evaluation_id'],
                                            actual_cost=chosen['cost'],score=chosen['score']))
                print(f'外层预算{budget_index+1:02d}={budget:,.2f}，累计评价{len(cache)}组频次，'
                      f'用时{time.perf_counter()-started:.1f}s',flush=True)
            workflow.write_json(folder/'budget_best.json',budget_best)
    finally:
        csvfile.close()
    # 物理成本/开行成本的候选非劣集，不将加权罚分当作前沿纵轴。
    front=[];best_physical=float('inf')
    for record in sorted(records,key=lambda x:(x['cost'],x['actual_total_cost'])):
        if record['actual_total_cost']<best_physical-1e-3:
            front.append(record);best_physical=record['actual_total_cost']
    # 从全部行为评价的非劣集保存完整快照；所有邻域评价另存NPZ及CSV。
    candidate_plans=[]
    for i,record in enumerate(front,1):
        data=dict(np.load(run/record['arrays']))
        point=folder/f'candidate_{i:03d}';point.mkdir(exist_ok=True)
        plan=export_point(model,p,record,data,run,point,i)
        candidate_plans.append(plan)
    if not candidate_plans:
        raise RuntimeError('未获得任何行为可行的频次方案')
    # 沿归一化弧长选六个展示点。
    selected=list(candidate_plans)
    if len(selected)>p['TARGET_SOLUTIONS']:
        xy=np.array([[x['cost'],-x['utility']] for x in selected])
        xy=(xy-xy.min(axis=0))/np.maximum(np.ptp(xy,axis=0),1e-12)
        distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        indices={0,len(selected)-1}
        for t in np.linspace(0,distance[-1],p['TARGET_SOLUTIONS'])[1:-1]:
            choices=[j for j in range(1,len(selected)-1) if j not in indices]
            indices.add(min(choices,key=lambda j:abs(distance[j]-t)))
        selected=[selected[j] for j in sorted(indices)]
    for i,item in enumerate(selected,1):item['plan_id']=i
    workflow.write_json(folder/'all_candidates.json',[workflow.encode_plan(x) for x in candidate_plans])
    workflow.write_json(folder/'front_plans.json',[workflow.encode_plan(x) for x in selected])
    pd.DataFrame([workflow.scalar(x) for x in selected]).to_csv(folder/'front.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(records).to_csv(folder/'all_evaluations.csv',index=False,encoding='utf-8-sig')
    combinations=int(np.prod(model.upper-model.lower+1))
    complete_enumeration=s['MODE']=='exhaustive' and len(cache)==combinations
    metadata=json.loads((folder/'parameters.json').read_text(encoding='utf-8'))
    metadata['outer_global_optimality_guaranteed']=complete_enumeration
    workflow.write_json(folder/'parameters.json',metadata)
    if complete_enumeration:
        for item in candidate_plans:
            info_path=run/item['snapshot_directory']/'solver_info.json'
            info=json.loads(info_path.read_text(encoding='utf-8'))
            info['outer_optimality_not_certified']=False
            info['all_frequency_combinations_enumerated']=True
            workflow.write_json(info_path,info)
    summary=dict(method=METHOD,evaluated_frequencies=len(cache),total_frequency_combinations=combinations,
                 exhaustive_complete=complete_enumeration,outer_global_optimality_guaranteed=complete_enumeration,
                 candidate_nondominated_count=len(front),display_count=len(selected),
                 max_probability_error=max(x['probability_error'] for x in records),
                 max_flow_error=max(x['flow_error'] for x in records),
                 elapsed_seconds=time.perf_counter()-started,capacity_penalty_used=True,probability_fit_penalty_used=False)
    workflow.write_json(folder/'search_summary.json',summary)
    print('仅调整行为分配完成：',summary,flush=True)
    return selected


def export_point(model,p,record,data,run,point,index):
    n=data['n'].astype(int);prob=data['P'];flow=data['f'];total=data['total_flow'];sigma=data['sigma']
    deviation=abs(prob-data['taylor'])
    plan=dict(plan_id=index,candidate_id=index,evaluation_id=record['evaluation_id'],source='独立行为外层搜索',
              epsilon=record['cost'],cost=record['cost'],utility=-p['THETA']*record['actual_total_cost'],
              choice_utility=-p['THETA']*record['actual_total_cost'],guidance_reward_seconds=0.,
              generalized_cost=record['actual_total_cost'],theta=p['THETA'],scenario='train_only',
              utility_definition=workflow.UTILITY_DEFINITION,method=METHOD,
              status='SEARCHED',mip_gap=None,objective=record['score'],objective_bound=None,
              utility_reformulation=-p['THETA']*record['actual_total_cost'],utility_residual=0.,
              fit_penalty=0.,fit_error_actual=float(deviation.sum()),cap_penalty=float(sigma.sum()),
              probability_fixed_point_error=record['probability_error'],
              flow_fixed_point_error=record['flow_error'],snapshot_directory=str(point.relative_to(run)))
    plan['n_dict']={int(k):int(v) for k,v in zip(model.line_ids,n)}
    plan['y_dict']={}
    for name,column in [('P','P'),('V','V'),('W','W'),('Taylor_Val','taylor')]:
        plan[name+'_dict']={key:float(v) for key,v in zip(model.keys,data[column])}
    plan['deviation_dict']={key:float(v) for key,v in zip(model.keys,deviation)}
    for name,column in [('f','f'),('h','h'),('sigma','sigma')]:
        plan[name+'_dict']={int(k):float(v) for k,v in zip(model.edges['index'],data[column])}
    paths=model.paths.copy();paths['q_id']=model.q
    for name,column in [('P','P'),('V','V'),('W','W'),('Taylor_Val','taylor')]:paths[name]=data[column]
    paths['y']=0.;paths['deviation']=deviation
    paths['generalized_cost']=-paths.V/p['THETA'];paths['choice_generalized_cost']=paths.generalized_cost
    paths['probability_model']='exact_logit_fixed_point'
    paths.to_csv(point/'paths.csv',index=False,encoding='utf-8-sig')
    edges=pd.DataFrame(dict(edge_id=model.edges['index'],line=model.edges.line.astype(int),
        sta1=model.edges.sta1,sta2=model.edges.sta2,induced_flow=flow,background_flow=model.background,
        total_flow=total,n=n[model.edge_line],capacity=n[model.edge_line]*model.C[model.edge_line],
        crowding=data['h'],capacity_slack=sigma))
    edges['load_rate']=edges.total_flow/edges.capacity
    edges.to_csv(point/'edges.csv',index=False,encoding='utf-8-sig')
    original=edges.copy();original['model_capacity']=original.capacity
    original['capacity']=n[model.edge_line]*model.lines.C.to_numpy()[model.edge_line]
    original['load_rate']=original.total_flow/original.capacity
    original.to_csv(point/'edges_original_capacity.csv',index=False,encoding='utf-8-sig')
    table=pd.DataFrame(dict(line=model.line_ids,n=n,n_base=model.n0,n_min=model.lower,n_max=model.upper,
                            capacity_per_train=model.C,line_capacity=n*model.C,
                            operating_cost=n*model.cost_per_frequency))
    table.to_csv(point/'lines.csv',index=False,encoding='utf-8-sig')
    workflow.write_json(point/'solution.json',workflow.encode_plan(plan))
    shutil.copy2(run/record['arrays'],point/'behavior_solution.npz')
    workflow.write_json(point/'solver_info.json',dict(solver='scipy fixed point + discrete outer search',
        gurobi_sol_not_applicable=True,outer_optimality_not_certified=True,
        Taylor_Val_diagnostic_only=True,probability_equation='P=softmax(V), without recommendation'))
    return plan


def run(parameters,search_settings=None,budgets=None,force_new=False):
    p,s=normalize(parameters,search_settings)
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in workflow.INPUTS}
    signature=dict(parameters=p,search=s,budgets=budgets,inputs=hashes,
                   source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),method=METHOD)
    fingerprint=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    parent=ROOT/'comparison_results/behavioral_train';parent.mkdir(exist_ok=True)
    if not force_new:
        for r in sorted(parent.glob('run_*'),reverse=True):
            if (r/'completion.json').exists() and json.loads((r/'completion.json').read_text(encoding='utf-8')).get('fingerprint')==fingerprint:
                print('复用相同配置的独立行为T结果：',r);return r
    target=parent/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    (target/'inputs').mkdir(parents=True);(target/'source').mkdir()
    for name in workflow.INPUTS:shutil.copy2(ROOT/name,target/'inputs'/name)
    shutil.copy2(__file__,target/'source'/Path(__file__).name)
    shutil.copy2(ROOT/'仅调整无诱导.ipynb',target/'source/仅调整无诱导.ipynb')
    workflow.write_json(target/'experiment.json',dict(signature,fingerprint=fingerprint))
    try:
        search_into(target,p,budgets,s)
        workflow.write_json(target/'completion.json',dict(completed=True,fingerprint=fingerprint))
    except Exception as error:
        workflow.write_json(target/'failure.json',dict(error=repr(error),intermediates_preserved=True));raise
    return target


def plot(run,coordinated_run=None):
    """只读取快照画实际成本图；可选协同来源不参与T搜索。"""
    from analysis_tools.strategy_runner import plotting,save
    run=Path(run);rows=[]
    parameters=json.loads((run/'train_only/parameters.json').read_text(encoding='utf-8'))
    for plan in workflow.load_front(run,'train_only'):
        paths=pd.read_csv(run/plan['snapshot_directory']/'paths.csv')
        demand=paths.groupby('q_id').original_flow.first().sum()
        rows.append(dict(scenario='T',plan='T'+str(plan['plan_id']),cost=plan['cost'],
                         mean_actual_cost=-plan['utility']/parameters['THETA']/demand,
                         behavior='exact_logit',status=plan['status']))
    if coordinated_run:
        source=Path(coordinated_run).resolve()
        for name in workflow.INPUTS:
            if (source/'inputs'/name).read_bytes()!=(run/'inputs'/name).read_bytes():
                raise ValueError('协同来源输入不同，停止比较：'+name)
        cp=json.loads((source/'coordinated/parameters.json').read_text(encoding='utf-8'))
        for key in ['BETA','THETA','PEAK_CAPACITY_FACTOR']:
            if cp[key]!=parameters[key]:raise ValueError('协同来源参数不同：'+key)
        for plan in workflow.load_front(source,'coordinated'):
            paths=pd.read_csv(source/plan['snapshot_directory']/'paths.csv')
            demand=paths.groupby('q_id').original_flow.first().sum()
            reward=cp['ALPHA']*float((paths.original_flow*paths.P*paths.y).sum())
            actual=workflow.cost_components(plan,cp['THETA'],reward)['excluding_reward']
            rows.append(dict(scenario='C',plan='C'+str(plan['plan_id']),cost=plan['cost'],
                             mean_actual_cost=actual/demand,behavior='original_soft_Taylor',status=plan['status']))
    table=pd.DataFrame(rows);plt=plotting();fig,ax=plt.subplots(figsize=(9.5,5.6))
    for scope,label,color,marker,style,offset in [
        ('T','仅列车调整（严格Logit）','#50C878','^','--',(7,7)),
        ('C','协同优化（原软拟合）','#4A90E2','o','-',(0,-14))]:
        group=table[table.scenario==scope].sort_values('cost')
        if group.empty:continue
        valid=group if scope=='T' else group[group.status==2]
        ax.plot(valid.cost,valid.mean_actual_cost,style,color='#94a3b8')
        ax.scatter(valid.cost,valid.mean_actual_cost,color=color,marker=marker,
                   edgecolor='#475569',label=label,s=55,zorder=3)
        for row in valid.to_dict('records'):
            ax.annotate(row['plan'],(row['cost'],row['mean_actual_cost']),xytext=offset,
                        textcoords='offset points',fontsize=9)
    ax.set_xlabel('列车总开行成本（元）');ax.set_ylabel('实际人均广义成本（秒/人）')
    ax.spines[['top','right']].set_visible(False);ax.grid(linestyle='--',alpha=.3)
    ax.margins(x=.08,y=.15);ax.legend()
    if coordinated_run:
        ax.text(0,-.2,'T为严格行为均衡；C保留原软拟合，差异包含行为约束差异，尚非纯诱导净效应。',
                transform=ax.transAxes,fontsize=8,color='#64748b')
    stem='仅列车调整_严格行为分配前沿' if not coordinated_run else '严格行为T与原协同C对比'
    image=save(fig,run,stem)
    table.to_csv(run/(stem+'.csv'),index=False,encoding='utf-8-sig')
    return table,image
