"""独立R2扩展：同参数、同分布式基准，只将各线频次固定为输入N。
复用C建模和公共单次诱导求解逻辑，不修改C/T/R1/L主求解文件，不重算它们。
R2是比较标签；独立单次求解内部plan_id仍为1，避免改变公共快照格式。
"""
from pathlib import Path
from datetime import datetime
import contextlib
import hashlib
import inspect
import json
import os
import shutil
import pandas as pd

import comparison_workflow as workflow
from analysis_tools import induction_extensions as ext
from analysis_tools.runtime_support import Tee

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT/'comparison_results/routing_baseline_index.json'


def comparison_directory(run=None):
    if run is None:
        run = ROOT/json.loads(ext.EXTENSION_INDEX.read_text(encoding='utf-8'))['comparison_run']
    return Path(run).resolve()


def fixed_baseline_solver_source():
    """仅在内存适配公共函数；保持固定频次的一次求解，不走预算扫描。
    对源码锚点计数，公共结构变化时明确停止，避免悄悄固定错频次。
    """
    source = inspect.getsource(workflow.solve_scope)
    replacements = [
        ("if scenario == 'routing_only':", "if scenario in ('routing_only', 'routing_baseline'): ", 2),
        ("if scenario != 'routing_only':", "if scenario not in ('routing_only', 'routing_baseline'): ", 1),
        ("ns['line_attrs'][line]['N_max']", "ns['line_attrs'][line]['N' if scenario == 'routing_baseline' else 'N_max']", 1),
        ('固定各线频次上限的仅诱导方案', '固定各线基准频次N的仅诱导R2方案', 1),
    ]
    for old, new, count in replacements:
        if source.count(old) != count:
            raise RuntimeError(f'公共求解结构已变化，R2适配需检查：{old}')
        source = source.replace(old, new)
    return source


def load_r2(comparison_run=None, r2_run=None):
    """只读定位R2并核对配置/全部输入哈希；绘图不会隐式求解。"""
    comparison_run = comparison_directory(comparison_run)
    if r2_run is None:
        if not INDEX.exists():
            raise FileNotFoundError('尚无R2结果，请先运行仅诱导_基准运能R2.ipynb')
        r2_run = ROOT/json.loads(INDEX.read_text(encoding='utf-8'))['r2_run']
    r2_run = Path(r2_run).resolve()
    manifest = json.loads((r2_run/'experiment.json').read_text(encoding='utf-8'))
    config = json.loads((comparison_run/'experiment.json').read_text(encoding='utf-8'))['config']
    if manifest['config'] != config:
        raise ValueError('R2与选定C/T/R1实验参数不同，请选择配套R2目录')
    for name, digest in manifest['input_sha256'].items():
        if ext.sha(comparison_run/'inputs'/name) != digest or ext.sha(r2_run/'inputs'/name) != digest:
            raise ValueError(f'R2与选定实验输入不一致或已修改：{name}')
    if not (r2_run/'completion.json').exists() or not json.loads(
            (r2_run/'completion.json').read_text(encoding='utf-8')).get('completed'):
        raise ValueError('R2实验尚未成功完成')
    plans = workflow.load_front(r2_run, 'routing_baseline')
    if len(plans) != 1:
        raise ValueError('R2必须有且仅有一个固定频次方案')
    parameters = json.loads((r2_run/'routing_baseline/parameters.json').read_text(encoding='utf-8'))
    for key in parameters.keys() & config.keys():
        if parameters[key] != config[key]:
            raise ValueError(f'R2实际求解参数与实验配置不同：{key}')
    lines = pd.read_csv(r2_run/'inputs/Line_info.csv').set_index('Line')
    if set(plans[0]['n_dict']) != set(lines.index) or any(
            plans[0]['n_dict'][l] != lines.loc[l, 'N'] for l in lines.index):
        raise ValueError('R2保存的频次不是基准N')
    return r2_run, plans[0]


def run_baseline_induction(comparison_run=None, force_new=False):
    comparison_run = comparison_directory(comparison_run)
    config = ext.read_config()
    saved = json.loads((comparison_run/'experiment.json').read_text(encoding='utf-8'))
    if saved['config'] != config:
        raise ValueError('主入口PARAMS与选定C/T/R1实验不同，请先核对配置')
    for scenario in ['coordinated', 'train_only', 'routing_only']:
        if not workflow.load_front(comparison_run, scenario):
            raise ValueError(f'选定实验缺少{scenario}，请先完成原C/T/R1；本入口只求R2')
    checks = ext.baseline_check(comparison_run/'inputs', config)
    solver_source = fixed_baseline_solver_source()
    tracked = ['analysis_tools/baseline_induction.py', 'analysis_tools/induction_extensions.py',
        'analysis_tools/strategy_runner.py', 'analysis_tools/runtime_support.py',
        'comparison_workflow.py', 'pareto_convex_reformulation.py', 'pareto_scan_compact.py',
        '协同优化.ipynb', '方案求解与前沿对比.ipynb']
    signature = dict(config=config,
        input_sha256={n: ext.sha(comparison_run/'inputs'/n) for n in workflow.INPUTS},
        source_sha256={n: ext.sha(ROOT/n) for n in tracked}, fixed_frequency='input N',
        utility_definition=workflow.UTILITY_DEFINITION)
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    parent = ROOT/'comparison_results/routing_baseline_runs'
    parent.mkdir(exist_ok=True)
    run = None
    if not force_new:
        for previous in sorted(parent.glob('trial_*'), reverse=True):
            if (previous/'completion.json').exists():
                done = json.loads((previous/'completion.json').read_text(encoding='utf-8'))
                if done.get('completed') and done.get('fingerprint') == fingerprint:
                    run = previous
                    print('复用R2：', run)
                    break
    if run is None:
        run = parent/('trial_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        (run/'source').mkdir(parents=True)
        (run/'inputs').mkdir()
        for name in workflow.INPUTS:
            shutil.copy2(comparison_run/'inputs'/name, run/'inputs'/name)
        for name in tracked:
            dest = run/'source'/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/name, dest)
        notebook = ROOT/'仅诱导_基准运能R2.ipynb'
        if notebook.exists():
            shutil.copy2(notebook, run/'source'/notebook.name)
        # 使用共享C模型，不经过旧routing_only的N_max固定段。
        model_source = ext.build_model(config, run/'inputs', 'localized')
        model_source += '\nfor l in n:\n    n[l].LB = n[l].UB = line_attrs[l]["N"]\nmodel.update()\n'
        (run/'source/r2_executed_model.py.txt').write_text(model_source, encoding='utf-8')
        (run/'source/r2_executed_solver.py.txt').write_text(solver_source, encoding='utf-8')
        workflow.write_json(run/'experiment.json', dict(signature, fingerprint=fingerprint,
            comparison_run=str(comparison_run), baseline_checks=checks,
            comparison_label='R2', internal_plan_id=1,
            note='原定员C及基准N不修改；推荐奖励只影响选择，实际效用目标剔除奖励'))
        ns = {}
        old_cwd = Path.cwd()
        try:
            os.chdir(ROOT)
            with (run/'run.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(Tee(log)):
                exec(compile(model_source, 'r2_model', 'exec'), ns)
                solver_globals = dict(vars(workflow))
                exec(compile(solver_source, 'r2_solver_adapter', 'exec'), solver_globals)
                plans = solver_globals['solve_scope'](ns, 'routing_baseline', run)
                if any(p['n_dict'][l] != ns['line_attrs'][l]['N'] for p in plans for l in ns['n']):
                    raise RuntimeError('R2频次未固定为基准N')
                workflow.write_json(run/'completion.json', dict(completed=True, fingerprint=fingerprint,
                    comparison_label='R2', fixed_frequency='N', status=plans[0]['status'], gap=plans[0]['mip_gap']))
        except Exception as error:
            workflow.write_json(run/'failure.json', dict(error=repr(error), intermediate_data_preserved=True))
            raise
        finally:
            if 'model' in ns:
                ns['model'].dispose()
            os.chdir(old_cwd)
    workflow.write_json(INDEX, dict(comparison_run=str(comparison_run),
        r2_run=str(run.relative_to(ROOT)), comparison_label='R2', frequency='N'))
    print('R2目录：', run)
    return run
