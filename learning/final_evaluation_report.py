"""Build Stage 8 tables, statistics and three figures solely from saved predictions."""
from collections import Counter, defaultdict
import os
# NumPy's MKL and PyTorch use different OpenMP runtimes on this Windows host.
# This affects report-only linear algebra; the frozen inference environment is unchanged.
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
if os.name == 'nt':
    import sys
import csv
import math
from pathlib import Path

if os.name == 'nt':
    _dll_dir = Path(sys.prefix) / 'Library' / 'bin'
    _dll_handle = os.add_dll_directory(str(_dll_dir)) if _dll_dir.exists() else None

from dataset.task import Task
from dataset.task_evaluator import evaluate
from evaluate import load_checkpoint
from learning.final_evaluation import OUT, DATA, SPLITS, read, rows, write, sha, verify, ratios

LABELS = {'m2_50':'M2-50', 'm5b_2000':'M5-B D2000', 'm5b_5000':'M5-B D5000',
          'm5b_10000':'M5-B D10000', 'm7_5000':'M7 D5000'}
ORDER = list(LABELS)
COLORS = ['#277da8', '#35966c', '#9063b5', '#e5b52e', '#d65f5f']


def table(headers, data):
    return '\n'.join(['| '+' | '.join(map(str, headers))+' |', '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str, r))+' |' for r in data])


def pct(value):
    return '—' if value is None else f'{100*value:.2f}%'


def csv_write(path, data):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader(); writer.writerows(data)


def wilson(k, n):
    z = 1.959963984540054
    den = 1+z*z/n
    center = (k/n+z*z/(2*n))/den
    half = z*math.sqrt(k/n*(1-k/n)/n+z*z/(4*n*n))/den
    return [center-half, center+half]


def paired(a, b):
    assert [r['sample_id'] for r in a] == [r['sample_id'] for r in b]
    counts = Counter((bool(x['success']), bool(y['success'])) for x,y in zip(a,b))
    gained, lost = counts[False,True], counts[True,False]
    discordant = gained+lost
    p = min(1., 2*sum(math.comb(discordant,k) for k in range(min(gained,lost)+1))/2**discordant) if discordant else 1.
    return dict(samples=len(a), failure_to_success=gained, success_to_failure=lost,
                both_success=counts[True,True], both_failure=counts[False,False], exact_mcnemar_p=p)


def historical():
    registry = [('M2','baseline','baseline_best.pt','train',2000),
                ('M2-A','diagnosis/a','diagnosis_a_best.pt','diagnosis_a',2000),
                ('M2-50','m2_50','m2_50_best.pt','m2_50',2000),
                ('M3-16','m3','m3_best.pt','m3',2000), ('M3-50','m3_50','m3_50_best.pt','m3_50',2000),
                ('M4-A','m4a','m4a_best.pt','m4a',2000), ('M4-B','m4','m4_best.pt','m4',2000),
                ('M5-A','m5a','m5a_best.pt','m5a',2000), ('M5-B D2000','m5b','m5b_best.pt','m5b',2000),
                ('M5-B D5000','m5b_5000','m5b_5000_best.pt','m5b_5000',5000),
                ('M5-B D10000','m5b_10000','m5b_10000_best.pt','m5b_10000',10000),
                ('M6 epoch 0','m6','m6_best.pt','m6',5000)]
    result=[]
    for name, folder, ck, config, n in registry:
        model, _, checkpoint = load_checkpoint('checkpoints/'+ck)
        base = Path('outputs')/folder
        history=list(csv.DictReader((base/'history.csv').open(encoding='utf-8')))
        summary_path=base/'training_summary.json'
        training=read(summary_path).get('baseline', {}) if summary_path.exists() else {}
        if name=='M2-A':
            metric=read('outputs/diagnosis/metrics.json')['a']
            source='outputs/diagnosis/metrics.json'
        else:
            source=(base/'metrics.json').as_posix()
            metric=read(source)
            if name=='M6 epoch 0':
                metric={'splits':{'validation':{'autoregressive':metric['results']['live']['autoregressive']}}}
            elif 'splits' not in metric:
                metric=metric[next(iter(metric))]
        ar=metric['splits']['validation']['autoregressive']
        result.append(dict(model=name, config_path='configs/'+config+'.yaml', config=checkpoint['config'],
                           checkpoint='checkpoints/'+ck, checkpoint_sha256=sha('checkpoints/'+ck), parameters=sum(p.numel() for p in model.parameters()),
                           training_samples=n, epochs=max(int(r['epoch']) for r in history), best_epoch=checkpoint['epoch'],
                           training_wall_seconds=training.get('wall_seconds'),
                           logged_train_seconds=sum(float(r['train_seconds']) for r in history if r.get('train_seconds')),
                           logged_epoch_seconds=sum(float(r['epoch_seconds']) for r in history if r.get('epoch_seconds')),
                           optimizer_steps=training.get('optimizer_steps', training.get('final',{}).get('optimizer_steps')),
                           evaluation_split='historical_validation', evaluation_protocol='historical_full_sequence' if name!='M6 epoch 0' else 'historical_M6_closed_loop',
                           validation_metrics=ar, metric_source=source, training_summary_source=summary_path.as_posix() if summary_path.exists() else None,
                           history_source=(base/'history.csv').as_posix(),
                           note='D10000 full train evaluation missing' if n==10000 else 'Untrained feedback branch; static bypass' if name=='M6 epoch 0' else ''))
    m6=read('outputs/m6/diagnosis/metrics.json')
    for mode, metrics in m6['evaluation']['modes'].items():
        r=dict(result[-1]); r.update(model='M6 epoch 10 '+mode, checkpoint='outputs/m6/baseline_last.pt',
              checkpoint_sha256=sha('outputs/m6/baseline_last.pt'), best_epoch=10,
              evaluation_protocol='closed_loop_first_physical_failure', validation_metrics=metrics,
              metric_source='outputs/m6/diagnosis/metrics.json', note='Saved trained epoch 10; epoch 6 checkpoint absent; epoch 10 is diagnostic, not selected best')
        result.append(r)
    r=dict(next(r for r in result if r['model']=='M5-B D5000'))
    r.update(model='M7 D5000', config_path='configs/m7.yaml', evaluation_protocol='first_physical_failure',
             validation_metrics=read('outputs/m7/metrics.json')['results']['m7'], metric_source='outputs/m7/metrics.json',
             note='Shared D5000 checkpoint, no additional training')
    result.append(r)
    return result


def figures(records, failures):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size':9, 'axes.spines.top':False, 'axes.spines.right':False, 'pdf.fonttype':42})
    dest=OUT/'figures'; dest.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(dest/(name+'.png'),dpi=220,bbox_inches='tight')
        fig.savefig(dest/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,3.8),layout='constrained')
    x=np.arange(len(SPLITS)); width=.15
    for j,name in enumerate(ORDER):
        ax.bar(x+(j-2)*width,[100*sum(r['success'] for r in records[name,s])/len(records[name,s]) for s in SPLITS],width,label=LABELS[name],color=COLORS[j])
    ax.set_xticks(x,[s.removeprefix('test_').capitalize() if s!='test_id' else 'ID' for s in SPLITS])
    ax.set_ylabel('Task success rate (%)'); ax.set_ylim(0,100)
    ax.legend(ncol=5,frameon=False,loc='upper center',bbox_to_anchor=(.5,1.16),fontsize=8)
    save(fig,'generalization')
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained',sharey=True)
    for ax,split,lengths in zip(axs,['test_id','test_length'],[[1,2,3],[4,5]]):
        ns=[sum(r['num_subtasks']==k for r in records['m7_5000',split]) for k in lengths]
        for j,name in enumerate(ORDER):
            values=[]
            for k in lengths:
                selected=[r for r in records[name,split] if r['num_subtasks']==k]
                values.append(100*sum(r['success'] for r in selected)/len(selected))
            ax.plot(lengths,values,'s--' if name=='m7_5000' else 'o-',color=COLORS[j],label=LABELS[name],linewidth=1.4,markersize=4,
                    markerfacecolor='none' if name=='m7_5000' else COLORS[j])
        ax.set_xticks(lengths,[f'{k}\n(n={n})' for k,n in zip(lengths,ns)])
        ax.set_xlabel('Number of subtasks'); ax.set_title('ID distribution' if split=='test_id' else 'Length distribution',fontsize=10)
        ax.set_ylim(0,100)
    axs[0].set_ylabel('Task success rate (%)')
    axs[1].legend(frameon=False,fontsize=8)
    save(fig,'task_length')
    # Mutually exclusive evaluator stop reasons, stratified by test distribution.
    reasons=sorted({k for v in failures.values() for k in v}, key=lambda k:sum(v.get(k,0) for v in failures.values()),reverse=True)
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    left=np.zeros(len(reasons))
    palette=['#277da8','#35966c','#9063b5','#e5b52e','#d65f5f','#6699aa','#999999']
    for split,color in zip(SPLITS,palette):
        vals=np.array([failures[split].get(k,0) for k in reasons]); ax.barh(reasons,vals,left=left,label='ID' if split=='test_id' else split.removeprefix('test_').capitalize(),color=color); left+=vals
    ax.invert_yaxis(); ax.set_xlabel('Failed tasks (M7 D5000; stratified by test set)')
    ax.legend(frameon=False,ncol=4,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.18))
    save(fig,'failure_reasons')


def main():
    verify(read(DATA/'freeze.json')['files'])
    protocol=read(OUT/'protocol.json'); verify(protocol['source_hashes'])
    records={}; metrics={}; flat=[]; groups=[]; counterfactual=[]
    samples={s:rows(DATA/(s+'.jsonl')) for s in SPLITS}
    for name in ORDER:
        for split in SPLITS:
            base=OUT/name/split
            met=read(base/'metrics.json'); assert met['prediction_sha256']==sha(base/'predictions.jsonl')
            rr=rows(base/'predictions.jsonl'); records[name,split]=rr
            assert [r['sample_id'] for r in rr]==[s['sample_id'] for s in samples[split]]
            metrics[name+'/'+split]=met
            item=dict(model=LABELS[name],split=split,samples=len(rr),parameters=met['parameters'])
            for key,value in met['counts'].items():
                for field in ('value','numerator','denominator'):
                    item[key+'_'+field]=value.get(field)
            flat.append(item)
            for group in sorted({g for r in rr for g in r['groups']}):
                selected=[r for r in rr if group in r['groups']]
                groups.append(dict(model=LABELS[name],split=split,group=group,metrics=ratios(selected)))
        pairs=defaultdict(list)
        for s,r in zip(samples['test_counterfactual'],records[name,'test_counterfactual']):
            pairs[s['pair_id']].append((s,r))
        details=[]
        def delta(a,b):
            return [(i,a[i] if i<len(a) else None,b[i] if i<len(b) else None) for i in range(max(len(a),len(b)))
                    if (a[i] if i<len(a) else None)!=(b[i] if i<len(b) else None)]
        for pid, pair in pairs.items():
            (a,pa),(b,pb)=pair
            both=pa['success'] and pb['success']; changed=pa['predicted_actions']!=pb['predicted_actions']
            cross_a=evaluate(b['initial_state'],Task.from_dict(b['task']),pa['predicted_actions'])
            cross_b=evaluate(a['initial_state'],Task.from_dict(a['task']),pb['predicted_actions'])
            details.append(dict(pair_id=pid,type=a['counterfactual_type'],both_success=both,prediction_changed=changed,
                                semantically_correct_change=both and changed,
                                exact_expert_delta=delta(a['actions'],b['actions'])==delta(pa['predicted_actions'],pb['predicted_actions']),
                                own_success_cross_failure=both and not cross_a.success and not cross_b.success,
                                cross_reasons=[cross_a.reason,cross_b.reason]))
        counterfactual.append(dict(model=LABELS[name], sample_success=ratios(records[name,'test_counterfactual'])['success'],
             pair_metrics={k:dict(numerator=sum(d[k] for d in details),denominator=len(details),value=sum(d[k] for d in details)/len(details))
                           for k in ('both_success','prediction_changed','semantically_correct_change','exact_expert_delta','own_success_cross_failure')}, pairs=details))
    stats={'wilson_id':{LABELS[n]:dict(successes=sum(r['success'] for r in records[n,'test_id']),samples=300,
                          interval=wilson(sum(r['success'] for r in records[n,'test_id']),300)) for n in ORDER},
           'paired_id':{LABELS[a]+' -> '+LABELS[b]:paired(records[a,'test_id'],records[b,'test_id']) for a,b in
                        [('m2_50','m5b_2000'),('m5b_2000','m5b_5000'),('m5b_5000','m5b_10000'),('m5b_5000','m7_5000')]}}
    failures={s:dict(Counter(r['reason'] for r in records['m7_5000',s] if not r['success'])) for s in SPLITS}
    failure_detail={s:dict(evaluator_reasons=failures[s],wrong_first_entity_among_failures=sum(not r['success'] and r['first_entity_accuracy'] is False for r in records['m7_5000',s]),
                          descriptive_mismatch_tags=dict(Counter(t for r in records['m7_5000',s] if not r['success'] for t in r['failure_tags']))) for s in SPLITS}
    cases=[]
    for split in SPLITS:
        # Deterministic first success and first failure per split, not hand-picked best cases.
        for success in (True,False):
            for s,r in zip(samples[split],records['m7_5000',split]):
                if r['success']==success:
                    cases.append(dict(sample_id=s['sample_id'],split=split,instruction=s['instruction'],initial_state=s['initial_state'],
                                      expert_actions=s['actions'],prediction=r,structured_task=s['task']))
                    break
    history=historical()
    write(OUT/'historical_experiments.json',history)
    hflat=[{k:r[k] for k in ('model','config_path','checkpoint','parameters','training_samples','epochs','best_epoch','training_wall_seconds','logged_train_seconds','logged_epoch_seconds','optimizer_steps','evaluation_split','evaluation_protocol','metric_source','note')} |
           {'TSR':r['validation_metrics']['task_success_rate'],'EM':r['validation_metrics']['exact_match']} for r in history]
    csv_write(OUT/'historical_experiments.csv',hflat)
    common=[]
    for r in history:
        common.append(dict(model=r['model'],split=r['evaluation_split'],protocol=r['evaluation_protocol'],
                           config=r['config_path'],checkpoint=r['checkpoint'],parameters=r['parameters'],training_samples=r['training_samples'],
                           epochs=r['epochs'],weight_epoch=r['best_epoch'],training_wall_seconds=r['training_wall_seconds'],
                           TSR=r['validation_metrics']['task_success_rate'],EM=r['validation_metrics']['exact_match'],
                           source=r['metric_source']))
    for r in flat:
        prior=next(h for h in history if h['model']==r['model'])
        name=next(k for k,v in LABELS.items() if v==r['model'])
        common.append(dict(model=r['model'],split='final_'+r['split'],protocol='first_physical_failure',
                           config=prior['config_path'],checkpoint=prior['checkpoint'],parameters=r['parameters'],training_samples=prior['training_samples'],
                           epochs=prior['epochs'],weight_epoch=prior['best_epoch'],training_wall_seconds=prior['training_wall_seconds'],
                           TSR=r['success_value'],EM=r['exact_match_value'],source=f'outputs/final_evaluation/{name}/{r["split"]}/metrics.json'))
    csv_write(OUT/'all_experiments.csv',common)
    csv_write(OUT/'metrics.csv',flat)
    csv_write(OUT/'group_metrics.csv',[dict(model=g['model'],split=g['split'],group=g['group'],metric=k,**v) for g in groups for k,v in g['metrics'].items() if 'denominator' in v and 'observations' not in v])
    write(OUT/'metrics.json',dict(protocol=protocol,results=metrics,groups=groups,counterfactual=counterfactual,statistics=stats,failures=failure_detail))
    write(OUT/'statistics.json',stats); write(OUT/'examples.json',cases)
    write(OUT/'all_experiments.json',dict(historical=history,final=flat,notes='Historical validation and frozen final test are separate; missing values are null. No final tests for other ablations.'))
    figures(records,failures)
    report=['# Stage 8：最终独立测试与泛化评价','日期：2026-12-04。固定既有权重，仅运行五组方案，共 4500 条正式任务推理；未训练、未调参、未根据结果筛选数据。',
      '## 1. 最终评价方案',
      '方案与权重 SHA256、完整 checkpoint 配置、代码摘要见 [protocol.json](../../outputs/final_evaluation/protocol.json)。测试冻结证据见 [freeze.json](../../data/final_test/freeze.json)。',
      table(['方案','训练量','参数量','最佳轮','解码'],[[LABELS[s['name']],s['training_samples'],s['parameters'],s['epoch'],'M7 物理约束' if s['constrained'] else '原始 Greedy'] for s in protocol['models']]),
      '所有方案使用 CPU、4 个计算线程/1 个 interop 线程、batch=1、32 步上限和同一执行器。Encoder 仅编码初态和语言；Decoder 仅使用自身动作前缀。M7 试执行候选物理动作，不读取任务、目标答案或评价器。EOS、首次物理失败、无候选、32 步任一条件终止。序列指标保留失败尝试本身，但剔除其后的未执行动作。评分在预测结束后独立进行。',
      '耗时包含输入编码、完整自回归和实时物理执行（M7 含候选物理检查），不含专家/语义评分；各模型仅用历史验证样本预热一次。固定模型顺序运行，墙钟耗时受系统负载影响，不能当作硬件无关基准。参数量是整数计数；中位耗时没有自然分子/分母，记录观测数；其余率的分子/分母均在机器文件中明确保存。',
      '## 2. 测试集构建与独立性核查',
      '复用 V3 生成器、语言模板、专家规划器和完整审计函数。随机种子为 20261204，七类环境种子从 100000000 起按百万间隔分配。每场景两个样本，拒绝仅依赖专家可执行性与原生成规则，发生在任何模型运行前。ID 300，其余各 100，共 900；反事实 position/color/occupancy/language 为 15/10/10/15 对。',
      '全部 900 新样本通过种子复现、专家动作回放、独立语义评分、语言反解析、模板重渲染和动作前状态核查。复用审计同时核查 D2000 的 2000 条参考数据，因此 data_audit.json 的 replay_total 为 2900。',
      '与 D2000、D5000、D10000、验证集及全部历史测试逐文件比较，场景哈希、输入哈希、scene_group_id、sample_id 和环境种子交集全部为零。Language 的 postposed 模板与三个训练集和验证集无模板 ID 重合；Composition 的留出定义为 (PICK_AND_PLACE, relative_left) 与 (GRASP, farthest)，不是整条任意任务序列的新颖性。构成该组合的单项原语已出现在训练中。',
      'Language 与 Composition 的留出规则及模板曾用于历史诊断测试，故这是全新样本的独立最终评价，不能称为开发者从未见过的分布或全新语言模板体系。Layout 沿用 separated，对照为 uniform/clustered；Obstacle 沿用 0.30 密度，对照为 0.15。完整分布、配对核查和重合明细见 [data_audit.json](../../outputs/final_evaluation/data_audit.json) 与 [independence.json](../../outputs/final_evaluation/independence.json)。',
      '## 3. 各模型完整结果',
      '以下分别报告各分布，不构造难度混合的唯一总体 TSR。完整数值及全部实际分子、分母见 [metrics.csv](../../outputs/final_evaluation/metrics.csv) 和 [metrics.json](../../outputs/final_evaluation/metrics.json)。']
    for name in ORDER:
        report += ['### '+LABELS[name],table(['测试','TSR','EM','首实体','动作类型序列','子任务完成','非法动作','非法序列','均值/中位 ms'],
            [[s.removeprefix('test_'),*[pct(metrics[name+'/'+s]['counts'][k]['value']) for k in ('success','exact_match','first_entity_accuracy','action_types_accuracy','completed_subtask_rate','illegal_action_rate','illegal_sequence_rate')],
              f"{metrics[name+'/'+s]['counts']['inference_mean_ms']['value']:.2f} / {metrics[name+'/'+s]['counts']['inference_median_ms']['value']:.2f}"] for s in SPLITS])]
    report+=['## 4. 泛化与任务分组',
      '![Generalization](../../outputs/final_evaluation/figures/generalization.png)',
      '![Task length](../../outputs/final_evaluation/figures/task_length.png)',
      '长度图分别展示 ID 的 1–3 子任务和 Length 的 4–5 子任务，不跨分布连线；每个长度标注实际样本数。M7 与 D5000 曲线数值完全重合，以虚线区分。长度、操作构成、指代及场景分布同时变化，不能把两侧差异仅归因于长度。Language/Composition 等与 ID 是不同样本，差异也是有限样本下的描述性比较。',
      'M7 在 ID、Language、Composition、Obstacle、Layout 的 TSR 为 34%、34%、29%、36%、34%。本次没有观察到语言模板、障碍或布局类别相对 ID 的一致下降；不能因此推断环境变化无影响。Composition 略低，长时序则降至 0/100；五个方案在 Length 均仅为 0–1%。ID 内 M7 的 1/2/3 子任务成功分别为 46/86、37/109、19/105，复杂度增加时明显下降。',
      '最终方案 M7 分组如下，分组可重叠；空分组记为 0/0，而非 0%：',
      table(['测试','纯属性','距离','相对空间','容器状态','动态指代'],[[s.removeprefix('test_')]+[
          next((f"{g['metrics']['success']['numerator']}/{g['metrics']['success']['denominator']}" for g in groups if g['model']=='M7 D5000' and g['split']==s and g['group']==key),'0/0')
          for key in ('pure_attribute','distance','relative_spatial','container_state_reasoning','dynamic_reference')] for s in SPLITS]),
      '完整逐模型、逐分布、逐子任务长度的分组指标见 [group_metrics.csv](../../outputs/final_evaluation/group_metrics.csv)。',
      'M7 的 ID 纯属性组为 13/13，但样本很少；距离 42/157、相对空间 15/69、容器状态 49/186、动态指代 43/189，表明主要困难仍集中于关系解析与状态变化。各组重叠且长度构成不同，不据此估计某个推理因素的独立因果效应。',
      '反事实“语义正确变化”要求两侧独立任务均成功且预测不同，不能用变化率代替正确率。另保留专家动作差异完全匹配的保守指标，以及将预测交换到另一侧后的评分结果；这些是预测后分析，未用于解码。',
      table(['方案','单样本 TSR','两侧均成功','预测变化','语义正确变化','专家动作差异匹配'],[[c['model'],f"{c['sample_success']['numerator']}/100"]+[f"{c['pair_metrics'][k]['numerator']}/50" for k in ('both_success','prediction_changed','semantically_correct_change','exact_expert_delta')] for c in counterfactual]),
      'M7 有 22/50 对预测发生变化，但只有 13/50 对满足两侧语义成功且变化，不能把 44% 变化率称为理解正确率。“专家动作差异匹配”只比较两序列之间的差异，可能伴随两边共有的错误，不能作为成功判据。该操作性语义标准也不证明模型内部具备因果推理能力。',
      '## 5. 结构与数据规模',
      'M2-50 与 M5-B D2000 使用相同 2000 条训练数据、50 轮训练预算；最终 ID 差异及配对统计见下节。历史验证 M3-50 为 10.33%，M4-A 为 9.67%，M4-B 为 27.33%，M5-A 为 27.67%，M5-B 为 31.33%。实体编码或词序列 Pointer 单独没有显示同等提升；实体编码与 Pointer 联合后提升较明显，双向融合在该设置下进一步提高验证 TSR。这些是单次训练的关联证据，不能把组合效应完全拆为各模块独立因果贡献。',
      '数据规模比较使用相同结构及词表，D5000 与 D10000 分别保留父训练集。训练历史中的优化器更新次数、耗时与原验证结果见第 9 节；同样 50 轮不意味着相同更新预算，不能把性能变化全部归因于样本量。D10000 不追加 M7 评价，训练集完整评价仍缺失。',
      '同预算结构对照中，ID 从 M2-50 的 22/300 提高到 M5-B D2000 的 69/300（+15.67 个百分点）。D2000→D5000 从 23% 提高到 34%（+11 个百分点）；D5000→D10000 降至 31.67%（−2.33 个百分点，配对 p=0.443），没有证据表明扩大至 D10000 能继续改善 ID。D10000 在 Language、Composition、Layout、Counterfactual 分别为 43%、33%、37%、55%，收益随分布变化，不是全面退化或全面改善。',
      '原验证 D2000→D5000→D10000 为 31.33%→38%→40%，增益从 6.67 降至 2 个百分点；训练 wall 约 323→822→1088 秒。D5000 和 D10000 的实际记录更新次数为 7850 和 15650，几乎翻倍，而本次 ID 未相应提升。较早 D2000 日志未记录累计 optimizer_steps，机器汇总保留 null，不伪装成实测值。',
      '## 6. 物理约束与计算成本',
      'Greedy D5000 与 M7 共用同一 checkpoint、样本与截断口径。下表比较成功样本数、非法序列数及完整任务平均耗时：',
      table(['测试','Greedy 成功','M7 成功','Greedy 非法序列','M7 非法序列','Greedy ms','M7 ms'],[[s.removeprefix('test_')]+[
        metrics[n+'/'+s]['counts'][k]['numerator'] for n,k in [('m5b_5000','success'),('m7_5000','success'),('m5b_5000','illegal_sequence_rate'),('m7_5000','illegal_sequence_rate')]]+[
        f"{metrics[n+'/'+s]['counts']['inference_mean_ms']['value']:.2f}" for n in ('m5b_5000','m7_5000')] for s in SPLITS]),
      '物理合法不等于任务正确：可执行的错误对象抓取、错误容器放置和提前 EOS 仍可失败。M7 只屏蔽不可执行候选，无语义完成检查，也不保证 TSR 必然上升。',
      '本批数据中 M7 消除了七类测试共 47 条物理非法序列，且每类 TSR 都与同权重 Greedy 一致。ID 非法序列由 18/300 降为 0/300，平均耗时由 11.28 ms 增至 31.67 ms（约 2.81 倍）。因此本次证据支持物理可靠性的改善，但不支持任务成功率增益。',
      '## 7. 置信区间与配对统计',
      table(['方案','ID 成功','Wilson 95% CI'],[[k,f"{v['successes']}/300",f"[{pct(v['interval'][0])}, {pct(v['interval'][1])}]"] for k,v in stats['wilson_id'].items()]),
      table(['比较（左→右）','失败→成功','成功→失败','均成功','均失败','精确 McNemar p'],[[k,v['failure_to_success'],v['success_to_failure'],v['both_success'],v['both_failure'],f"{v['exact_mcnemar_p']:.6g}"] for k,v in stats['paired_id'].items()]),
      '检验基于 ID 逐样本配对，双侧精确二项 McNemar，四次检验报告未校正 p 值，不进行多随机种子训练。Wilson 区间采用样本级 Bernoulli 口径；同场景两个样本存在相关性，区间可能低估场景聚类不确定性，McNemar 的独立配对假设也受此限制。固定权重、有限测试样本的区间和检验不能替代多随机种子训练实验。',
      '## 8. 失败原因与代表案例',
      '![Failure reasons](../../outputs/final_evaluation/figures/failure_reasons.png)',
      '图中采用独立评价器首个停止原因，互斥计数并以颜色保留测试集来源。UNEXPECTED_GRASP 表示语义要求之外的抓取，UNEXPECTED_RELEASE 表示错误放置事件，PREMATURE_EOS 表示未完成就结束。实体选择错误另以首实体错误和对齐动作不匹配统计，不把重叠诊断标签相加为互斥失败原因，也不声称找到模型内部因果机制。',
      table(['测试','失败数','失败中首实体错误','评价器原因'],[[s.removeprefix('test_'),sum(failures[s].values()),failure_detail[s]['wrong_first_entity_among_failures'],str(failures[s])] for s in SPLITS]),
      '按冻结文件顺序，每类取首个成功和首个失败；不存在成功样本时只记录失败。完整初态、真实指令、专家动作、预测、结构任务及原因均保存在 [examples.json](../../outputs/final_evaluation/examples.json)。']
    for case in cases:
        report += [f"### {case['sample_id']} · {case['prediction']['reason']}",case['instruction'],
                   '专家：`'+str(case['expert_actions'])+'`','预测：`'+str(case['prediction']['predicted_actions'])+'`']
    report += ['## 9. 全部历史实验汇总',
      '历史记录只读提取；以下均为原验证集，不能与第 3 节的最终独立测试混用。完整配置、权重哈希、评价口径和来源见 [historical_experiments.json](../../outputs/final_evaluation/historical_experiments.json)；所有历史与本阶段结果统一见 [all_experiments.json](../../outputs/final_evaluation/all_experiments.json)。',
      table(['实验','参数','训练量','实际轮/权重轮','原验证 TSR','原验证 EM','训练 wall s','更新次数'],[[r['model'],r['parameters'],r['training_samples'],f"{r['epochs']}/{r['best_epoch']}",pct(r['validation_metrics']['task_success_rate']),pct(r['validation_metrics']['exact_match']),round(r['training_wall_seconds'],2) if r['training_wall_seconds'] is not None else '缺失（另存日志累计）',r['optimizer_steps'] if r['optimizer_steps'] is not None else '未记录'] for r in history]),
      'M6 第 0 轮是未学习反馈的静态旁路；第 10 轮 live/fixed 诊断使用真实训练后的保存权重，不能将其权重轮误写为验证最佳轮。第 6 轮未保存 checkpoint，不提供复评。M7 没有新增参数或训练时间，表中训练成本属于复用的 M5-B。历史 M2–M5 的完整序列 EM/类型序列口径与本阶段首次物理失败截断不同，不能直接据此解释模型变化。D10000 保留验证 TSR 40.00%，不补填缺失训练集评价。',
      '## 10. 局限性',
      '固定生成器、模板系统和小型离散仿真，不能代表开放自然语言或真实机器人；历史诊断已见过 OOD 规则。两样本/场景及反事实配对存在依赖；每类 100 样本时估计较粗。单次训练、不同规模更新预算、固定顺序墙钟测量限制因果解释与性能外推。动作标签完全匹配比语义成功更严格；语义失败停止原因不一定等于最早的模型决策错误。',
      '## 11. 文件整理与完整性',
      '新增数据与产物位于 data/final_test、outputs/final_evaluation，另保留两份 Stage 8 脚本、只读核验测试及报告/索引；共享解码入口只增加 M2 输入 dtype 与 padding 兼容。5 项原物理解码测试、3 项统计/冻结产物测试及 9 个历史验证动作回归通过，未在正式测试样本上调试模型。原 data 的 13 份文件、全部 22 份正式/恢复权重和历史 outputs 均按原 SHA256 核验，共 301 份文件无修改。详细数量见 [integrity.json](../../outputs/final_evaluation/integrity.json)。',
      '重建报告：`D:\\conda-envs\\rt\\python.exe -B -m learning.final_evaluation_report`。报告脚本为本机 Windows DLL 路径显式注册 Conda Library/bin，并仅对报告设置 MKL_THREADING_LAYER=SEQUENTIAL，避免 NumPy/PyTorch 的 OpenMP 冲突；正式推理未使用该改动。续跑入口：`python -B -m learning.final_evaluation run`，只跳过签名、数据和预测哈希一致的完成组合；测试生成入口遇已有 freeze 仅核验，不重新生成。PDF/PNG 与绘图源码保留，本阶段结束后不开展训练、界面或论文撰写。']
    Path('docs/reports/final_evaluation_report.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    verify(read(OUT/'preserved.json'))
    write(OUT/'integrity.json',dict(unchanged_files=len(read(OUT/'preserved.json')), differences=[],
         formal_data_files=sum(p.startswith('data/') for p in read(OUT/'preserved.json')),
         retained_weight_files=sum(p.endswith('.pt') for p in read(OUT/'preserved.json')),
         completed_combinations=len(metrics),formal_predictions=sum(len(v) for v in records.values())))
    print('Report, CSV/JSON summaries, statistics, cases, and three PNG/PDF figures saved.')


if __name__=='__main__':
    main()
