from pathlib import Path
import os,hashlib,json,shutil,zipfile,subprocess
O=Path(__file__).resolve().parent
os.chdir(O.parents[1])
S=O/'07_summary'
F=O/'08_thesis_figures'
A=O/'01_single_joint'
B=O/'02_two_joint_formal'
C=O/'03_five_joint_exploratory'
D=O/'04_failed_experiments'
L=O/'05_legacy_experiments'
for p in [S,F,A/'comparison',B/'comparison',D,L,*[O/'06_mlp'/x for x in ['dataset','training','deployment']]]:
 p.mkdir(exist_ok=True,parents=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def scan():
 out={}
 for root in sorted(Path('.').iterdir()):
  if root.name in ('.venv','.git'):continue
  for p in sorted(root.rglob('*')) if root.is_dir() else [root]:
   if O in p.absolute().parents or not p.is_file():continue
   b=p.read_bytes()
   out[str(p)]=(len(b),sha(b))
   if p.suffix=='.zip':
    with zipfile.ZipFile(p) as z:
     for n in z.namelist():
      if not n.endswith('/'):
       b=z.read(n);out[str(p)+'!/'+n]=(len(b),sha(b))
 return out
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False))
src=scan()
lock=S/'source_snapshot.json'
if not lock.exists():dump(lock,src)
assert json.loads(lock.read_text())=={k:list(v) for k,v in src.items()},'Source changed since snapshot'
os.environ.update(MPLCONFIGDIR=str(O/'.mpl'),MPLBACKEND='Agg',SOURCE_DATE_EPOCH='1798588800')
import pandas as pd,numpy as np
def csv(p,x):pd.DataFrame(x).to_csv(p,index=False,encoding='utf-8-sig')
seen={};dup=[]
for p,(n,h) in sorted(src.items(),key=lambda a:(not a[0].startswith('data/'),a[0].count('/'),a[0])):
 if h in seen:dup.append(dict(original=seen[h],duplicate=p,sha256=h))
 else:seen[h]=p
csv(S/'file_manifest.csv',[dict(path=p,bytes=n,sha256=h) for p,(n,h) in src.items()])
csv(S/'duplicate_files.csv',dup)
idx=[]; rows=[];runs={}; copies=[];refs=set()
def copy(p,d):
 d.mkdir(parents=True,exist_ok=True)
 q=d/p.name
 if not q.exists() or sha(q.read_bytes())!=src[str(p)][1]:shutil.copyfile(p,q)
 copies.append((p,q))
def rel(p):return str(p.relative_to(O))
joints=['shoulder_pan.pos','wrist_roll.pos']
gains={'baseline':[0,0,0],'pd':[.5,0,.02],'pid':[.8,.1,.05]}
for p in sorted(Path('data').rglob('*.csv')):
 if 'tracking_' not in p.name and '_run_' not in p.name:continue
 if seen[src[str(p)][1]]!=str(p):continue
 r=p.stem; x=pd.read_csv(p);m={};meta='';pics=[];missing=[];formal=abort=False
 assert np.allclose(x.target-x.actual,x.error)
 x.error=x.target-x.actual
 if '_run_' in r:
  meta=p.parents[1]/'metadata'/r/'metadata.json'
  m=json.loads(meta.read_text());c=m['control'];t=m['task_id']
  assert m['run_id']==r and m['actual_rows']==len(x) and list(x.joint.unique())==m['joints']
  abort=m['status']=='aborted'
  assert m['protocol']=='quintic_fixed_read_before_send_v2' and [m[k] for k in ['duration','period','hold']]==[3,.05,2]
  if abort:
   assert len(x)==200 and m['expected_rows']==505
   d=D/r;reason=m['abort_reason'];bad=m
  else:
   assert m['status']=='completed' and len(x)==m['expected_rows']==101*len(m['joints'])
   if t=='two_joint_fixed_25_0_to_30_3_v2':
    assert m['conditions']=='empty_load_pose_A' and [m[k] for k in ['Kp','Ki','Kd']]==gains[c]
    assert m['joints']==joints and m['nominal_start']==dict(zip(joints,[25,0])) and m['target']==dict(zip(joints,[30,3]))
    refs.add(json.dumps(m['reference_pose'],sort_keys=True))
    formal=True;d=B/c/r;reason=''
   else:
    d=C/{'five_joint_small_motion_20261230_v1':'original_pose','five_joint_new_pose_v2':'new_pose'}[t]/r
    reason='五关节探索，按任务独立分析'
  copy(meta,d)
  for k in ['metrics','tracking','error','compensation']:
   q=Path('results')/c/k/(r+'_'+k+('.json' if k=='metrics' else '.png'))
   if q.exists():
    copy(q,d)
    if k!='metrics':pics.append(str(q))
   else:missing.append(k+(' (Baseline 无补偿)' if k=='compensation' and c=='baseline' else ''))
 else:
  c='unknown (pid_tracking)' if 'pid' in r else 'unknown'
  t='';reason='缺独立元数据、增益与条件';missing=['metadata.json','原始指标 JSON']
  if r.startswith('single'):
   d=A/r.split('_')[2].replace('step','step_response')/r
   x['joint']='single_unspecified'
  else:d=L/r
  for q in sorted(Path('data').rglob('*.png')):
   if r[-15:] in q.name and seen[src[str(q)][1]]==str(q):
    copy(q,d);pics.append(str(q))
  if not pics:missing.append('未匹配带时间戳的原图')
 copy(p,d)
 category=d.relative_to(O).parts[0]
 runs[r]=(x,d,c)
 local=[]
 for j,y in x.groupby('joint',sort=False):
  a=y
  time=y.actual_time if 'actual_time' in y else y.time
  dt=np.diff(time)
  assert min(dt)>0
  if m:
   assert np.allclose(y.planned_time,np.arange(len(y))*.05) and list(y.phase)==['motion']*min(61,len(y))+['hold']*max(0,len(y)-61)
   a=y[y.phase=='motion']
   assert np.isclose(a.target.iloc[0],m['nominal_start'][j])
   if not abort:assert np.isclose(a.target.iloc[-1],m['target'][j])
  e=a.error
  z=dict(run_id=r,category=category,formal=formal,task_id=t,control=c,joint=j,scope='partial' if abort else 'motion' if m else 'recorded',samples=len(a),MAE=e.abs().mean(),RMSE=np.sqrt((e**2).mean()),max_absolute_error=e.abs().max(),mean_dt=dt.mean(),max_dt=dt.max(),first_actual=y.actual.iloc[0],first_target=y.target.iloc[0],last_target=a.target.iloc[-1],actual_delta=a.actual.iloc[-1]-a.actual.iloc[0],target_delta=a.target.iloc[-1]-a.target.iloc[0])
  if 'pid_u' in y:z.update(max_abs_compensation=y.pid_u.abs().max())
  if not abort:z.update(final_absolute_error=abs(e.iloc[-1]),final_signed_error=e.iloc[-1])
  if m:
   z.update(initial_offset=m['initial'][j]-m['nominal_start'][j],first_offset=-e.iloc[0])
   if not abort:
    w=y[(y.phase=='hold')&(y.planned_time>=4.5-1e-9)]
    assert len(w)==11
    z.update(hold_window_MAE=w.error.abs().mean(),hold_window_signed_error=w.error.mean(),hold_end_delta=y.actual.iloc[-1]-y.actual.iloc[0])
    old=json.loads((d/(r+'_metrics.json')).read_text())[j]
    for k in ['MAE','RMSE','mean_dt','max_dt','hold_window_MAE','max_abs_compensation']:
     assert np.isclose(z[k],old[k]),(r,k)
  rows.append(z);local.append(z)
 dump(d/'recomputed.json',local)
 (d/'记录.md').write_text(f'# {r}\n\n{reason or "双关节正式组"}\n\n原件缺项或不适用项：'+('、'.join(missing) or '无'))
 info={k:m.get(k,'') for k in 'date conditions status Kp Ki Kd nominal_start target initial reference_pose duration period hold protocol expected_rows'.split()}
 if not m:
  info.update(date=r[-15:-7],status='legacy_unverified',nominal_start=x.groupby('joint').target.first().to_dict(),target=x.groupby('joint').target.last().to_dict())
  if 'planned_time' in x:info.update(duration=x.planned_time.max(),period=np.median(np.diff(x.planned_time.unique())))
 idx.append(dict(run_id=r,category=category,task_id=t,control=c,joint_count=x.joint.nunique(),**info,actual_rows=len(x),source_csv=str(p),metadata=str(meta),images='|'.join(pics),folder=rel(d),formal=formal,excluded_reason=reason,missing='|'.join(missing)))
assert len(refs)==1
I=pd.DataFrame(idx);M=pd.DataFrame(rows);T=M[M.formal]
print(I.category.value_counts(),len(src),len(dup),flush=True)
assert len(T)==30 and len(T.run_id.unique())==15 and not T.run_id.eq(bad['run_id']).any()
keys='MAE RMSE max_absolute_error final_absolute_error final_signed_error hold_window_MAE hold_window_signed_error mean_dt max_dt max_abs_compensation initial_offset first_offset'.split()
G=T.groupby(['control','joint'])[keys].agg(['mean','std'])
G.columns=['_'.join(k) for k in G.columns];G=G.reset_index()
G['n']=T.groupby(['control','joint']).size().values
assert (G.n==5).all()
G['improvement_pct']=100*(1-G.RMSE_mean/G.joint.map(G[G.control=='baseline'].set_index('joint').RMSE_mean))
V=M[M.category==C.name]
for p,u in [(S/'experiment_index',I),(S/'per_run_metrics',M),(S/'comparison_summary',G),(C/'exploratory',V),(A/'comparison/single',M[M.category==A.name]),(B/'comparison/formal',T)]:
 csv(p.with_suffix('.csv'),u)
dump(S/'comparison_summary.json',G.to_dict('records'))
print(G.iloc[:,[0,1,4,5,-1]].to_string(index=False))
print(T.groupby('joint').initial_offset.agg(['min','max']))
print(V[['run_id','joint','target_delta','actual_delta','hold_end_delta','hold_window_MAE']].to_string(index=False))
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True,'pdf.fonttype':42,'lines.linewidth':1.5,'axes.titleweight':'bold','axes.titlecolor':'#183249','legend.frameon':False,'path.simplify':False})
colors=['#536988','#ce641d','#008677']
names=['Baseline','PD','PID']
figs=[]
def grid(n,k,title,h=2.25):
 f,ax=plt.subplots(n,k,figsize=(7.6 if k<3 else 10,n*h+.55),squeeze=False,layout='constrained')
 f.suptitle(title,fontsize=12,fontweight='bold',color='#183249')
 return ax
def save(name,caption):
 f=plt.gcf()
 for ext in ['png','pdf']:f.savefig(F/(name+'.'+ext),dpi=320)
 plt.close(f)
 figs.append(f'- [{name} · PDF](../08_thesis_figures/{name}.pdf) / [PNG](../08_thesis_figures/{name}.png)　{caption}')
def panel(ax,title,ylabel,hold=False,xlabel='Planned time (s)'):
 ax.set(title=title,ylabel=ylabel,xlabel=xlabel)
 if hold:ax.axvspan(3,5,color='#7895ab',alpha=.12)
 if ax.get_legend_handles_labels()[0]:ax.legend(ncol=4,fontsize=8)
for r,(x,d,c) in runs.items():
 if A not in d.parents or 'pid' in r:continue
 if 'step' in r:
  for key in ['response','error']:
   ax=grid(1,1,'Single joint  /  Step '+key,3)[0,0]
   if key=='response':
    ax.plot(x.time,x.target,'--',color=colors[0],label='Target')
    ax.plot(x.time,x.actual,color=colors[2],label='Measured')
   else:ax.plot(x.time,x.error,color=colors[1])
   panel(ax,'','Position (deg)' if key=='response' else 'Error (deg)',xlabel='Recorded time (s)')
   save('step_'+key,r)
 else:
  t=x.planned_time
  v=x.target_velocity if 'target_velocity' in x else np.full(len(t),(x.target.iloc[-1]-x.target.iloc[0])/(t.iloc[-1]-t.iloc[0]))
  acc=x.target_acceleration if 'target_acceleration' in x else np.zeros(len(t))
  axes=grid(3,1,d.parent.name.title()+' interpolation  /  Single joint',1.95)[:,0]
  for ax,y,u in zip(axes,[x.target,v,acc],['Position (deg)','Velocity (deg/s)','Acceleration (deg/s²)']):
   ax.plot(t,y,color=colors[0],label='Planned')
   if ax==axes[0]:ax.plot(t,x.actual,color=colors[2],label='Measured')
   panel(ax,'',u)
  save(d.parent.name,r+('。速度、加速度由线性段解析求得，不含启停瞬间。' if 'linear' in r else '。速度和加速度取规划列。'))
for key,label in [('actual','Position'),('error','Tracking error'),('pid_u','Compensation')]:
 axes=grid(2,1,label+'  /  Five-run means with individual traces')[:,0]
 for ax,j in zip(axes,joints):
  for c,col,name in zip(gains,colors,names):
   if key=='pid_u' and c=='baseline':continue
   ys=[]
   for r in T[T.control==c].run_id.unique():
    x=runs[r][0];y=x[x.joint==j];t=y.planned_time
    ys.append(y[key].values)
    ax.plot(t,y[key],color=col,alpha=.19,lw=.8)
   ax.plot(t,np.mean(ys,axis=0),color=col,label=name)
  if key=='actual':ax.plot(t,y.target,'k--',lw=1,label='Target')
  panel(ax,j[:-4],label+' (deg)',True)
 save('two_'+key,'双关节 '+label+'。浅线为独立运行，深线为同一规划时刻的均值，底色为保持段。')
for keyset,title in [(['MAE'],'Motion MAE'),(['RMSE'],'Motion RMSE'),(['final_absolute_error','hold_window_MAE'],'Endpoint and late hold')]:
 axes=grid(1,len(keyset),title+'  /  Mean ± sample SD (n = 5)',3)[0]
 for ax,k in zip(axes,keyset):
  for i,(c,col,n) in enumerate(zip(gains,colors,names)):
   u=G[G.control==c].set_index('joint').loc[joints]
   ax.bar(np.arange(2)+(i-1)*.24,u[k+'_mean'],.22,yerr=u[k+'_std'],capsize=3,color=col,label=n)
  ax.set_xticks([0,1],[j[:-4] for j in joints]);ax.set_ylim(0,ax.get_ylim()[1]*1.26)
  panel(ax,{'final_absolute_error':'Absolute error at 3 s','hold_window_MAE':'MAE at 4.5–5 s'}.get(k,''),'Error (deg)',xlabel='')
 save('two_'+keyset[0],title+'，每组五次，误差棒为样本标准差。')
for r,(x,d,c) in runs.items():
 if C not in d.parents and D not in d.parents:continue
 aborted=D in d.parents
 axes=grid(5,3 if aborted else 2,'Aborted PID  /  Recorded samples only' if aborted else d.parent.name.replace('_',' ').title()+'  /  '+names[list(gains).index(c)]+'  /  Exploratory',1.96)
 for row,(j,y) in zip(axes,x.groupby('joint',sort=False)):
  for ax,key,label,col in zip(row,['actual','error','pid_u'],['Position','Error','Compensation'],[colors[2],colors[1],colors[0]]):
   if key=='actual':ax.plot(y.planned_time,y.target,'k--',lw=1,label='Target')
   ax.plot(y.planned_time,y[key],color=col,label='Measured' if key=='actual' else None)
   ax.ticklabel_format(useOffset=False)
   panel(ax,j[:-4],label+' (deg)',not aborted)
 save('aborted_pid' if aborted else 'five_'+d.parent.name+'_'+c,r+'，仅此一次运行。')
(S/'论文图表索引.md').write_text('# 论文图表\n\n'+'\n'.join(figs))
def table(u):
 return '| '+' | '.join(u.columns)+' |\n|'+'---|'*len(u.columns)+'\n'+'\n'.join('| '+' | '.join(f'{v:.6f}' if isinstance(v,float) else str(v) for v in row)+' |' for row in u.itertuples(index=False,name=None))
single=M[M.category==A.name]
(S/'实验阶段总结.md').write_text(f"""# SO-ARM101 Pro 阶段总结 · 2026-12-30

## 双关节固定轨迹

在 empty_load_pose_A 下，shoulder_pan 与 wrist_roll 从 [25, 0]° 到 [30, 3]°，五次多项式规划 3 s，保持 2 s。每种方法 5 次。三组增益按 Kp、Ki、Kd 排列为 {gains}。先读后发，每关节 61 个运动点、40 个保持点。下表角度单位为度，改善率单位为百分比。

{table(G[['control','joint','MAE_mean','RMSE_mean','RMSE_std','improvement_pct','final_absolute_error_mean','hold_window_MAE_mean','first_offset_mean']])}

本轨迹中 PID 的平均运动 RMSE 最低。改善率按 (1 − 方法平均 RMSE / 同关节 Baseline 平均 RMSE) × 100 计算。重复单位为运行，标准差分母为 n−1。未做显著性检验。

15 份参考姿态相同，原值为 {next(iter(refs))}。initial 相对规划起点的肩部偏差为 −0.5165 至 +0.4505°，腕部均为 +0.3956°，均在配置的 0.7° 容差内。表中 first_offset 是 CSV 首次反馈减规划起点。肩部组间起点分布有差异，改善率只描述这批实验。全程实测最大采样间隔为 {T.max_dt.max()*1000:.3f} ms。

## 单关节记录

{table(single[['run_id','first_actual','last_target','mean_dt','MAE','RMSE','max_absolute_error','final_absolute_error']])}

阶跃首个目标已跳变。线性、三次、五次的起点和幅度不同，三次记录延伸到 4.02 s。全记录指标保留最后一个样本，不据此排列插值精度。PID 文件作为调试记录保留。另有三次双关节历史运行，见 05 目录，均缺独立条件与增益证明。

## 五关节探索

下表逐次列出运动位移与误差。143816 和 161619 为原姿态，163631 为新姿态。完整五关节结果见 03 目录。

{table(V[V.joint.isin(['shoulder_lift.pos','elbow_flex.pos'])][['run_id','joint','target_delta','actual_delta','hold_end_delta','RMSE','hold_window_MAE']])}

原姿态两次肩抬升均未达到期望位移的一半，肘部净位移为零。新姿态肩抬升净位移为零，肘部到保持结束仅移动约 −0.615°。净位移不能证明全程静止。各条件仅一次，原因待查，五关节 PID 中止，尚无完整成功记录。

## 后续

真实机械臂 MLP 训练、跨轨迹测试和在线补偿尚未完成。本次未加载项目中的模型文件。
""")
(S/'异常实验记录.md').write_text(f"""# 异常与证据边界

## {bad['run_id']}

{bad['task_id']}，状态 aborted。记录 200 / 505 行，五关节各 40 点，最后规划时间 {runs[bad['run_id']][0].planned_time.max():.2f} s。原文如下。

> {bad['abort_reason']}

按关节顺序第三项 elbow_flex 的绝对补偿超过 {bad['task_config']['max_compensation']}°。触发向量来自元数据，图中只绘已记录数据。未补齐轨迹，未计算终点和保持指标，未进入正式统计。

## 证据缺口

- 12 月 28 日 182226、29 日 230627、30 日 110939 三次旧双关节实验无独立增益与完整条件，无法确认哪次为 PD。单关节五份记录亦缺独立元数据。无时间戳的图片保留在清单中，不强行配对。
- Baseline 原报告未生成补偿图。中止运行无原始结果图与指标 JSON。逐次缺项见 experiment_index.csv。
- results/comparison_20261230_135729_323031.csv 为早期统计，历史压缩包只作清点。示教点及 leader/follower 快照不计为轨迹。
""")
(S/'MLP下一阶段实验计划.md').write_text("""# 双关节误差预测实验计划

已学习 Tensor、MLP、反向传播、DataLoader、标准化、Adam 与模型保存加载。尚未训练真机补偿模型。

1. 先用现有 15 次固定轨迹验证解析、对齐、训练和评估流程。分别标记控制器与增益，避免把不同控制器下的残差混为同一标签分布。
2. 为 shoulder_pan 和 wrist_roll 设计不同起点、目标、方向和时长的重复实验。记录负载、参考姿态、复位偏差、时间戳和限幅事件。中止数据单独保留。
3. 按先读后发协议，在读到 q[k] 后，输入当前规划位置、速度、加速度、当前反馈及此前命令与已知时间间隔，预测 e[k+1] = q_ref[k+1] − q[k+1]。禁止输入下一次实测反馈、未来间隔和依赖本次预测的命令。按运行和关节移位，去掉末行，禁止跨运行拼接。
4. 先按完整轨迹条件分组，保留未见轨迹作测试，再按组划分训练与验证。固定轨迹流程验证至少按 run_id 隔离。仅用训练集拟合标准化参数，保存划分清单、随机种子、特征顺序与模型版本。
5. 离线比较零预测、上一误差与 MLP，按轨迹报告 MAE、RMSE、峰值及保持末段表现。预测准确度不能替代闭环验证。后续另行评审时延、限幅、异常回退与停机条件，再设计同条件有无补偿的重复对照。
""")
(O/'README.md').write_text("""# SO-ARM101 Pro · 2026-12-30 离线整理

从 [阶段总结](07_summary/实验阶段总结.md)、[运行索引](07_summary/experiment_index.csv) 和 [论文图表](07_summary/论文图表索引.md) 开始。01 为单关节，02 为正式双关节，03 为五关节探索，04 为中止，05 为历史调试。06 仅预留数据、训练与部署目录。07 保存总表和核验记录，08 保存 320 DPI PNG 与矢量 PDF。

在项目根执行 `.venv/bin/python -B experiments/organized_20261230/organize.py`。只使用离线文件，不导入控制模块。重复运行写回同名成果。首次快照覆盖项目普通文件及 ZIP 成员，排除本目录、.venv 和 .git。源集合或内容变化时停止，避免混入后续批次。清单路径相对项目根，!/ 表示压缩包成员。索引 folder 相对此目录，其他源路径相对项目根。无独立编号的历史数据以文件主名作索引，空白表示未知或不适用。历史起止取首末目标，时长与周期取规划时间末值与相邻差中位数。

各运行目录保留原件副本，recomputed.json 为重算值。per_run_metrics.csv 包含全部类别，正式筛选用 formal=True。comparison_summary 仅使用正式组。角度用度，时间用秒。误差为目标减反馈。沿用 scripts/analysis/reports.py 口径，motion 指标截至 3 s，final 为运动末点，保持末窗为 [4.5, 5] s 共 11 点，不等同于稳态。dt 取同关节全记录 actual_time 差分，阶跃取 time。补偿峰值取全记录绝对最大值。target_delta、actual_delta 为分析段末减首，hold_end_delta 为保持结束反馈减首反馈。recorded 表示无阶段标记的整段记录，partial 仅描述中止前片段。
""")
from PIL import Image
assert scan()==src
for p,q in copies:assert sha(q.read_bytes())==src[str(p)][1]
for r,(x,d,c) in runs.items():
 assert (d/(r+'.csv')).exists() and all(v['run_id']==r for v in json.loads((d/'recomputed.json').read_text()))
 if (d/'metadata.json').exists():assert json.loads((d/'metadata.json').read_text())['run_id']==r
assert len(figs)==15 and len(I)==27 and len(V)==15
for p in O.rglob('*'):
 if not p.is_file():continue
 assert p.stat().st_size
 if p.suffix=='.json':json.loads(p.read_text())
 elif p.suffix=='.csv':assert len(pd.read_csv(p))
 elif p.suffix=='.png':
  with Image.open(p) as im:
   if p.parent==F:assert min(im.info['dpi'])>=300
   im.load()
 elif p.suffix=='.pdf':subprocess.run(['pdfinfo',p],stdout=subprocess.DEVNULL,check=True)
 else:p.read_text()
msg=f"""SHA-256 前后相同，含脚本和配置。清单 {len(src)} 项，重复映射 {len(dup)} 条。核对 {len(copies)} 个副本。
27 次独立运行，正式 15 次、30 个关节结果，三组各 5 次。中止运行已排除。15 对论文图表及输出文件读取通过。
历史 8 次缺独立元数据，旧 PD 身份未确认，Baseline 无原补偿图，中止无原结果图与指标。"""
(S/'验收.md').write_text(msg)
print(O,msg,sep='\n')
