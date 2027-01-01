"""Offline analysis of SO101 deployment runs, using only CSV + metadata.

Example:
  python analyze_mlp_deployment.py --deployment path/to/deployment --out results
Formal runs start at the pre-specified timestamp below; earlier runs are pilots.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FORMAL_START = "compensation_20270101_121113_008807"
JOINTS = ["shoulder_pan.pos", "wrist_roll.pos"]
NAMES = ["Shoulder pan", "Wrist roll"]
ALPHAS = [0.0, 0.75, 1.0]
COLORS = ["#64748b", "#2563eb", "#0d9488"]
LABELS = ["Baseline", "MLP (0.75)", "MLP (1.00)"]
T, DT, HOLD = 4.0, .05, 2.0
N = 121
NM = 81


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a, b, atol=1e-8):
    return np.allclose(a, b, atol=atol, rtol=0)


def get_json(path):
    return json.loads(path.read_text())


def raw_check(raw, meta, is_shadow=False):
    """Fail rather than silently omit damaged or inconsistent runs."""
    task = meta["task"]
    tag = meta["mode"]
    require(meta["status"] == "completed", f"{tag}: incomplete")
    require(task["joints"] == JOINTS and task["duration"] == T
            and task["period"] == DT and task["hold"] == HOLD
            and task["start"] == [25., 0.] and task["goal"] == [30., 3.],
            f"{tag}: task mismatch")
    require(len(raw) == 2*N and not raw.duplicated(["joint","planned_time"]).any()
            and set(raw["joint"]) == set(JOINTS), f"{tag}: count or duplicate")
    common = ["planned_time","actual_time","target","sent","actual","error",
              "target_velocity","target_acceleration"]
    require(np.isfinite(raw[common]).all().all(), f"{tag}: invalid numeric values")
    times = np.arange(N)*DT
    t = np.minimum(times,T)
    tau = t/T
    s = 10*tau**3-15*tau**4+6*tau**5
    v = (30*tau**2-60*tau**3+30*tau**4)/T
    a = (60*tau-180*tau**2+120*tau**3)/T**2
    initial = meta["initial"]
    for name, ref in meta["reference_pose"].items():
        tol = task["gripper_tolerance"] if name == "gripper.pos" else task["other_joint_tolerance"]
        require(abs(initial[name]-ref) <= tol, f"{tag}: reference mismatch {name}")
    for i, name in enumerate(JOINTS):
        g = raw[raw.joint==name].sort_values("planned_time")
        delta = task["goal"][i]-task["start"][i]
        require(close(g.planned_time,times), f"{tag}: incorrect time grid {name}")
        require(g.phase.tolist() == ["motion"]*NM+["hold"]*(N-NM), f"{tag}: phase mismatch")
        require(close(g.target, task["start"][i]+delta*s)
                and close(g.target_velocity,delta*v) and close(g.target_acceleration,delta*a),
                f"{tag}: plan mismatch")
        require(close(g.error,g.target-g.actual), f"{tag}: incorrect error")
        require(abs(initial[name]-task["start"][i]) <= task["start_tolerance"],
                f"{tag}: initial tolerance")
        require(np.all(np.diff(g.actual_time)>0), f"{tag}: nonmonotonic feedback")
        require(np.all((g.sent >= task["command_min"][i]-1e-8) &
                       (g.sent <= task["command_max"][i]+1e-8)), f"{tag}: sent outside range")
        if is_shadow:
            require(close(g.sent,g.target) and close(g.pid_u,0), "shadow changed command")
            continue
        p = g.predicted_error_next.to_numpy()
        u = g.mlp_u.to_numpy()
        require(np.isfinite(g[["mlp_u","command","command_time"]]).all().all(), "invalid command")
        require(np.isfinite(p[:NM-1]).all() and np.isnan(p[NM-1:]).all(),
                "prediction slots invalid")
        infer = g.inference_ms.to_numpy()
        require(np.isfinite(infer[:NM-1]).all() and (infer[:NM-1]>=0).all()
                and np.isnan(infer[NM-1:]).all(), "inference slots invalid")
        ramp = meta["ramp_s"]
        f = np.clip(np.minimum(t,T-t)/ramp,0,1)
        w = f*f*(3-2*f)
        expected = np.zeros(N)
        expected[:NM-1] = np.clip(meta["alpha"]*w[:NM-1]*p[:NM-1],
                                   -meta["compensation_cap_deg"],meta["compensation_cap_deg"])
        require(close(u,expected), "compensation equation mismatch")
        require(close(g.command,g.target+u) and close(g.command,g.sent), "command/sent mismatch")
        require(close(u[NM-1:],0), "nonzero hold compensation")
        require((g.command_time>=g.actual_time).all(), "command before feedback")
        require((g.error.abs()<=meta["pilot_error_stop_deg"]+1e-8).all(), "tracking threshold exceeded")
    a,b = [raw[raw.joint==j].sort_values("planned_time") for j in JOINTS]
    require(close(a.actual_time,b.actual_time), "joint timestamps differ")
    if not is_shadow:
        require(close(a.command_time,b.command_time), "joint command timestamps differ")
        require(close(a.inference_ms.iloc[:NM-1],b.inference_ms.iloc[:NM-1]), "inference time mismatch")
    return True


def joint_metrics(g, cap=None):
    g=g.sort_values("planned_time")
    motion=g[g.phase=="motion"]
    hold=g[g.phase=="hold"]
    e=motion.error.to_numpy()
    result=dict(MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),max_error=np.abs(e).max(),
                final_error=abs(e[-1]),hold_final_error=abs(hold.error.iloc[-1]),
                hold_last_0_5s_MAE=hold.error.tail(10).abs().mean(),
                signed_min=e.min(),signed_max=e.max(),
                initial_actual=float(motion.actual.iloc[0]))
    if cap is not None:
        u=motion.mlp_u.to_numpy()
        result.update(max_u=np.abs(u).max(), mean_abs_u=np.abs(u).mean(),
                      saturation_samples=int(np.isclose(np.abs(u),cap,atol=1e-8,rtol=0).sum()),
                      saturation_rate=np.isclose(np.abs(u),cap,atol=1e-8,rtol=0).mean(),
                      prediction_rmse_on_own_run=np.sqrt(np.mean(
                          (motion.predicted_error_next.to_numpy()[:-1]-e[1:])**2)))
    return result


def analyse(deployment,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/"figures").mkdir(exist_ok=True)
    runrows=[]; timings=[]; checks=[]; allraw=[]
    folders=sorted(deployment.glob("compensation_*"))
    require(len(folders)==20, "expected 20 compensation folders; review the archive")
    reference_meta=get_json(folders[0]/"metadata.json")
    for idx,p in enumerate(folders):
        m=get_json(p/"metadata.json")
        require(m["mode"]=="mlp_compensation",p.name)
        for key in ["task","conditions","reference_pose","model","protocol","compensation_cap_deg",
                    "ramp_s","pilot_error_stop_deg","baseline_shadow"]:
            require(m[key]==reference_meta[key],f"{p.name}: {key} differs")
        require(m["expected_rows"]==m["actual_rows"]==242,p.name)
        raw=pd.read_csv(p/"tracking_raw.csv")
        raw_check(raw,m)
        split="formal" if p.name>=FORMAL_START else "exploration"
        a=float(m["alpha"])
        record=dict(run_id=p.name,stage=split,alpha=a)
        for j in JOINTS:
            g=raw[raw.joint==j]
            runrows.append(dict(**record,joint=j,metadata_initial=m["initial"][j],
                                **joint_metrics(g,m["compensation_cap_deg"])))
        g=raw[raw.joint==JOINTS[0]].sort_values("planned_time")
        infer=g.inference_ms.dropna().to_numpy()
        intervals=np.diff(g.actual_time)*1000
        late=(g.command_time>g.planned_time+DT).sum()
        timing=dict(**record,mean_inference_ms=infer.mean(),max_inference_ms=infer.max(),
                    p95_inference_ms=np.quantile(infer,.95),mean_feedback_interval_ms=intervals.mean(),
                    max_feedback_interval_ms=intervals.max(),max_abs_timing_error_ms=np.max(
                        np.abs(g.actual_time-g.planned_time))*1000,
                    max_command_latency_ms=((g.command_time-g.actual_time)*1000).max(),
                    late_commands=int(late))
        timings.append(timing)
        checks.append(dict(**record,valid_rows=len(raw),motion_rows=NM*2,
                           hold_rows=(N-NM)*2,initial_pan=m["initial"][JOINTS[0]],
                           initial_roll=m["initial"][JOINTS[1]],status="verified",
                           late_commands=int(late)))
        allraw.append(raw.assign(**record))
    runs=pd.DataFrame(runrows)
    timing=pd.DataFrame(timings)
    raw_all=pd.concat(allraw,ignore_index=True)
    checks=pd.DataFrame(checks)
    formal=runs[runs.stage=="formal"].copy()
    pilot=runs[runs.stage=="exploration"].copy()
    require(pilot.groupby("alpha").run_id.nunique().to_dict()=={0.:1,.25:1,.5:1,.75:1,1.:1},
            "pilot groups differ from planned design")
    require(formal.groupby("alpha").run_id.nunique().to_dict()=={0.:5,.75:5,1.:5},
            "formal groups differ from planned design")
    # The replicate (whole trajectory) is the statistical unit, not an individual sample.
    cols=["MAE","RMSE","max_error","final_error","hold_final_error","hold_last_0_5s_MAE",
          "max_u","mean_abs_u","saturation_rate","prediction_rmse_on_own_run"]
    summary=formal.groupby(["alpha","joint"])[cols].agg(["mean","std"])
    summary.columns=[f"{k}_{s}" for k,s in summary.columns]
    summary=summary.reset_index()
    summary["n"]=5
    ref=summary[summary.alpha==0].set_index("joint").RMSE_mean
    summary["RMSE_improvement_pct"]=100*(1-summary.RMSE_mean/summary.joint.map(ref))
    overall=(formal.groupby(["alpha","run_id"]).RMSE.apply(
        lambda x: np.sqrt(np.mean(x**2))).rename("overall_RMSE").reset_index())
    os=overall.groupby("alpha").overall_RMSE.agg(["mean","std","count"]).reset_index()
    os["improvement_pct"]=100*(1-os["mean"]/os.loc[os.alpha==0,"mean"].iloc[0])
    pilot_overall=pilot.groupby("alpha").RMSE.apply(lambda x: np.sqrt(np.mean(x**2)))
    pilot=pilot.assign(overall_RMSE=pilot.alpha.map(pilot_overall))
    pilot["joint_improvement_pct"]=100*(1-pilot.RMSE/pilot.joint.map(
        pilot[pilot.alpha==0].set_index("joint").RMSE))
    pilot["overall_improvement_pct"]=100*(1-pilot.overall_RMSE/pilot_overall.loc[0.])
    formal_pan_initial = formal[formal.joint==JOINTS[0]][["run_id","metadata_initial"]].rename(
        columns={"metadata_initial":"metadata_initial_pan"})
    sensitivity = formal.merge(formal_pan_initial,on="run_id")
    sensitivity = sensitivity[np.isclose(sensitivity.metadata_initial_pan,25.274725274725274,
                                           atol=1e-8,rtol=0)]
    sensitivity.groupby(["alpha","joint"]).RMSE.agg(["count","mean","std"]).to_csv(
        out/"posthoc_equal_start_sensitivity.csv")
    formal.groupby(["alpha","joint","metadata_initial","initial_actual"]).size().rename(
        "n").reset_index().to_csv(out/"formal_initial_distribution.csv",index=False)
    time_formal=timing[timing.stage=="formal"]
    time_summary=time_formal.groupby("alpha").agg(
        n=("run_id","count"),mean_inference_ms=("mean_inference_ms","mean"),
        worst_inference_ms=("max_inference_ms","max"),
        mean_feedback_interval_ms=("mean_feedback_interval_ms","mean"),
        worst_feedback_interval_ms=("max_feedback_interval_ms","max"),
        worst_abs_feedback_timing_error_ms=("max_abs_timing_error_ms","max"),
        worst_command_latency_ms=("max_command_latency_ms","max"),
        late_commands=("late_commands","sum")).reset_index()
    for data,name in [(checks,"run_manifest"),(runs,"per_run_joint_metrics"),(timing,"per_run_timing"),
                      (summary,"formal_joint_summary"),(overall,"formal_overall_per_run"),
                      (os,"formal_overall_summary"),(pilot,"exploration_metrics"),
                      (time_summary,"formal_timing_summary")]:
        data.to_csv(out/f"{name}.csv",index=False,float_format="%.10g")

    # Independently verify the shadow prediction labels/feature alignment against raw data.
    shadows=list(deployment.glob("shadow_*"))
    require(len(shadows)==1,"expected one shadow run")
    sd=shadows[0]; sm=get_json(sd/"metadata.json")
    require(sm["task"]==reference_meta["task"] and sm["model"]==reference_meta["model"]
            and sm["reference_pose"]==reference_meta["reference_pose"]
            and sm["conditions"]==reference_meta["conditions"],"shadow metadata mismatch")
    b=pd.read_csv(sd/"baseline_raw.csv"); raw_check(b,sm,True)
    pred=pd.read_csv(sd/"online_predictions.csv").sort_values("time_now")
    require(len(pred)==80 and sm["actual_predictions"]==80 and sm["expected_predictions"]==80
            and close(pred.time_now,np.arange(80)*DT) and close(pred.time_next,np.arange(1,81)*DT),
            "shadow prediction count/time mismatch")
    for p,j in zip(["pan","roll"],JOINTS):
        g=b[b.joint==j].sort_values("planned_time")
        require(close(pred[f"{p}_error_now"],g.error.iloc[:80])
                and close(pred[f"{p}_error_next"],g.error.iloc[1:81])
                and close(pred[f"{p}_actual_now"],g.actual.iloc[:80])
                and close(pred[f"{p}_target_next"],g.target.iloc[1:81])
                and close(pred[f"{p}_velocity_next"],g.target_velocity.iloc[1:81])
                and close(pred[f"{p}_acceleration_next"],g.target_acceleration.iloc[1:81])
                and close(pred.actual_time_now,g.actual_time.iloc[:80])
                and close(pred.actual_time_next,g.actual_time.iloc[1:81]),"shadow feature/label mismatch")
    sp=[]
    for method,suffix in [("Persistence","persistence"),("Constant Position","constant"),("Model B","prediction")]:
        errors=[]
        for p,j in zip(["pan","roll"],JOINTS):
            e=(pred[f"{p}_error_next"]-pred[f"{p}_{suffix}"]).to_numpy()
            errors.append(e)
            sp.append(dict(method=method,joint=j,MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),
                           max_error=np.abs(e).max()))
        e=np.array(errors)
        sp.append(dict(method=method,joint="Overall",MAE=np.abs(e).mean(),RMSE=np.sqrt(np.mean(e**2)),
                       max_error=np.abs(e).max()))
    pd.DataFrame(sp).to_csv(out/"shadow_prediction_metrics.csv",index=False,float_format="%.10g")
    (out/"validation.json").write_text(json.dumps(dict(
        compensation_runs=len(folders),exploration_runs=5,formal_runs=15,
        shadow_runs=len(shadows),raw_rows_compensation=len(raw_all),raw_rows_formal=15*N*2,
        shadow_rows=len(b),shadow_prediction_samples=len(pred),
        formal_commands_late=int(time_formal.late_commands.sum()),
        all_compensation_commands_late=int(timing.late_commands.sum()),
        shadow_predictions_late=int(pred.deadline_missed.sum()),
        conditions=reference_meta["conditions"],task=reference_meta["task"],
        reference_pose=reference_meta["reference_pose"],model=reference_meta["model"],
        formal_start=FORMAL_START,
        note="Metadata confirms initial noncontrolled joints; no continuous noncontrolled joint feedback in raw CSV. No checkpoint bytes included."),indent=2))
    plots(out,formal,pilot,summary,overall,time_formal,raw_all)
    print(summary[["alpha","joint","RMSE_mean","RMSE_std","MAE_mean","max_error_mean",
                   "final_error_mean","hold_last_0_5s_MAE_mean","saturation_rate_mean",
                   "RMSE_improvement_pct"]].to_string(index=False))
    print(os.to_string(index=False))
    print(time_summary.to_string(index=False))
    print("verified",len(folders),"compensation runs and",len(shadows),"shadow run")


def plots(out,formal,pilot,summary,overall,timing,allraw):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.titleweight":"bold",
                         "axes.grid":True,"grid.alpha":.22,"grid.linestyle":"--",
                         "figure.dpi":140,"savefig.dpi":300,"svg.fonttype":"none"})
    figdir=out/"figures"
    def save(fig,name):
        fig.tight_layout()
        for ext in ["png","svg"]:
            fig.savefig(figdir/f"{name}.{ext}",bbox_inches="tight")
        plt.close(fig)
    def series(j,metric):
        d=summary[summary.joint==j].set_index("alpha").loc[ALPHAS]
        return d[f"{metric}_mean"],d[f"{metric}_std"]
    # Gain exploration only, with no uncertainty bars because n=1.
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for j,display,c,m in zip(JOINTS,NAMES,["#2563eb","#0d9488"],["o","s"]):
        g=pilot[pilot.joint==j].sort_values("alpha")
        ax[0].plot(g.alpha,g.RMSE,marker=m,color=c,label=display)
        ax[1].plot(g.alpha,100*g.saturation_rate,marker=m,color=c,label=display)
    g=pilot.drop_duplicates("alpha").sort_values("alpha")
    ax[0].plot(g.alpha,g.overall_RMSE,marker="^",color="#334155",ls="--",label="Overall")
    for a,y,title in zip(ax,["Tracking RMSE (deg)","At compensation cap (%)"],
                         ["Tracking performance","Compensation saturation"]):
        a.set(xlabel="Compensation gain α",ylabel=y,title=title,xticks=[0,.25,.5,.75,1])
        a.set_ylim(bottom=0)
        a.legend(frameon=False)
    fig.suptitle("Exploratory gain sweep (one run per gain)",fontsize=14)
    save(fig,"01_exploratory_gain_sweep")
    # Replicate-level RMSE, means ± sample SD and raw replicate dots.
    fig,ax=plt.subplots(1,3,figsize=(12,4))
    for a,j,n in zip(ax[:2],JOINTS,NAMES):
        mean,sd=series(j,"RMSE")
        a.bar(range(3),mean,yerr=sd,color=COLORS,alpha=.85,capsize=5)
        for k,alpha in enumerate(ALPHAS):
            v=formal[(formal.alpha==alpha)&(formal.joint==j)].RMSE.to_numpy()
            a.scatter(k+np.linspace(-.1,.1,len(v)),v,s=19,c="white",edgecolors="#172554",zorder=4)
        a.set_title(n)
    ov=overall.groupby("alpha").overall_RMSE.agg(["mean","std"]).loc[ALPHAS]
    ax[2].bar(range(3),ov["mean"],yerr=ov["std"],color=COLORS,alpha=.85,capsize=5)
    for k,alpha in enumerate(ALPHAS):
        v=overall[overall.alpha==alpha].overall_RMSE.to_numpy()
        ax[2].scatter(k+np.linspace(-.1,.1,len(v)),v,s=19,c="white",edgecolors="#172554",zorder=4)
    ax[2].set_title("Overall")
    for a in ax:
        a.set(xticks=range(3),xticklabels=["0","0.75","1.00"],xlabel="α",
              ylabel="Tracking RMSE (deg)",ylim=(0,.68))
    fig.suptitle("Formal repeated experiments (n=5 per group; mean ± SD)",fontsize=14)
    save(fig,"02_formal_rmse_mean_sd")
    # Box plots including all five samples, no pooling time points.
    fig,ax=plt.subplots(1,2,figsize=(9,4),sharey=True)
    for a,j,n in zip(ax,JOINTS,NAMES):
        groups=[formal[(formal.alpha==alpha)&(formal.joint==j)].RMSE.to_numpy() for alpha in ALPHAS]
        bp=a.boxplot(groups,patch_artist=True,showfliers=False,widths=.5,medianprops={"color":"black"})
        for patch,c in zip(bp["boxes"],COLORS):patch.set_facecolor(c);patch.set_alpha(.65)
        for k,v in enumerate(groups,1):a.scatter(k+np.linspace(-.12,.12,len(v)),v,c="#172554",s=22,zorder=3)
        a.set(title=n,xticks=[1,2,3],xticklabels=["0","0.75","1.00"],xlabel="α",ylabel="Tracking RMSE (deg)",ylim=(0,.68))
    fig.suptitle("Run-level RMSE distribution (n=5)",fontsize=14)
    save(fig,"03_formal_rmse_boxplot")
    # Endpoint and tail error; columns are joints.
    fig,ax=plt.subplots(1,2,figsize=(10,4),sharey=True)
    x=np.arange(3)
    for a,j,n in zip(ax,JOINTS,NAMES):
        for off,metric,lab,c in [(-.15,"final_error","At t = 4 s","#64748b"),
                                 (.15,"hold_last_0_5s_MAE","Final 0.5 s of hold","#0d9488")]:
            mean,sd=series(j,metric)
            a.bar(x+off,mean,width=.28,yerr=sd,capsize=4,label=lab,color=c,alpha=.85)
        a.set(title=n,xticks=x,xticklabels=["0","0.75","1.00"],xlabel="α",
              ylabel="Absolute error (deg)",ylim=(0,.72));a.legend(frameon=False,fontsize=9)
    fig.suptitle("Endpoint and hold accuracy (mean ± SD; n=5)",fontsize=14)
    save(fig,"04_endpoint_and_hold")
    # Saturation and actual inference/feedback timing.
    fig,ax=plt.subplots(1,3,figsize=(12,4))
    for i,j in enumerate(JOINTS):
        mean,sd=series(j,"saturation_rate")
        ax[0].bar(x+(-.16 if i==0 else .16),100*mean,width=.28,yerr=100*sd,capsize=3,
                  color=["#2563eb","#0d9488"][i],label=NAMES[i])
    ax[0].set(title="Compensation cap",ylabel="Samples at cap (%)");ax[0].legend(frameon=False,fontsize=9)
    for i,alpha in enumerate(ALPHAS):
        g=timing[timing.alpha==alpha]
        dot= ax[1].scatter(np.full(len(g),i)+np.linspace(-.09,.09,len(g)),g.max_inference_ms,color=COLORS[i],s=25)
        ax[2].scatter(np.full(len(g),i)+np.linspace(-.09,.09,len(g)),g.max_feedback_interval_ms,color=COLORS[i],s=25)
    ax[1].set(title="Worst inference in each run",ylabel="Inference time (ms)",ylim=(0,None))
    ax[2].axhline(50,ls="--",color="#334155",label="Nominal period")
    ax[2].set(title="Longest feedback interval",ylabel="Feedback interval (ms)");ax[2].legend(frameon=False,fontsize=9)
    for a in ax:a.set(xticks=x,xticklabels=["0","0.75","1.00"],xlabel="α")
    fig.suptitle("Saturation and realtime performance (formal runs)",fontsize=14)
    save(fig,"05_saturation_and_timing")
    # All replicate trajectories, mean ± SD. No selected showcase run.
    formalraw=allraw[allraw.stage=="formal"]
    fig,ax=plt.subplots(2,3,figsize=(13,7),sharex=True)
    for i,j in enumerate(JOINTS):
        d=formalraw[formalraw.joint==j]
        target=d.groupby("planned_time").target.mean()
        ax[i,0].plot(target.index,target,ls="--",color="#111827",lw=1.5,label="Desired")
        for k,alpha in enumerate(ALPHAS):
            g=d[d.alpha==alpha].groupby("planned_time")
            for c,field in enumerate(["actual","error","mlp_u"]):
                mu=g[field].mean();sd=g[field].std()
                ax[i,c].plot(mu.index,mu,color=COLORS[k],label=LABELS[k],lw=1.4)
                ax[i,c].fill_between(mu.index,mu-sd,mu+sd,color=COLORS[k],alpha=.12,lw=0)
        ax[i,1].axhline(0,color="#334155",lw=.8)
        ax[i,2].axhline(.3,color="#334155",lw=.7,ls=":")
        ax[i,2].axhline(-.3,color="#334155",lw=.7,ls=":")
        for c,title in enumerate(["Position","Signed tracking error","Compensation"]):
            a=ax[i,c];a.axvline(4,ls=":",color="#64748b",lw=1)
            a.set(title=NAMES[i]+" · "+title,ylabel="deg",xlabel="Time (s)")
            if i==0:a.legend(frameon=False,fontsize=8)
    fig.suptitle("All five repeated trajectories per group (mean ± SD; dashed line = end of motion)",fontsize=14)
    save(fig,"06_formal_tracking_curves")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--deployment",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    analyse(args.deployment,args.out)
