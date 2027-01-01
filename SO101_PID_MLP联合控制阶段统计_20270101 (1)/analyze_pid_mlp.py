"""统计2027-01-01 PID+MLP实验。用法: python analyze_pid_mlp.py --mlp-dir <06_mlp> --out <新目录>"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

JOINTS = ["shoulder_pan.pos", "wrist_roll.pos"]
PREFIX = ["pan", "roll"]
PILOTS = {
    "pid_mlp_20270101_215815_435957",
    "pid_mlp_20270101_215840_967620",
    "pid_mlp_20270101_215909_129469",
}
FIRST_FORMAL = "pid_mlp_20270101_220106_915729"
DT = .05
T = 4.


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readj(path):
    return json.loads(path.read_text())


def assert_close(a, b, label):
    if not np.allclose(a, b, atol=1e-8, rtol=1e-7):
        raise ValueError(label)


def analyse(root, out):
    out.mkdir(parents=True, exist_ok=True)
    dirs = sorted((root/"deployment").glob("pid_mlp_20270101_*"))
    if not dirs:
        raise ValueError("没有实验")
    rows, overall, timing, manifest, frames = [], [], [], [], {}
    reference, initial_others, expected_task, expected_model = None, None, None, None
    for d in dirs:
        m = readj(d/"metadata.json")
        if m["status"] != "completed":
            raise ValueError(f"未完成：{d.name}")
        if d.name in PILOTS:
            stage = "pilot"
        elif d.name >= FIRST_FORMAL:
            stage = "formal"
        else:
            raise ValueError(f"不在已知实验设计中：{d.name}")
        alpha = float(m["alpha"])
        if stage == "formal" and alpha not in [0., .5]:
            raise ValueError(f"非正式组参数：{d.name}")
        task = m["task"]
        assert task["start"] == [25.,0.] and task["goal"] == [30.,3.]
        assert task["duration"] == T and task["period"] == DT and task["hold"] == 2.
        assert task["joints"] == JOINTS and m["conditions"] == "empty_load_pose_A"
        assert m["protocol"] == "quintic_pid_read_predict_send_v1"
        assert [m[k] for k in ("Kp","Ki","Kd")] == [.8,.1,.05]
        assert m["mlp_cap_deg"] == .3 and m["ramp_s"] == .5 and m["total_compensation_cap_deg"] == 1.5
        other = {k:v for k,v in m["initial"].items() if k not in JOINTS}
        if reference is None:
            reference, initial_others, expected_task, expected_model = m["reference_pose"],other,task,m["model_sha256"]
        assert m["reference_pose"] == reference and other == initial_others and task == expected_task
        assert m["model_sha256"] == expected_model and m["model_kind"] == "finetuned"
        model = root/"training"/Path(m["training_dir"]).name/"finetuned/best_model.pth"
        assert sha256(model) == m["model_sha256"]
        df = pd.read_csv(d/"tracking_raw.csv")
        assert len(df) == m["actual_rows"] == m["expected_rows"] == 242
        assert not df.duplicated(["joint","planned_time"]).any()
        assert set(df.joint) == set(JOINTS)
        logged = pd.read_csv(d/"metrics.csv").set_index("joint")
        pair_e, pair_rmse = [], []
        for idx,joint in enumerate(JOINTS):
            g = df[df.joint==joint].sort_values("planned_time").reset_index(drop=True)
            assert len(g)==121
            assert_close(g.planned_time,np.arange(121)*DT,d.name+" time")
            assert g.phase.tolist() == ["motion"]*81+["hold"]*40
            columns = ["target","actual","error","pid_u","mlp_u","total_u","command","sent",
                       "actual_time","command_time","target_velocity","target_acceleration"]
            assert np.isfinite(g[columns].to_numpy()).all()
            assert g.predicted_error_next.iloc[:80].notna().all() and g.predicted_error_next.iloc[80:].isna().all()
            assert g.inference_ms.iloc[:80].notna().all() and g.inference_ms.iloc[80:].isna().all()
            assert (g.command_time >= g.actual_time).all()
            assert (g.actual_time.diff().dropna() > 0).all()
            assert_close(g.actual.iloc[0],m["initial"][joint],d.name+" initial")
            tau = np.minimum(g.planned_time.to_numpy(),T)/T
            delta = task["goal"][idx]-task["start"][idx]
            assert_close(g.target,task["start"][idx]+delta*(10*tau**3-15*tau**4+6*tau**5), d.name+" q")
            assert_close(g.target_velocity,delta/T*(30*tau**2-60*tau**3+30*tau**4),d.name+" v")
            assert_close(g.target_acceleration,delta/T**2*(60*tau-180*tau**2+120*tau**3),d.name+" a")
            assert_close(g.error,g.target-g.actual,d.name+" error")
            assert_close(g.command,g.target+g.total_u,d.name+" command")
            assert_close(g.total_u,g.pid_u+g.mlp_u,d.name+" compensation sum")
            assert_close(g.sent,g.command,d.name+" sent")
            assert np.max(np.abs(g.total_u)) <= 1.5+1e-9
            assert g.command.min() >= task["command_min"][idx] and g.command.max() <= task["command_max"][idx]
            # 重新计算完整 PID 递推（含保持阶段）。
            expected_pid=[]; u=e1=e2=0.
            for e in g.error:
                u += .8*(e-e1)+.1*e+.05*(e-2*e1+e2)
                e2,e1=e1,e
                expected_pid.append(u)
            assert_close(g.pid_u,expected_pid,d.name+" PID")
            ramp = np.clip(np.minimum(g.planned_time.iloc[:80],T-g.planned_time.iloc[:80])/.5,0,1)
            expected_mlp = np.clip(alpha*ramp**2*(3-2*ramp)*g.predicted_error_next.iloc[:80],-.3,.3)
            assert_close(g.mlp_u,np.r_[expected_mlp,np.zeros(41)],d.name+" MLP")
            motion,hold=g.iloc[:81],g.iloc[81:]
            e=motion.error.to_numpy(); pred=motion.predicted_error_next.to_numpy()[:-1]
            p=motion.pid_u.to_numpy(); u=motion.mlp_u.to_numpy(); total=motion.total_u.to_numpy()
            r=dict(run_id=d.name,stage=stage,alpha=alpha,joint=joint,
                   RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e)),Max_Error=max(abs(e)),
                   Final_Error=abs(e[-1]),Hold_Final_Error=abs(hold.error.iloc[-1]),
                   Hold_Last_0_5s_MAE=hold.error.tail(10).abs().mean(),
                   prediction_RMSE=np.sqrt(np.mean((e[1:]-pred)**2)),
                   pid_signed_mean=np.mean(p),mlp_signed_mean=np.mean(u),total_signed_mean=np.mean(total),
                   pid_RMS=np.sqrt(np.mean(p**2)),mlp_RMS=np.sqrt(np.mean(u**2)),total_RMS=np.sqrt(np.mean(total**2)),
                   max_pid_u=g.pid_u.abs().max(),max_mlp_u=g.mlp_u.abs().max(),max_total_u=g.total_u.abs().max(),
                   MLP_saturation_fraction=np.mean(np.isclose(abs(u),.3)),
                   actual_initial=m["initial"][joint])
            for k in ["RMSE","MAE","Max_Error","Final_Error","Hold_Final_Error","prediction_RMSE",
                      "max_pid_u","max_mlp_u","max_total_u"]:
                assert_close(r[k],logged.loc[joint,k],d.name+" logged metric "+k)
            assert_close(r["Hold_Last_0_5s_MAE"], logged.loc[joint,"Hold_Last_0.5s_MAE"],d.name+" hold")
            rows.append(r);pair_e.append(e);pair_rmse.append(r["RMSE"])
        a = df[df.joint==JOINTS[0]].sort_values("planned_time").reset_index(drop=True)
        b = df[df.joint==JOINTS[1]].sort_values("planned_time").reset_index(drop=True)
        assert_close(a.actual_time,b.actual_time,d.name+" paired time")
        assert_close(a.command_time,b.command_time,d.name+" paired command time")
        overall.append(dict(run_id=d.name,stage=stage,alpha=alpha,
                            RMSE=np.sqrt(np.mean(np.asarray(pair_rmse)**2))))
        intervals=a.actual_time.diff().dropna()*1000
        timing.append(dict(run_id=d.name,stage=stage,alpha=alpha,
                           inference_mean_ms=a.inference_ms.mean(),inference_max_ms=a.inference_ms.max(),
                           feedback_mean_ms=intervals.mean(),feedback_max_ms=intervals.max(),
                           late_commands=int((a.command_time>a.planned_time+DT).sum())))
        manifest.append(dict(run_id=d.name,stage=stage,alpha=alpha,status=m["status"],
                             rows=len(df),initial_pan=m["initial"][JOINTS[0]],initial_roll=m["initial"][JOINTS[1]],
                             model_sha256=m["model_sha256"]))
        frames[d.name]=df

    table=pd.DataFrame(rows); ov=pd.DataFrame(overall); ti=pd.DataFrame(timing); runs=pd.DataFrame(manifest)
    for name,value in [("per_run_joint_metrics",table),("per_run_overall_rmse",ov),("per_run_timing",ti),("run_manifest",runs)]:
        value.to_csv(out/(name+".csv"),index=False)
    formal=table[table.stage=="formal"]; fov=ov[ov.stage=="formal"]; ft=ti[ti.stage=="formal"]
    summary=formal.groupby(["alpha","joint"]).agg(
        n=("RMSE","size"), RMSE_mean=("RMSE","mean"), RMSE_std=("RMSE","std"),
        MAE_mean=("MAE","mean"), Max_Error_mean=("Max_Error","mean"),
        Final_Error_mean=("Final_Error","mean"), Hold_Final_Error_mean=("Hold_Final_Error","mean"),
        Hold_Last_0_5s_MAE_mean=("Hold_Last_0_5s_MAE","mean"), prediction_RMSE_mean=("prediction_RMSE","mean"),
        initial_min=("actual_initial","min"),initial_max=("actual_initial","max")).reset_index()
    ref=summary[summary.alpha==0].set_index("joint").RMSE_mean
    summary["RMSE_improvement_pct"]=100*(1-summary.RMSE_mean/summary.joint.map(ref))
    os=fov.groupby("alpha").RMSE.agg(n="size",RMSE_mean="mean",RMSE_std="std").reset_index()
    os["RMSE_improvement_pct"]=100*(1-os.RMSE_mean/os.loc[os.alpha==0,"RMSE_mean"].iloc[0])
    comp=formal.groupby(["alpha","joint"]).agg(
        pid_signed_mean=("pid_signed_mean","mean"),mlp_signed_mean=("mlp_signed_mean","mean"),
        total_signed_mean=("total_signed_mean","mean"),pid_RMS_mean=("pid_RMS","mean"),
        mlp_RMS_mean=("mlp_RMS","mean"),total_RMS_mean=("total_RMS","mean"),
        max_total_u=("max_total_u","max"),MLP_saturation_fraction=("MLP_saturation_fraction","mean")).reset_index()
    ts=ft.groupby("alpha").agg(n=("run_id","size"),inference_mean_ms=("inference_mean_ms","mean"),
        inference_max_ms=("inference_max_ms","max"),feedback_mean_ms=("feedback_mean_ms","mean"),
        feedback_max_ms=("feedback_max_ms","max"),late_commands=("late_commands","sum")).reset_index()
    for name,value in [("formal_joint_summary",summary),("formal_overall_summary",os),
                       ("formal_compensation_summary",comp),("formal_timing_summary",ts),
                       ("pilot_metrics",table[table.stage=="pilot"])]:
        value.to_csv(out/(name+".csv"),index=False)
    check={"total_runs":len(dirs),"pilot_runs":int((runs.stage=="pilot").sum()),
           "formal_runs":len(fov),"formal_counts":{str(k):int(v) for k,v in fov.alpha.value_counts().items()},
           "planned_formal_counts":{"0.0":5,"0.5":5},"all_rows":int(runs.rows.sum()),
           "formal_rows":int(runs.loc[runs.stage=="formal","rows"].sum()),
           "checkpoint_SHA256_verified":True,"all_tracking_metrics_recalculated":True,
           "all_PID_MLP_commands_recalculated":True,"noncontrolled_initial_pose_consistent":True,
           "formal_late_commands":int(ft.late_commands.sum()),
           "note":"All included runs checked. Missing planned alpha=0.5 run if count=4. Noncontrolled joints logged only initially."}
    (out/"validation.json").write_text(json.dumps(check,indent=2),encoding="utf-8")
    return runs, table, fov, summary, os, comp, ts, frames


def validate_training(root,out):
    train=next((root/"training").glob("pid_residual_*_transfer_*"))
    tm=readj(train/"training_manifest.json")
    dataset=root/"dataset"/Path(tm["dataset_dir"]).name
    assert sha256(dataset/"manifest.json")==tm["dataset_manifest_sha256"]
    data={s:pd.read_csv(dataset/(s+".csv")) for s in ["train","val","test"]}
    assert [len(data[s]) for s in data]==[640,160,400]
    for a,b in [("train","val"),("val","test"),("train","test")]:
        assert set(data[a].run_id).isdisjoint(data[b].run_id)
    assert set(data["test"].duration_s)=={4.}
    assert set(data["train"].duration_s)==set(data["val"].duration_s)=={3.,5.}
    eva=next((root/"evaluation").glob("pid_residual_test_*"))
    manifest=readj(eva/"evaluation_manifest.json")
    best=[]
    for mode,method in [("finetuned","Finetuned B"),("scratch","Scratch B")]:
        ck=train/mode/"best_model.pth"
        assert sha256(ck)==manifest["checkpoints"][method]["sha256"]
        log=pd.read_csv(train/mode/"loss_history.csv")
        r=log.loc[log.val_loss.idxmin()]
        best.append(dict(method=method,best_epoch=int(r.epoch),best_val_MSE=r.val_loss,best_val_RMSE=r.val_loss**.5))
    pd.DataFrame(best).to_csv(out/"residual_training_best.csv",index=False)
    pred=pd.read_csv(eva/"predictions.csv")
    assert pred.run_id.tolist()==data["test"].run_id.tolist()
    assert_close(pred.time_next,data["test"].time_next,"validation test time")
    true=data["test"][["pan_error_next","roll_error_next"]].to_numpy()
    assert_close(pred[["pan_error_next","roll_error_next"]],true,"evaluation labels")
    methods=["Persistence","Constant Position","Original B","Finetuned B","Scratch B"]
    old=pd.read_csv(eva/"metrics.csv")
    for method in methods:
        prediction=pred[[method+"_pan_pred",method+"_roll_pred"]].to_numpy()
        if method=="Persistence":
            assert_close(prediction,data["test"][["pan_error_now","roll_error_now"]],"persistence")
        if method=="Constant Position":
            assert_close(prediction,data["test"][["pan_target_next","roll_target_next"]].to_numpy()-
                         data["test"][["pan_actual_now","roll_actual_now"]].to_numpy(),"constant")
        r=true-prediction
        expected=old[(old.method==method)&(old.joint=="overall")].iloc[0]
        assert_close(np.sqrt(np.mean(r**2)),expected.RMSE,"evaluation "+method)
    old.to_csv(out/"residual_prediction_metrics.csv",index=False)
    return old


def plots(out,runs,table,fov,summary,comp,frames,evals):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    colors=["#507099","#169b8b"]
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=False)
    names=JOINTS+["overall"]
    for i,name in enumerate(names):
        ax=axes[i]
        r=table[(table.stage=="formal")&(table.joint==name)] if i<2 else fov
        for n,alpha in enumerate([0.,.5]):
            vals=r[r.alpha==alpha].RMSE.to_numpy()
            ax.bar(n,vals.mean(),yerr=vals.std(ddof=1),color=colors[n],alpha=.75,capsize=4,width=.6)
            ax.scatter(n+np.linspace(-.1,.1,len(vals)),vals,color="#172a3a",s=17,zorder=3)
            ax.text(n,vals.mean()+vals.std(ddof=1)+.004,f"{vals.mean():.4f}\nn={len(vals)}",ha="center",fontsize=9)
        ax.set_xticks([0,1],["PID","PID + MLP"])
        ax.set_ylim(0,max(r.RMSE)*1.28)
        ax.set_title(["Shoulder pan","Wrist roll","Overall"][i])
        ax.set_ylabel("Tracking RMSE (deg)")
        ax.grid(axis="y",alpha=.25)
    fig.suptitle("Formal runs only | mean ± sample SD; individual runs")
    fig.tight_layout()
    save(fig,out/"01_formal_rmse")
    fig,axes=plt.subplots(2,2,figsize=(11,6))
    for i,joint in enumerate(JOINTS):
        for col,field in enumerate(["error","total_u"]):
            ax=axes[i,col]
            for k,alpha in enumerate([0.,.5]):
                ids=runs[(runs.stage=="formal")&(runs.alpha==alpha)].run_id
                traces=np.stack([frames[r][frames[r].joint==joint].sort_values("planned_time")[field].to_numpy() for r in ids])
                t=np.arange(traces.shape[1])*DT
                avg=traces.mean(axis=0);std=traces.std(axis=0,ddof=1)
                ax.plot(t,avg,color=colors[k],label="PID" if k==0 else "PID + MLP")
                ax.fill_between(t,avg-std,avg+std,color=colors[k],alpha=.13)
            ax.axvline(T,color="gray",linestyle=":")
            ax.axhline(0,color="gray",linewidth=.7)
            ax.set(title=joint+" "+("tracking error" if col==0 else "total compensation"),xlabel="Time (s)",ylabel="deg")
            ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle("Formal motion and hold | mean ± sample SD")
    fig.tight_layout()
    save(fig,out/"02_tracking_and_total_compensation")
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for i,joint in enumerate(JOINTS):
        ax=axes[i]; c=comp[comp.joint==joint].sort_values("alpha")
        ax.bar([0,1],c.pid_signed_mean,color=colors[0],label="PID compensation",width=.55)
        ax.bar([0,1],c.mlp_signed_mean,bottom=c.pid_signed_mean,color=colors[1],label="MLP compensation",width=.55)
        for pos,(_,row) in enumerate(c.iterrows()):
            ax.text(pos,row.total_signed_mean+.008,f"{row.total_signed_mean:.4f}",ha="center")
        ax.set_xticks([0,1],["PID","PID + MLP"])
        ax.set_title(joint); ax.set_ylabel("Mean signed compensation (deg)")
        ax.set_ylim(0,.48);ax.legend(fontsize=8);ax.grid(axis="y",alpha=.2)
    fig.suptitle("Motion phase: average signed control contributions")
    fig.tight_layout()
    save(fig,out/"03_compensation_components")
    e=evals[evals.joint=="overall"]
    fig,ax=plt.subplots(figsize=(9,4))
    bars=ax.bar(e.method,e.RMSE,color=["#8a9bb0","#8a9bb0","#c98465","#507099","#169b8b"])
    ax.bar_label(bars,fmt="%.4f",padding=3)
    ax.set(ylabel="Prediction RMSE (deg)",title="PID residual prediction | held-out 4 s, 400 samples")
    ax.set_ylim(0,e.RMSE.max()*1.2);ax.grid(axis="y",alpha=.2)
    ax.tick_params(axis="x",labelsize=9)
    fig.tight_layout()
    save(fig,out/"04_residual_prediction")


def save(fig,path):
    fig.savefig(str(path)+".png",dpi=260,bbox_inches="tight")
    fig.savefig(str(path)+".svg",bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mlp-dir",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    runs,table,fov,summary,os,comp,ts,frames=analyse(args.mlp_dir,args.out)
    eva=validate_training(args.mlp_dir,args.out)
    plots(args.out,runs,table,fov,summary,comp,frames,eva)
    print(os.to_string(index=False))
    print(summary.to_string(index=False))
    print("Completed:",args.out)
