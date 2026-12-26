#!/usr/bin/env python3
"""End-to-end analysis pipeline for trajectory judgments, metacognition, and gaze.

Run from this folder with ``python run_analysis.py``. The script reads the data tables, applies QC,
fits mixed models with R and stable ordinal
likelihoods, creates publication figures, and writes the Chinese result report.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo
from importlib.metadata import version as package_version
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE_DIR = ROOT / "cache"
OUT_DIR = ROOT / "outputs"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
LOG_DIR = OUT_DIR / "logs"
REPORT_DIR = OUT_DIR / "report"
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
SEED = int(CONFIG["random_seed"])
RNG = np.random.default_rng(SEED)
MODEL_INPUTS_UNCHANGED = False
CONDITIONS = CONFIG["conditions"]
OKABE_ITO = {"gravity": "#0072B2", "zero_gravity": "#D55E00", "ball": "#009E73", "position": "#CC79A7"}


def ensure_dirs() -> None:
    for p in (CACHE_DIR, TABLE_DIR, FIG_DIR, LOG_DIR, REPORT_DIR):
        p.mkdir(parents=True, exist_ok=True)


def write_log(message: str) -> None:
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with (LOG_DIR / "pipeline.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_csv(df: pd.DataFrame, name: str) -> Path:
    path = TABLE_DIR / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def paired_ci(x: np.ndarray, y: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float]:
    d = np.asarray(y, float) - np.asarray(x, float)
    d = d[np.isfinite(d)]
    mean = float(np.mean(d))
    if len(d) < 2:
        return mean, np.nan, np.nan
    se = stats.sem(d)
    q = stats.t.ppf((1 + confidence) / 2, len(d) - 1)
    return mean, mean - q * se, mean + q * se


def paired_effects(wide: pd.DataFrame, variable: str) -> dict:
    x = wide[f"{variable}_gravity"].to_numpy(float)
    y = wide[f"{variable}_zero_gravity"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    d = y - x
    t = stats.ttest_rel(y, x)
    try:
        w = stats.wilcoxon(y, x, zero_method="wilcox", alternative="two-sided")
        w_stat, w_p = float(w.statistic), float(w.pvalue)
    except ValueError:
        w_stat, w_p = np.nan, np.nan
    mean_diff, lo, hi = paired_ci(x, y)
    dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 0 else np.nan
    positive = np.sum(d > 0); negative = np.sum(d < 0)
    rank_biserial = (positive - negative) / max(1, positive + negative)
    return {
        "metric": variable, "n": len(d),
        "gravity_mean": np.mean(x), "gravity_sd": np.std(x, ddof=1),
        "zero_gravity_mean": np.mean(y), "zero_gravity_sd": np.std(y, ddof=1),
        "difference_zero_minus_gravity": mean_diff, "ci95_low": lo, "ci95_high": hi,
        "paired_t": t.statistic, "paired_t_p": t.pvalue, "cohens_dz": dz,
        "wilcoxon_w": w_stat, "wilcoxon_p": w_p, "rank_biserial_sign": rank_biserial,
    }


def type2_auc(g: pd.DataFrame) -> float:
    if g["correct"].nunique() < 2 or g["confidence"].nunique() < 2:
        return np.nan
    return float(roc_auc_score(g["correct"], g["confidence"]))


def load_behavior():
    qc = pd.read_csv(DATA / "behavior_qc.csv")
    trial = pd.read_csv(DATA / "trial_model.csv", float_precision="round_trip")
    trial["trial_c2"] = trial.trial_c ** 2
    trial["answer_rt"] = np.exp(trial.log_answer_rt)
    trial["confidence_rt"] = np.exp(trial.log_confidence_rt)
    trial["valid_response"] = trial.correct.notna()
    trial["confidence_valid"] = trial.confidence.notna()
    bq = CONFIG["behavior_qc"]; aq = CONFIG["auc_qc"]
    qc["condition_behavior_pass"] = (qc.n_valid >= bq["minimum_valid_trials_per_condition"]) & (qc.n_correct >= bq["minimum_correct_trials_per_condition"]) & (qc.n_error >= bq["minimum_error_trials_per_condition"])
    qc["condition_auc_pass"] = (qc.n_confidence >= aq["minimum_confidence_trials_per_condition"]) & (qc.n_conf_correct >= aq["minimum_correct_trials_per_condition"]) & (qc.n_conf_error >= aq["minimum_error_trials_per_condition"])
    subj_qc = qc.groupby("subject").agg(behavior_included=("condition_behavior_pass","all"), auc_included=("condition_auc_pass","all"), conditions=("condition","nunique")).reset_index()
    subj_qc["behavior_included"] &= subj_qc["conditions"].eq(2)
    subj_qc["auc_included"] &= subj_qc["conditions"].eq(2) & subj_qc["behavior_included"]
    trial = trial.merge(subj_qc[["subject","behavior_included","auc_included"]], on="subject", how="left")
    trial["behavior_included"] = trial["behavior_included"].astype(int)
    trial["auc_included"] = trial["auc_included"].astype(int)
    trial["confidence_between"] = trial.groupby("subject")["confidence"].transform("mean")
    trial["confidence_within"] = trial["confidence"] - trial["confidence_between"]
    return trial, qc.merge(subj_qc, on="subject", how="left")


def summarize_behavior(trial: pd.DataFrame, qc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    core = trial[trial.behavior_included.eq(1)].copy()
    summaries=[]
    for (subject,condition),g in core.groupby(["subject","condition"],observed=True):
        v=g[g.valid_response]; c=g[g.confidence_valid]
        summaries.append({"subject":subject,"condition":condition,"accuracy":v.correct.mean(),
                          "answer_rt_median":v.answer_rt.median(),"answer_rt_mean":v.answer_rt.mean(),
                          "confidence_mean":c.confidence.mean(),"confidence_rt_median":c.confidence_rt.median(),
                          "auc":type2_auc(c) if bool(g.auc_included.iloc[0]) else np.nan,
                          "n_valid":len(v),"n_confidence":len(c)})
    summary=pd.DataFrame(summaries)
    wide=summary.pivot(index="subject",columns="condition",values=["accuracy","answer_rt_median","answer_rt_mean","confidence_mean","confidence_rt_median","auc"]) 
    wide.columns=[f"{a}_{b}" for a,b in wide.columns]
    wide=wide.reset_index()
    effects=pd.DataFrame([paired_effects(wide,m) for m in ["accuracy","answer_rt_median","answer_rt_mean","confidence_mean","confidence_rt_median","auc"]])
    effects["p_bh"] = multipletests(effects["paired_t_p"].fillna(1),method="fdr_bh")[1]
    return summary, effects


def process_eye():
    qc = pd.read_csv(DATA / "eye_qc.csv")
    regions = pd.read_csv(DATA / "eye_tracking_metrics.csv", float_precision="round_trip")
    eq=CONFIG["eye_qc"]
    qc["condition_primary_pass"]=(qc.non_gap_coverage>=eq["primary_non_gap_coverage"])&(qc.fixation_events>=eq["minimum_fixation_events_per_condition"])
    for threshold in eq["sensitivity_non_gap_coverage"]:
        qc[f"condition_pass_{int(threshold*100)}"]=(qc.non_gap_coverage>=threshold)&(qc.fixation_events>=eq["minimum_fixation_events_per_condition"])
    sq=qc.groupby("subject").agg(eye_included=("condition_primary_pass","all"),conditions=("condition","nunique"),
                                  min_coverage=("non_gap_coverage","min"),total_events=("fixation_events","sum")).reset_index()
    sq["eye_included"] &= sq.conditions.eq(2)
    for threshold in eq["sensitivity_non_gap_coverage"]:
        col=f"condition_pass_{int(threshold*100)}"
        flag=f"eye_included_{int(threshold*100)}"
        z=qc.groupby("subject")[col].all().rename(flag).reset_index()
        sq=sq.merge(z,on="subject",how="left")
        sq[flag]=sq[flag].fillna(False)&sq["conditions"].eq(2)
    regions = regions.merge(sq[["subject", "eye_included"]], on="subject")
    met = regions.loc[regions.eye_included].drop(columns="eye_included").copy()
    met["mean_fixation_time"] = met.total_fixation_time / met.fixation_count
    total = met.groupby(["subject", "condition"]).total_fixation_time.transform("sum")
    met["fixation_time_ratio"] = met.total_fixation_time / total
    eps=1e-5
    if not met.empty:
        met["fixation_time_ratio_logit"]=np.log(np.clip(met.fixation_time_ratio,eps,1-eps)/(1-np.clip(met.fixation_time_ratio,eps,1-eps)))
        for c in ["total_fixation_time","fixation_count","mean_fixation_time"]: met[f"{c}_log1p"]=np.log1p(met[c])
    return regions, qc.merge(sq, on="subject"), met


def build_dyads(events, behavior_summary):
    auc = behavior_summary[["subject", "condition", "auc"]].dropna()
    subjects = sorted(set(auc.subject) & set(events.loc[events.eye_included, "subject"]))
    counts = pd.read_csv(DATA / "scanpath_counts.csv")
    keys = ["subject", "condition", "dyad"]
    counts = counts.set_index(keys)["count"]
    states = [region + "_" + duration for region in ["ball", "position"] for duration in ["MED", "LONG"]]
    labels = [a + "->" + b for a in states for b in states]
    index = pd.MultiIndex.from_product([subjects, CONDITIONS, labels], names=keys)
    duration_rows = counts.reindex(index, fill_value=0).reset_index()
    collapsed = duration_rows.copy()
    collapsed["dyad"] = collapsed.dyad.str.replace("_(MED|LONG)", "", regex=True)
    event_rows = collapsed.groupby(keys, sort=False, as_index=False)["count"].sum()
    for rows in (event_rows, duration_rows):
        rows["total_transitions"] = rows.groupby(keys[:2])["count"].transform("sum")
        rows["rate"] = rows["count"] / rows.total_transitions
    totals = event_rows.groupby("subject")["count"].sum().rename("dyad_total").reset_index()
    threshold=float(totals.dyad_total.mean()-CONFIG["spam_dsm_qc"]["dyad_total_sd_cutoff"]*totals.dyad_total.std(ddof=1))
    totals["spam_included"]=totals.dyad_total>=threshold
    totals["m_minus_2sd_threshold"]=threshold
    er=pd.DataFrame(event_rows).merge(totals,on="subject").query("spam_included")
    dr=pd.DataFrame(duration_rows).merge(totals,on="subject").query("spam_included")
    er=er.merge(auc,on=["subject","condition"],how="left"); dr=dr.merge(auc,on=["subject","condition"],how="left")
    return er,dr,totals,auc


def permutation_difference(x: np.ndarray,y: np.ndarray,n_perm:int) -> tuple[float,float]:
    x=np.asarray(x,float);y=np.asarray(y,float);x=x[np.isfinite(x)];y=y[np.isfinite(y)]
    obs=float(np.mean(x)-np.mean(y)); pooled=np.r_[x,y]; nx=len(x)
    if nx<2 or len(y)<2:return obs,np.nan
    exceed=0
    for _ in range(n_perm):
        p=RNG.permutation(pooled); diff=np.mean(p[:nx])-np.mean(p[nx:])
        exceed+=abs(diff)>=abs(obs)
    return obs,(exceed+1)/(n_perm+1)


def analyze_dsm(df: pd.DataFrame, representation: str) -> tuple[pd.DataFrame,pd.DataFrame]:
    rows=[]; continuous=[]; n_perm=int(CONFIG["spam_dsm_qc"]["permutations"])
    for cond,gc in df.groupby("condition"):
        q1,q3=gc[["subject","auc"]].drop_duplicates().auc.quantile([.25,.75])
        group_auc=gc[["subject","auc"]].drop_duplicates()
        group_auc["group"]=np.where(group_auc.auc<q1,"Low",np.where(group_auc.auc>q3,"High","Middle/tie"))
        z=gc.merge(group_auc,on=["subject","auc"],how="left")
        for dyad,g in z.groupby("dyad"):
            hi=g.loc[g.group.eq("High"),"rate"].to_numpy();lo=g.loc[g.group.eq("Low"),"rate"].to_numpy()
            diff,p=permutation_difference(hi,lo,n_perm)
            wt=stats.ttest_ind(hi,lo,equal_var=False,nan_policy="omit")
            rows.append({"representation":representation,"condition":cond,"dyad":dyad,"q1":q1,"q3":q3,
                         "n_high":np.isfinite(hi).sum(),"n_low":np.isfinite(lo).sum(),"high_mean_rate":np.nanmean(hi),"low_mean_rate":np.nanmean(lo),
                         "high_minus_low":diff,"permutation_p":p,"welch_t":wt.statistic,"welch_p":wt.pvalue})
            gg=g[["rate","auc"]].dropna()
            if len(gg)>=20 and gg.auc.nunique()>2:
                m=OLS.from_formula("rate ~ auc",data=gg).fit(cov_type="HC3")
                continuous.append({"representation":representation,"condition":cond,"dyad":dyad,"n":len(gg),"auc_slope":m.params.get("auc",np.nan),"robust_se":m.bse.get("auc",np.nan),"p_value":m.pvalues.get("auc",np.nan),"r_squared":m.rsquared})
    res=pd.DataFrame(rows); cont=pd.DataFrame(continuous)
    if not res.empty:
        res["permutation_p_fdr"]=res.groupby(["representation","condition"])["permutation_p"].transform(lambda p:multipletests(p.fillna(1),method="fdr_bh")[1])
    if not cont.empty:
        cont["p_fdr"]=cont.groupby(["representation","condition"])["p_value"].transform(lambda p:multipletests(p.fillna(1),method="fdr_bh")[1])
    return res,cont


def prepare_r_input(trial: pd.DataFrame, eye_metrics: pd.DataFrame) -> Path:
    global MODEL_INPUTS_UNCHANGED
    cols=["subject","condition","correct","confidence","confidence_within","confidence_between","velocity","size_pair","target","trial_c","trial_c2",
          "log_answer_rt","log_confidence_rt","occlusion_hidden_c","behavior_included"]
    d=trial[cols].copy()
    old_inputs = [CACHE_DIR/'behavior_model_input.csv', CACHE_DIR/'eye_metrics_model_input.csv']
    unchanged = []
    for path, current in zip(old_inputs,[d,eye_metrics]):
        try:
            old=pd.read_csv(path,dtype={'subject':str})
            pd.testing.assert_frame_equal(old.reset_index(drop=True),current.reset_index(drop=True),
                                          check_dtype=False,rtol=1e-10,atol=1e-12)
            unchanged.append(True)
        except (FileNotFoundError,AssertionError,ValueError):
            unchanged.append(False)
    MODEL_INPUTS_UNCHANGED = all(unchanged)
    path=CACHE_DIR/"behavior_model_input.csv"; d.to_csv(path,index=False)
    eye_metrics.to_csv(CACHE_DIR/"eye_metrics_model_input.csv",index=False)
    return path


def run_r_models(input_path: Path, reuse: bool=False) -> None:
    state_path=CACHE_DIR/'model_state.json'
    if reuse:
        state=json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else {}
        if not MODEL_INPUTS_UNCHANGED or state.get('r_script_mtime_ns') != (ROOT/'r_models.R').stat().st_mtime_ns:
            raise RuntimeError('Requested model reuse but model input or R specification changed; run without --reuse-models')
        required=['behavior_mixed_model_coefficients.csv','behavior_model_diagnostics.csv',
                  'eye_mixed_model_coefficients.csv','eye_model_diagnostics.csv']
        if not all((TABLE_DIR/p).exists() for p in required):
            raise RuntimeError('Requested model reuse but required outputs are missing')
        write_log('Reusing completed R models after direct input-table equality check')
        return
    rscript=shutil.which("Rscript")
    if not rscript:
        save_csv(pd.DataFrame([{"status":"not_run","reason":"Rscript not found; install R, lme4, and ordinal"}]),"r_model_status.csv")
        write_log("Rscript not found; mixed models skipped")
        raise RuntimeError('Rscript is required for the requested complete analysis')
    probe=subprocess.run([rscript,"-e","quit(status=ifelse(requireNamespace('lme4',quietly=TRUE)&&requireNamespace('ordinal',quietly=TRUE),0,2))"])
    if probe.returncode!=0:
        save_csv(pd.DataFrame([{"status":"not_run","reason":"Required R packages lme4/ordinal unavailable"}]),"r_model_status.csv")
        raise RuntimeError('R packages lme4 and ordinal are required')
    import ordinal_workflow
    ordinal_workflow.ensure(ROOT,'confidence',write_log)
    ordinal_workflow.ensure(ROOT,'bias',write_log)
    cmd=[rscript,str(ROOT/"r_models.R"),str(input_path),str(TABLE_DIR)]
    write_log("Fitting R mixed models")
    with (LOG_DIR/'r_models_stdout.log').open('w',encoding='utf-8') as out, (LOG_DIR/'r_models_stderr.log').open('w',encoding='utf-8') as err:
        proc=subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=err)
    public_command = "Rscript r_models.R cache/behavior_model_input.csv outputs/tables"
    save_csv(pd.DataFrame([{"status":"success" if proc.returncode==0 else "failed","return_code":proc.returncode,"command":public_command}]),"r_model_status.csv")
    if proc.returncode!=0: raise RuntimeError(f"R models failed; see {LOG_DIR/'r_models_stderr.log'}")
    state_path.write_text(json.dumps({'r_script_mtime_ns':(ROOT/'r_models.R').stat().st_mtime_ns,
                                     'status':'completed','behavior_rows':len(pd.read_csv(input_path))}),encoding='utf-8')


def normalize_model_diagnostics() -> None:
    for name in ["behavior_model_diagnostics.csv","eye_model_diagnostics.csv"]:
        path=TABLE_DIR/name
        if not path.exists(): continue
        d=pd.read_csv(path)
        if d.empty or "model" not in d: continue
        rows=[]
        for model,g in d.groupby("model",sort=False):
            row=g.iloc[0].to_dict()
            row["formula"]=" ".join(dict.fromkeys(g["formula"].dropna().astype(str)))
            if ("fallback_reason" not in row or pd.isna(row.get("fallback_reason"))) and float(row.get("formula_index",1))>1:
                row["fallback_reason"]="Full/uncorrelated random structure was singular or non-convergent; retained the first acceptable fallback."
            rows.append(row)
        pd.DataFrame(rows).to_csv(path,index=False,encoding="utf-8-sig")


def setup_plot_style() -> None:
    mpl.rcParams.update({
        "font.family":"sans-serif","font.sans-serif":["Arial","Microsoft YaHei","DejaVu Sans"],
        "font.size":8,"axes.labelsize":8.5,"axes.titlesize":9,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
        "legend.fontsize":7.5,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.7,
        "xtick.major.width":0.6,"ytick.major.width":0.6,"savefig.facecolor":"white","pdf.fonttype":42,"ps.fonttype":42,
    })


def export_figure(fig: plt.Figure,name: str) -> None:
    dpi=int(CONFIG["figure_dpi"])
    fig.savefig(FIG_DIR/f"{name}.png",dpi=dpi,bbox_inches="tight",facecolor="white")
    fig.savefig(FIG_DIR/f"{name}.pdf",bbox_inches="tight",facecolor="white")
    fig.savefig(FIG_DIR/f"{name}.svg",bbox_inches="tight",facecolor="white")
    plt.close(fig)


def add_panel_label(ax: plt.Axes,label: str) -> None:
    ax.text(-.15,1.07,label,transform=ax.transAxes,fontweight="bold",fontsize=10,va="top")


def paired_panel(ax:plt.Axes,summary:pd.DataFrame,metric:str,ylabel:str) -> None:
    w=summary.pivot(index="subject",columns="condition",values=metric).dropna()
    x=np.array([0,1]);
    for _,r in w.iterrows(): ax.plot(x,[r.gravity,r.zero_gravity],color="#9E9E9E",alpha=.18,lw=.45,zorder=1)
    jitter=RNG.normal(0,.035,(len(w),2))
    ax.scatter(np.zeros(len(w))+jitter[:,0],w.gravity,s=8,color=OKABE_ITO["gravity"],alpha=.42,edgecolors="none",zorder=2)
    ax.scatter(np.ones(len(w))+jitter[:,1],w.zero_gravity,s=8,color=OKABE_ITO["zero_gravity"],alpha=.42,edgecolors="none",zorder=2)
    for i,c in enumerate(CONDITIONS):
        v=w[c].to_numpy(); mean=np.mean(v);ci=stats.t.interval(.95,len(v)-1,loc=mean,scale=stats.sem(v))
        ax.errorbar(i,mean,yerr=[[mean-ci[0]],[ci[1]-mean]],fmt="o",ms=5,color="black",mfc="white",mew=1,capsize=3,zorder=4)
    ax.set_xticks(x,["Gravity","Zero gravity"]);ax.set_ylabel(ylabel);ax.set_title(f"n = {len(w)}")


def make_behavior_figure(summary:pd.DataFrame) -> None:
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),constrained_layout=True)
    specs=[("accuracy","Accuracy"),("answer_rt_median","Median decision RT (ms)"),("confidence_mean","Mean confidence (1-7)"),("auc","Type-2 ROC AUC")]
    for label,ax,(metric,ylabel) in zip("ABCD",axes.ravel(),specs):
        paired_panel(ax,summary,metric,ylabel);add_panel_label(ax,label)
        if metric in ["accuracy","auc"]: ax.axhline(.5,color="#777777",ls="--",lw=.6,zorder=0)
    export_figure(fig,"Figure_1_behavior_and_metacognition")


def make_eye_figure(eye_metrics:pd.DataFrame) -> None:
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.5),constrained_layout=True)
    specs=[("fixation_time_ratio","Fixation-time proportion"),("total_fixation_time","Total fixation time (s)"),
           ("fixation_count","Fixation-event count"),("mean_fixation_time","Mean fixation duration (s)")]
    for label,ax,(metric,ylabel) in zip("ABCD",axes.ravel(),specs):
        z=eye_metrics.groupby(["subject","condition","region"],observed=True)[metric].mean().reset_index()
        s=z.groupby(["condition","region"])[metric].agg(["mean","sem"]).reset_index()
        for j,cond in enumerate(CONDITIONS):
            q=s[s.condition.eq(cond)]
            xpos=np.array([0,1])+(j-.5)*.16
            ax.errorbar(xpos,q["mean"],yerr=1.96*q["sem"],fmt="o-",capsize=3,color=OKABE_ITO[cond],label=cond.replace("_"," "))
        ax.set_xticks([0,1],["Ball region","Position region"]);ax.set_ylabel(ylabel);add_panel_label(ax,label)
        if label=="A":ax.legend(frameon=False)
    export_figure(fig,"Figure_4_gaze_allocation")


def make_spam_figure(event_res:pd.DataFrame,duration_res:pd.DataFrame,continuous:pd.DataFrame) -> None:
    # Extra vertical space keeps long duration-dyad labels and panel letters
    # separated in both the raster and vector publication exports.
    fig=plt.figure(figsize=(7.1,7.2),constrained_layout=False)
    gs=fig.add_gridspec(2,2,height_ratios=[1,1.25],left=.20,right=.98,
                        bottom=.08,top=.94,wspace=.48,hspace=.58)
    for idx,cond in enumerate(CONDITIONS):
        ax=fig.add_subplot(gs[0,idx]);z=event_res[event_res.condition.eq(cond)].set_index("dyad").reindex(["ball->ball","ball->position","position->ball","position->position"])
        vals=z.high_minus_low.to_numpy().reshape(2,2);norm=TwoSlopeNorm(vcenter=0,vmin=min(-1e-5,np.nanmin(vals)),vmax=max(1e-5,np.nanmax(vals)))
        im=ax.imshow(vals,cmap="PuOr",norm=norm)
        ax.set_xticks([0,1],["Ball","Position"]);ax.set_yticks([0,1],["Ball","Position"]);ax.set_xlabel("To");ax.set_ylabel("From");ax.set_title(cond.replace("_"," ").title()+" event dyads")
        for i in range(2):
            for j in range(2): ax.text(j,i,f"{vals[i,j]:.3f}",ha="center",va="center",fontsize=7)
        fig.colorbar(im,ax=ax,shrink=.68,label="High - low AUC rate");add_panel_label(ax,"AB"[idx])
    ax=fig.add_subplot(gs[1,0]);z=duration_res.sort_values("permutation_p_fdr").head(12).sort_values("high_minus_low")
    colors=[OKABE_ITO[c] for c in z.condition]
    ax.barh(np.arange(len(z)),z.high_minus_low,color=colors,alpha=.8)
    ax.axvline(0,color="black",lw=.7);ax.set_yticks(np.arange(len(z)),[f"{r.condition[:1].upper()} | {r.dyad}" for r in z.itertuples()],fontsize=5.8);ax.set_xlabel("High - low AUC normalized dyad rate");ax.set_title("Duration-dyad group contrasts",pad=10);ax.text(-.28,1.10,"C",transform=ax.transAxes,fontsize=10,fontweight="bold",va="top")
    ax=fig.add_subplot(gs[1,1]);z=continuous.sort_values("p_fdr").head(12).sort_values("auc_slope")
    colors=[OKABE_ITO[c] for c in z.condition]
    ax.barh(np.arange(len(z)),z.auc_slope,color=colors,alpha=.8);ax.axvline(0,color="black",lw=.7)
    ax.set_yticks(np.arange(len(z)),[f"{r.condition[:1].upper()} | {r.dyad}" for r in z.itertuples()],fontsize=5.8);ax.set_xlabel("Continuous AUC slope");ax.set_title("Continuous-AUC associations",pad=10);ax.text(-.28,1.10,"D",transform=ax.transAxes,fontsize=10,fontweight="bold",va="top")
    export_figure(fig,"Figure_5_SPAM_DSM_exploratory")


def make_diagnostic_figure(trial:pd.DataFrame,eye_qc:pd.DataFrame,dyad_totals:pd.DataFrame) -> None:
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.4),constrained_layout=True)
    ax=axes[0,0];d=trial[trial.behavior_included.eq(1)&trial.answer_rt.notna()]
    for cond in CONDITIONS: ax.hist(np.log(d.loc[d.condition.eq(cond),"answer_rt"]),bins=45,density=True,histtype="step",lw=1.2,color=OKABE_ITO[cond],label=cond.replace("_"," "))
    ax.set_xlabel("Log decision RT (ms)");ax.set_ylabel("Density");ax.legend(frameon=False);add_panel_label(ax,"A")
    ax=axes[0,1];q=eye_qc.drop_duplicates("subject")
    ax.hist(q.min_coverage,bins=np.linspace(0,1,31),color="#56B4E9",edgecolor="white");ax.axvline(.5,color="#D55E00",ls="--",label="Primary threshold");ax.set_xlabel("Minimum condition non-gap coverage");ax.set_ylabel("Participants");ax.legend(frameon=False);add_panel_label(ax,"B")
    ax=axes[1,0];ax.hist(dyad_totals.dyad_total,bins=35,color="#009E73",edgecolor="white");thr=dyad_totals.m_minus_2sd_threshold.iloc[0];ax.axvline(thr,color="#D55E00",ls="--",label=f"M - 2SD = {thr:.1f}");ax.set_xlabel("Total usable dyads");ax.set_ylabel("Participants");ax.legend(frameon=False);add_panel_label(ax,"C")
    ax=axes[1,1];counts=pd.Series({"Behavior included":trial.drop_duplicates("subject").behavior_included.sum(),"Eye included":q.eye_included.sum(),"SPAM/DSM included":dyad_totals.spam_included.sum()})
    ax.barh(counts.index,counts.values,color=["#0072B2","#CC79A7","#E69F00"]);ax.set_xlabel("Participants");
    for i,v in enumerate(counts):ax.text(v+2,i,str(int(v)),va="center");add_panel_label(ax,"D")
    export_figure(fig,"Figure_S1_quality_control_and_diagnostics")


def sample_flow(trial:pd.DataFrame,eye_qc:pd.DataFrame,dyad_totals:pd.DataFrame) -> pd.DataFrame:
    s=trial.drop_duplicates("subject")[["subject","behavior_included","auc_included"]]
    e=eye_qc.drop_duplicates("subject")[["subject","eye_included","eye_included_40","eye_included_60"]]
    x=s.merge(e,on="subject",how="outer").merge(dyad_totals[["subject","spam_included"]],on="subject",how="left")
    rows=[
        ("Matched behavior-eye files",len(x)),
        ("Behavior QC included",int(x.behavior_included.fillna(False).sum())),
        ("AUC QC included",int(x.auc_included.fillna(False).sum())),
        ("Eye QC included (50%)",int(x.eye_included.fillna(False).sum())),
        ("Eye QC included (40% sensitivity)",int(x.eye_included_40.fillna(False).sum())),
        ("Eye QC included (60% sensitivity)",int(x.eye_included_60.fillna(False).sum())),
        ("SPAM/DSM M-2SD included",int(x.spam_included.fillna(False).sum())),
    ]
    return pd.DataFrame(rows,columns=["stage","n"])


def write_runtime_manifest(participants:list[str]) -> None:
    info={"timestamp":datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),"python":sys.version,"platform":platform.platform(),
          "participants":len(participants),"random_seed":SEED,"command":" ".join(sys.argv)}
    info['python_packages']={name:package_version(name) for name in ['numpy','pandas','scipy','statsmodels','scikit-learn','matplotlib','python-calamine','python-docx']}
    info['analysis_scope']='Behavior, metacognition, gaze allocation, scanpaths, and questionnaire analyses'
    info['scanpath_bootstrap']={
        'seed':SEED+3,'resamples':3500,'random_stream':'reinitialized for each metric',
        'contrast_order':['permutation_p_fdr','dyad'],
    }
    try:
        rp=subprocess.run([shutil.which("Rscript") or "Rscript","--version"],capture_output=True,text=True)
        info['r_version']=(rp.stdout+rp.stderr).strip()
    except Exception: info["r_version"]="not available"
    (OUT_DIR/"runtime_manifest.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")


def robustness_tables(trial:pd.DataFrame,summary:pd.DataFrame,eye_events:pd.DataFrame,eye_qc:pd.DataFrame) -> None:
    d=trial[trial.behavior_included.eq(1)].copy();lo,hi=CONFIG["rt_sensitivity_ms"]
    rt=d[d.valid_response & d.answer_rt.between(lo,hi)].groupby(["subject","condition"]).answer_rt.median().unstack().dropna()
    rt_eff=paired_ci(rt.gravity,rt.zero_gravity)
    save_csv(pd.DataFrame([{"analysis":"decision_rt_restricted","lower_ms":lo,"upper_ms":hi,"n":len(rt),"zero_minus_gravity":rt_eff[0],"ci95_low":rt_eff[1],"ci95_high":rt_eff[2],"paired_p":stats.ttest_rel(rt.zero_gravity,rt.gravity).pvalue}]),"rt_sensitivity.csv")
    corr=[]
    for cond,g in summary.groupby("condition"):
        z=g[["accuracy","auc"]].dropna();r,p=stats.pearsonr(z.accuracy,z.auc);rs,ps=stats.spearmanr(z.accuracy,z.auc)
        corr.append({"condition":cond,"n":len(z),"pearson_r":r,"pearson_p":p,"spearman_rho":rs,"spearman_p":ps})
    save_csv(pd.DataFrame(corr),"accuracy_auc_correlations.csv")
    option = pd.read_csv(DATA / "stimulus_summary.csv")
    save_csv(option,"stimulus_generation_checks.csv")
    # Leave-one-participant-out stability of paired condition effects.
    loo=[]
    for metric in ["accuracy","answer_rt_median","confidence_mean","auc"]:
        w=summary.pivot(index="subject",columns="condition",values=metric).dropna();diff=w.zero_gravity-w.gravity
        estimates=[diff.drop(i).mean() for i in diff.index]
        loo.append({"metric":metric,"full_difference":diff.mean(),"loo_min":np.min(estimates),"loo_max":np.max(estimates),"sign_stable":bool(np.all(np.sign(estimates)==np.sign(diff.mean())))})
    save_csv(pd.DataFrame(loo),"leave_one_subject_out_stability.csv")
    # Eye threshold sensitivity: direct within-participant change in the share
    # of fixation time allocated to the position AOI.  Because the ball and
    # position shares sum to one, this is the clearest single-scale expression
    # of the same reallocation pattern on an interpretable percentage-point scale.
    sens=[];eq=eye_qc.drop_duplicates("subject")
    for pct,col in [(40,"eye_included_40"),(50,"eye_included"),(60,"eye_included_60")]:
        ids=set(eq.loc[eq[col].fillna(False),"subject"]);ev=eye_events[eye_events.subject.isin(ids)].copy()
        m = ev.rename(columns={"total_fixation_time": "dur"})
        m["ratio"]=m.dur/m.groupby(["subject","condition"]).dur.transform("sum")
        w=m.pivot(index="subject",columns=["condition","region"],values="ratio").dropna()
        if len(w):
            change=(w[("zero_gravity","position")]-w[("gravity","position")])*100
            ci=stats.t.interval(.95,len(change)-1,loc=change.mean(),scale=stats.sem(change))
            t=stats.ttest_1samp(change,0)
            sens.append({"coverage_threshold":pct/100,"n":len(change),
                         "position_share_change_pp":change.mean(),
                         "ci95_low_pp":ci[0],"ci95_high_pp":ci[1],
                         "t":t.statistic,"p":t.pvalue})
    save_csv(pd.DataFrame(sens),"eye_coverage_threshold_sensitivity.csv")


def main() -> None:
    parser=argparse.ArgumentParser()
    for flag in ['skip-models','reuse-models','skip-report','skip-figures','skip-simulations','skip-questionnaire']:
        parser.add_argument('--'+flag,action='store_true')
    args=parser.parse_args()
    ensure_dirs();setup_plot_style();(LOG_DIR/"pipeline.log").write_text("",encoding="utf-8")
    trial, qc = load_behavior()
    participants = sorted(qc.subject.unique())
    write_runtime_manifest(participants)
    save_csv(qc, "behavior_qc_by_condition.csv")
    summary,effects=summarize_behavior(trial,qc)
    import metacognition_analysis
    summary,effects=metacognition_analysis.extend_summary(sys.modules[__name__],trial,summary,qc)
    save_csv(summary,"participant_condition_summary.csv");save_csv(effects,"paired_condition_effects.csv")
    write_log(f"Behavior included: {trial.drop_duplicates('subject').behavior_included.sum()}; AUC included: {trial.drop_duplicates('subject').auc_included.sum()}")
    events,eye_qc,eye_metrics=process_eye();save_csv(eye_qc,"eye_qc_by_condition.csv");save_csv(eye_metrics,"eye_metrics_subject_condition_region.csv")
    er,dr,totals,auc=build_dyads(events,summary);save_csv(er,"event_dyad_subject_rates.csv");save_csv(dr,"duration_dyad_subject_rates.csv");save_csv(totals,"spam_dsm_dyad_qc.csv")
    event_res,event_cont=analyze_dsm(er,"event");dur_res,dur_cont=analyze_dsm(dr,"duration");dsm=pd.concat([event_res,dur_res],ignore_index=True);cont=pd.concat([event_cont,dur_cont],ignore_index=True)
    save_csv(dsm,"dsm_results_all.csv");save_csv(cont,"dsm_continuous_auc_sensitivity.csv")
    metacognition_analysis.extend_dsm(sys.modules[__name__],events,summary,(dsm,cont,er,dr,totals))
    support=[]
    for rep,df in [("event",er),("duration",dr)]:
        for (cond,dyad),g in df.groupby(["condition","dyad"]):support.append({"representation":rep,"condition":cond,"dyad":dyad,"n_participants":g.subject.nunique(),"s_support":(g['count']>0).mean(),"i_support_total":g['count'].sum(),"mean_normalized_i_support":g.rate.mean()})
    save_csv(pd.DataFrame(support),"spam_support_summary.csv")
    flow=sample_flow(qc,eye_qc,totals);save_csv(flow,"sample_flow.csv");robustness_tables(trial,summary,events,eye_qc)
    model_input=prepare_r_input(trial,eye_metrics)
    if not args.skip_models:
        run_r_models(model_input,reuse=args.reuse_models)
    normalize_model_diagnostics()
    metacognition_analysis.coupling_interpretation(sys.modules[__name__])
    if not args.skip_questionnaire:
        # Principal comparisons: Q13 groups in gravity; Q14 groups in zero gravity.
        # Both comparisons include all ten endpoints and the four metacognitive measures.
        cmd=[sys.executable,str(ROOT/'questionnaire_public/analyze_questionnaire.py')]
        proc=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,encoding='utf-8',errors='replace')
        (LOG_DIR/'questionnaire_stdout.log').write_text(proc.stdout,encoding='utf-8')
        (LOG_DIR/'questionnaire_stderr.log').write_text(proc.stderr,encoding='utf-8')
        if proc.returncode:raise RuntimeError('Questionnaire analysis failed: '+proc.stderr)
        # Additional paired-condition interaction tests are reported separately in S14.
        import questionnaire_moderation
        questionnaire_moderation.run(ROOT, reuse=args.reuse_models, skip_models=args.skip_models)
    if not args.skip_simulations:
        import design_simulations
        design_simulations.run(ROOT,write_log)
    # Generate the fixed 183-mm Nature-style figure system after all source
    # tables and model diagnostics are available.
    if not args.skip_figures:
        import nature_figures
        nature_figures.generate_all()
    summary_json={"matched":len(participants),"behavior_included":int(flow.loc[flow.stage.eq('Behavior QC included'),'n'].iloc[0]),"auc_included":int(flow.loc[flow.stage.eq('AUC QC included'),'n'].iloc[0]),"eye_included":int(flow.loc[flow.stage.eq('Eye QC included (50%)'),'n'].iloc[0]),"spam_included":int(flow.loc[flow.stage.eq('SPAM/DSM M-2SD included'),'n'].iloc[0]),"significant_dsm_fdr":int((dsm.permutation_p_fdr<.05).sum())}
    sf=pd.read_csv(TABLE_DIR/'metad_sample_flow.csv')
    summary_json['finite_paired_by_metric']={row.metric:int(row.finite_paired) for row in sf.itertuples()}
    summary_json['workflow_switches']=vars(args)
    summary_json['complete_workflow']=False
    (OUT_DIR/"analysis_summary.json").write_text(json.dumps(summary_json,ensure_ascii=False,indent=2),encoding="utf-8")
    if not args.skip_report:
        proc=subprocess.run([sys.executable,'-X','faulthandler',str(ROOT/"generate_report.py")],cwd=ROOT,text=True,capture_output=True,encoding="utf-8",errors="replace")
        (LOG_DIR/"report_stdout.log").write_text(proc.stdout,encoding="utf-8");(LOG_DIR/"report_stderr.log").write_text(proc.stderr,encoding="utf-8")
        if proc.returncode:raise RuntimeError(f"Report generation failed (exit {proc.returncode}): {proc.stderr}")
    write_log("Analysis pipeline completed successfully")
    summary_json['complete_workflow']=not any([args.skip_models,args.skip_report,args.skip_figures,args.skip_simulations,args.skip_questionnaire])
    summary_json['status']='completed' if summary_json['complete_workflow'] else 'partial_workflow_completed'
    summary_json['completed_at']=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    if (TABLE_DIR/'mixed_model_power_summary.csv').exists():
        summary_json['mixed_model_simulation']=pd.read_csv(TABLE_DIR/'mixed_model_power_summary.csv').to_dict('records')
    (OUT_DIR/'analysis_summary.json').write_text(json.dumps(summary_json,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=="__main__":main()
