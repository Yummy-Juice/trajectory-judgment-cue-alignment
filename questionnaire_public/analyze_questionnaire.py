from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE=Path(__file__).resolve().parent
PUBLIC=HERE
OUTPUT=PUBLIC/"questionnaire_outputs"
GROUPS=PUBLIC/"participant_questionnaire_group_codes.csv"
METRICS=PUBLIC/"participant_condition_metrics.csv"
TRIAL_INPUT=PUBLIC/"q14_moderation_model_input.csv"
ENDPOINTS=["accuracy","answer_rt_median","answer_rt_mean","confidence_mean","confidence_rt_median","auc","meta_d","m_ratio","auc_ratio","d_prime"]
LABELS=dict(zip(ENDPOINTS,["Accuracy","Decision RT median (ms)","Decision RT mean (ms)","Mean confidence (1–7)","Confidence RT median (ms)","Type-2 ROC AUC","meta-d′","M-ratio","AUC-ratio","d′ (reference)"]))
BASE={"accuracy","answer_rt_median","answer_rt_mean"}
SPECS={"Q13":("q13_group_code","gravity","3D gravity understanding"),"Q14":("q14_group_code","zero_gravity","3D zero/microgravity understanding")}

def welch(b,a):
    b=pd.to_numeric(pd.Series(b),errors="coerce").dropna().to_numpy(float)
    a=pd.to_numeric(pd.Series(a),errors="coerce").dropna().to_numpy(float)
    r={"n_billiards":len(b),"n_three_dimensional":len(a),
       "billiards_mean":np.mean(b) if len(b) else np.nan,"billiards_sd":np.std(b,ddof=1) if len(b)>1 else np.nan,"billiards_median":np.median(b) if len(b) else np.nan,
       "three_dimensional_mean":np.mean(a) if len(a) else np.nan,"three_dimensional_sd":np.std(a,ddof=1) if len(a)>1 else np.nan,"three_dimensional_median":np.median(a) if len(a) else np.nan,
       "mean_difference_billiards_minus_3d":np.mean(b)-np.mean(a) if len(b) and len(a) else np.nan,"welch_t":np.nan,"welch_df":np.nan,
       "welch_ci95_low":np.nan,"welch_ci95_high":np.nan,"p_value":np.nan,"hedges_g":np.nan}
    if min(len(a),len(b))<2:return r
    test=stats.ttest_ind(b,a,equal_var=False); vb,va=b.var(ddof=1),a.var(ddof=1); xb,xa=vb/len(b),va/len(a)
    df=(xb+xa)**2/(xb**2/(len(b)-1)+xa**2/(len(a)-1)); delta=b.mean()-a.mean(); se=np.sqrt(xb+xa)
    crit=stats.t.ppf(.975,df); pooled_df=len(a)+len(b)-2
    pooled=np.sqrt(((len(b)-1)*vb+(len(a)-1)*va)/pooled_df)
    r.update(welch_t=test.statistic,welch_df=df,welch_ci95_low=delta-crit*se,welch_ci95_high=delta+crit*se,p_value=test.pvalue,
             hedges_g=(1-3/(4*pooled_df-1))*delta/pooled if pooled>0 else np.nan)
    return r

def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    groups=pd.read_csv(GROUPS,dtype={"participant_id":str}); metrics=pd.read_csv(METRICS,dtype={"subject":str})
    if groups.participant_id.duplicated().any() or metrics.duplicated(["subject","condition"]).any(): raise ValueError("Participant-level inputs must have unique IDs and conditions.")
    if set(groups.participant_id)!=set(metrics.subject): raise ValueError("Group and metric participant IDs do not match.")
    for col in ["q13_group_code","q14_group_code"]:
        if not set(groups[col]).issubset({0,1,2}): raise ValueError(f"Unexpected response code in {col}.")
    metrics=metrics.merge(groups.rename(columns={"participant_id":"subject"}),on="subject",validate="many_to_one")
    subject_rows=[];comparison_rows=[];flow=[]
    for item,(group_col,condition,three_d_label) in SPECS.items():
        selected=metrics.loc[metrics.condition.eq(condition)].copy()
        selected=selected.loc[selected[group_col].isin([1,2])].copy()
        selected["response_code"]=selected[group_col]
        selected["questionnaire_item"]=item
        selected["interpretation_group"]=np.where(selected.response_code.eq(2),"billiards","three_dimensional")
        selected["interpretation_label"]=np.where(selected.response_code.eq(2),"2D plane motion after collision, like billiards",three_d_label)
        selected["group"]=np.where(selected.response_code.eq(2),"billiards","three_d")
        selected["respondent_id"]=selected.subject
        subject_rows.append(selected)
        for endpoint in ENDPOINTS:
            qc="choice_qc_pass" if endpoint in BASE else "confidence_qc_pass"
            vals={}
            for group in ["billiards","three_dimensional"]:
                frame=selected.loc[selected.interpretation_group.eq(group)]; eligible=frame.loc[frame[qc].astype(bool)]
                finite=pd.to_numeric(eligible[endpoint],errors="coerce").dropna()
                vals[group]=finite.to_numpy(float)
                flow.append({"analysis_scope":"condition_specific_group_comparison","questionnaire_item":item,"condition":condition,
                    "interpretation_group":group,"metric":endpoint,"metric_label":LABELS[endpoint],"qc_required":"choice" if endpoint in BASE else "confidence",
                    "n_questionnaire_selected":len(frame),"n_behavior_matched":len(frame),"n_choice_qc_pass":int(frame.choice_qc_pass.sum()),
                    "n_confidence_qc_pass":int(frame.confidence_qc_pass.sum()),"n_qc_eligible":len(eligible),"n_analyzed":len(finite),
                    "n_excluded_qc":len(frame)-len(eligible),"n_excluded_missing_endpoint":len(eligible)-len(finite)})
            row=welch(vals["billiards"],vals["three_dimensional"])
            row.update({"questionnaire_item":item,"condition":condition,"comparison":f"{three_d_label} vs two-dimensional billiards-like group in {condition} condition",
                "metric":endpoint,"metric_label":LABELS[endpoint],"unit":"proportion" if endpoint=="accuracy" else ("rating points" if endpoint=="confidence_mean" else ("dimensionless" if endpoint in {"auc","meta_d","m_ratio","auc_ratio","d_prime"} else "ms")),
                "n_questionnaire_focal":len(selected),"mean_difference_direction":"two-dimensional billiards-like minus 3D",
                "hedges_g_method":"pooled SD with small-sample correction J=1-3/(4*df_pooled-1)"})
            comparison_rows.append(row)
    comparisons=pd.DataFrame(comparison_rows); comparisons["q_bh_10_endpoints"]=np.nan;comparisons["q_bh_4_metacognition"]=np.nan
    for item in ["Q13","Q14"]:
        mask=comparisons.questionnaire_item.eq(item)
        comparisons.loc[mask,"q_bh_10_endpoints"]=multipletests(comparisons.loc[mask,"p_value"].fillna(1),method="fdr_bh")[1]
        meta=mask & comparisons.metric.isin(["auc","meta_d","m_ratio","auc_ratio"])
        comparisons.loc[meta,"q_bh_4_metacognition"]=multipletests(comparisons.loc[meta,"p_value"].fillna(1),method="fdr_bh")[1]
    comparisons["p_bh"]=comparisons.q_bh_10_endpoints
    comparisons["n_three_d"]=comparisons.n_three_dimensional;comparisons["mean_billiards"]=comparisons.billiards_mean
    comparisons["sd_billiards"]=comparisons.billiards_sd;comparisons["median_billiards"]=comparisons.billiards_median
    comparisons["mean_three_d"]=comparisons.three_dimensional_mean;comparisons["sd_three_d"]=comparisons.three_dimensional_sd
    comparisons["median_three_d"]=comparisons.three_dimensional_median
    comparisons["difference_billiards_minus_three_d"]=comparisons.mean_difference_billiards_minus_3d
    comparisons["ci95_low"]=comparisons.welch_ci95_low;comparisons["ci95_high"]=comparisons.welch_ci95_high
    subject=pd.concat(subject_rows,ignore_index=True)
    subject.to_csv(OUTPUT/"questionnaire_subject_metrics.csv",index=False,encoding="utf-8-sig")
    comparisons.to_csv(OUTPUT/"questionnaire_group_comparisons.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(flow).to_csv(OUTPUT/"questionnaire_sample_flow.csv",index=False,encoding="utf-8-sig")
    metrics.to_csv(OUTPUT/"questionnaire_all_conditions_metrics.csv",index=False,encoding="utf-8-sig")
    trial=pd.read_csv(TRIAL_INPUT,dtype={"subject":str})
    trial.to_csv(OUTPUT/"questionnaire_trial_model_input.csv",index=False,encoding="utf-8-sig")
    audit={"coded_participant_rows":len(groups),"participants_with_metrics":groups.participant_id.nunique(),
        "condition_metric_rows":len(metrics),"q13_focal_responses":int(groups.q13_group_code.isin([1,2]).sum()),
        "q14_focal_responses":int(groups.q14_group_code.isin([1,2]).sum()),"q14_moderation_model_trials":len(trial)}
    pd.DataFrame([{"category":k,"count":v} for k,v in audit.items()]).to_csv(OUTPUT/"questionnaire_match_audit_public.csv",index=False,encoding="utf-8-sig")
    summary={"analysis":"Two exploratory condition-specific questionnaire group comparisons","input_basis":"Participant-condition metrics and coded Q13/Q14 response groups",
        "participant_count":len(groups),"condition_metric_rows":len(metrics),"q13_condition":"gravity","q14_condition":"zero_gravity",
        "group_code_legend":{"0":"other or excluded response","1":"item-specific 3D understanding","2":"2D billiards-like understanding"},
        "outputs":["questionnaire_subject_metrics.csv","questionnaire_group_comparisons.csv","questionnaire_sample_flow.csv","questionnaire_all_conditions_metrics.csv","questionnaire_trial_model_input.csv"]}
    (OUTPUT/"questionnaire_analysis_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(audit,ensure_ascii=False))
if __name__=="__main__":run()
