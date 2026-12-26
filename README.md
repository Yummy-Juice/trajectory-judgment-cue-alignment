# Trajectory judgment and metacognition

This repository contains the data, code and results for *When Visual Motion Departs from Earth-Gravity Dynamics: Attentional Allocation and Metacognitive Sensitivity in a Trajectory Judgment Task*.

In each trial, two moving balls collided and disappeared from view. Participants chose the target ball’s landing position and rated their confidence on a seven-point scale. The study compared gravity and zero-gravity motion within participants and recorded their eye movements. Each participant completed 36 trials per condition.

## Explore the data and results

| Research question | Data | Results |
| --- | --- | --- |
| How did performance, confidence and metacognition differ between conditions? | [Participant table](data/participant_metrics.csv) · [Data dictionary](data/README.md) | [Paired comparisons](outputs/tables/paired_condition_effects.csv) |
| How closely did confidence track accuracy? | [Trial data](data/trial_model.csv) | [Confidence and accuracy models](outputs/tables/coupling_joint_interpretation.csv) |
| Where did participants look, and how did their gaze shift? | [Fixations by region](data/eye_tracking_metrics.csv) · [Transition counts](data/scanpath_counts.csv) | [Eye movement models](outputs/tables/eye_mixed_model_coefficients.csv) · [Scanpath comparisons](outputs/tables/dsm_results_by_metric.csv) |
| Did judgments differ by how participants interpreted the scene? | [Questionnaire and group definitions](questionnaire_public/README.md) | [Group comparisons](questionnaire_public/questionnaire_outputs/questionnaire_group_comparisons.csv) · [Interactions](questionnaire_public/questionnaire_outputs/questionnaire_moderation_summary.csv) |

The main sample includes 393 participants. Of these, 354 met the behavioral criteria and 353 met the eye-tracking criteria. Paired estimates were available for 258 participants for AUC and AUC-ratio and 247 for meta-d′ and signed M-ratio. The questionnaire analyses use 286 matched records and separate inclusion criteria. See the [sample counts](outputs/tables/sample_flow.csv), [counts by measure](outputs/tables/metad_sample_flow.csv) and [analysis methods](ANALYSIS_METHODS.md).

The [figures](outputs/figures/) are available in PNG and PDF. Figures 1–4 in this repository correspond to Figures 3–6 in the article. Supplementary figures use the article’s numbering. The Chinese analysis report is available in [Markdown](outputs/report/轨迹判断与元认知分析报告.md), [Word](outputs/report/轨迹判断与元认知分析报告.docx) and [HTML](outputs/report/轨迹判断与元认知分析报告.html).

## Run the analyses

Download the repository and open a terminal in the folder containing `run_analysis.py`. Keep the supplied results in place. The scripts write results to `outputs/` and `questionnaire_public/questionnaire_outputs/`.

Use Python 3.12 and install the dependencies with `python -m pip install -r requirements.txt`. Model fitting also requires R 4.4 with `lme4`, `ordinal` and `MASS`, with `Rscript` on the system path. Alternatively, create and activate the [Conda environment](environment.yml).

```sh
conda env create -f environment.yml
conda activate pbr-eye-metacognition
```

### Reproduce the analyses using the supplied model estimates and simulations

```sh
python run_analysis.py --skip-models --skip-simulations
```

This command calculates participant measures, condition contrasts, gaze statistics, scanpath comparisons and questionnaire group differences. It generates the figures and report using the supplied mixed-model estimates and simulation results. The [run summary](outputs/analysis_summary.json) records this mode as `partial_workflow_completed` because model fitting and simulation were skipped.

### Fit the models and run the simulation workflow

```sh
python run_analysis.py
```

The default workflow fits the mixed models and resumes simulations from available replicate records. The [G*Power calculations](power_analysis/README.md) run separately on Windows. The [runtime manifest](outputs/runtime_manifest.json) records the execution environment. Local model fits and checkpoints are stored in `cache/` and logs in `outputs/logs/`.

To regenerate only the figures or report from the supplied results, run `python nature_figures.py` or `python generate_report.py`, respectively.

## Citation and licensing

See [citation metadata](CITATION.cff). The [MIT license](LICENSE-CODE) covers the code. [CC BY 4.0](LICENSE-DATA) covers the data and results.
