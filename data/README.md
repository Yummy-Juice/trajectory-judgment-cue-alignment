# Behavioral and eye-tracking data

The main sample comprises 393 participants (S001–S393). IDs link tables within this sample only. Conditions are gravity and zero_gravity. Empty metric cells denote missing, ineligible or undefined estimates. See [sample sizes by measure](../outputs/tables/metad_sample_flow.csv).

| File | Unit and interpretation |
| --- | --- |
| [participant_metrics.csv](participant_metrics.csv) | One row per participant with paired performance, confidence and metacognitive measures. Accuracy is a proportion. Response times are in ms. Condition suffixes distinguish the two observations. Use `behavior_included` for behavioral eligibility and `auc_included` for confidence-count eligibility. A finite AUC also requires variation in confidence. |
| [behavior_qc.csv](behavior_qc.csv) | Counts of valid responses, confidence ratings and correct and incorrect decisions by participant and condition before exclusions. |
| [trial_model.csv](trial_model.csv) | 354 eligible participants × 72 trials. Correctness (1 correct, 0 error), confidence (1–7), vertical speed in task units, left/right size pair, target side (0 left, 1 right), standardized trial order, natural logs of valid response times in ms and standardized hidden duration. The analysis reconstructs within- and between-person confidence terms. |
| [sdt_counts.csv](sdt_counts.csv) | Frequencies by participant, condition, stimulus category, response category and confidence. All 28 cells per condition support signal detection fits without linking individual responses to trial order. |
| [eye_qc.csv](eye_qc.csv) | Proportion of samples outside gaps and number of fixation events by condition. |
| [eye_tracking_metrics.csv](eye_tracking_metrics.csv) | Fixation counts and summed durations in seconds by participant, condition and region. The pipeline derives means, proportions and model transformations. |
| [scanpath_counts.csv](scanpath_counts.csv) | Observed adjacent region and duration pairs within condition blocks. Missing pairs have count zero. LONG exceeds the participant median log duration and MED covers the remainder. The pipeline collapses duration categories for region-only analyses. |
| [stimulus_summary.csv](stimulus_summary.csv) | Task geometry and occlusion summaries by speed and condition. |

## How to read the tables

For a participant’s accuracy change, subtract `accuracy_gravity` from `accuracy_zero_gravity`. A difference of −0.04 means accuracy was four percentage points lower in zero gravity. Use only participants with values in both conditions for the measure of interest.

AUC and meta-d′ measure how well confidence distinguishes correct from incorrect judgments. AUC-ratio and signed M-ratio measure metacognitive efficiency. The 351 participants who met the confidence-count criteria include participants for whom individual measures were undefined.

The signal detection models use frequency counts. The gaze analyses use regional totals and counts of adjacent fixations within condition blocks. These tables support comparisons of fixation times and transition rates. They do not specify gaze coordinates or the order of an individual’s full scanpath. See [analysis methods](../ANALYSIS_METHODS.md) for estimation and inclusion criteria.
