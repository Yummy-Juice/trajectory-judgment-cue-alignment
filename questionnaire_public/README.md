# Questionnaire analyses

The questionnaire sample consists of 286 participants with matched questionnaire and behavioral records. Join `participant_id` in the [group table](participant_questionnaire_group_codes.csv) to `subject` in the [condition table](participant_condition_metrics.csv). P identifiers apply only to this sample. The [questionnaire codebook](questionnaire_codebook.csv) lists the items and response options. The [variable dictionary](variable_dictionary.csv) defines the analysis columns.

| Item | Condition | Code 1 | Code 2 | Participants in the two groups before quality checks |
| --- | --- | --- | --- | --- |
| Q13 | Gravity | 3D motion with downward acceleration | 2D billiards-like motion | 246 + 26 = 272 |
| Q14 | Zero gravity | 3D motion without downward acceleration | 2D billiards-like motion | 204 + 58 = 262 |

Code 0 combines other responses. Each comparison uses the two groups defined by that item. The [sample flow](questionnaire_outputs/questionnaire_sample_flow.csv) gives the number of participants contributing to each measure after quality checks.

## Reproduce the comparisons

Run the following commands from the package root with the [study dependencies](../README.md#run-the-analyses) installed.

```sh
python questionnaire_public/analyze_questionnaire.py
python questionnaire_moderation.py
```

The first command compares the groups on ten measures per question using Welch’s t tests. Differences are the 2D group mean minus the 3D group mean. The [results for Table S16](questionnaire_outputs/questionnaire_group_comparisons.csv) include confidence intervals, Hedges’ g and Benjamini–Hochberg adjustments within each question.

The second command tests whether the change from gravity to zero gravity differs between the two Q14 groups. The [trial table](q14_moderation_model_input.csv) contains 17,064 rows for 237 participants meeting the paired behavioral criteria. The accuracy and confidence models use valid observations for each outcome. The four metacognitive comparisons use paired participant estimates. See the [six interaction tests for Table S14](questionnaire_outputs/questionnaire_moderation_summary.csv).
