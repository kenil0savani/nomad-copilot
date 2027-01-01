# Triage evaluation

> Older test: these alerts come from the detector before the repeated rows were removed and without the
> burst check (see `CHANGES.md`). The test with the current detector is in `copilot_evaluation_seed3.md`.

Detector `NOMAD|static`, seed 1. All modes are scored on the same alerts. The 3 check alerts used while building the prompts are not included.

| mode              |   alerts |   real_attacks | verdict_accuracy   | attacks_caught   | attacks_dismissed   | false_alarms_dismissed   | unsure_rate   |   risk_auc | type_accuracy   | json_valid   |   sec_per_alert |   output_tokens | cites_valid_note   |
|:------------------|---------:|---------------:|:-------------------|:-----------------|:--------------------|:-------------------------|:--------------|-----------:|:----------------|:-------------|----------------:|----------------:|:-------------------|
| trust_every_alarm |       40 |             12 | 30%                | 100%             | 0%                  | 0%                       | 0%            |       0.81 |                 |              |                 |                 |                    |
| rules             |       40 |             12 | 70%                | 75%              | 0%                  | 68%                      | 30%           |       0.96 | 8%              | 100%         |               0 |               0 |                    |
| llm_rag           |       40 |             12 | 88%                | 58%              | 42%                 | 100%                     | 0%            |       0.79 | 8%              | 100%         |              97 |             142 | 100%               |
| llm_only          |       40 |             12 | 62%                | 75%              | 25%                 | 57%                      | 0%            |       0.66 | 8%              | 100%         |              74 |             127 |                    |

## Check alerts (not scored)

| mode              |   alerts |   real_attacks | verdict_accuracy   | attacks_caught   | attacks_dismissed   | false_alarms_dismissed   | unsure_rate   |   risk_auc | type_accuracy   | json_valid   |   sec_per_alert |   output_tokens | cites_valid_note   |
|:------------------|---------:|---------------:|:-------------------|:-----------------|:--------------------|:-------------------------|:--------------|-----------:|:----------------|:-------------|----------------:|----------------:|:-------------------|
| trust_every_alarm |        3 |              2 | 67%                | 100%             | 0%                  | 0%                       | 0%            |          1 |                 |              |                 |                 |                    |
| rules             |        3 |              2 | 67%                | 100%             | 0%                  | 0%                       | 33%           |          1 | 0%              | 100%         |               0 |               0 |                    |
| llm_rag           |        3 |              2 | 100%               | 100%             | 0%                  | 100%                     | 0%            |          1 | 0%              | 100%         |             129 |             150 | 100%               |
| llm_only          |        3 |              2 | 100%               | 100%             | 0%                  | 100%                     | 0%            |          1 | 50%             | 100%         |              92 |             132 |                    |
