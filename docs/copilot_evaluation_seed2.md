# Triage evaluation

> Older test: these alerts come from the detector before the repeated rows were removed and without the
> burst check (see `CHANGES.md`). The test with the current detector is in `copilot_evaluation_seed3.md`.

Detector `NOMAD|static`, seed 2. All modes are scored on the same alerts. No check alerts: nothing was changed after seeing these alerts.

| mode              |   alerts |   real_attacks | verdict_accuracy   | attacks_caught   | attacks_dismissed   | false_alarms_dismissed   | unsure_rate   |   risk_auc | type_accuracy   | json_valid   |   sec_per_alert |   output_tokens | cites_valid_note   |
|:------------------|---------:|---------------:|:-------------------|:-----------------|:--------------------|:-------------------------|:--------------|-----------:|:----------------|:-------------|----------------:|----------------:|:-------------------|
| trust_every_alarm |       40 |              5 | 12%                | 100%             | 0%                  | 0%                       | 0%            |       0.87 |                 |              |                 |                 |                    |
| rules             |       40 |              5 | 80%                | 80%              | 0%                  | 80%                      | 15%           |       0.95 | 40%             | 100%         |               0 |               0 |                    |
| llm_rag           |       40 |              5 | 90%                | 40%              | 60%                 | 97%                      | 0%            |       0.69 | 0%              | 100%         |              84 |             142 | 100%               |
| llm_only          |       40 |              5 | 75%                | 80%              | 20%                 | 74%                      | 0%            |       0.77 | 40%             | 100%         |              64 |             125 |                    |
| llm_rag_safe      |       40 |              5 | 95%                | 80%              | 20%                 | 97%                      | 0%            |       0.89 | 0%              | 100%         |              84 |             142 | 100%               |
| llm_only_safe     |       40 |              5 | 75%                | 80%              | 20%                 | 74%                      | 0%            |       0.77 | 40%             | 100%         |              64 |             125 |                    |

