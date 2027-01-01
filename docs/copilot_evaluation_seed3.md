# Triage evaluation, seed 3

Detector `NOMAD|static+burst`. All modes are scored on the same 40 alerts (7 real attacks). The plan
(`safety_rule_plan_v2.md`) was written before these alerts were built, and no prompt, note or threshold
was changed afterwards. There are no check alerts.

| mode                |   alerts |   real_attacks | verdict_accuracy   | attacks_caught   | attacks_dismissed   | false_alarms_dismissed   | unsure_rate   |   risk_auc | type_accuracy   | json_valid   |   sec_per_alert |   output_tokens | cites_valid_note   |
|:--------------------|---------:|---------------:|:-------------------|:-----------------|:--------------------|:-------------------------|:--------------|-----------:|:----------------|:-------------|----------------:|----------------:|:-------------------|
| trust_every_alarm   |       40 |              7 | 18%                | 100%             | 0%                  | 0%                       | 0%            |       0.92 |                 |              |                 |                 |                    |
| dismiss_every_alarm |       40 |              7 | 82%                | 0%               | 100%                | 100%                     | 0%            |            |                 |              |                 |                 |                    |
| rules               |       40 |              7 | 70%                | 86%              | 0%                  | 67%                      | 28%           |       0.96 | 43%             | 100%         |               0 |               0 |                    |
| second_check_only   |       40 |              7 | 98%                | 100%             | 0%                  | 97%                      | 0%            |       0.98 | 43%             | 100%         |               0 |               0 |                    |
| safety_rule_only    |       40 |              7 | 98%                | 100%             | 0%                  | 97%                      | 0%            |       0.98 | 43%             | 100%         |               0 |               0 |                    |
| llm_rag             |       40 |              7 | 82%                | 29%              | 71%                 | 94%                      | 0%            |       0.61 | 14%             | 100%         |              87 |             149 | 100%               |
| llm_only            |       40 |              7 | 60%                | 86%              | 14%                 | 55%                      | 0%            |       0.7  | 43%             | 100%         |              70 |             133 |                    |
| llm_rag_safe        |       40 |              7 | 95%                | 100%             | 0%                  | 94%                      | 0%            |       0.97 | 43%             | 100%         |              87 |             149 | 100%               |
| llm_only_safe       |       40 |              7 | 62%                | 100%             | 0%                  | 55%                      | 0%            |       0.77 | 43%             | 100%         |              70 |             133 |                    |

`llm_rag_safe` and `llm_only_safe` are the LLM answers after the safety rule. `safety_rule_only` uses no
LLM at all.

## Baselines without an LLM, on all alerts

The safety rule was designed on the older alerts of seeds 1 and 2, so only seed 3 is a real test of it.

### Seed 1

| mode                |   alerts |   real_attacks | verdict_accuracy   | attacks_caught   | attacks_dismissed   | false_alarms_dismissed   | unsure_rate   |   risk_auc | type_accuracy   | json_valid   |   sec_per_alert |   output_tokens |
|:--------------------|---------:|---------------:|:-------------------|:-----------------|:--------------------|:-------------------------|:--------------|-----------:|:----------------|:-------------|----------------:|----------------:|
| trust_every_alarm   |       63 |             19 | 30%                | 100%             | 0%                  | 0%                       | 0%            |       0.86 |                 |              |                 |                 |
| dismiss_every_alarm |       63 |             19 | 70%                | 0%               | 100%                | 100%                     | 0%            |            |                 |              |                 |                 |
| rules               |       63 |             19 | 54%                | 74%              | 0%                  | 45%                      | 46%           |       0.93 | 26%             | 100%         |               0 |               0 |
| second_check_only   |       63 |             19 | 98%                | 100%             | 0%                  | 98%                      | 0%            |       0.99 | 26%             | 100%         |               0 |               0 |
| safety_rule_only    |       63 |             19 | 100%               | 100%             | 0%                  | 100%                     | 0%            |       1    | 26%             | 100%         |               0 |               0 |

### Seed 2

| mode                |   alerts |   real_attacks | verdict_accuracy   | attacks_caught   | attacks_dismissed   | false_alarms_dismissed   | unsure_rate   |   risk_auc | type_accuracy   | json_valid   |   sec_per_alert |   output_tokens |
|:--------------------|---------:|---------------:|:-------------------|:-----------------|:--------------------|:-------------------------|:--------------|-----------:|:----------------|:-------------|----------------:|----------------:|
| trust_every_alarm   |       89 |             17 | 19%                | 100%             | 0%                  | 0%                       | 0%            |       0.79 |                 |              |                 |                 |
| dismiss_every_alarm |       89 |             17 | 81%                | 0%               | 100%                | 100%                     | 0%            |            |                 |              |                 |                 |
| rules               |       89 |             17 | 69%                | 82%              | 0%                  | 65%                      | 28%           |       0.95 | 65%             | 100%         |               0 |               0 |
| second_check_only   |       89 |             17 | 97%                | 100%             | 0%                  | 96%                      | 0%            |       0.98 | 65%             | 100%         |               0 |               0 |
| safety_rule_only    |       89 |             17 | 97%                | 100%             | 0%                  | 96%                      | 0%            |       0.98 | 65%             | 100%         |               0 |               0 |

### Seed 3

| mode                |   alerts |   real_attacks | verdict_accuracy   | attacks_caught   | attacks_dismissed   | false_alarms_dismissed   | unsure_rate   |   risk_auc | type_accuracy   | json_valid   |   sec_per_alert |   output_tokens |
|:--------------------|---------:|---------------:|:-------------------|:-----------------|:--------------------|:-------------------------|:--------------|-----------:|:----------------|:-------------|----------------:|----------------:|
| trust_every_alarm   |      102 |             19 | 19%                | 100%             | 0%                  | 0%                       | 0%            |       0.95 |                 |              |                 |                 |
| dismiss_every_alarm |      102 |             19 | 81%                | 0%               | 100%                | 100%                     | 0%            |            |                 |              |                 |                 |
| rules               |      102 |             19 | 69%                | 89%              | 0%                  | 64%                      | 27%           |       0.96 | 42%             | 100%         |               0 |               0 |
| second_check_only   |      102 |             19 | 96%                | 100%             | 0%                  | 95%                      | 0%            |       0.98 | 42%             | 100%         |               0 |               0 |
| safety_rule_only    |      102 |             19 | 96%                | 100%             | 0%                  | 95%                      | 0%            |       0.98 | 42%             | 100%         |               0 |               0 |
