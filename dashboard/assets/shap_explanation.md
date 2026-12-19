**How to read this.** The ranking below is the Random Forest's built-in feature importance, as reported by Ahmed. It shows how much each input helped the model separate dropouts from non-dropouts. It is not an average of SHAP values. The plot above is a SHAP summary of 100 sample students across the model's 88 inputs.

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | Due assessments missed (first 4 weeks) | 0.112 |
| 2 | Date of last activity | 0.069 |
| 3 | Highest clicks in a single day | 0.051 |
| 4 | Average assessment score | 0.046 |
| 5 | Variety of activity types used | 0.040 |
| 6 | Total clicks (first 4 weeks) | 0.038 |
| 7 | Number of different resources used | 0.037 |
| 8 | Clicks in week 4 | 0.035 |
| 9 | No recorded last-activity date (flag) | 0.032 |
| 10 | Course module GGG | 0.032 |

**In plain language**

- **Assessment behaviour matters most.** Missing due assessments in the first four weeks is the strongest signal, about 1.6 times as important as the next feature. Average score, the number of assessments due, and whether a submission rate exists also rank in the top 15.
- **How recently a student was active.** The date of last activity is the second most important feature, and a flag for students with no recorded activity at all is also in the top ten.
- **How much and how varied the engagement is.** Peak daily clicks, variety of activity types, total clicks, number of resources used and week-4 clicks all rank high. These measures overlap, so their importance is shared between them.
- **Background matters less.** None of gender, age, region, education, deprivation or disability appears in the top 15. Credits studied and the course module (GGG) do. Module GGG had the lowest dropout rate in Moaz's EDA (11.5%).
- **Consistent with the EDA.** Moaz found that students who missed more assessments and were less active dropped out more often, and the model relies on the same signals.

**Cautions.** Feature importance describes how the model behaves, not what causes dropout. Use these explanations to support and investigate students, not to label or penalize them. Re-run them after any retraining or major data change.
