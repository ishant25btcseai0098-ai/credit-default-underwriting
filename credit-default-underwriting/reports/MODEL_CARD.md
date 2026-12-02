# Model card · research challenger

**Intended use:** offline education and comparison of two-year serious-delinquency scores. **Not for:** autonomous lending, adverse-action notices, legal compliance claims, or predicting realized loan losses. The data are from Kaggle Give Me Some Credit, not a sample from a specific NBFC.

**Model:** engineered, unweighted LightGBM with raw probability mapping; threshold 0.166945. See config, search ledger and metadata for reproducibility. The thin-file mask is evaluation-only; age is an input to the main academic benchmark. Interpretable comparator: 12-column L2 logistic-regression scorecard (isotonic probability mapping). Reason codes never print age by policy, and `predict.py` reports per-row data-quality flags (`data_flags`).

## Performance and calibration
| model     | calibration   |   threshold |   approval |   cost |     AP |    ROC |   Brier |   LogLoss |
|:----------|:--------------|------------:|-----------:|-------:|-------:|-------:|--------:|----------:|
| boost     | raw           |      0.1669 |     0.8959 | 0.2121 | 0.4046 | 0.8660 |  0.0490 |    0.1775 |
| scorecard | isotonic      |      0.1455 |     0.8920 | 0.2205 | 0.3914 | 0.8563 |  0.0499 |    0.1860 |
| lda       | isotonic      |      0.2000 |     0.8868 | 0.2208 | 0.3880 | 0.8590 |  0.0499 |    0.1877 |
| no_age    | raw           |      0.1772 |     0.9031 | 0.2145 | 0.3993 | 0.8619 |  0.0492 |    0.1788 |

At the 5:1 assumed cost ratio, the validation-selected 0.1669 cutoff approved 89.6% of held-out applicants. The approved group's observed default rate was 3.25%. Mean loss was 0.2121 units per applicant, 36.5% below approve-all (0.3342); reject-all cost 0.9332. These are simulated decisions, not realized loan profits. On 30,000 held-out applicants, boosting minus the LR scorecard improved ranking AP by 0.0132 (paired 95% interval 0.0053 to 0.0217); minus LDA-shrink the gain was 0.0166 (0.0082 to 0.0248). Ranking is measured on pre-calibration scores. Boosting's simulated policy cost differed from the scorecard's by -0.0085 units per applicant (95% interval -0.0129 to -0.0038). The ranking gain is supported on this split. The economic gain is favorable and its interval excludes zero under the assumed costs; without actual exposure, implementation cost and recoveries, production materiality is unproven.

## Segment evaluation
| group       |     n |   defaults |   approval |   observed |   mean_PD |    FPR |    FNR |     AP |    ROC |    ECE |   Brier |
|:------------|------:|-----------:|-----------:|-----------:|----------:|-------:|-------:|-------:|-------:|-------:|--------:|
| overall     | 30000 |       2005 |     0.8959 |     0.0668 |    0.0668 | 0.0712 | 0.4359 | 0.4046 | 0.8660 | 0.0029 |  0.0490 |
| thin-file   |  2371 |        312 |     0.7305 |     0.1316 |    0.1293 | 0.2035 | 0.2949 | 0.4325 | 0.8453 | 0.0064 |  0.0905 |
| rest        | 27629 |       1693 |     0.9101 |     0.0613 |    0.0614 | 0.0606 | 0.4619 | 0.3968 | 0.8629 | 0.0033 |  0.0454 |
| <30         |  1717 |        208 |     0.7979 |     0.1211 |    0.1136 | 0.1425 | 0.3654 | 0.4374 | 0.8429 | 0.0151 |  0.0843 |
| 30–44       |  7860 |        746 |     0.8445 |     0.0949 |    0.0935 | 0.1088 | 0.3995 | 0.4346 | 0.8450 | 0.0054 |  0.0675 |
| 45–59       | 10753 |        760 |     0.8912 |     0.0707 |    0.0699 | 0.0742 | 0.4355 | 0.4030 | 0.8498 | 0.0029 |  0.0520 |
| 60+         |  9669 |        291 |     0.9603 |     0.0301 |    0.0333 | 0.0279 | 0.5808 | 0.3092 | 0.8705 | 0.0047 |  0.0243 |
| invalid age |     1 |          0 |     1.0000 |     0.0000 |    0.1238 | 0.0000 |        |        |        | 0.1238 |         |

Calibration ECE uses ten equal-width bins. The raw/Platt/isotonic comparison is in `artifacts/tables/calibration.csv`. Subgroup estimates have different prevalences and sample sizes. The age-excluded challenger changes AP by -0.0053; omission is not proof of fairness.

## Limitations and oversight
No true alternative data, temporal split, verified thin-file indicator, exposure or realized monetary costs. Age may be restricted; causal explanations and fairness certification are unsupported. Use the full report §5 before proposing any deployment. Provide independent review, corrected-data rescores and appeals.

## Monitoring and retraining
Monthly input/score PSI, reporting completeness and segment approval reviews. PSI >0.10: investigate; >0.25: escalate. After outcomes mature, monitor AP, ECE, Brier, realized cost, FPR and FNR. Investigate sustained AP degradation >10% relative or ECE >0.05 across two adequately sized vintages. Retrain only on verified new labels and release after external validation and independent approval. No automatic rejection or retraining trigger is authorized by this card.
