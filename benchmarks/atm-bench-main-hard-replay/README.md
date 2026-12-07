# ATM-Bench Main and Hard replay snapshots

| Track | Questions | Local QS | Status |
| --- | ---: | ---: | --- |
| Hard | 31 | 70.49% | Verified staged replay with 80.76% Recall@10 |
| Main | 1,013 | 76.39%–77.47% | Local score range with 11 open judgments pending |

Both candidates were tuned on the benchmark. Hard uses archived answers and deterministic post-processing. The ZIP includes the frozen predictions, grading records, and a verifier. Main includes aggregate scores and the prediction digest. The reports do not include end-to-end token counts.

To verify Hard, extract the ZIP and follow the instructions in its README.
