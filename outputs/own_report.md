# Final system: our own CNN + LSTM, 53 species, three areas (test)

| Test set | Sequences | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| All three areas | 444 | 0.847 | 0.855 | 0.829 | 0.834 |
| Missouri | 291 | 0.856 | 0.820 | 0.811 | 0.813 |
| ENA24 | 95 | 0.895 | 0.872 | 0.850 | 0.853 |
| Snapshot Kruger | 58 | 0.724 | 0.772 | 0.722 | 0.731 |
| Missouri · v2 (20 species only) | 291 | 0.845 | 0.842 | 0.843 | 0.841 |

Fuzzy layer ('not sure' below 50 support):

| Test set | Says KNOWN | Right when KNOWN | Says NOT SURE |
|---|---|---|---|
| All three areas | 78% | 93% | 18% |
| Missouri | 84% | 91% | 15% |
| ENA24 | 77% | 100% | 21% |
| Snapshot Kruger | 53% | 97% | 31% |
