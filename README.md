# BNPL credit risk: what does a lender know at application time?

**Users with a credit score below 550 defaulted 49.3% of the time. Above that line the rate was 8.7%.** A model that uses only application data scores 0.68 (ROC AUC), down from 0.76 when it can also see payment history.

[Interactive case study (Indonesian)](https://diaznaufalargani.github.io/#karya-bnpl) · [Slide deck (PDF)](https://diaznaufalargani.github.io/berkas/bnpl.pdf)

![Default rate by credit score: 51.7%, 46.6% and 48.7% in the three bands up to 550, then 8.3% and 6.5%](images/credit-score.png)

| | |
| --- | --- |
| **Role** | Individual project: cleaning, modelling, recommendation |
| **Tools** | Python (pandas, scikit-learn, matplotlib) |
| **Data** | [Public Kaggle dataset](https://www.kaggle.com/datasets/shree0910/buy-now-and-pay-later-fintech-ml-dataset), 10,345 users, 17 columns |
| **Context** | Coursework, fifth semester, Digital Business at Telkom University Surabaya |

## The question

A buy now, pay later (BNPL) lender sets a limit before it has seen the customer pay. Which data helps with that decision, and how much of a model's score comes from data that only exists later?

## What I found

1. **A score of 550 is the clearest warning sign.** On 3,104 test users, reviewing everyone below 550 catches 94.4% of defaults. It also sends 74.8% of applicants to manual review.
2. **Default risk doubles after day 15.** It rises from 36.3% for payments 11 to 15 days late to 72.5% for 16 to 20 days.
3. **The fair score for new applicants is 0.68.** Repayment delays and missed payments do not exist before a loan starts, so I removed them and trained the same models again.

![ROC AUC by available inputs: 0.76 with payment history, 0.68 with application data only](images/feature-timing.png)

| Decision tree inputs | ROC AUC | Precision | Recall |
| --- | ---: | ---: | ---: |
| All inputs except the risk score | 0.7600 | 80.7% | 36.3% |
| Application data only | 0.6832 | 57.1% | 25.3% |

At its default threshold, the application-only tree still misses three out of four defaults. All eight runs are in [results.csv](results.csv).

## Recommendation

Approve scores of 550 or more quickly and review the rest by hand. Contact active customers before a payment is 15 days late. Test any model on later applicants before using it.

## Limits

- This is a practice dataset. One group of 1,458 training users has no default at all, which suggests that part of the data follows a rule.
- 817 exported risk scores were damaged (several decimal points). I left the whole column out instead of guessing the values.
- The split is random, so it does not show how the model behaves on later customers.

## Run it

```sh
python -m pip install -r requirements.txt
python audit.py                  # demo on 800 invented rows
python -m unittest               # 3 tests
```

To reproduce the results, download the Kaggle file, save it as `data/bnpl.csv`, then run `python audit.py data/bnpl.csv` or open [analysis.ipynb](analysis.ipynb). The dataset itself is not in this repository.

| File | Content |
| --- | --- |
| [analysis.ipynb](analysis.ipynb) | Full analysis with charts and output |
| [audit.py](audit.py) | Trains the same models four times with different inputs |
| [test_audit.py](test_audit.py) | Checks repeated IDs, damaged scores and removed inputs |

---

Diaz Naufal Argani · [LinkedIn](https://www.linkedin.com/in/diaz-naufal-argani-9aa937455/)
