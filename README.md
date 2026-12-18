# Automated Routing and Risk-Flagging of Consumer Financial Complaints

An end-to-end NLP pipeline that reads consumer complaints about financial products, routes each one to the right product team, decides when the prediction is confident enough to automate, and flags complaints that carry legal or monetary risk.

Built for **M508 Big Data Analytics** (Gisma University of Applied Sciences).

**Author:** [Your name] · Student ID: [ID]

---

## Results at a glance

Evaluated once on **14,087 unseen complaints from 2016**, after all modelling choices were made on 2015 data.

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| Naive Bayes (baseline) | 0.819 | 0.612 |
| A: TF-IDF + linear SVM | 0.859 | 0.779 |
| B: CNN over spaCy word vectors | 0.774 | 0.667 |
| **C: Weighted ensemble of A and B (selected)** | **0.860** | **0.787** |

- **Routing:** at a confidence threshold of τ = 0.72, **65.6%** of complaints are routed automatically at **94.9%** accuracy; the rest go to human triage.
- **Risk flags:** the statute-citation rule has precision 1.00 and recall 0.72; the legal-action rule is unreliable (precision 0.28), so only statute citations and high amounts (≥ $6,000) set priority.
- **Root causes:** topic modelling of Debt collection complaints finds calls (28%), payment disputes (23%) and validation letters (16%) as the main themes.

---

## Pipeline

```
complaint ─► clean ─► TF-IDF + SVM ─┐
                 └──► CNN ──────────┴► ensemble ─► conf ≥ τ ? auto-route : human triage
complaint ─► rule-based extraction (statute, amount) ─► priority flag
history ─► NMF topics ─► root-cause report
```

| Component | Method | Purpose |
|---|---|---|
| Preprocessing | Regex cleaning, NLTK stop-words | Remove redaction masks, digits and punctuation; mask amounts as `_money_` |
| Model A | TF-IDF (1–2 grams) + linear SVM, Platt-calibrated confidence | Strong sparse text classifier |
| Model B | Multi-filter 1D CNN over frozen spaCy `en_core_web_md` vectors | Deep learning model using word order |
| Model C | Soft-voting ensemble (weight chosen on validation) | Combines complementary errors |
| Router | Confidence threshold τ chosen for a 95% accuracy target | Automates confident cases only |
| Information extraction | Regular expressions, evaluated on a hand-labelled gold set | Flags statute citations and large amounts |
| Topic modelling | NMF on TF-IDF, k chosen by UMass coherence and topic diversity | Explains what drives complaints |

### Evaluation design

Data are split **by time**, as a deployed system would meet them:

| Split | Period | Size | Used for |
|---|---|---|---|
| Development | Jan–Sep 2015 | 35,171 | Training and hyper-parameter search |
| Validation | Oct–Dec 2015 | 16,279 | Model selection, ensemble weight, τ, CNN early stopping |
| Test | 2016 | 14,087 | Final evaluation, scored once |

The primary metric is **macro-F1**, because classes are imbalanced (about 26:1).

---

## Data

This repository does **not** include the complaint dataset (≈175 MB).

1. Download `consumer_complaints.csv` from Kaggle: <https://www.kaggle.com/datasets/kaggle/us-consumer-finance-complaints>
   (original source: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)).
2. Place it in the repository root.

`ie_gold_sample.csv` (included) contains 160 hand-labelled 2016 complaints, used to evaluate the extraction rules. It holds complaint IDs, sampling strata and two labels:

- `gold_statute`: the complaint names a specific law or section (e.g. FCRA, FDCPA, 15 U.S.C.).
- `gold_action`: the consumer takes, or threatens, legal action against the company.

---

## Setup and running

Requires Python 3.10+ and about 15 minutes on a laptop CPU (no GPU needed).

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install pandas scikit-learn spacy nltk tensorflow matplotlib jupyter
python -m spacy download en_core_web_md
# put consumer_complaints.csv in this folder, then:
jupyter notebook M508_Consumer_Complaints_NLP_Pipeline.ipynb
```

Run all cells from top to bottom. Random seeds are fixed. Exact numbers may vary slightly with library versions or hardware; the versions used are printed in the first code cell.

---

## Repository structure

```
├── M508_Consumer_Complaints_NLP_Pipeline.ipynb   # main notebook (code, results, discussion)
├── M508_Consumer_Complaints_NLP_Pipeline.html    # executed notebook, as submitted
├── ie_gold_sample.csv                            # hand-labelled gold set for extraction rules
├── README.md
└── consumer_complaints.csv                       # download separately (not tracked)
```

Add `consumer_complaints.csv` to `.gitignore` so the large dataset is not committed.

---

## Limitations

- Data are from 2015–16, and only complaints where consumers opted to share a narrative (11.8%) are used, so selection bias is possible.
- Product labels are chosen by consumers and overlap (e.g. Payday loan vs Debt collection).
- The gold set is small (160 complaints) and was labelled by a single annotator.
- The CNN uses frozen, general-purpose word vectors and cuts texts at 256 tokens; a fine-tuned Transformer was not feasible on CPU.
- The routing threshold is tuned on a model trained on Jan–Sep 2015 but applied to one retrained on all of 2015.

## Future work

- Fine-tune a Transformer model (e.g. BERT) and compare it at the same routing threshold.
- Validate on recent complaints and monitor accuracy over time.
- Expand the gold set and measure agreement between annotators.

---

## References

- Consumer Financial Protection Bureau (n.d.) *Consumer Complaint Database*. Available at: https://www.consumerfinance.gov/data-research/consumer-complaints/
- Kaggle (n.d.) *US Consumer Finance Complaints*. Available at: https://www.kaggle.com/datasets/kaggle/us-consumer-finance-complaints
- Joachims, T. (1998) 'Text categorization with support vector machines: learning with many relevant features', *Proceedings of ECML-98*, pp. 137–142.
- Kim, Y. (2014) 'Convolutional neural networks for sentence classification', *Proceedings of EMNLP*, pp. 1746–1751.
- Lee, D.D. and Seung, H.S. (1999) 'Learning the parts of objects by non-negative matrix factorization', *Nature*, 401, pp. 788–791.
- Mimno, D. et al. (2011) 'Optimizing semantic coherence in topic models', *Proceedings of EMNLP*, pp. 262–272.
- Platt, J. (1999) 'Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods', in *Advances in Large Margin Classifiers*. MIT Press, pp. 61–74.
