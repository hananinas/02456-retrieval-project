# Dense Passage Retrieval on FiQA and SQuAD


This repository was made for the final academic project in [02456 Deep Learning](https://kurser.dtu.dk/course/02456) at the Technical University of Denmark.

## Content
- [Introduction](#introduction)
- [Data](#data)
- [Results](#results)
- [Weights and logs](#weights-and-logs)
- [Reproducing results](#reproducing-results)
- [Repository structure](#repository-structure)

## Introduction
Dense Passage Retrieval (DPR, EMNLP 2020) ranks passages by embedding queries and passages with two Transformer encoders and scoring them with cosine similarity, trained with a contrastive loss over in-batch and BM25-mined hard negatives. This repo implements the full pipeline: TF-IDF and BM25 from scratch, a Transformer encoder, DPR training, a FAISS vector index, and retrieval metrics (precision@k, recall@k, MRR, nDCG).

A ModernBERT-base DPR model was trained on FiQA and SQuAD with CLS, mean and max pooling, and scored against TF-IDF and BM25. On FiQA every pooling mode beats both BM25 settings on every metric; on SQuAD the DPR models beat BM25 at recall@10 and recall@20.

## Data
Both datasets are downloaded from the Hugging Face Hub on first use.

### FiQA
[`vibrantlabsai/fiqa`](https://huggingface.co/datasets/vibrantlabsai/fiqa): personal finance questions with their posted answers. 17,071 passages.

| Split | Questions |
|---|---|
| train | 5,500 |
| validation | 500 |
| test | 648 |

### SQuAD
[`rajpurkar/squad`](https://huggingface.co/datasets/rajpurkar/squad) (v1.1): questions with the paragraph as gold passage. No test split, so the repo builds one by article. 20,958 passages.

| Split | Questions |
|---|---|
| train | 78,872 |
| validation | 8,727 |
| test | 10,570 |

## Results
Test split, every passage in each run's corpus searched exactly, same metric code for every row.

**FiQA** (648 questions, 17,071 passages)

| Method | nDCG@10 | MRR@10 | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Hit@20 |
|---|---|---|---|---|---|---|---|
| DPR, ModernBERT-base, CLS pooling | 0.3849 | 0.4479 | 0.3549 | 0.3899 | 0.4718 | 0.5606 | 0.7346 |
| DPR, ModernBERT-base, mean pooling | 0.3704 | 0.4290 | 0.3318 | 0.3765 | 0.4543 | 0.5422 | 0.7315 |
| DPR, ModernBERT-base, max pooling | 0.3564 | 0.4175 | 0.3287 | 0.3494 | 0.4387 | 0.5360 | 0.7160 |
| BM25, k1 1.5, b 0.75 | 0.2802 | 0.3480 | 0.2685 | 0.2847 | 0.3437 | 0.4184 | 0.6188 |
| BM25, k1 0.9, b 0.75 | 0.2790 | 0.3465 | 0.2623 | 0.2806 | 0.3431 | 0.4145 | 0.6142 |
| TF-IDF | 0.1226 | 0.1587 | 0.1019 | 0.1180 | 0.1639 | 0.2399 | 0.4151 |

**SQuAD** (10,570 questions, 20,958 passages)

| Method | nDCG@10 | MRR@10 | Recall@1 | Recall@5 | Recall@10 | Recall@20 | Hit@20 |
|---|---|---|---|---|---|---|---|
| DPR, ModernBERT-base, mean pooling | 0.7834 | 0.7416 | 0.6493 | 0.8640 | 0.9133 | 0.9455 | 0.9455 |
| DPR, ModernBERT-base, CLS pooling | 0.7783 | 0.7358 | 0.6426 | 0.8600 | 0.9100 | 0.9425 | 0.9425 |
| DPR, ModernBERT-base, max pooling | 0.7418 | 0.6952 | 0.5941 | 0.8289 | 0.8866 | 0.9266 | 0.9266 |
| BM25, k1 0.9, b 0.75 | 0.8065 | 0.7754 | 0.7056 | 0.8672 | 0.9026 | 0.9285 | 0.9285 |
| BM25, k1 1.5, b 0.75 | 0.7936 | 0.7603 | 0.6851 | 0.8572 | 0.8966 | 0.9256 | 0.9256 |
| TF-IDF | 0.4207 | 0.3666 | 0.2748 | 0.4904 | 0.5949 | 0.7048 | 0.7048 |

**From-scratch encoder**

To see what pretraining is worth, a DPR encoder was trained from scratch on FiQA: 6 Transformer layers, 128-d embeddings, 4 heads, random initialisation, with the same contrastive loss, in-batch negatives and BM25 hard negatives as the ModernBERT runs. Three settings were tried on a single A100.

| Pooling | LR | Val nDCG@10 | Test nDCG@10 | Recall@1 | Recall@10 | Recall@20 | Selected epoch |
|---|---|---|---|---|---|---|---|
| mean | 1e-3 | 0.0270 | 0.0365 | 0.0170 | 0.0624 | 0.0944 | 54/60 |
| CLS | 1e-3 | 0.0125 | 0.0112 | 0.0015 | 0.0237 | 0.0451 | 37/52 |
| CLS | 3e-4 | 0.0019 | 0.0005 | 0.0015 | 0.0003 | 0.0010 | 1/16 |

The mean-pooled model learns something: recall@20 reaches 9.4%, against under 1% for random ranking, and it was still improving when the 60-epoch cap stopped it. It also overfits. On 64 training questions the loss falls from 4.32 to 0.18 in 300 steps (chance is ln 64 = 4.16), but on the full run training loss drops to 0.46 while validation nDCG@10 stays around 0.027. With 5,500 FiQA questions and no pretraining it memorises the training pairs instead of learning to match questions to passages. At 0.037 test nDCG@10 it is far below TF-IDF (0.123) and every ModernBERT DPR variant (0.36 to 0.38). CLS pooling at lr 3e-4 never left the random-guess loss, and early stopping ended it at epoch 16.

## Weights and logs
| Model | Repository |
|---|---|
| FiQA, ModernBERT-base (A100) | [hananinas/02456-dpr-fiqa-modernbert-a100](https://huggingface.co/hananinas/02456-dpr-fiqa-modernbert-a100) |
| SQuAD, ModernBERT-base (A100) | [hananinas/02456-dpr-squad-modernbert-a100](https://huggingface.co/hananinas/02456-dpr-squad-modernbert-a100) |

Metrics and results for every run are committed under [`experiments/`](experiments).

## Reproducing results
```bash
git clone https://github.com/linxuansong1022/02456-retrieval-project.git
cd 02456-retrieval-project
python -m venv venv && source venv/bin/activate
python -m pip install -r requirements.txt
```

Run a baseline retriever:
```bash
python main.py                     # TF-IDF on FiQA
python main.py retriever=bm25      # BM25
python main.py dataset=squad retriever=bm25 top_k=20
```

Train the ModernBERT DPR model:
```bash
python train_dpr.py --config-name train_dpr_modernbert \
  train.hard_negatives_file=out/hard_negatives.json output_dir=out/full
```

Score a DPR checkpoint:
```bash
python main.py retriever=dpr retriever.checkpoint_dir=out/full/hf_mean device=cuda
```

## Repository structure
```
config/                 Hydra configs: experiments, datasets, retrievers and encoders
experiments/            committed metrics and results of every run
src/
├── data_utils/         dataset download, corpus build, query and document classes
├── retrievers/         TF-IDF, BM25 and DPR retrievers; encoders and pooling in models/
├── training/           loss, pair and question datasets, collators, trainer
└── evaluation/         recall, precision, MRR and nDCG
main.py                 run one retriever and print its scores
train_dpr.py            train a DPR model
```
