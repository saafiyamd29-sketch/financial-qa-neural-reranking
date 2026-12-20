Financial Question Answering & Neural Re-Ranking (FiQA-2018)

MSc in Computing Research Project — Dublin City University (DCU), Ireland
Author: Saafiya Mudanaldesai | LinkedIn Profile | Work Authorization: Ireland Stamp 1G (Full-Time)

Executive Summary

In financial analytics and customer advisory workflows, traditional keyword search engines (BM25) frequently fail to surface the right answer because financial queries rely on domain context rather than exact word overlap (resulting in 97% zero-hit retrieval on baseline lexical lookups).
To solve this, I engineered and evaluated a two-stage Information Retrieval (IR) and Transformer Re-Ranking pipeline across 57,601 cleaned financial documents and 6,649 queries from the FiQA-2018 benchmark dataset:
• Improved Mean Reciprocal Rank (MRR@10) by +43% over the BM25 baseline (0.3046 → 0.4360).
• Boosted Precision@1 to 0.3660 with fine-tuned Financial-RoBERTa cross-encoder re-ranking (and up to 0.73 Precision@1 when extended with FinMPNet dense retrieval and Retrieval-Augmented Generation in the final dissertation stage).
• Built an automated false-negative error-profiling pipeline to audit retrieval edge cases and improve answer reliability.

End-to-End Pipeline Architecture

1. Data Cleaning & Exploratory Profiling (Pandas, Regex, NLTK):
	• Audited 57,639 raw passages and 17,111 QA pairs; removed empty/corrupted records and normalized text across 57,601 valid financial documents.
	• Profiled token length distributions (avg. 11 tokens/question, 139 tokens/answer) and flagged 1,283 passages exceeding the 512-token transformer context window.
	• Built an 80,534-token domain vocabulary to analyze term frequency distributions.
2. Stage 1 — High-Speed Lexical Candidate Retrieval (Pyserini / Apache Lucene, rank_bm25):
	• Indexed the cleaned corpus and extracted the top-50 candidate passages per query to narrow the search space efficiently.
3. Stage 2 — Transformer Cross-Encoder Re-Ranking (PyTorch, Hugging Face):
	• Fine-tuned binary sequence classification models (BERT-base and Financial-RoBERTa-large) using AdamW optimization, linear learning-rate warmup, and gradient clipping on NVIDIA T4 / A100 GPUs.
	• Scored (question, candidate_passage) pairs with softmax relevance probabilities to re-rank top candidates.
4. Quantitative Evaluation & Error Analysis:
	• Evaluated ranking quality using industry-standard IR metrics (nDCG@10, MRR@10, Precision@1) across 333 unseen test queries.
	• Exported missed top-10 ground-truth cases (error_analysis_finRoberta.csv) for systematic root-cause diagnostics.

Benchmark Results (333 Test Queries)


Stage / Model	nDCG@10	MRR@10	Precision@1	Key Takeaway
BM25 Lexical Baseline
	0.3348	0.3046	—	Fast keyword matching, misses semantic financial intent
BERT-QA Cross-Encoder
	0.3440	0.4170	0.3420	+36.9% lift in MRR@10 via contextual query-passage scoring
Financial-RoBERTa Re-Ranker
	0.3620	0.4360	0.3660	Best cross-encoder performance using finance-pretrained weights

Benchmark Results (333 Test Queries)Export to Sheets
(Note: Extending this architecture with dense retrieval FinMPNet + RAG in the final dissertation phase raised Precision@1 from 0.366 to 0.730.)

Repository Contents

• Financial_QA_BERT_FinRoBERTa_Pipeline.ipynb — Complete Jupyter/Colab notebook with data cleaning, BM25 evaluation, PyTorch fine-tuning loops, ranking metrics, qualitative answer comparisons, and error analysis outputs saved inline.

Technical Stack

• Data Wrangling & Analytics: Python, Pandas, NumPy, NLTK, Regular Expressions
• Search & Information Retrieval: Pyserini (Apache Lucene), BM25Okapi
• Machine Learning & NLP: PyTorch, Hugging Face Transformers (bert-base-uncased, soleimanian/financial-roberta-large-sentiment), CUDA GPU Acceleration
• Evaluation & Diagnostics: nDCG@10, MRR@10, Precision@1, False-Negative Error Profiling
