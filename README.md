# RanD-CEM: Rank–Distance Based Confidence Estimation for ASR

This repository contains the implementation of **RanD-CEM**, a word-level Confidence Estimation Model (CEM) for Automatic Speech Recognition. RanD-CEM uses a novel continuous target score — the **RanD score** — that captures how confidently an ASR model positions the correct token in its output distribution, based on its rank and Euclidean distance from the ideal one-hot distribution.

This work has been accepted at Interspeech 2026

Pipelines are provided for four ASR architectures:

| Pipeline | ASR Architecture | Model | Language | Training Data |
|---|---|---|---|---|
| [`CTC/`](CTC/) | Connectionist Temporal Classification | Hindi Conformer-CTC | Hindi | KathBath |
| [`RNNT_PIPELINE/`](RNNT_PIPELINE/) | Recurrent Neural Network Transducer | Conformer Transducer Medium | English | LibriSpeech |
| [`TDT_RANK/`](TDT_RANK/) | Token Duration Transducer | Parakeet-TDT-0.6b-v2 | English | LibriSpeech |
| [`AED_RANK_PIPELINE/`](AED_RANK_PIPELINE/) | Attention Encoder-Decoder | Canary-1B Flash | English | LibriSpeech |

---

## Token Duration Transducer (TDT) [1]

Standard RNN-Transducer models emit one token per step and use a blank symbol to advance through encoder frames — this means many steps produce blanks, and the model must decide when to move forward in time. TDT removes this inefficiency by having the model **jointly predict a token and a duration** at each step:

```
(a_k, d_k) — token a_k emitted at step k, with duration d_k
```

The duration `d_k ∈ ℕ` is the number of encoder frames to advance after the current emission. This gives:

- **Exact emission frames per token** — no blank collapsing required, each non-blank token has a precise timestamp `t_u`
- **Faster decoding** — the model skips ahead by the predicted duration rather than processing one frame at a time
- **Native word timestamps** — the decoder directly provides word-level start and end offsets, which this pipeline uses for word-to-token mapping

For confidence estimation, these exact emission frames allow precise extraction of the encoder context window `E_u = enc[t_u−k : t_u+k+1]` around each token to form the CEM input feature.

---

**CTC — PB Hindi RanD Score Distribution**

![CTC PB Hindi RanD Score Distribution](assets/ctc_pb_hindi_rand_score_dist.png)

---
## Evaluation Metrics
All pipelines are evaluated using the metrics defined in [2].

---

## Estimated Confidence — Examples

The table below shows reference transcripts, ASR hypotheses, word alignment operations, and CEM predicted confidence scores for representative samples. 

| Language | Reference | Prediction | Alignment | CEM Score |
|---|---|---|---|---|
| Hindi | महालनोबिस का जन्म सुधारवादी और बुद्धिजीवियों के परिवार में हुआ था<br>*(mahālanobis kā janma sudhārvādī aur buddhijīviyoṃ ke parivār meṃ huā thā)* | वहाँ लनोबिस का जन्म सुधारवादी और बुद्धिजीवियों के परिवार में हुआ था<br>*(vahā̃ lanobis kā janma sudhārvādī aur buddhijīviyoṃ ke parivār meṃ huā thā)* | I, S, C, C, C, C, C, C, C, C, C, C | 0.797, 0.731, 0.995, 0.970, 0.949, 0.979, 0.940, 1.000, 0.996, 0.999, 0.977, 0.990 |
| Hindi | रही बात प्लानिंग की तो मैच से पहले हर टीम<br>*(Rahi baat planning ki to match se pahle har team)* | रही बात प्लानिंग की तो मैच से पहले हर टीम<br>*(same)* | C, C, C, C, C, C, C, C, C, C | 0.97, 0.99, 0.99, 1.00, 1.00, 0.98, 1.00, 1.00, 0.99, 1.00 |


## Prerequisites

All pipelines use [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) for ASR models.

```bash
pip install nemo_toolkit[asr] torch torchaudio jiwer scikit-learn torchmetrics tqdm pyyaml matplotlib sentencepiece
```

## References

[1] Xu, H., Jia, F., Majumdar, S., Huang, H., Watanabe, S. &amp; Ginsburg, B.. (2023). Efficient Sequence Transduction by Jointly Predicting Tokens and Durations. Proceedings of the 40th International Conference on Machine Learning, in Proceedings of Machine Learning Research 202:38462-38484 Available from https://proceedings.mlr.press/v202/xu23g.html.

[2] N. Ravi, T. R. T and V. Arora, "TeLeS: Temporal Lexeme Similarity Score to Estimate Confidence in End-to-End ASR," in IEEE/ACM Transactions on Audio, Speech, and Language Processing, vol. 32, pp. 4399-4408, 2024, doi: 10.1109/TASLP.2024.3416687.

## Citation

If you find this work useful, please cite:

```
@inproceedings{ravi2026rankdistance,
  title     = {Rank--Distance Based Confidence Estimation for ASR},
  author    = {Ravi, Nagarathna and Rajalakshmi, E and Aiswarya Lakshmi, Madduri and Ragesh, M},
  booktitle = {Proceedings of INTERSPEECH 2026},
  year      = {2026},
  note       = {Accepted for publication}
}
```
