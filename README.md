# MMSR Music Retrieval

Practical project for the course *Multimedia Search and Retrieval* (KV 344.038), JKU Linz, winter term 2026/27.

Given a query track from the Music4All-Onion dataset (4,148 tracks), the system returns the most similar tracks. Several single- and multimodal retrieval systems are implemented and can be compared in a web interface.

Live interface: https://mmsr-retrieval-jku-2026.streamlit.app

## Retrieval systems

All systems exclude the query track from the results. Similarity is cosine similarity between feature vectors.

| System | Features |
|---|---|
| Random | random tracks, new list for every query |
| Lyrics | BERT lyrics embeddings (768-d) |
| Audio | MFCC bag-of-words (500-d) |
| Video | VGG19 video features (8192-d) |
| Early Fusion | concatenation of the L2-normalised lyrics, audio and video features |
| Late Fusion | mean of the per-query min-max-normalised lyrics, audio and video similarities |
| NN Lyrics / NN Audio / NN Video | provided neural-network embeddings (128-d) |

## Evaluation

A retrieved track is relevant if it shares at least one genre with the query track.
Accuracy: Precision@k, Recall@k, MRR@k, nDCG@k. Beyond accuracy: Coverage@k, Pop@k (mean total listens).
Metrics are computed for every query and k ∈ {5, 10, 20, 50, 100}.

## Repository structure

```
app.py                          Streamlit user interface
requirements.txt                Python packages for the interface
notebooks/
  01_export_results.ipynb       computes the rankings and metrics in data/
  02_analysis.ipynb             tables and figures for the report (RQ1, RQ2, cutoffs)
data/
  tracks.csv                    track metadata, genres, listens, YouTube URL
  rankings.npz                  top-100 retrieved tracks per system and query
  summary_metrics.csv           mean metrics per system and k
  per_query_metrics.csv.gz      metrics for every query, system and k
figures/                        figures for the report (PDF, PNG)
tables/                         tables for the report (CSV, LaTeX)
```

## Reproduce the results
The result files in `data/` are already included. The steps below are only needed to create them again from the original dataset.

The original dataset (TSV files) is provided by the course and is not included in this repository. The notebook expects it in this folder in Google Drive:

```
MyDrive/MMSR_dataset/
  id_information_mmsr.tsv
  id_genres_mmsr.tsv
  id_total_listens.tsv
  id_url_mmsr.tsv
  id_lyrics_bert_mmsr.tsv
  id_mfcc_bow_mmsr.tsv
  id_vgg19_mmsr.tsv
  neural_embeddings/
    f1_lyrics_bert.tsv
    f1_mfcc_bow.tsv
    f1_vgg19_2.tsv
```

1. Open `notebooks/01_export_results.ipynb` in Google Colab and run all cells.
2. The notebook writes the result files to `MMSR_dataset/export`.
3. Copy them to `data/` to use them in the interface.
4. Run `notebooks/02_analysis.ipynb` to create the files in `figures/` and `tables/`. It does not need the original dataset: in Colab it downloads the files in `data/` from this repository.

## Run the interface locally

```
pip install -r requirements.txt
streamlit run app.py
```
