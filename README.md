# RCCR: Reference-Cluster Consensus Reranking for Image-to-Text Retrieval

Supplementary material, code and results for the paper

> **Reference-Cluster Consensus Reranking for Image-to-Text Retrieval**
> Zhichao Li, Zhen Li, Jie Liu, Ning Wang
> Submitted to *Image and Vision Computing* (Elsevier)

RCCR is a training-free, parameter-free reranker for zero-shot image-to-text retrieval.
It adds a candidate image's reference-cluster consensus (the mean of the top-k similarities
between the query image and the image's reference captions) to the CSLS-calibrated caption
scores. It adds no parameters, no training and no extra encodings.

## Contents

| Path | What it is |
|---|---|
| `paper_ivc_main.tex` / `paper_ivc_main.pdf` | Main paper (Elsevier `elsarticle`, single-column preprint), 26 pp. with references (21 references, 13 numbered equations); 4 tables, 8 figures (framework, one module diagram, six experiment figures); ~5.2k words of main text (within the IVC 4500-7500 word limit). |
| `paper_ivc_supp.tex` / `paper_ivc_supp.pdf` | Supplementary material - the 12-page appendix moved out of the main paper: implementation details, dataset/protocol details, full hyperparameter grids, additional results, MS-COCO replication, ablations, error analysis and qualitative examples, reproducibility checklist, extended limitations, and the leakage audit for the text-to-image direction. Section labels A-J, tables S.1-S.11. |
| `figures/` | Main-paper figures: `fig1_framework.png` (Fig. 1, 3840x2160, TPAMI tensor-style overview drawn with the jens-sci-figure/xsimple pipeline; isometric heat-map slabs, 1-D embedding strips, small R@1 inset; the Query-images block embeds a real photograph from the Flickr30K test split, filename `180209719.jpg`, CC-licensed Flickr image), and vector PDFs drawn with matplotlib in a flat style: `fig2_module_csls.pdf` (module diagram, Fig. 2), `fig5_gain_summary.pdf`, `fig6_shortlist.pdf`, `fig7_val_heatmap.pdf`, `fig8_test_beta.pdf`, `fig9_error_decomp.pdf`, `fig10_t2i.pdf` (file names keep their original numbering; in the paper they appear as Figs. 3-8); and appendix figures (`app_*.pdf`). |
| `code/` | The exact P14 scripts used to produce every number in the paper and appendix (see `code/README.md`). |
| `results/` | JSON result files behind the tables and in-text numbers. |
| `highlights.txt` | The five IVC highlights. |
| `cover_letter_IVC.docx` / `cover_letter_IVC.pdf` | Cover letter (1 page), SDU template layout. |
| `abstract_IVC.docx` | Abstract file for the Editorial Manager upload step (title, author list, abstract text). |
| `paper_zh_main.tex` / `paper_zh_main.pdf` | Chinese (中文) full-text version of the main paper, 28 pp. (编译方式: `xelatex paper_zh_main.tex && bibtex paper_zh_main && xelatex ×2`, 需 ctex 宏包). 同一内容、同一实验数字，仅供阅读/评审参考；投稿用英文版。 |

## Headline numbers (Flickr30K test, CLIP ViT-B/32, image-to-text)

| Method | R@1 | R@5 | R@10 | mean recall |
|---|---|---|---|---|
| CLIP zero-shot | 79.30 | 95.00 | 98.10 | 90.80 |
| CLIP + CSLS (k_c=10) | 82.90 | 96.40 | 98.60 | 92.63 |
| CLIP + Inverted Softmax | 85.30 | 96.50 | 98.60 | 93.47 |
| **RCCR (k=5, beta=2.5)** | **86.40** | 95.50 | 98.30 | 93.40 |
| RCCR-S (T=5) | 86.30 | 96.40 | 98.60 | **93.77** |

The gain replicates on CLIP ViT-L/14 (88.90 -> 91.60 R@1), on a 1,000-image MS-COCO val2014
5-reference protocol (74.20 -> 77.60), and on a leak-free text-to-image variant
(57.90 -> 65.80). On top of a BLIP ITM cross-encoder reranker the group term adds +0.3 R@1.

## How to rebuild the two PDFs

```bash
pdflatex paper_ivc_main.tex && bibtex paper_ivc_main \
  && pdflatex paper_ivc_main.tex && pdflatex paper_ivc_main.tex

pdflatex paper_ivc_supp.tex && bibtex paper_ivc_supp \
  && pdflatex paper_ivc_supp.tex && pdflatex paper_ivc_supp.tex
```

The main paper refers to supplementary items by fixed labels: Supplementary Sections C/E/J and
Supplementary Tables S.2, S.3, S.7, S.10 and S.11. These match the appendix numbering in
`paper_ivc_supp.tex`.

## Reproducibility

Feature extraction and ranking are deterministic. The bootstrap uses 1,000 image-level
resamples with seed 0 on Flickr30K (5,000 on MS-COCO). Encoders:
`openai/clip-vit-base-patch32` (main), `openai/clip-vit-large-patch14` (second encoder) and
`Salesforce/blip-itm-base-coco` (trained-retriever check). Datasets: Flickr30K (public release)
and MS-COCO val2014 (public). The full protocol, the hyperparameter grids and the selected
operating points are documented in `paper_ivc_supp.tex`.

## Contact

Corresponding author: Zhen Li, `jens@sdu.edu.cn`, Institute of Digital Intelligence Support,
Shandong University, Jinan, China.
