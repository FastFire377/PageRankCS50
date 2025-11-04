# PageRankCS50
An AI to rank web pages by importance — extended with a **Date Relevance** feature.

## How to Run

Choose the folder with the HTML page files and pass that folder name on the first input:
```
python pagerank.py corpus0
```

## Date Relevance
Each page may include a meta tag with its publication date:
```html
<meta name="date" content="2025-10-23">
```
Newer pages get a higher rank via a freshness factor:
```
freshness = exp(-decay_rate * days_old)
```
Ranks are adjusted and normalized to favor recent content.

Trabalho realizado por: Ricardo Vilhena; Ricardo Batista