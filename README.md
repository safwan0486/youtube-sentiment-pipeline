# Real-time YouTube Comment Sentiment Pipeline

Streams comments from Malaysia-related YouTube videos through **Apache Kafka** and a
**Spark Structured Streaming** cluster. Each comment is classified as positive,
neutral or negative, indexed into **Elasticsearch**, and shown live on a
**Kibana** dashboard. The whole stack starts with one `docker compose` command.

![dashboard](docs/dashboard.png)

## Architecture

```mermaid
flowchart LR
  subgraph Batch layer
    A[collect_comments.py<br/>yt-dlp + youtube-comment-downloader] --> B[(comments_raw.csv)]
    B --> C[labeler<br/>RoBERTa teacher] --> D[(comments_labeled.csv)]
    D --> E[trainer<br/>TF-IDF + LR / NB / SVM<br/>5-fold CV] --> F[(sentiment_pipeline.joblib)]
  end
  subgraph Speed layer
    P[producer<br/>live poll or replay] -->|JSON, key=video_id| K[[Kafka topic<br/>youtube-comments<br/>3 partitions]]
    K --> S[Spark Structured Streaming<br/>1 master + 2 workers<br/>mapInPandas inference]
    F -. loaded once per Python worker .-> S
    S -->|bulk, _id=comment_id| ES[(Elasticsearch<br/>youtube-comments)]
    S -->|StreamingQueryListener| M[(pipeline-metrics)]
    ES --> KB[Kibana dashboard]
    M --> KB
  end
```

| Component | Image | Role |
|---|---|---|
| Kafka | `apache/kafka:3.7.0` (KRaft, no ZooKeeper) | Durable, replayable buffer; 3 partitions keyed by video |
| Spark | PySpark 3.5.3 on Python 3.11 + Java 17 | Standalone cluster: master, 2 workers (scalable) and a streaming driver |
| Elasticsearch | `8.13.4` | Explicitly mapped index; comment id as `_id`, so replays are idempotent |
| Kibana | `8.13.4` | Dashboard imported automatically from code |
| Trainer | same image as Spark | Guarantees the pickled model matches the inference runtime |

## Quick start

Requires Docker Desktop with about 6 GB of memory, and Python 3.11+ for the collection script.

```powershell
# 1. Collect a training corpus (no API key needed)
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install yt-dlp youtube-comment-downloader langdetect emoji pandas
python scripts/collect_comments.py --target 20000

# 2. Weak-label with RoBERTa, then train and compare models (both in Docker)
docker compose --profile train run --rm labeler
docker compose --profile train run --rm trainer

# 3. Start the streaming pipeline (live producer polls config/videos.txt)
docker compose up -d --build
```

Then open:
- Kibana dashboard: http://localhost:5601/app/dashboards#/view/ytsent-dashboard
- Spark master UI: http://localhost:8080 (and the streaming job UI at :4040)

The micro-batch interval defaults to 1 second; change it with `$env:TRIGGER="5 seconds"; docker compose up -d spark-stream`.

Load test with recorded comments instead of live ones:

```powershell
pip install kafka-python elasticsearch
python producer/producer.py replay --file data/comments_raw.csv --rate 0   # as fast as possible
python scripts/pipeline_report.py --since 10m
```

Scale out with `docker compose up -d --scale spark-worker=3`.

## Results

<!-- RESULTS:START -->
Measured on a laptop (Docker Desktop: 8 CPUs, 8 GB RAM). Spark ran 2 workers × 2 cores.

### Model (batch layer)

15,225 English comments from 175 Malaysia-related videos, weak-labelled by
`cardiffnlp/twitter-roberta-base-sentiment-latest` (42% positive, 35% neutral,
23% negative). 14,841 remained after cleaning and de-duplication. The split was
stratified 80/20, and the model was selected by 5-fold CV macro-F1.

| Model | Accuracy | Macro-F1 | CV macro-F1 | Train time | Inference |
|---|---|---|---|---|---|
| **Logistic Regression** (selected) | **0.735** | **0.718** | **0.721 ± 0.008** | 7.7 s | 20.9k comments/s |
| Linear SVM (calibrated) | 0.740 | 0.719 | 0.719 ± 0.007 | 1.0 s | 22.8k comments/s |
| Complement NB | 0.702 | 0.680 | 0.684 ± 0.004 | 0.7 s | 30.1k comments/s |
| Multinomial NB | 0.700 | 0.670 | 0.675 ± 0.009 | 0.9 s | 25.7k comments/s |

Per class (LR, held-out test): positive F1 0.85, neutral 0.67, negative 0.63.
Plots are in `models/model_comparison.png` and `models/confusion_matrix.png`.

### Streaming (speed layer)

Measured with `producer.py replay` and `scripts/pipeline_report.py`:

| Scenario | Comments | Kept up? | Median latency | p95 | p99 |
|---|---|---|---|---|---|
| Sustained 200 comments/s, 1 s trigger (default) | 12,000 | ✅ | **1.08 s** | 1.69 s | 1.87 s |
| Sustained 200 comments/s, 5 s trigger | 12,000 | ✅ | 3.33 s | 8.59 s | 10.6 s |
| Burst: 15,225 comments at once | 15,225 | ✅ | 5.57 s | 6.62 s | 6.75 s |

- **Peak Spark throughput: about 3,400 comments/s.** The full 15k burst was cleaned, classified and indexed in one 4.5 s micro-batch.
- Latency is measured **producer → Kafka → Spark → Elasticsearch** from a `produced_at` timestamp stamped on every message.
- 7 of 15,225 comments were dropped as too short to classify. Replays never created duplicates.
<!-- RESULTS:END -->

## Design decisions

- **One shared package for training and inference.** Text cleaning, label handling and model loading live in `ytsent/`, so the batch trainer and the Spark job can't drift apart.
- **Labels come from the model, never assumed.** Inference maps predictions through `model.classes_`, and teacher labels through `model.config.id2label`. A unit test and a trainer sanity gate (it refuses to save a model whose predictions collapse onto one class) guard this.
- **Vectorizer and classifier are saved as one scikit-learn `Pipeline`.** They can't be paired with the wrong vectorizer at inference time.
- **Emojis become tokens** (`emoji_face_with_tears_of_joy`) instead of being deleted, because they carry a lot of comment sentiment. There's no stop-word list, so negations like "not good" survive as bigrams.
- **Models are selected by 5-fold CV macro-F1** with `class_weight="balanced"`. The 20% test split is only used for the final report.
- **Real Spark cluster.** A standalone master plus N workers, with inference vectorised on the executors via `mapInPandas`. The model is loaded once per Python worker.
- **Exactly-once-ish indexing.** The comment id is the Elasticsearch `_id`, and the producer keeps a seen-set on disk, so replays don't create duplicates. Kafka is read from `earliest` with a checkpoint on a named volume, so nothing is lost while Spark is down.
- **Measured, not claimed.** Every message carries `produced_at`. End-to-end latency and Spark's per-batch throughput are stored in Elasticsearch and shown on the dashboard.
- **Explicit index templates** instead of dynamic mapping, and a **dashboard-as-code** generator (`elastic/build_dashboard.py`).
- **Version-matched images.** Spark 3.5.3 / Scala 2.12 Kafka jars are baked into the image, and the trainer runs in the same image as inference.

## Project layout

```
ytsent/            shared code: text cleaning, labels, model inference, ES sink
scripts/           collect_comments.py, label_comments.py, train_model.py, pipeline_report.py
producer/          Kafka producer (live + replay) and its Dockerfile
spark/             Spark streaming job and the shared Spark/trainer image
elastic/           index templates, Kibana data views, dashboard-as-code
config/            keywords.txt (training search terms), videos.txt (live videos)
tests/             unit tests (pytest)
```

## Known limitations

- Labels come from a RoBERTa "teacher", so the TF-IDF model's accuracy is agreement with that teacher, not with human labels.
- English only (comments are filtered with `langdetect`). Malay and Manglish are future work.
- Spark's Python workers are recycled after about 60 s idle, so the first micro-batch after a pause pays a 2–5 s import cost. Continuous streams stay warm.
- `youtube-comment-downloader` scrapes the public site. For production use, switch to the YouTube Data API v3.
