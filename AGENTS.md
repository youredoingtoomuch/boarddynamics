# Agent Notes

This repository keeps multiple generations of transcript data that feed the embedding and inference pipelines. Use the following map when reading or writing data files.

## Key directories
- `generated_transcripts/`: Raw transcripts and annotation payloads. Base transcripts live alongside annotation runs (`simple_runs`, `redundancy_focus_annotations`, `importance_valence_annotations`, `expertise_topic_annotations`) plus minutes conversions such as `segmented_minutes` and `simple_runs_minutes`.
- `generated_transcripts_with_predictions/`: Derived transcripts enriched with embedding-driven features and predictions; produced by `embed.py` and consumed by evaluation scripts like `minimal_inference.py`.

## Data shapes
- **Raw transcripts** (`generated_transcripts/*.json`): Each file carries board-level metadata (e.g., `board`, `agenda_index`, `agenda_items`) and a `transcript` list of speaker turns containing fields such as `speaker`, `content`, guidance `prompt`, and baseline labels (`redundancy`, `focus`, `importance`, `response_valence_triggered`, `expertise`, plus topical cues). These are the starting point for embedding and inference pipelines.
- **Hybrid transcripts that mix simple runs with annotations**:
  - Annotation payloads combine base simple-run files (`simple_runs/*.json` or `simple_runs_minutes/*.json`) with one or more annotation streams. Segmented annotation folders (`redundancy_focus_annotations`, `importance_valence_annotations`, `expertise_topic_annotations`) add contextual windows and requested label targets around each injected entry. Minutes variants (`segmented_minutes`, `simple_runs_minutes`) carry the same structure but use `minute_entry`/`context_minutes` blocks instead of transcript text.
  - Enriched outputs in `generated_transcripts_with_predictions/` preserve the link back to the originating simple run through `base_file` and `insert_index`, and include both textual content and derived telemetry (`embed_sim`, `has_new_clusters`, variety/novelty metrics, DBpedia coverage, requested labels, etc.). These hybrid records let embedding (`genembeds.py`) and scoring (`embed.py`) pipelines blend raw minutes or transcript text with per-annotation features before downstream evaluation (`minimal_inference.py`).

When updating or adding data-processing code, keep these directory conventions and payload shapes intact so embedding, generation, and evaluation scripts interoperate without extra configuration.
