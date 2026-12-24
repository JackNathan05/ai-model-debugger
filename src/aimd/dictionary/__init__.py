"""Feature dictionary data: example contexts, statistics and labels for transcoder features.

Neuronpedia has no dashboards for the Qwen3 0.6B development transcoders, so this package
builds our own (PRD Phase 1.2: "View example text that activates a feature", "Inspect feature
descriptions"). Layout on disk, one directory per transcoder set and revision:

    data/dictionary/<transcoder_set_id>/<revision[:12]>/
        manifest.json        how it was built (corpus, revisions, software) - PRD 10.3
        contexts.parquet     corpus contexts: context id, token ids, token strings
        layer_<L>.parquet    top-k activating examples per feature (feature, rank, activation,
                             context, position)
        stats_<L>.parquet    per-feature max activation and firing frequency
        labels.jsonl         descriptions, by Claude (aimd.dictionary.label) or a person, append-only
        checks.jsonl         tests of descriptions on unseen texts (ADR-007), append-only
        reviews.jsonl        a person's verdicts: confirmed, rejected, cleared; append-only
        firings/L<L>_<F>.parquet  every firing of one feature, collected on request

Readers (aimd.dictionary.store) need only pyarrow, so the API can serve this without torch.
"""

from pathlib import Path

DEFAULT_DICTIONARY_DIR = Path(__file__).resolve().parents[3] / "data" / "dictionary"


def set_dir(root: Path, transcoder_set_id: str, revision: str) -> Path:
    return Path(root) / transcoder_set_id / revision[:12]
