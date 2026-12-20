"""Download the raw inputs for the AI Product Performance Dashboard.

Pulls three sources and writes slim Parquet extracts to data/raw/:

  wildchat_conversations.parquet  one row per WildChat conversation; the text is
                                  reduced to length stats and never saved
  arena_battles.parquet           one row per Arena vote; conversation text skipped
  hf_models_<YYYY-MM-DD>.parquet  one snapshot of the mistralai models on the Hub

Parquet is read straight from the Hub (HfFileSystem), so the raw shards are not
written to disk. transform.py builds the star schema from these extracts.

Usage (from the repo root):
  uv run data_prep/download.py                      # everything
  uv run data_prep/download.py --only arena hf      # some sources
  uv run data_prep/download.py --max-files 1        # quick test on one shard each

Set HF_TOKEN (or run `hf auth login`) if a dataset is gated.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

WILDCHAT_REPO = "allenai/WildChat-1M"
ARENA_REPO = "lmarena-ai/arena-human-preference-140k"
HF_AUTHOR = "mistralai"

# Mistral model names, for checking which ones the Arena data includes.
MISTRAL_PATTERN = re.compile(
    r"mistral|mixtral|magistral|codestral|ministral|devstral|pixtral", re.IGNORECASE
)

# WildChat columns kept as they are; `conversation` and the moderation lists are
# reduced to derived fields below, and `header` is dropped.
WILDCHAT_KEEP = [
    "conversation_hash",
    "model",
    "timestamp",
    "turn",
    "language",
    "toxic",
    "redacted",
    "state",
    "country",
    "hashed_ip",
]

# Arena columns: everything except the three conversation-text columns.
ARENA_KEEP = [
    "id",
    "model_a",
    "model_b",
    "winner",
    "evaluation_session_id",
    "evaluation_order",
    "conv_metadata",
    "category_tag",
    "language",
    "is_code",
    "timestamp",
]

fs = HfFileSystem()


# --------------------------------------------------------------------------- helpers


def parquet_files(repo_id: str, max_files: int | None) -> list[str]:
    """Paths of a dataset's Parquet shards on the Hub, sorted."""
    files = sorted(fs.glob(f"datasets/{repo_id}/**/*.parquet"))
    if not files:
        raise RuntimeError(f"No Parquet files found in {repo_id}")
    print(f"{repo_id}: {len(files)} Parquet file(s)")
    return files[:max_files] if max_files else files


def print_schema(path: str) -> pa.Schema:
    with fs.open(path, "rb") as f:
        schema = pq.ParquetFile(f).schema_arrow
    print(f"\nSchema of {path.split('/')[-1]}:\n{schema}\n")
    return schema


def flatten_structs(table: pa.Table) -> pa.Table:
    """Flatten nested struct columns into dotted names (a.b.c) for Power BI."""
    while any(pa.types.is_struct(field.type) for field in table.schema):
        table = table.flatten()
    return table


def per_parent_sum(values: np.ndarray, parents: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(parents, weights=values, minlength=n)


def per_parent_max(values: np.ndarray, parents: np.ndarray, n: int) -> np.ndarray:
    out = np.full(n, np.nan)
    np.fmax.at(out, parents, values)
    return out


# --------------------------------------------------------------------------- WildChat


def conversation_stats(conv: pa.ChunkedArray, n: int) -> dict[str, np.ndarray]:
    """Character and word counts per conversation, split by user and assistant."""
    conv = conv.combine_chunks()
    parents = pc.list_parent_indices(conv).to_numpy()
    messages = pc.list_flatten(conv)
    role = messages.field("role").to_numpy(zero_copy_only=False)
    content = pc.fill_null(messages.field("content"), "")

    chars = pc.utf8_length(content).to_numpy().astype(float)
    words = pc.list_value_length(pc.utf8_split_whitespace(content)).to_numpy().astype(float)
    is_user = role == "user"
    is_assistant = role == "assistant"

    return {
        "user_chars": per_parent_sum(chars * is_user, parents, n),
        "assistant_chars": per_parent_sum(chars * is_assistant, parents, n),
        "user_words": per_parent_sum(words * is_user, parents, n),
        "assistant_words": per_parent_sum(words * is_assistant, parents, n),
        "first_prompt_words": _first_user_message_words(words, is_user, parents, n),
    }


def _first_user_message_words(words, is_user, parents, n) -> np.ndarray:
    out = np.zeros(n)
    idx = np.flatnonzero(is_user)
    # Messages come in order, so the first index per parent is the first prompt.
    first_parents, first_pos = np.unique(parents[idx], return_index=True)
    out[first_parents] = words[idx[first_pos]]
    return out


def moderation_stats(table: pa.Table, n: int) -> dict[str, np.ndarray]:
    """Per-conversation summaries of the OpenAI and Detoxify moderation results.

    Each column holds one result per message. A missing field is skipped with a
    warning, so a schema change does not stop the download.
    """
    out: dict[str, np.ndarray] = {}

    if "openai_moderation" in table.column_names:
        mod = table.column("openai_moderation").combine_chunks()
        parents = pc.list_parent_indices(mod).to_numpy()
        items = pc.list_flatten(mod)
        names = [items.type.field(i).name for i in range(items.type.num_fields)]
        if "flagged" in names:
            flagged = pc.fill_null(items.field("flagged"), False).to_numpy(zero_copy_only=False)
            out["openai_flagged_messages"] = per_parent_sum(flagged.astype(float), parents, n)
        else:
            print("  warning: openai_moderation has no 'flagged' field")
        if "category_scores" in names:
            scores = items.field("category_scores")
            per_category = [
                pc.fill_null(scores.field(i), 0.0).to_numpy(zero_copy_only=False)
                for i in range(scores.type.num_fields)
            ]
            max_score = np.max(np.vstack(per_category), axis=0).astype(float)
            out["openai_max_score"] = per_parent_max(max_score, parents, n)
        else:
            print("  warning: openai_moderation has no 'category_scores' field")

    if "detoxify_moderation" in table.column_names:
        mod = table.column("detoxify_moderation").combine_chunks()
        parents = pc.list_parent_indices(mod).to_numpy()
        items = pc.list_flatten(mod)
        names = [items.type.field(i).name for i in range(items.type.num_fields)]
        if "toxicity" in names:
            tox = pc.fill_null(items.field("toxicity"), 0.0).to_numpy(zero_copy_only=False)
            out["detoxify_max_toxicity"] = per_parent_max(tox.astype(float), parents, n)
        else:
            print("  warning: detoxify_moderation has no 'toxicity' field")

    return out


def download_wildchat(max_files: int | None) -> None:
    files = parquet_files(WILDCHAT_REPO, max_files)
    print_schema(files[0])
    out_path = RAW_DIR / "wildchat_conversations.parquet"
    writer: pq.ParquetWriter | None = None
    rows = 0
    try:
        for path in files:
            print(f"  reading {path.split('/')[-1]}")
            with fs.open(path, "rb") as f:
                pf = pq.ParquetFile(f)
                read_cols = [
                    c
                    for c in WILDCHAT_KEEP + ["conversation", "openai_moderation", "detoxify_moderation"]
                    if c in pf.schema_arrow.names
                ]
                for i in range(pf.num_row_groups):
                    table = pf.read_row_group(i, columns=read_cols)
                    n = table.num_rows
                    derived = conversation_stats(table.column("conversation"), n)
                    derived |= moderation_stats(table, n)
                    slim = table.select([c for c in WILDCHAT_KEEP if c in table.column_names])
                    for name, values in derived.items():
                        slim = slim.append_column(name, pa.array(values))
                    if writer is None:
                        writer = pq.ParquetWriter(out_path, slim.schema)
                    writer.write_table(slim)
                    rows += n
    finally:
        if writer is not None:
            writer.close()
    print(f"  wrote {rows:,} conversations to {out_path.relative_to(ROOT)}")

    summary = pq.read_table(out_path, columns=["model", "timestamp", "toxic"])
    print(f"  timestamps: {pc.min(summary['timestamp'])} to {pc.max(summary['timestamp'])}")
    print(f"  conversations flagged toxic: {pc.sum(summary['toxic'].cast(pa.int64()))}")
    print("  models:")
    for row in summary.group_by("model").aggregate([("model", "count")]).sort_by(
        [("model_count", "descending")]
    ).to_pylist():
        print(f"    {row['model']:<30} {row['model_count']:>9,}")


# --------------------------------------------------------------------------- Arena


def download_arena(max_files: int | None) -> None:
    files = parquet_files(ARENA_REPO, max_files)
    schema = print_schema(files[0])
    columns = [c for c in ARENA_KEEP if c in schema.names]
    missing = sorted(set(ARENA_KEEP) - set(columns))
    if missing:
        print(f"  warning: columns not in the dataset: {missing}")

    tables = []
    for path in files:
        print(f"  reading {path.split('/')[-1]}")
        with fs.open(path, "rb") as f:
            tables.append(pq.read_table(f, columns=columns))
    table = flatten_structs(pa.concat_tables(tables))

    out_path = RAW_DIR / "arena_battles.parquet"
    pq.write_table(table, out_path)
    print(f"  wrote {table.num_rows:,} votes to {out_path.relative_to(ROOT)}")
    print(f"  timestamps: {pc.min(table['timestamp'])} to {pc.max(table['timestamp'])}")

    # Battles per model, counting both sides, so you can check coverage before
    # claiming any Mistral comparison.
    sides = pa.concat_arrays(
        [table["model_a"].combine_chunks(), table["model_b"].combine_chunks()]
    )
    counts = pc.value_counts(sides).to_pylist()
    counts.sort(key=lambda r: r["counts"], reverse=True)
    print(f"  {len(counts)} models; battles per model:")
    for r in counts:
        mark = "  <- Mistral" if MISTRAL_PATTERN.search(r["values"] or "") else ""
        print(f"    {r['values']:<45} {r['counts']:>7,}{mark}")
    if not any(MISTRAL_PATTERN.search(r["values"] or "") for r in counts):
        print("  warning: no Mistral models found in this data")


# --------------------------------------------------------------------------- HF Hub


def download_hf_models() -> None:
    """Snapshot of every mistralai model: downloads and likes.

    `downloads` covers the last 30 days; `downloads_all_time` is cumulative. Run
    this again on later dates to build up FactHFModelSnapshot.
    """
    today = dt.date.today()
    models = HfApi().list_models(
        author=HF_AUTHOR,
        expand=["downloads", "downloadsAllTime", "likes", "createdAt", "pipeline_tag", "library_name"],
    )
    rows = [
        {
            "snapshot_date": today,
            "model_id": m.id,
            "downloads_30d": m.downloads,
            "downloads_all_time": m.downloads_all_time,
            "likes": m.likes,
            "created_at": m.created_at,
            "pipeline_tag": m.pipeline_tag,
            "library_name": m.library_name,
        }
        for m in models
    ]
    table = pa.Table.from_pylist(rows)
    out_path = RAW_DIR / f"hf_models_{today.isoformat()}.parquet"
    pq.write_table(table, out_path)
    print(f"{HF_AUTHOR}: wrote {len(rows)} models to {out_path.relative_to(ROOT)}")
    for r in sorted(rows, key=lambda r: r["downloads_30d"] or 0, reverse=True)[:10]:
        print(f"    {r['model_id']:<55} {r['downloads_30d'] or 0:>12,}")


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["wildchat", "arena", "hf"],
        default=["wildchat", "arena", "hf"],
        help="which sources to download (default: all)",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="read at most this many Parquet files per dataset (for a quick test)",
    )
    args = parser.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if "hf" in args.only:
        download_hf_models()
    if "arena" in args.only:
        download_arena(args.max_files)
    if "wildchat" in args.only:
        download_wildchat(args.max_files)


if __name__ == "__main__":
    main()
