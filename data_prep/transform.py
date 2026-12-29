"""Build the dashboard's star schema from the raw extracts.

Reads data/raw/ (written by download.py) and data_prep/seeds/models.csv, and
writes one Parquet file per table to data/model/, ready for Power BI:

  Facts       FactConversation   one row per WildChat conversation
              FactArenaResult    two rows per Arena vote: one from each model's side
              FactHFSnapshot     one row per mistralai repo per snapshot date
  Dimensions  DimDate, DimModel, DimOpponent (copy of DimModel), DimLanguage,
              DimCountry, DimUser, DimPromptType

Every key is an integer. Every relationship is many-to-one from a fact to a
dimension; the script stops if a fact has a key its dimension lacks.

Usage (from the repo root):
  uv run data_prep/transform.py
"""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl
import pycountry

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "data" / "model"
SEED_MODELS = Path(__file__).resolve().parent / "seeds" / "models.csv"

# An IP with at least this many conversations is a "heavy IP": likely a script
# or a shared IP. Flagged on DimUser, not removed. See notebooks/01.
HEAVY_IP_THRESHOLD = 500

# A language gets its own group if it has at least this share of conversations
# (WildChat) or votes (Arena); the rest are grouped as "Other".
LANGUAGE_GROUP_MIN_SHARE = 0.01

UNKNOWN = "Unknown"

# --------------------------------------------------------------------------- language

# WildChat stores language names; map them to ISO 639-1 codes (Arena's format).
WILDCHAT_LANGUAGE_CODES = {
    "Afrikaans": "af", "Albanian": "sq", "Arabic": "ar", "Armenian": "hy",
    "Azerbaijani": "az", "Basque": "eu", "Belarusian": "be", "Bengali": "bn",
    "Bokmal": "nb", "Bosnian": "bs", "Bulgarian": "bg", "Catalan": "ca",
    "Chinese": "zh", "Croatian": "hr", "Czech": "cs", "Danish": "da",
    "Dutch": "nl", "English": "en", "Esperanto": "eo", "Estonian": "et",
    "Finnish": "fi", "French": "fr", "Ganda": "lg", "Georgian": "ka",
    "German": "de", "Greek": "el", "Gujarati": "gu", "Hebrew": "he",
    "Hindi": "hi", "Hungarian": "hu", "Icelandic": "is", "Indonesian": "id",
    "Irish": "ga", "Italian": "it", "Japanese": "ja", "Kazakh": "kk",
    "Korean": "ko", "Latin": "la", "Latvian": "lv", "Lithuanian": "lt",
    "Macedonian": "mk", "Malay": "ms", "Maori": "mi", "Marathi": "mr",
    "Mongolian": "mn", "Nolang": "und", "Nynorsk": "nn", "Persian": "fa",
    "Polish": "pl", "Portuguese": "pt", "Romanian": "ro", "Russian": "ru",
    "Serbian": "sr", "Shona": "sn", "Slovak": "sk", "Slovene": "sl",
    "Somali": "so", "Sotho": "st", "Spanish": "es", "Swahili": "sw",
    "Swedish": "sv", "Tagalog": "tl", "Tamil": "ta", "Thai": "th",
    "Tsonga": "ts", "Tswana": "tn", "Turkish": "tr", "Ukrainian": "uk",
    "Urdu": "ur", "Vietnamese": "vi", "Welsh": "cy", "Xhosa": "xh",
    "Yoruba": "yo", "Zulu": "zu",
}

# Arena codes that differ from the ones above.
ARENA_CODE_FIXES = {"iw": "he", "in": "id", "ji": "yi", "no": "nb", "<err>": "und"}

# Rough characters per token, used only to estimate WildChat tokens (the text
# was dropped). Chinese, Japanese and Korean use about one token per character;
# other non-Latin scripts sit in between. State this as an estimate.
CJK_CODES = {"zh", "ja", "ko"}
OTHER_SCRIPT_CODES = {
    "ru", "uk", "be", "bg", "mk", "sr", "kk", "mn", "ky", "tg",  # Cyrillic
    "ar", "fa", "ur", "ps", "ku", "he", "yi",  # Arabic, Hebrew
    "el", "hy", "ka", "th", "lo", "km", "my", "am", "si",
    "hi", "mr", "ne", "bn", "gu", "pa", "ta", "te", "kn", "ml", "or",  # Indic
}


def normalize_arena_code(code: str | None) -> str:
    if not code or code == "und":
        return "und"
    code = ARENA_CODE_FIXES.get(code, code)
    code = code.split("-")[0].lower()  # zh-Hant -> zh, pt-BR -> pt
    # Codes that are not ISO 639 (e.g. "xx") count as unknown.
    known = (
        code in WILDCHAT_LANGUAGE_CODES.values()
        or (len(code) == 2 and pycountry.languages.get(alpha_2=code) is not None)
        or (len(code) == 3 and pycountry.languages.get(alpha_3=code) is not None)
    )
    return code if known else "und"


def language_name(code: str) -> str:
    if code == "und":
        return UNKNOWN
    for name, c in WILDCHAT_LANGUAGE_CODES.items():
        if c == code:
            return name
    lang = (
        pycountry.languages.get(alpha_2=code)
        if len(code) == 2
        else pycountry.languages.get(alpha_3=code)
    )
    if lang is None:
        return code
    return re.sub(r"\s*\(.*\)$", "", lang.name)  # "Malay (macrolanguage)" -> "Malay"


def chars_per_token(code: str) -> float:
    if code in CJK_CODES:
        return 1.0
    if code in OTHER_SCRIPT_CODES:
        return 2.5
    return 4.0


def build_dim_language(wc: pl.DataFrame, arena: pl.DataFrame) -> pl.DataFrame:
    shares = []
    for df in (wc, arena):
        shares.append(
            df.group_by("language_code")
            .agg(pl.len().alias("n"))
            .with_columns((pl.col("n") / pl.col("n").sum()).alias("share"))
            .select("language_code", "share")
        )
    codes = (
        pl.concat(shares)
        .group_by("language_code")
        .agg(pl.col("share").max().alias("max_share"))
        .sort("language_code")
    )
    return (
        codes.with_columns(
            pl.col("language_code").map_elements(language_name, return_dtype=pl.String).alias("language"),
            pl.col("language_code").map_elements(chars_per_token, return_dtype=pl.Float64).alias("chars_per_token"),
        )
        .with_columns(
            pl.when(pl.col("language_code") == "und").then(pl.lit(UNKNOWN))
            .when(pl.col("max_share") >= LANGUAGE_GROUP_MIN_SHARE).then(pl.col("language"))
            .otherwise(pl.lit("Other"))
            .alias("language_group")
        )
        .with_row_index("language_key", offset=1)
        .select("language_key", "language_code", "language", "language_group", "chars_per_token")
    )


# --------------------------------------------------------------------------- model

HF_VARIANT = r"(?i)(gguf|bf16|fp8|nvfp4|onnx|eagle)"


def hf_family(repo: str) -> str:
    """Family from a mistralai repo name: Mistral-Small-... -> Mistral Small."""
    name = repo.split("/", 1)[1]
    if "Codestral" in name:
        return "Codestral"
    parts = name.split("-")
    if parts[0] == "Mistral" and len(parts) > 1:
        return f"Mistral {parts[1]}"
    return parts[0]


def build_dim_model(wc: pl.DataFrame, arena: pl.DataFrame, hf: pl.DataFrame) -> pl.DataFrame:
    seed = pl.read_csv(
        SEED_MODELS,
        schema_overrides={
            "input_price_per_1m": pl.Float64,
            "output_price_per_1m": pl.Float64,
            "open_weights": pl.Boolean,
        },
    )
    wildchat_models = set(wc["model"].unique())
    arena_models = set(arena["model_a"].unique()) | set(arena["model_b"].unique())
    hf_repos = set(hf["model_id"].unique())

    missing = sorted((wildchat_models | arena_models) - set(seed["model_name"]))
    if missing:
        print(f"  warning: models not in seeds/models.csv (provider set to {UNKNOWN}): {missing}")

    used = pl.DataFrame({"model_name": sorted(wildchat_models | arena_models)})
    models = used.join(seed, on="model_name", how="left").with_columns(
        pl.col("provider").fill_null(UNKNOWN),
        pl.col("family").fill_null(UNKNOWN),
    )

    # Mistral repos on the Hub that no WildChat or Arena model maps to get rows of their own.
    seeded_repos = set(seed["hf_repo"].drop_nulls())
    hf_only = pl.DataFrame({"hf_repo": sorted(hf_repos - seeded_repos)}).with_columns(
        pl.col("hf_repo").str.replace(r"^mistralai/", "").alias("model_name"),
        pl.lit("Mistral AI").alias("provider"),
        pl.col("hf_repo").map_elements(hf_family, return_dtype=pl.String).alias("family"),
        pl.lit(True).alias("open_weights"),
    )
    models = pl.concat([models, hf_only], how="diagonal_relaxed")

    return (
        models.with_columns(
            pl.col("model_name").is_in(list(wildchat_models)).alias("in_wildchat"),
            pl.col("model_name").is_in(list(arena_models)).alias("in_arena"),
            pl.col("hf_repo").is_in(list(hf_repos)).fill_null(False).alias("on_hf"),
            # Quantized or format copies of another repo (GGUF, BF16, ...).
            pl.col("hf_repo").str.contains(HF_VARIANT).fill_null(False).alias("is_hf_variant"),
        )
        .sort("provider", "family", "model_name")
        .with_row_index("model_key", offset=1)
        .select(
            "model_key", "model_name", "provider", "family", "open_weights",
            "input_price_per_1m", "output_price_per_1m", "price_source", "hf_repo",
            "in_wildchat", "in_arena", "on_hf", "is_hf_variant",
        )
    )


# --------------------------------------------------------------------------- other dimensions


def build_dim_country(wc: pl.DataFrame) -> pl.DataFrame:
    return (
        wc.select(pl.col("country").fill_null(UNKNOWN))
        .unique()
        .sort("country")
        .with_row_index("country_key", offset=1)
    )


def build_dim_user(wc: pl.DataFrame) -> pl.DataFrame:
    return (
        wc.sort("timestamp")
        .group_by("hashed_ip")
        .agg(
            pl.col("timestamp").first().dt.date().alias("first_seen_date"),
            pl.col("timestamp").last().dt.date().alias("last_seen_date"),
            pl.col("country").first().fill_null(UNKNOWN).alias("first_country"),
            pl.len().alias("conversations"),
        )
        .with_columns(
            pl.col("first_seen_date").dt.truncate("1w").alias("cohort_week"),
            pl.col("first_seen_date").dt.truncate("1mo").alias("cohort_month"),
            (pl.col("conversations") >= HEAVY_IP_THRESHOLD).alias("is_heavy_ip"),
        )
        .sort("hashed_ip")
        .with_row_index("user_key", offset=1)
        .select(
            "user_key", "hashed_ip", "first_seen_date", "last_seen_date", "cohort_week",
            "cohort_month", "first_country", "conversations", "is_heavy_ip",
        )
    )


PROMPT_TYPES = ["Code", "Math", "Creative writing", "Instruction following", "Other"]


def build_dim_prompt_type() -> pl.DataFrame:
    return pl.DataFrame({"prompt_type": PROMPT_TYPES}).with_row_index("prompt_type_key", offset=1)


def build_dim_date(dates: list[pl.Series]) -> pl.DataFrame:
    all_dates = pl.concat([d.cast(pl.Date) for d in dates])
    days = pl.date_range(all_dates.min(), all_dates.max(), "1d", eager=True).alias("date")
    return (
        pl.DataFrame(days)
        .with_columns(
            date_key_expr(pl.col("date")).alias("date_key"),
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.quarter().alias("quarter"),
            pl.col("date").dt.month().alias("month_number"),
            pl.col("date").dt.strftime("%B").alias("month_name"),
            pl.col("date").dt.strftime("%Y-%m").alias("year_month"),
            pl.col("date").dt.truncate("1mo").alias("month_start"),
            pl.col("date").dt.truncate("1w").alias("week_start"),
            pl.col("date").dt.week().alias("iso_week"),
            pl.col("date").dt.weekday().alias("day_of_week"),  # 1 = Monday
            pl.col("date").dt.strftime("%A").alias("day_name"),
            (pl.col("date").dt.weekday() >= 6).alias("is_weekend"),
        )
        .select("date_key", pl.exclude("date_key"))
    )


def date_key_expr(date: pl.Expr) -> pl.Expr:
    """yyyymmdd as an integer, e.g. 2023-04-09 -> 20230409."""
    return date.dt.strftime("%Y%m%d").cast(pl.Int64)


# --------------------------------------------------------------------------- facts


def build_fact_conversation(wc, dim_user, dim_model, dim_language, dim_country) -> pl.DataFrame:
    return (
        wc.with_row_index("conversation_key", offset=1)
        .with_columns(
            pl.col("timestamp").dt.replace_time_zone(None).alias("timestamp_utc"),
            pl.col("country").fill_null(UNKNOWN),
        )
        .join(dim_user.select("hashed_ip", "user_key"), on="hashed_ip", how="left")
        .join(dim_model.select(pl.col("model_name").alias("model"), "model_key"), on="model", how="left")
        .join(dim_language.select("language_code", "language_key", "chars_per_token"), on="language_code", how="left")
        .join(dim_country, on="country", how="left")
        .select(
            "conversation_key",
            "conversation_hash",
            date_key_expr(pl.col("timestamp_utc")).alias("date_key"),
            pl.col("timestamp_utc").dt.hour().alias("hour_utc"),
            "user_key",
            "model_key",
            "language_key",
            "country_key",
            pl.col("state").fill_null(UNKNOWN),
            pl.col("turn").alias("turns"),
            *[
                pl.col(c).cast(pl.Int64)
                for c in ("user_chars", "assistant_chars", "user_words", "assistant_words", "first_prompt_words")
            ],
            # Estimates: text sent and received, ignoring the history resent with each turn.
            (pl.col("user_chars") / pl.col("chars_per_token")).round(0).cast(pl.Int64).alias("est_input_tokens"),
            (pl.col("assistant_chars") / pl.col("chars_per_token")).round(0).cast(pl.Int64).alias("est_output_tokens"),
            pl.col("redacted").alias("is_redacted"),
            # Always false in the public WildChat-1M; filled in the gated full version.
            pl.col("toxic").alias("is_toxic"),
            (pl.col("openai_flagged_messages") > 0).alias("has_openai_flag"),
        )
    )


def prompt_type_expr() -> pl.Expr:
    """One label per vote; the first matching tag wins, in PROMPT_TYPES order."""
    return (
        pl.when(pl.col("is_code")).then(pl.lit("Code"))
        .when(pl.col("is_math")).then(pl.lit("Math"))
        .when(pl.col("is_creative_writing")).then(pl.lit("Creative writing"))
        .when(pl.col("is_instruction_following")).then(pl.lit("Instruction following"))
        .otherwise(pl.lit("Other"))
        .alias("prompt_type")
    )


def build_fact_arena(arena, dim_model, dim_language, dim_prompt_type) -> pl.DataFrame:
    def side(me: str, other: str) -> pl.DataFrame:
        # One row per vote from one model's point of view.
        return arena.select(
            pl.col("id").alias("vote_id"),
            "evaluation_session_id",
            "evaluation_order",
            pl.lit(me[-1].upper()).alias("side"),
            pl.col("timestamp").alias("timestamp_utc"),
            pl.col(f"model_{me}").alias("model"),
            pl.col(f"model_{other}").alias("opponent"),
            pl.when(pl.col("winner") == f"model_{me}").then(pl.lit("win"))
            .when(pl.col("winner") == f"model_{other}").then(pl.lit("loss"))
            .otherwise(pl.col("winner"))  # tie, both_bad
            .alias("result"),
            "language_code",
            pl.col("is_code").fill_null(False),
            pl.col("category_tag.math_v0.1.math").fill_null(False).alias("is_math"),
            pl.col("category_tag.creative_writing_v0.1.creative_writing").fill_null(False).alias("is_creative_writing"),
            pl.col("category_tag.if_v0.1.if").fill_null(False).alias("is_instruction_following"),
            pl.col("conv_metadata.turns").alias("turns"),
            # Input actually sent to this model (prompt plus earlier turns of the session).
            pl.col(f"conv_metadata.context_{me}_tokens").alias("input_tokens"),
            pl.col(f"conv_metadata.sum_assistant_{me}_tokens").alias("output_tokens"),
            pl.col(f"conv_metadata.sum_assistant_{other}_tokens").alias("opponent_output_tokens"),
        )

    model_keys = dim_model.select(pl.col("model_name").alias("model"), "model_key")
    return (
        pl.concat([side("a", "b"), side("b", "a")])
        .sort("timestamp_utc", "vote_id", "side")
        .with_row_index("arena_result_key", offset=1)
        .with_columns(prompt_type_expr())
        .join(model_keys, on="model", how="left")
        .join(model_keys.rename({"model": "opponent", "model_key": "opponent_key"}), on="opponent", how="left")
        .join(dim_language.select("language_code", "language_key"), on="language_code", how="left")
        .join(dim_prompt_type, on="prompt_type", how="left")
        .select(
            "arena_result_key", "vote_id", "evaluation_session_id", "evaluation_order", "side",
            date_key_expr(pl.col("timestamp_utc")).alias("date_key"),
            "model_key", "opponent_key", "language_key", "prompt_type_key",
            "result", "is_code", "is_math", "is_creative_writing", "is_instruction_following",
            "turns", "input_tokens", "output_tokens", "opponent_output_tokens",
        )
    )


def build_fact_hf(hf, dim_model) -> pl.DataFrame:
    return (
        hf.join(
            dim_model.select(pl.col("hf_repo").alias("model_id"), "model_key"),
            on="model_id",
            how="left",
        )
        .select(
            date_key_expr(pl.col("snapshot_date")).alias("date_key"),
            "model_key",
            "downloads_30d",
            "downloads_all_time",
            "likes",
            pl.col("created_at").dt.replace_time_zone(None).dt.date().alias("repo_created_date"),
        )
    )


# --------------------------------------------------------------------------- checks and output


def check_keys(fact_name: str, fact: pl.DataFrame, key: str, dim: pl.DataFrame, dim_key: str | None = None) -> None:
    """Every fact key must exist in its dimension (no blanks in Power BI)."""
    dim_key = dim_key or key
    nulls = fact[key].null_count()
    orphans = fact.select(key).drop_nulls().join(dim.select(dim_key).rename({dim_key: key}), on=key, how="anti")
    if nulls or orphans.height:
        raise ValueError(f"{fact_name}.{key}: {nulls} nulls, {orphans.height} keys missing from the dimension")


def for_power_bi(df: pl.DataFrame) -> pl.DataFrame:
    """Use types Power BI reads cleanly: signed 64-bit integers, no time zones."""
    casts = []
    for name, dtype in df.schema.items():
        if dtype in (pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Int8, pl.Int16, pl.Int32):
            casts.append(pl.col(name).cast(pl.Int64))
        elif isinstance(dtype, pl.Datetime):
            casts.append(pl.col(name).dt.replace_time_zone(None).dt.cast_time_unit("us"))
    return df.with_columns(casts) if casts else df


def main() -> None:
    print("Reading data/raw/")
    wc = pl.read_parquet(RAW_DIR / "wildchat_conversations.parquet").with_columns(
        pl.col("language").replace_strict(WILDCHAT_LANGUAGE_CODES, default="und").alias("language_code")
    )
    arena = pl.read_parquet(RAW_DIR / "arena_battles.parquet").with_columns(
        pl.col("language").map_elements(normalize_arena_code, return_dtype=pl.String).alias("language_code")
    )
    hf = pl.read_parquet(RAW_DIR / "hf_models_*.parquet")

    print("Building dimensions")
    dim_language = build_dim_language(wc, arena)
    dim_model = build_dim_model(wc, arena, hf)
    dim_country = build_dim_country(wc)
    dim_user = build_dim_user(wc)
    dim_prompt_type = build_dim_prompt_type()
    dim_opponent = dim_model.select(
        pl.col("model_key").alias("opponent_key"),
        pl.col("model_name").alias("opponent_model"),
        pl.col("provider").alias("opponent_provider"),
        pl.col("family").alias("opponent_family"),
        pl.col("open_weights").alias("opponent_open_weights"),
    )

    print("Building facts")
    fact_conversation = build_fact_conversation(wc, dim_user, dim_model, dim_language, dim_country)
    fact_arena = build_fact_arena(arena, dim_model, dim_language, dim_prompt_type)
    fact_hf = build_fact_hf(hf, dim_model)

    dim_date = build_dim_date(
        [
            pl.Series(fact_conversation["date_key"].cast(pl.String).str.to_date("%Y%m%d")),
            pl.Series(fact_arena["date_key"].cast(pl.String).str.to_date("%Y%m%d")),
            hf["snapshot_date"],
        ]
    )

    print("Checking keys")
    for fact_name, fact, keys in [
        ("FactConversation", fact_conversation, [("date_key", dim_date), ("user_key", dim_user), ("model_key", dim_model), ("language_key", dim_language), ("country_key", dim_country)]),
        ("FactArenaResult", fact_arena, [("date_key", dim_date), ("model_key", dim_model), ("opponent_key", dim_opponent), ("language_key", dim_language), ("prompt_type_key", dim_prompt_type)]),
        ("FactHFSnapshot", fact_hf, [("date_key", dim_date), ("model_key", dim_model)]),
    ]:
        for key, dim in keys:
            check_keys(fact_name, fact, key, dim)
    for name, dim, key in [("DimModel", dim_model, "model_key"), ("DimUser", dim_user, "user_key"), ("DimLanguage", dim_language, "language_key")]:
        if dim[key].n_unique() != dim.height:
            raise ValueError(f"{name}.{key} is not unique")
    if dim_language["language_code"].n_unique() != dim_language.height:
        raise ValueError("DimLanguage.language_code is not unique")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tables = {
        "FactConversation": fact_conversation,
        "FactArenaResult": fact_arena,
        "FactHFSnapshot": fact_hf,
        "DimDate": dim_date,
        "DimModel": dim_model,
        "DimOpponent": dim_opponent,
        "DimLanguage": dim_language,
        "DimCountry": dim_country,
        "DimUser": dim_user,
        "DimPromptType": dim_prompt_type,
    }
    print(f"Writing {MODEL_DIR.relative_to(ROOT)}/")
    for name, table in tables.items():
        for_power_bi(table).write_parquet(MODEL_DIR / f"{name}.parquet")
        print(f"  {name:<18} {table.height:>9,} rows  {table.width:>3} columns")

    heavy = dim_user.filter(pl.col("is_heavy_ip"))
    print(
        f"\nHeavy IPs (>= {HEAVY_IP_THRESHOLD} conversations): {heavy.height} users, "
        f"{heavy['conversations'].sum() / fact_conversation.height:.1%} of conversations"
    )
    unpriced = dim_model.filter(pl.col("in_arena") & pl.col("input_price_per_1m").is_null())
    if unpriced.height:
        print(f"Arena models without prices in seeds/models.csv: {unpriced.height} (fill them in for the cost page)")
    print(f"Language groups: {sorted(dim_language['language_group'].unique())}")


if __name__ == "__main__":
    main()
