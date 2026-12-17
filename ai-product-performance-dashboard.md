# AI Product Performance Dashboard (Power BI Project)

Portfolio project: a Power BI dashboard, built on public data, that measures how a chat AI product performs.

**Goal:** define the product's key metrics, model the data behind them, and turn the results into findings and ideas for improvement: usage and retention, model quality, cost, and the adoption of open-weight models.

**Format:** Power BI Project (`.pbip`). The semantic model is saved as TMDL text files, so the repo on GitHub shows the DAX measures, the metric definitions and the commit history. Nobody needs Power BI Desktop to review it.

---

## Data sources

| Dataset | Where | What it gives | Used for |
|---|---|---|---|
| WildChat-1M | Hugging Face `allenai/WildChat-1M` (ODC-BY, not gated) | 837,987 real chatbot conversations from 178,724 distinct IPs, 9 Apr 2023 – 29 Apr 2024: `timestamp`, `country`, `state`, `language`, `model` (GPT-3.5 and GPT-4 versions), `turn`, `hashed_ip`. Toxic conversations removed (see notes) | Usage and engagement (stands in for product logs) |
| WildChat-1M full version | Hugging Face, gated: request access (name and terms on the WildChat-1M card, under "Full Version with Toxic Content") | The same data with the toxic conversations kept | Trust and safety (page 3) |
| Chatbot Arena preferences | Hugging Face `lmarena-ai/arena-human-preference-140k` (CC-BY-4.0, not gated) | 135,634 human votes between pairs of 53 models, 17 Apr – 24 Jul 2025: `winner` (`model_a`, `model_b`, `tie`, `both_bad`), `language`, `is_code`, `category_tag` (creative writing, math, instruction-following, criteria), token counts in `conv_metadata` | Quality: win rates. Token counts for cost |
| Hugging Face Hub API | `https://huggingface.co/api/models?author=mistralai` | Downloads (last 30 days and all-time) and likes for each Mistral AI model (86 models on 16 Dec 2026) | Open-weight model adoption |
| Artificial Analysis / Epoch AI | Their websites (CSV or API) | Benchmark scores, price per token, speed and latency for each model | Cost vs. quality |

Left out for now: **LMSYS-Chat-1M** (`lmsys/lmsys-chat-1m`, gated). It was collected Apr–Aug 2023, before Mistral released any model, and has no timestamps or user IDs. The older `lmsys/chatbot_arena_conversations` (2023) has no Mistral models either.

**Notes**
- WildChat comes from ChatGPT conversations. The dashboard uses it as a stand-in for a chat product's usage logs.
- There is no user ID in WildChat. An "active user" is a `hashed_ip`, so say that in the metric definitions (shared IPs merge users, changing IPs split them).
- Public WildChat-1M has the toxic conversations removed, and the moderation scores with them: in a test shard no conversation is flagged by OpenAI moderation and the highest Detoxify score is 0.10. Page 3 needs the gated full version.
- Licenses: WildChat-1M is ODC-BY and Arena 140k is CC-BY-4.0 (model responses fall under each provider's terms). Both allow redistribution with attribution, but commit the download script, not the data: the files are several GB. Credit both datasets in the README.
- Drop the conversation text in Python and keep derived fields (word counts, number of turns). Load Parquet, not CSV.
- Mistral models in Arena 140k (battles, full download): `mistral-medium-2505` (9,135, 4th most of 53 models), `mistral-small-3.1-24b-instruct-2503` (3,271), `magistral-medium-2506` (2,606), `mistral-small-2506` (2,373). All have enough votes for overall win rates; check the counts before splitting by language or category.
- WildChat covers 2023–24 and Arena covers 2025. They feed different pages; don't put them on one date axis or join them on model.

---

## Dashboard pages

### 1. Product health (from WildChat)
- Daily, weekly and monthly active users, and stickiness (daily ÷ monthly)
- Conversations per user, turns per conversation
- Retention by cohort (week 1 and week 4)
- Language and country mix over time

### 2. Model quality (from Arena)
- Win rate for each model, overall and against each opponent
- Win rate by language and by prompt category. This shows where a model underperforms.
- Tie rate and "both bad" rate

### 3. Trust and safety (from the gated WildChat full version)
- Share of conversations flagged as toxic, by language, country and model
- Trend over time
- If access isn't granted, drop this page and say why in the README. Public WildChat has no toxic conversations to count.

### 4. Cost and efficiency (from token counts and public prices)
- Estimated cost per conversation, from the Arena token counts (`conv_metadata`) and 2025 prices
- Estimated cost per active user, from WildChat character counts (characters per token by language: word counts fail for Chinese and Japanese) and 2023 GPT-3.5 and GPT-4 prices
- Quality vs. price scatter plot (Arena win rate or benchmark score against $ per 1M tokens)

### 5. Open-weight adoption (Mistral AI models on Hugging Face)
- Downloads and likes for each `mistralai` model
- Share of downloads by model family

### 6. Opportunities
A written page of 3–5 findings backed by visuals, e.g.:
- "Users writing in language X leave after one turn N% more often than English users."
- "Model Y loses most often on coding prompts."
- "Toxicity flags are concentrated in segment Z."

This page turns the metrics into concrete ideas for improving the product.

---

## Metric definitions (write these down; this is part of the deliverable)

| Metric | Definition | Measure name (DAX) |
|---|---|---|
| Active user | A `hashed_ip` with ≥1 conversation in the period (an IP stands in for a user) | `[Active Users]` |
| Stickiness | Daily active users ÷ monthly active users (average over the month) | `[Stickiness]` |
| Engaged conversation | A conversation with ≥3 turns | `[Engaged Conv %]` |
| Week-N retention | Share of a cohort (users grouped by first week of use) active in week N | `[Retention WN]` |
| Win rate | Wins ÷ (wins + losses), ties and "both bad" left out (state that choice) | `[Win Rate]` |
| Toxicity rate | Conversations with `toxic` = true ÷ all conversations (full WildChat version only) | `[Toxicity Rate]` |
| Cost per conversation | (input tokens × input price + output tokens × output price) ÷ conversations | `[Cost per Conv]` |

Put each definition in the measure's description in TMDL as well, so it shows up in the model.

---

## Data model (star schema)

Built by `data_prep/transform.py` into `data/model/` (one Parquet file per table). Model attributes come from the hand-written seed `data_prep/seeds/models.csv`.

```
                         DimDate
                 ┌──────────┼──────────────┐
                 │          │              │
  DimUser ── FactConversation   FactArenaResult ── DimPromptType
                 │    │         │      │
          DimCountry  └─ DimModel ─┘   └─ DimOpponent (copy of DimModel)
                      │          │
                 DimLanguage     FactHFSnapshot
             (shared by both conversation facts)
```

### Facts

| Table | Grain | Rows | Keys | Main columns |
|---|---|---|---|---|
| `FactConversation` | 1 per WildChat conversation | 837,987 | date, user, model, language, country | `turns`, user/assistant chars and words, `first_prompt_words`, `est_input_tokens`, `est_output_tokens`, `hour_utc`, `is_toxic`, `has_openai_flag` |
| `FactArenaResult` | **2 per Arena vote**, one from each model's side | 271,268 | date, model, opponent, language, prompt type | `result` (win, loss, tie, both_bad), `vote_id`, `side`, `is_code`/`is_math`/`is_creative_writing`/`is_instruction_following`, `input_tokens`, `output_tokens` |
| `FactHFSnapshot` | 1 per `mistralai` repo per snapshot date | 86 per snapshot | date, model | `downloads_30d`, `downloads_all_time`, `likes`, `repo_created_date` |

### Dimensions

| Table | Key | Rows | Columns |
|---|---|---|---|
| `DimDate` | `date_key` (yyyymmdd) | 1,348 | date, year, quarter, month, `year_month`, `month_start`, `week_start` (Monday), ISO week, day of week, `is_weekend` |
| `DimModel` | `model_key` | 144 | `model_name`, **`provider`**, `family`, `open_weights`, input/output price per 1M tokens, `price_source`, `hf_repo`, `in_wildchat`, `in_arena`, `on_hf`, `is_hf_variant` |
| `DimOpponent` | `opponent_key` | 144 | copy of DimModel's main columns, prefixed `opponent_` |
| `DimLanguage` | `language_key` | 123 | ISO code, name, `language_group` (≥ 1% share in either source, else "Other"), `chars_per_token` |
| `DimCountry` | `country_key` | 202 | country (nulls → "Unknown") |
| `DimUser` | `user_key` | 178,724 | `hashed_ip`, first and last seen, `cohort_week`, `cohort_month`, `first_country`, conversations, `is_heavy_ip` |
| `DimPromptType` | `prompt_type_key` | 5 | Code, Math, Creative writing, Instruction following, Other |

### Design decisions

1. **Provider is a column on DimModel, not its own dimension.** One value per model, so a separate table would only add a relationship hop. A slicer on `DimModel[provider]` reaches every fact.
2. **Arena votes are stored twice, once per side.** A table can have only one active relationship to DimModel, so `model_a`/`model_b` can't both use it. With one row per side, filtering a model gives all its votes, `[Win Rate]` is a plain `DIVIDE`, and DimOpponent gives the head-to-head matrix.
3. **DimLanguage is shared.** WildChat names (`English`) and Arena codes (`en`, `iw`, `zh-Hant`, …) are mapped to one ISO code. Non-ISO codes (`und`, `<err>`, `xx`, `Nolang`) become "Unknown". This is the dimension where cross-page filtering means the most.
4. **Sync slicers selectively.** Sync the provider and language slicers across the pages where they mean something (View → Sync slicers). Add a "No data for this selection" card where a page would go blank: WildChat is OpenAI only, and the Hub data is Mistral only.
5. **One DimDate, separate date slicers.** WildChat (2023–24) and Arena (2025) don't overlap, so a synced date slicer would always blank one page.
6. **Hugging Face repos join DimModel through `hf_repo`.** Repos matched in the seed share a row with their Arena model (`mistral-small-3.1-24b-instruct-2503`, `mistral-small-2506`). Unmatched repos get their own rows. Family comes from the repo name (`Mistral-Small-…` → "Mistral Small").
7. **Heavy IPs are flagged, not deleted.** `DimUser[is_heavy_ip]` (≥ 500 conversations: 91 IPs, 15% of conversations) is a report-level filter, default exclude. The threshold goes in the README.
8. **Conventions.** Integer surrogate keys (WildChat's `conversation_hash` is a content hash, not unique). Many-to-one relationships, single direction (dimension → fact), no bidirectional filters. `transform.py` stops if any fact key is missing from its dimension.
9. **Measures stay in DAX,** including active users, stickiness and cohort retention. If retention is slow, add a precomputed `FactUserWeek` (user × active week).

### Cost estimates
- **Arena:** `input_tokens` is the context actually sent to the model (the prompt plus earlier turns of the session); `output_tokens` is the answer.
- **WildChat:** the text was dropped, so tokens are estimated from characters: 4 characters per token for Latin scripts, 2.5 for other scripts (Cyrillic, Arabic, Indic…), 1 for Chinese, Japanese and Korean. The estimate ignores the history resent with each turn, so it is a lower bound.
- **Prices** live in `seeds/models.csv`: WildChat's GPT models use OpenAI prices at release. **The 53 Arena models still need prices**: fill them from one source (Artificial Analysis) and record it in `price_source`.

---

## Repo layout

```
ai-product-dashboard/
├─ README.md                  # the story, metric definitions, screenshots
├─ pyproject.toml / uv.lock   # Python dependencies (uv)
├─ data_prep/
│  ├─ download.py             # pulls datasets from Hugging Face into data/raw/
│  ├─ transform.py            # builds the star schema into data/model/
│  └─ seeds/models.csv        # provider, family, prices, open weights, HF repo per model
├─ notebooks/
│  └─ 01_inspect_datasets.ipynb   # first look at the raw data (polars)
├─ data/                      # gitignored: raw/ and model/
├─ AIProductDashboard.pbip
├─ AIProductDashboard.SemanticModel/   # TMDL: tables, measures, relationships
└─ AIProductDashboard.Report/
```

---

## Steps

1. [ ] Request access to the gated WildChat full version (for page 3); licenses checked (ODC-BY, CC-BY-4.0)
2. [x] `download.py`: fetch WildChat, the Arena data and the HF API stats (`uv run data_prep/download.py`, full run done 16 Dec 2026)
3. [x] `transform.py`: build the star schema as Parquet (`uv run data_prep/transform.py`)
   - [ ] Fill in Arena model prices in `data_prep/seeds/models.csv`, then rerun `transform.py`
4. [x] Turn on PBIP saving in Power BI Desktop (Options → Preview features → Power BI Project / TMDL)
5. [ ] Build the model and relationships; write the measures, each with a description
6. [ ] Build pages 1–5, then write the Opportunities page
7. [ ] README with screenshots and the metric definitions; push to GitHub
