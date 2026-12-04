# Dataset: UCI "Apartment for Rent Classified"

Decision (Week 4 Day 1): the primary plan, a real-estate listing dataset, works, so the
fallback datasets (CUAD contracts, FinQA) are not needed.

## Source

| | |
|---|---|
| Name | Apartment for Rent Classified (UCI Machine Learning Repository, dataset 555) |
| Link | https://archive.ics.uci.edu/dataset/555/apartment+for+rent+classified |
| DOI | [10.24432/C5X623](https://doi.org/10.24432/C5X623) |
| License | **CC BY 4.0**: reuse and adaptation for any purpose, including commercial, with attribution |
| Content | US apartments for rent, classified ads collected in December 2019 |
| Size | 99,492 rows (the 100K file) + a 10K file; 22 columns; 10 MB zip |
| Download | `scripts/download_data.sh` → `data/raw/` (git-ignored, SHA-256 checked) |

Attribution: *Apartment for Rent Classified* [Dataset]. (2019). UCI Machine Learning
Repository. https://doi.org/10.24432/C5X623.

## Task

**Listing text (title + body) → JSON with the facts the text states.** This is the kind of
job fine-tuning is good at: a fixed output format, a narrow domain, many examples, and
answers that can be scored field by field. A RAG system cannot teach this: the
answer is in the input itself, and the model has to learn *how* to read it.

```json
{
  "bedrooms": 2,
  "bathrooms": 1,
  "square_feet": 874,
  "price_usd_month": null,
  "pets_allowed": "cats_and_dogs",
  "city": "Princeton Junction",
  "state": "NJ"
}
```

| Field | Type | Source column |
|---|---|---|
| `bedrooms` | int (0 = studio) or null | `bedrooms` |
| `bathrooms` | number (1.5 allowed) or null | `bathrooms` |
| `square_feet` | int or null | `square_feet` |
| `price_usd_month` | int or null | `price` (rows with monthly USD prices only) |
| `pets_allowed` | `"cats"`, `"dogs"`, `"cats_and_dogs"`, `"no"` or null | `pets_allowed` |
| `city` | string or null | `cityname` |
| `state` | 2-letter code or null | `state` |

**Label rule: a field gets the column value only if the text states it, otherwise `null`.**
The structured columns came from the listing site, not from the text, and the text often
leaves them out (table below). Training on values the text does not contain would teach the
model to *guess*, which is the hallucination we want to remove. Labels made this way are
"silver" labels (from data, checked by rules), not human-checked gold labels; a sample
gets a manual check on Day 2.

Amenities (27 fixed values such as Pool, Gym, Parking) are left out of version 1: the
text-match check for them is loose, so the labels would be noisy.

## What the data looks like (`scripts/inspect_uci.py`, 100K file)

| Field | Column filled | Value stated in title+body |
|---|---|---|
| bedrooms | 99.9% | 73.8% |
| city | 99.7% | 73.3% |
| square_feet | 100% | 47.7% |
| price | 100% | **28.7%** |
| bathrooms | 99.9% | 27.2% |
| state | 99.7% | 19.8% (2-letter code; full state names not checked yet) |
| pets | 39.3% | 74.3% of those |

Other findings:
- 91% of rows come from one site (RentDigs.com); 7% are a short template
  ("This unit is located at ... Monthly rental rates range from $790 - $1090").
- Body length: median 145 words (p10 45, p90 167), so ~200-250 tokens of input.
- **Distractor numbers:** many bodies list *other* units of the same building ("More units
  available: 0 Bd / 1 Bedrooms 545 square ft for $3,270/mo"). The model must take the
  facts of *this* unit, which is a good test of reading rather than pattern matching.
- 4,989 exact duplicate bodies; ignoring digits, 89,657 distinct bodies (same building
  text, different unit number/size/price). Largest group: 47 rows.
- 61 non-apartment rows (commercial, short term) and 4 non-monthly prices.

## Prepared data (Day 2, `scripts/prepare_data.py`, seed 42)

| Step | Rows |
|---|---|
| raw CSV | 99,492 |
| monthly-USD apartment rows | 99,424 |
| after exact-duplicate removal | 99,062 |
| near-duplicate groups (body with digits removed) | 89,572 |
| **sampled: one row per group** | **train 3,000 / val 300 / test 200** |

Because every group gives at most one row, no test listing has a near-copy in train.
Files: `data/{train,val,test}.jsonl` (committed: CC BY 4.0 allows redistribution with the
attribution above), one line = `{"id", "label", "messages": [system, user, assistant]}`.
Stats: `results/data_stats.json`.

**Label rules, refined by reading examples** (`extraction/labels.py`, `tests/test_labels.py`):

| Rule | Why (case found in manual review) |
|---|---|
| Ignore everything after "More units available:" | Bedrooms and sq ft came from *other* units (sq ft label dropped for 6% of all listings) |
| Room count: title first; else the body must give exactly one count | "Our one, 2 and 3 beds homes" + column 3 was labelled 3: about 1 in 4 bedroom labels (74% → 55% of listings) were this ambiguous |
| Lists and ranges count as several values | "one - three beds", "1 or 2 beds" |
| Price needs a `$` and must not be followed by more digits | "$13,900" is not 1390; "Price from: 1,469" is the building's starting price |
| Square feet needs a size word next to the number | "unit number: 874" is not 874 sq ft |
| Pets: the text must name the same animals as the column | "Pet OK!" or "dog park" do not say cats *and* dogs |
| State: code in address form (", WA" / "WA 98122") or full name, case-sensitive | "Pet OK!" is not Oklahoma |
| Template text is un-glued for model and labels | "..., NYMonthly rental rates range from $1600We have ..." |
| City matches with `-` or space | column "Winston Salem", text "Winston-Salem" |

**Share of examples with a non-null label (train):** city 71%, bedrooms 55%, state 40%,
sq ft 39%, price 26%, bathrooms 26%, pets 9%; 3.6% of listings have no field at all.
Pets values in train: 212 cats_and_dogs, 41 no, 22 cats, 0 dogs (rare classes are a known
weak spot).

**Tokens (Llama 3.2 tokenizer, chat template):** prompt p50 417 / p95 491, answer ~49,
total max 608 → `max_seq_length` 1024 is plenty. Train set: 1.35 M tokens per epoch, of
which only **11% are answer tokens**: without loss masking 89% of the training signal
would go into re-predicting the prompt.

## Limitations

- US only, December 2019 prices, mostly one site's writing style: results say little about
  other countries or other listing sites.
- Silver labels: the text-match rules can be wrong in both directions (a "2 bed" in the
  "more units" part, or a number written in a form the rule misses).
- With `null` for unstated fields, about half of all field values are `null`, so the metric
  must count `null` correctly (saying null when the value is stated is a miss; giving a
  value when the label is null is a hallucination). Day 2 eval script.

## Alternatives checked and rejected

| Dataset | Why not |
|---|---|
| Grayling-Data/uk-property-listings (HF) | License "other", viewer cannot load it |
| mindweave/real-estate-listings (HF) | Synthetic and non-commercial (CC BY-NC) |
| weknowinc/latam-real-estate-listings (HF) | Spanish; description column empty in the sample |
| AiMasterful/rightmove-listings-sample (HF) | No description text, scraped, < 1K rows |
| CUAD / FinQA (fallbacks) | Not real estate; not needed because the primary plan works |
