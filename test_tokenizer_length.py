import json
import statistics
from pathlib import Path
from transformers import AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ID = "google/gemma-4-12B-it"

# train_dataset.jsonl is inside the data folder
DATA_FILE = Path(__file__).parent / "data" / "train_dataset.jsonl"

MAX_LENGTH = 512 # 768, 1024 


# ============================================================
# LOAD TOKENIZER
# ============================================================

print(f"Loading tokenizer: {MODEL_ID}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("Tokenizer loaded successfully.")


# ============================================================
# LOAD DATASET (JSONL FORMAT)
# ============================================================

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found at: {DATA_FILE}\n"
        f"Please check that train_dataset.jsonl is inside the data folder."
    )

print(f"\nLoading dataset: {DATA_FILE}")

samples = []
with open(DATA_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            samples.append(json.loads(line))


print(f"Total examples loaded: {len(samples)}")


# ============================================================
# TOKEN LENGTH ANALYSIS
# ============================================================

token_lengths = []

fully_preserved = 0
truncated_count = 0
total_tokens_discarded = 0

truncated_examples = []


for index, sample in enumerate(samples):

    # --------------------------------------------------------
    # EXACT SAME FORMAT AS YOUR TRAINING CODE
    # --------------------------------------------------------

    text = (
        f"Question: {sample['question']}\n"
        f"Reasoning: {sample['reasoning']}\n"
        f"Answer: {sample['final_answer']}"
    )

    # --------------------------------------------------------
    # TOKENIZE WITHOUT TRUNCATION
    # --------------------------------------------------------

    raw_tokens = tokenizer(
        text,
        truncation=False
    )["input_ids"]

    original_length = len(raw_tokens)

    token_lengths.append(original_length)

    # --------------------------------------------------------
    # CHECK AGAINST 256 TOKEN LIMIT
    # --------------------------------------------------------

    if original_length <= MAX_LENGTH:

        fully_preserved += 1

    else:

        truncated_count += 1

        discarded = original_length - MAX_LENGTH

        total_tokens_discarded += discarded

        truncated_examples.append({
            "index": index,
            "original_tokens": original_length,
            "tokens_kept": MAX_LENGTH,
            "tokens_discarded": discarded
        })


# ============================================================
# CALCULATE STATISTICS
# ============================================================

total_examples = len(samples)

minimum_length = min(token_lengths)
maximum_length = max(token_lengths)
average_length = sum(token_lengths) / total_examples
median_length = statistics.median(token_lengths)

percentage_truncated = (
    truncated_count / total_examples
) * 100

if truncated_count > 0:
    average_discarded_per_truncated = (
        total_tokens_discarded / truncated_count
    )
else:
    average_discarded_per_truncated = 0


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("TOKEN LENGTH ANALYSIS")
print("=" * 70)

print(f"Dataset                  : {DATA_FILE.name}")
print(f"Model                    : {MODEL_ID}")
print(f"Maximum sequence length  : {MAX_LENGTH}")

print("\n--- TOKEN LENGTH STATISTICS ---")

print(f"Total examples           : {total_examples}")
print(f"Minimum token length     : {minimum_length}")
print(f"Maximum token length     : {maximum_length}")
print(f"Average token length     : {average_length:.2f}")
print(f"Median token length      : {median_length:.2f}")

print("\n--- TRUNCATION STATISTICS ---")

print(f"Fully preserved          : {fully_preserved}")
print(f"Truncated                : {truncated_count}")
print(f"Percentage truncated     : {percentage_truncated:.2f}%")

print(f"Total tokens discarded   : {total_tokens_discarded}")

print(
    f"Average tokens discarded "
    f"per truncated example   : {average_discarded_per_truncated:.2f}"
)

print("=" * 70)


# ============================================================
# SHOW TRUNCATED EXAMPLES
# ============================================================

if truncated_examples:

    print("\n")
    print("=" * 70)
    print("TRUNCATED EXAMPLES")
    print("=" * 70)

    # Sort by number of discarded tokens
    truncated_examples.sort(
        key=lambda x: x["tokens_discarded"],
        reverse=True
    )

    # Show first 20
    for item in truncated_examples[:20]:

        print(
            f"Example {item['index'] + 1}: "
            f"{item['original_tokens']} tokens → "
            f"{item['tokens_kept']} kept → "
            f"{item['tokens_discarded']} discarded"
        )

    if len(truncated_examples) > 20:
        print(
            f"\n... and "
            f"{len(truncated_examples) - 20} more truncated examples."
        )

else:

    print("\n✅ No examples were truncated.")


# ============================================================
# SAVE RESULTS TO JSON
# ============================================================

results = {
    "dataset": str(DATA_FILE),
    "model": MODEL_ID,
    "max_length": MAX_LENGTH,

    "total_examples": total_examples,

    "minimum_token_length": minimum_length,
    "maximum_token_length": maximum_length,
    "average_token_length": round(average_length, 2),
    "median_token_length": round(median_length, 2),

    "fully_preserved": fully_preserved,
    "truncated": truncated_count,
    "percentage_truncated": round(percentage_truncated, 2),

    "total_tokens_discarded": total_tokens_discarded,

    "average_tokens_discarded_per_truncated_example":
        round(average_discarded_per_truncated, 2),

    "truncated_examples": truncated_examples
}


OUTPUT_FILE = Path(__file__).parent / "token_length_analysis.json"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)


print(f"\n📁 Detailed results saved to:")
print(OUTPUT_FILE)

print("\n✅ Analysis complete.")