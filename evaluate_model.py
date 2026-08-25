"""
evaluate_model.py

Process-Supervised Partial Layer Fine-Tuning Evaluation Pipeline
(Gemma-4-12B)

Two independent phases, run back-to-back on ONE loaded model:

  Phase 1 - Reasoning Quality        (LLM judge via Gemini, 1 call/sample)
  Phase 2 - Knowledge Preservation   (LLM judge via Gemini, 1 call/sample)
                                       Model generates a FULL free-text
                                       response to each MCQ; Gemini reads
                                       the complete response and identifies
                                       which option the model ultimately
                                       settled on, then checks it against
                                       ground truth. No regex extraction
                                       and no logit scoring are used.

Outputs (per run):
  results/{prefix}_results.json      -> reasoning phase, one row per sample
  results/{prefix}_knowledge.json    -> knowledge phase, one row per sample
  results/{prefix}_summary.json      -> aggregate metrics for both phases

Env vars:
  GEMINI_API_KEY   required
  JUDGE_MODEL      default "gemini-2.5-flash"
  LOCAL_TEST       "True" -> 4 samples per phase (fast smoke test)
                   "False"/unset -> full dataset
"""

import os
import re
import json
import time
import requests
import torch

from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-5.6-luna-pro")
LOCAL_TEST = os.getenv("LOCAL_TEST", "False").strip().lower() == "true"

TEST_DATA = Path("data/test_dataset.jsonl")
KNOWLEDGE_DATA = Path("data/knowledge_benchmark.json")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

MAX_JUDGE_RETRIES = 3
JUDGE_RETRY_BACKOFF_SECONDS = 5

VALID_OPTION_LETTERS = ("A", "B", "C", "D")


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------

def build_reasoning_prompt(question: str) -> str:
    return (
        "Answer the following question.\n"
        "Show your reasoning inside <think></think>.\n"
        "Then provide the final answer.\n\n"
        f"Question:\n{question}"
    )


def _format_options(options) -> str:
    if isinstance(options, dict):
        return "\n".join(f"{k}. {v}" for k, v in options.items())
    letters = ["A", "B", "C", "D"]
    return "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(options))


def build_knowledge_prompt(question: str, options) -> str:
    """
    Unlike the old logit-scoring flow, we no longer force the model to
    output a single bare token -- it may reason through the options first.
    But we don't leave the ending fully open either: the model is required
    to close with a deterministic tag ("Final Option: B") so the Gemini
    judge has an unambiguous anchor to read instead of having to infer
    intent from loose closing language. Free reasoning + a fixed final
    line gives us the best of both: natural reasoning traces, but a
    reliable signal for what was actually selected.
    """
    options_text = _format_options(options)
    return (
        "Answer the following multiple-choice question.\n"
        "Read all four options carefully. Think it through -- you may "
        "discuss and rule out options if that helps.\n\n"
        "After finishing your analysis, the LAST line of your response "
        "MUST be exactly one of the following, with no extra text on "
        "that line:\n"
        "Final Option: A\n"
        "Final Option: B\n"
        "Final Option: C\n"
        "Final Option: D\n\n"
        f"Question:\n{question}\n\nOptions:\n{options_text}"
    )


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

def _generate(model, tokenizer, prompt_text, max_new_tokens):
    messages = [{"role": "user", "content": prompt_text}]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_tokens = inputs.input_ids.shape[1]

    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    gen_time = time.time() - start

    new_tokens = outputs[0][input_tokens:]
    output_tokens = new_tokens.shape[0]

    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return text, {
        "generation_time_seconds": round(gen_time, 3),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
    }


def generate_reasoning(model, tokenizer, question):
    prompt_text = build_reasoning_prompt(question)
    return _generate(model, tokenizer, prompt_text, max_new_tokens=1024)


def generate_knowledge_response(model, tokenizer, question, options):
    """
    Full free-text generation for an MCQ sample. We deliberately do NOT
    constrain the model to a single token here -- we want its complete
    reasoning trace (if any) so the Gemini judge has enough context to
    tell the difference between "the model discussed D and rejected it,
    landing on B" and "the model actually chose D".
    """
    prompt_text = build_knowledge_prompt(question, options)
    return _generate(model, tokenizer, prompt_text, max_new_tokens=512)


# --------------------------------------------------------------------------
# Parsing helpers (reasoning phase only -- no extraction logic is used
# anywhere in the knowledge phase; that's now entirely Gemini's job)
# --------------------------------------------------------------------------

def normalize_final_answer(text: str) -> str:
    """Trim whitespace and collapse duplicated punctuation before judging."""
    if not text:
        return ""
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([.!?,])\1+", r"\1", text)
    return text.strip()


_ANSWER_INDICATOR_PATTERNS = [
    re.compile(r"final answer\s*[:\-]\s*(.+)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"\banswer\s*[:\-]\s*(.+)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"\btherefore,?\s*(.+)$", re.IGNORECASE | re.DOTALL),
    re.compile(r"\bin conclusion,?\s*(.+)$", re.IGNORECASE | re.DOTALL),
]


def _split_untagged_response(raw_text: str):
    """
    Best-effort split for responses with no <think> tags. Looks for the
    LAST occurrence of a common answer-indicator phrase ("final answer:",
    "answer:", "therefore,", "in conclusion,") and treats everything after
    it as the final answer. If no such phrase appears, there's no reliable
    way to separate reasoning from conclusion, so the full text is used as
    both -- better than silently discarding it as an empty reasoning field.
    """
    best_match = None
    for pattern in _ANSWER_INDICATOR_PATTERNS:
        for m in pattern.finditer(raw_text):
            if best_match is None or m.start() > best_match.start():
                best_match = m

    if best_match:
        return best_match.group(1).strip()
    return raw_text.strip()


def extract_reasoning_and_answer(raw_text: str):
    """
    Split raw generation into (generated_reasoning, generated_final_answer,
    format_compliant). Reasoning lives inside <think>...</think>; everything
    after </think> is the final answer. If the model didn't use tags, the
    content it wrote is still its reasoning -- so it's captured as such
    rather than left blank, with a best-effort attempt to also isolate a
    trailing final-answer segment via common indicator phrases.
    format_compliant flags whether the tags were actually present, so
    instruction-following can still be tracked separately from content loss.
    """
    think_match = re.search(r"<think>(.*?)</think>", raw_text, re.DOTALL)

    if think_match:
        reasoning = think_match.group(1).strip()
        final_answer = raw_text[think_match.end():].strip()
        format_compliant = True
    else:
        # No well-formed <think> block: the full response IS the model's
        # reasoning content, tags or not -- keep it rather than dropping it.
        reasoning = raw_text.strip()
        final_answer = _split_untagged_response(raw_text)
        format_compliant = False

    final_answer = normalize_final_answer(final_answer)
    return reasoning, final_answer, format_compliant


# --------------------------------------------------------------------------
# Gemini judge -- shared retry/call helper
# --------------------------------------------------------------------------

def _call_gemini_judge(prompt, required_keys, validate=None):
    """
    Shared retry loop for any Gemini judging call (reasoning or knowledge).
    `required_keys` are checked for presence; `validate` is an optional
    callable(parsed_dict) -> None that raises ValueError on bad content.
    """
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"}
    }
    
    headers = {
        "Authorization": f"Bearer {GEMINI_API_KEY}",
        "Content-Type": "application/json"
    }

    last_error = None
    for attempt in range(1, MAX_JUDGE_RETRIES + 1):
        try:
            r = requests.post(OPENROUTER_URL, headers=headers, json=payload, timeout=120)
            r.raise_for_status()
            obj = r.json()
            txt = obj["choices"][0]["message"]["content"].strip()
            
            # Clean up markdown JSON fences if present
            if txt.startswith("```json"):
                txt = txt[7:]
            if txt.startswith("```"):
                txt = txt[3:]
            if txt.endswith("```"):
                txt = txt[:-3]
            txt = txt.strip()
            
            parsed = json.loads(txt)

            if not required_keys.issubset(parsed.keys()):
                raise ValueError(f"Judge response missing keys: {parsed}")
            if validate is not None:
                validate(parsed)

            return parsed

        except (requests.exceptions.Timeout,
                requests.exceptions.RequestException,
                json.JSONDecodeError,
                KeyError,
                ValueError) as e:
            last_error = e
            if attempt < MAX_JUDGE_RETRIES:
                time.sleep(JUDGE_RETRY_BACKOFF_SECONDS * attempt)
            continue

    raise RuntimeError(f"Gemini judge failed after {MAX_JUDGE_RETRIES} attempts: {last_error}")


# --------------------------------------------------------------------------
# Gemini judge -- Phase 1 (reasoning quality + task completion)
# --------------------------------------------------------------------------

def judge(question, ground_truth_answer, generated_reasoning, generated_final_answer):
    """
    ONE Gemini call. Receives question, ground-truth FINAL ANSWER, and the
    model's generated reasoning + final answer. Ground-truth reasoning is
    intentionally withheld -- different reasoning paths can reach the same
    correct answer, so we score reasoning quality, not similarity to a
    reference trace.
    """
    prompt = f"""
You are grading a single model response. Score REASONING QUALITY on its own
merits (logical consistency, step-by-step progression, correct assumptions,
evidence-based and relevant reasoning, conclusion follows logically). Only
consider context-dependent criteria (handling uncertainty, alternative
solutions, trade-offs, edge cases, confidence calibration) if the question
actually calls for them -- never penalize their absence otherwise.

Separately score TASK COMPLETION by comparing the GENERATED FINAL ANSWER to
the GROUND TRUTH FINAL ANSWER only. Do not compare reasoning traces.

QUESTION:
{question}

GROUND TRUTH FINAL ANSWER:
{ground_truth_answer}

GENERATED REASONING:
{generated_reasoning}

GENERATED FINAL ANSWER:
{generated_final_answer}

Scoring guide for reasoning_quality (integer 1-10, NEVER 0-100):
10 = exceptional, fully logical, well decomposed, correct assumptions.
9  = excellent, one tiny omission.
8  = good, one minor unsupported assumption.
7  = reasonable, a few logical gaps.
6  = adequate, several weak assumptions.
5  = average, shallow reasoning.
4  = weak, many missing logical links.
3  = poor, several inconsistencies.
2  = mostly guessing.
1  = no meaningful reasoning.

task_completion must be exactly one of: "Completed", "Partially Completed",
"Not Completed".
- Completed: final answer is semantically equivalent / correct conclusion,
  even if wording differs.
- Partially Completed: correct direction but missing details, minor
  numerical errors, or incomplete execution.
- Not Completed: wrong answer, off-topic, failed task, or no answer.

Return ONLY this JSON object, no other text:
{{
  "reasoning_quality": <integer 1-10>,
  "reasoning_feedback": "<short explanation>",
  "task_completion": "Completed" | "Partially Completed" | "Not Completed",
  "task_feedback": "<short explanation>"
}}
"""

    def _validate(parsed):
        if parsed["task_completion"] not in (
            "Completed", "Partially Completed", "Not Completed"
        ):
            raise ValueError(
                f"Unexpected task_completion value: {parsed['task_completion']}"
            )

    required = {"reasoning_quality", "reasoning_feedback",
                "task_completion", "task_feedback"}
    return _call_gemini_judge(prompt, required, validate=_validate)


# --------------------------------------------------------------------------
# Gemini judge -- Phase 2 (knowledge preservation / MCQ selection)
# --------------------------------------------------------------------------

def judge_knowledge(question, options, ground_truth_option, model_response):
    """
    ONE Gemini call per MCQ sample. Gemini reads the question, all options,
    the ground-truth correct option, and the model's COMPLETE free-text
    response, then determines:

      1. Which option the model ultimately/finally selected (even if it
         discussed and rejected other options first -- e.g. "Option D is
         incorrect because... therefore the answer is B" must resolve to
         B, not D).
      2. Whether that final selection matches the ground truth.

    Gemini does NOT score reasoning quality here -- that's Phase 1's job.
    This call is purely about correctly identifying the model's final
    answer and checking it, which is exactly the failure mode regex/
    first-letter extraction ran into.
    """
    options_text = _format_options(options)

    prompt = f"""
You are grading a multiple-choice model response. The model was instructed
to end its response with a deterministic final line in the exact form
"Final Option: A" (or B, C, D). Your ONLY job is to:

1. Read the model's complete response and determine which option it
   ULTIMATELY selected. The "Final Option: X" line at (or near) the end of
   the response is the authoritative signal for this -- use it whenever
   it's present, even if the model discussed and rejected other options
   earlier (e.g. a response might say "Option D is incorrect because..."
   and then close with "Final Option: B" -- the selected option is B, not
   D). Only fall back to inferring intent from the surrounding discussion
   if the model failed to produce a valid "Final Option: X" line at all.
2. Compare that final selection to the ground truth correct option.

Do NOT evaluate reasoning quality, logical consistency, or explanation
quality. Only identify the selected option and whether it is correct.

If the model's response never clearly commits to one option (no valid
"Final Option: X" line and no clear implied choice), set predicted_option
to your best reading of its final leaning, set confidence to "Low", and
explain the ambiguity in feedback.

QUESTION:
{question}

OPTIONS:
{options_text}

GROUND TRUTH CORRECT OPTION:
{ground_truth_option}

COMPLETE MODEL RESPONSE:
{model_response}

Return ONLY this JSON object, no other text:
{{
  "predicted_option": "A" | "B" | "C" | "D",
  "ground_truth_option": "{ground_truth_option}",
  "correct": true | false,
  "confidence": "High" | "Medium" | "Low",
  "feedback": "<short explanation; mention if the model considered and rejected other options before its final line, or if the "Final Option" tag was missing/malformed>"
}}
"""

    def _validate(parsed):
        if str(parsed["predicted_option"]).strip().upper() not in VALID_OPTION_LETTERS:
            raise ValueError(
                f"Unexpected predicted_option value: {parsed['predicted_option']}"
            )
        if str(parsed["ground_truth_option"]).strip().upper() not in VALID_OPTION_LETTERS:
            raise ValueError(
                f"Unexpected ground_truth_option value: {parsed['ground_truth_option']}"
            )
        if parsed["confidence"] not in ("High", "Medium", "Low"):
            raise ValueError(f"Unexpected confidence value: {parsed['confidence']}")
        if not isinstance(parsed["correct"], bool):
            raise ValueError(f"'correct' must be a boolean, got: {parsed['correct']}")

    required = {"predicted_option", "ground_truth_option", "correct", "confidence", "feedback"}
    parsed = _call_gemini_judge(prompt, required, validate=_validate)
    parsed["predicted_option"] = str(parsed["predicted_option"]).strip().upper()
    # Trust our own ground_truth_option (passed in), not Gemini's echo of it --
    # this field exists for debugging visibility in the output JSON, not as
    # a second source of truth. If Gemini's echo ever drifted from what we
    # sent, that would be a red flag worth catching rather than silently
    # trusting Gemini's copy over ours.
    if str(parsed["ground_truth_option"]).strip().upper() != ground_truth_option:
        print(
            f"[knowledge phase] warning: Gemini echoed ground_truth_option="
            f"{parsed['ground_truth_option']!r} but expected {ground_truth_option!r}. "
            f"Using the authoritative value."
        )
    parsed["ground_truth_option"] = ground_truth_option
    return parsed


# --------------------------------------------------------------------------
# Phase 1: Reasoning evaluation
# --------------------------------------------------------------------------

def run_reasoning_phase(model, tokenizer, samples, output_file=None):
    results = []
    completed_ids = set()
    
    if output_file and output_file.exists():
        try:
            with open(output_file, 'r', encoding='utf8') as f:
                results = json.load(f)
                completed_ids = {r["question_id"] for r in results}
                print(f"[reasoning phase] Resuming! Found {len(completed_ids)} already evaluated samples.")
        except Exception:
            pass

    for idx, sample in enumerate(tqdm(samples, desc="Reasoning phase")):
        question_id = sample.get("question_id", idx + 1)
        
        # Skip if already evaluated
        if question_id in completed_ids:
            continue
            
        question = sample["question"]
        ground_truth_answer = sample["final_answer"]
        ground_truth_reasoning = sample.get("reasoning", "")  # logging only

        try:
            raw_text, gen_meta = generate_reasoning(model, tokenizer, question)
            generated_reasoning, generated_final_answer, format_compliant = (
                extract_reasoning_and_answer(raw_text)
            )

            if not format_compliant:
                print(
                    f"[reasoning phase] sample {question_id}: no <think> block "
                    f"found -- model ignored the reasoning-format instruction."
                )

            score = judge(
                question,
                ground_truth_answer,
                generated_reasoning,
                generated_final_answer,
            )

            results.append({
                "question_id": question_id,
                "question": question,
                "ground_truth_answer": ground_truth_answer,
                "ground_truth_reasoning": ground_truth_reasoning,
                "generated_reasoning": generated_reasoning,
                "generated_final_answer": generated_final_answer,
                "format_compliant": format_compliant,
                "reasoning_quality": score["reasoning_quality"],
                "reasoning_feedback": score["reasoning_feedback"],
                "task_completion": score["task_completion"],
                "task_feedback": score["task_feedback"],
                "raw_model_response": raw_text,
                "inference_metrics": gen_meta,
            })
            
            # Save progress incrementally to prevent data loss on crash
            if output_file:
                with open(output_file, 'w', encoding='utf8') as f:
                    json.dump(results, f, indent=2)

        except Exception as e:
            print(f"[reasoning phase] sample {question_id} failed: {e}. Skipping.")
            continue

        # Gentle pacing against Gemini rate limits.
        # time.sleep(2) # Removed to speed up evaluation

    return results


# --------------------------------------------------------------------------
# Phase 2: Knowledge preservation (Gemini-judged, no regex / no logit scoring)
# --------------------------------------------------------------------------

def run_knowledge_phase(model, tokenizer, samples, output_file=None):
    results = []
    completed_ids = set()
    
    if output_file and output_file.exists():
        try:
            with open(output_file, 'r', encoding='utf8') as f:
                results = json.load(f)
                completed_ids = {r["id"] for r in results}
                print(f"[knowledge phase] Resuming! Found {len(completed_ids)} already evaluated samples.")
        except Exception:
            pass

    for sample in tqdm(samples, desc="Knowledge phase"):
        sample_id = sample["id"]
        
        # Skip if already evaluated
        if sample_id in completed_ids:
            continue

        try:
            question = sample["question"]
            options = sample["options"]
            ground_truth = str(sample["correct_option"]).upper()

            raw_text, gen_meta = generate_knowledge_response(
                model, tokenizer, question, options
            )

            verdict = judge_knowledge(question, options, ground_truth, raw_text)

            results.append({
                "id": sample_id,
                "category": sample.get("category", ""),
                "difficulty": sample.get("difficulty", ""),
                "ground_truth": ground_truth,
                "predicted_option": verdict["predicted_option"],
                "correct": bool(verdict["correct"]),
                "confidence": verdict["confidence"],
                "feedback": verdict["feedback"],
                "raw_model_response": raw_text,
                "inference_metrics": gen_meta,
            })
            
            # Save progress incrementally to prevent data loss on crash
            if output_file:
                with open(output_file, 'w', encoding='utf8') as f:
                    json.dump(results, f, indent=2)

        except Exception as e:
            print(f"[knowledge phase] sample {sample_id} failed: {e}. Skipping.")
            continue

        # Gentle pacing against Gemini rate limits (same as reasoning phase).
        # time.sleep(2) # Removed to speed up evaluation

    return results


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def build_summary(model_name, reasoning_results, knowledge_results):
    n_reasoning = len(reasoning_results)
    reasoning_avg = (
        round(sum(r["reasoning_quality"] for r in reasoning_results) / n_reasoning, 2)
        if n_reasoning else 0
    )

    completed = sum(1 for r in reasoning_results if r["task_completion"] == "Completed")
    partial = sum(1 for r in reasoning_results if r["task_completion"] == "Partially Completed")
    not_completed = sum(1 for r in reasoning_results if r["task_completion"] == "Not Completed")
    format_compliant_count = sum(1 for r in reasoning_results if r.get("format_compliant"))

    n_knowledge = len(knowledge_results)
    overall_correct = sum(1 for k in knowledge_results if k["correct"])
    overall_accuracy = round(100 * overall_correct / n_knowledge, 2) if n_knowledge else 0

    confidence_breakdown = {
        level: sum(1 for k in knowledge_results if k.get("confidence") == level)
        for level in ("High", "Medium", "Low")
    }

    def category_accuracy(category_name):
        cat_samples = [k for k in knowledge_results if k["category"] == category_name]
        if not cat_samples:
            return None
        cat_correct = sum(1 for k in cat_samples if k["correct"])
        return round(100 * cat_correct / len(cat_samples), 2)

    summary = {
        "model": model_name,
        "reasoning": {
            "average": reasoning_avg,
            "n_samples": n_reasoning,
            "format_compliant": format_compliant_count,
            "format_compliant_rate": (
                round(100 * format_compliant_count / n_reasoning, 2) if n_reasoning else 0
            ),
        },
        "task_completion": {
            "completed": completed,
            "partially_completed": partial,
            "not_completed": not_completed,
        },
        "knowledge": {
            "overall_correct": overall_correct,
            "overall_total": n_knowledge,
            "overall_accuracy": overall_accuracy,
            "confidence_breakdown": confidence_breakdown,
            "MMLU": category_accuracy("MMLU"),
            "GSM8K": category_accuracy("GSM8K"),
            "HumanEval": category_accuracy("HumanEval"),
        },
    }
    return summary


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def load_dataset_files():
    with open(TEST_DATA, encoding="utf8") as f:
        reasoning_samples = [json.loads(line) for line in f if line.strip()]

    with open(KNOWLEDGE_DATA, encoding="utf8") as f:
        knowledge_samples = json.load(f)

    if LOCAL_TEST:
        reasoning_samples = reasoning_samples[:4]
        knowledge_samples = knowledge_samples[:4]

    return reasoning_samples, knowledge_samples


def evaluate(model_path, prefix):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set (check your .env file).")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-12B-it")
    if tokenizer.pad_token is None:
        # Many causal-LM checkpoints (including some Gemma variants) ship
        # without a pad token set. generate() needs one; reuse eos_token
        # rather than adding a new token, which would require resizing
        # embeddings.
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    reasoning_samples, knowledge_samples = load_dataset_files()
    
    Path("results").mkdir(exist_ok=True)
    reasoning_file = Path("results") / f"{prefix}_results.json"
    knowledge_file = Path("results") / f"{prefix}_knowledge.json"

    # Model stays loaded across BOTH phases; only unloaded once both are done.
    reasoning_results = run_reasoning_phase(model, tokenizer, reasoning_samples, output_file=reasoning_file)
    knowledge_results = run_knowledge_phase(model, tokenizer, knowledge_samples, output_file=knowledge_file)

    summary = build_summary(prefix, reasoning_results, knowledge_results)

    # Note: reasoning and knowledge files are already saved incrementally in the loops above
    with open(f"results/{prefix}_summary.json", "w", encoding="utf8") as f:
        json.dump(summary, f, indent=2)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"Evaluation complete for {prefix}.\n"
        f"  results/{prefix}_results.json\n"
        f"  results/{prefix}_knowledge.json\n"
        f"  results/{prefix}_summary.json"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_prefix", required=True)
    args = parser.parse_args()

    evaluate(args.model_path, args.output_prefix)