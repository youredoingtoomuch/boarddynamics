#!/usr/bin/env python3
import os
import random
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

# ---------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------
client = OpenAI()

MODEL_NAME = "gpt-5-nano"

NUM_SAMPLES = 1000
NUM_WORKERS = 10
OUTPUT_PATH = "bod_meeting_comments.jsonl"

# ---------------------------------------------------------------------
# 1. Mad-libs configuration
# ---------------------------------------------------------------------

NAMES = [
    "Farah Idris",
    "James Tan",
    "Nurul Huda",
    "Victor Ong",
    "Sheila Govind",
    "Arif Rahman",
    "Melissa Chong",
    "Ravi Subramaniam",
    "Hani Abdullah",
    "Daniel Lim",
    "Catherine Ong",
]

BUSINESS_ASPECTS = [
    "retail banking performance",
    "wholesale lending portfolio quality",
    "digital transformation roadmap",
    "risk appetite and capital adequacy",
    "cost efficiency and operating leverage",
    "ESG and climate-related commitments",
    "talent and culture initiatives",
]

GENERIC_ISSUES = [
    "governance and accountability",
    "execution risk and implementation discipline",
    "data quality and management information limitations",
    "regulatory expectations and supervisory scrutiny",
]

THEORETICAL_LENSES = [
    "principal–agent theory",
    "risk–return trade-off",
    "scenario analysis and stress testing",
    "stakeholder capitalism",
    "organizational learning and culture",
    "behavioral finance",
]

TARGET_SENTIMENTS = ["neutral", "positive", "negative"]
OVERALL_SENTIMENTS = ["negative", "neutral", "positive"]

# ---------------------------------------------------------------------
# 2. Static, cacheable prompt components
# ---------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert director speaking in a bank Board of Directors meeting. "
    "You always speak in a concise, professional tone.\n"
    "Write a SINGLE comment as it might appear in a meeting transcript. "
    "The comment must be between 50 and 150 words."
)

USER_PROMPT_PREFIX = """
You will generate a 50–150 word comment for a bank Board of Directors meeting.

The style constraints are always the same:
- Professional, formal, and realistic for a bank’s Board discussion (no slang or jokes).
- First person as a board member (e.g., "I would suggest…", "I am concerned that…").
- A single coherent paragraph, no bullet points or headings.
- Strictly between 50 and 150 words.

The meeting context and sentiment requirements will be provided as a compact JSON block:
""".strip()

USER_PROMPT_SUFFIX = """
Use the JSON block to guide the content, but DO NOT copy the JSON format.
Instead, write a natural-sounding board comment that reflects:
- The specified aspect of the business.
- The generic issue.
- The theoretical lens, implicitly (you do NOT need to name the lens explicitly).
- The target sentiment toward any immediate subject or previous speaker.
- The overall sentiment about the broader situation.

Addressing rules:
- If "person_explicit" is a name, you MUST mention that person at least once.
- If "addressing_someone" is true:
    - Either address the named person directly, OR
    - Address colleagues generically (e.g., "colleagues", "members of the Board").
- If "addressing_someone" is false:
    - Do NOT address anyone explicitly; just make a general comment to the Board.
- Never use informal forms of address like "guys" or "folks".
""".strip()

# ---------------------------------------------------------------------
# 3. Sampling helpers
# ---------------------------------------------------------------------

def choose_person():
    if random.random() < 0.5:
        return None, False
    return random.choice(NAMES), True


def choose_overall_sentiment():
    r = random.random()
    if r < 0.8:
        return "neutral"
    elif r < 0.9:
        return "negative"
    else:
        return "positive"


def choose_target_sentiment():
    return random.choice(TARGET_SENTIMENTS)


def sample_madlibs_params():
    person, person_explicit = choose_person()
    business_aspect = random.choice(BUSINESS_ASPECTS)
    generic_issue = random.choice(GENERIC_ISSUES)
    lens = random.choice(THEORETICAL_LENSES)
    target_sentiment = choose_target_sentiment()
    overall_sentiment = choose_overall_sentiment()

    if person_explicit:
        addressing_someone = True
    else:
        if target_sentiment in ("positive", "negative"):
            addressing_someone = random.random() < 0.5
        else:
            addressing_someone = random.random() < 0.3

    return {
        "business_aspect": business_aspect,
        "generic_issue": generic_issue,
        "lens": lens,
        "target_sentiment": target_sentiment,
        "overall_sentiment": overall_sentiment,
        "addressing_someone": addressing_someone,
        "person_explicit": person,
    }


def sentiment_instructions(target_sentiment: str, overall_sentiment: str) -> str:
    if target_sentiment == "neutral":
        target_instr = (
            "Target sentiment: NEUTRAL.\n"
            "- The comment may either (a) have no clear individual or proposal as its target, "
            "or (b) refer to a target but only in a balanced, non-judgmental way.\n"
            "- Acknowledge points or facts without clear support or opposition, and avoid "
            "overt praise or criticism of any one person or proposal."
        )
    elif target_sentiment == "positive":
        target_instr = (
            "Target sentiment: POSITIVE.\n"
            "- The speaker is clearly supportive of the immediate subject or previous speaker’s "
            "position, while remaining professional."
        )
    else:
        target_instr = (
            "Target sentiment: NEGATIVE.\n"
            "- The speaker challenges, pushes back on, or raises concerns about the immediate "
            "subject or previous speaker’s position, in a respectful professional manner."
        )

    if overall_sentiment == "neutral":
        overall_instr = (
            "Overall sentiment: NEUTRAL.\n"
            "- The broader situation (e.g., the quarter, the bank’s position, the environment) "
            "is presented in a balanced, fact-based way."
        )
    elif overall_sentiment == "positive":
        overall_instr = (
            "Overall sentiment: POSITIVE.\n"
            "- The broader situation is seen as encouraging or strong, without being informal or celebratory."
        )
    else:
        overall_instr = (
            "Overall sentiment: NEGATIVE.\n"
            "- The broader situation is seen as challenging or disappointing "
            "(e.g., weak performance, heightened risk), and the speaker expresses concern."
        )

    return target_instr + "\n\n" + overall_instr

# ---------------------------------------------------------------------
# 4. Prompt construction
# ---------------------------------------------------------------------

def build_user_prompt(params: dict) -> str:
    context_block = {
        "business_aspect": params["business_aspect"],
        "generic_issue": params["generic_issue"],
        "theoretical_lens": params["lens"],
        "target_sentiment": params["target_sentiment"],
        "overall_sentiment": params["overall_sentiment"],
        "addressing_someone": params["addressing_someone"],
        "person_explicit": params["person_explicit"],
    }

    json_lines = [
        "{",
        f'  "business_aspect": "{context_block["business_aspect"]}",',
        f'  "generic_issue": "{context_block["generic_issue"]}",',
        f'  "theoretical_lens": "{context_block["theoretical_lens"]}",',
        f'  "target_sentiment": "{context_block["target_sentiment"]}",',
        f'  "overall_sentiment": "{context_block["overall_sentiment"]}",',
        f'  "addressing_someone": {str(context_block["addressing_someone"]).lower()},',
        (
            f'  "person_explicit": "{context_block["person_explicit"]}"'
            if context_block["person_explicit"] is not None
            else '  "person_explicit": null'
        ),
        "}",
    ]
    json_block_str = "\n".join(json_lines)

    sentiments_block = sentiment_instructions(
        params["target_sentiment"], params["overall_sentiment"]
    )

    prompt = (
        USER_PROMPT_PREFIX
        + "\n\nJSON context:\n"
        + json_block_str
        + "\n\nSentiment semantics:\n"
        + sentiments_block
        + "\n\n"
        + USER_PROMPT_SUFFIX
    )

    return prompt

# ---------------------------------------------------------------------
# 5. Robust response text extraction
# ---------------------------------------------------------------------

def extract_text_from_chat_response(resp):
    """
    Handle both object-style and dict-style chat completion responses.
    Raise a clear error if the structure is unexpected.
    """
    if resp is None:
        raise RuntimeError("Chat completion returned None")

    # Try object-style first (newer OpenAI SDK)
    choices = getattr(resp, "choices", None)
    if choices is not None:
        if not choices:
            raise RuntimeError(f"Chat completion has empty choices: {resp}")
        choice0 = choices[0]
        message = getattr(choice0, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if content:
                # content might be a plain string (usual case) or a list of parts
                if isinstance(content, str):
                    return content
                try:
                    # list of content parts (safety if they ever flip to that)
                    parts_text = []
                    for part in content:
                        # best-effort: part.text if present, else treat part as str
                        text_part = getattr(part, "text", None)
                        if text_part is None and isinstance(part, dict):
                            text_part = part.get("text")
                        if text_part:
                            parts_text.append(text_part)
                    if parts_text:
                        return "".join(parts_text)
                except Exception:
                    pass  # fall through to dict-style attempt

    # Dict-style fallback (older SDKs)
    try:
        if isinstance(resp, dict):
            choices = resp.get("choices")
            if not choices:
                raise RuntimeError(f"Chat completion dict has empty choices: {resp}")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if content:
                return content
    except Exception:
        pass

    # If we get here, we really don't know how to decode it
    raise RuntimeError(f"Unexpected chat completion structure: {repr(resp)}")

# ---------------------------------------------------------------------
# 6. API call + generation
# ---------------------------------------------------------------------

def generate_single_comment(sample_id: int) -> dict:
    params = sample_madlibs_params()
    user_prompt = build_user_prompt(params)

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],

        # No max_tokens / max_completion_tokens – let it think and answer
    )

    text_raw = extract_text_from_chat_response(resp)
    text = text_raw.strip()

    return {
        "id": sample_id,
        "text": text,
        "params": params,
    }

# ---------------------------------------------------------------------
# 7. Parallel generation: 1000 calls with 10 workers
# ---------------------------------------------------------------------

def main():
    print(f"Generating {NUM_SAMPLES} comments with {NUM_WORKERS} workers...")

    results = [None] * NUM_SAMPLES

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {
            executor.submit(generate_single_comment, i): i
            for i in range(NUM_SAMPLES)
        }

        for fut in as_completed(futures):
            i = futures[fut]
            try:
                result = fut.result()
                results[i] = result
                if (i + 1) % 50 == 0:
                    print(f"Completed {i + 1}/{NUM_SAMPLES}")
            except Exception as e:
                # This will show exactly which sample and what our helper saw
                print(f"Error in sample {i}: {e}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for obj in results:
            if obj is not None:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"Done. Wrote {NUM_SAMPLES} records to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
