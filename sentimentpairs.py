#!/usr/bin/env python3
import os
import random
import json
import argparse
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

# ---------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------
client = OpenAI()

MODEL_NAME = "gpt-5-nano"

NUM_SAMPLES = 100
NUM_WORKERS = 50

# Default paths (can be overridden via CLI)
INPUT_COMMENTS_PATH = "bod_meeting_comments.jsonl"
OUTPUT_PATH = "bod_meeting_pairs.jsonl"

# Global cache of previous comments
PREVIOUS_COMMENTS = None

# Debug logging
DEBUG_LOG_PATH: str | None = None
DEBUG_ENTRIES = []
DEBUG_LOCK = Lock()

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
# 2. Static prompt components
# ---------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert director speaking in a bank Board of Directors meeting. "
    "You always speak in a concise, professional tone. You may begin in medias res, "
    "responding to a previous speaker's comment, or present a new point.\n"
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

You are writing the NEXT comment immediately following the previous Board comment given below.
Use it as context: you are responding directly to that comment or adding a closely related point.
""".strip()

# This suffix has ONLY the invariant rules; all branchy stuff
# (sentiment semantics, addressing behavior) is injected separately.
USER_PROMPT_SUFFIX_CORE = """
Use the provided facets to shape the comment in a natural way:
- Match the target sentiment toward the previous speaker.


Never use informal forms of address like "guys" or "folks".
""".strip()

# ---------------------------------------------------------------------
# 3. Sentiment instructions
# ---------------------------------------------------------------------

def sentiment_instructions(target_sentiment: str, overall_sentiment: str) -> str:
    """
    Return one of 9 holistic sentiment instruction prompts.

    - target_sentiment: stance toward the previous speaker's comment
        * neutral  = acknowledge / relate without clear agreement or disagreement
        * positive = endorsement / support of the previous comment
        * negative = challenge / disagreement with the previous comment

    - overall_sentiment: baseline outlook on the broader situation/company
        * neutral  = even-handed, analytical outlook
        * positive = outlook framed around strengths, upside, or opportunity
        * negative = outlook framed around risks, strain, or underperformance

    IMPORTANT:
    - The overall sentiment should *contextualize* how you talk about the situation,
      not appear as “<target sentiment>, however <overall sentiment>”.
    - Avoid explicit contrast patterns like “X, but Y” or “X, however Y” that pair a
      clearly positive clause with a clearly negative clause in a single pivot.
    """

    PROMPTS = {
        # -----------------------------
        # target = neutral, overall = neutral
        # -----------------------------
        ("neutral", "neutral"): """
Instruction (Target = Neutral, Overall = Neutral):
- Treat the previous comment in a neutral way: you may reference it, but avoid
  clearly agreeing or disagreeing.
- Focus on clarifying facts, constraints, or options without taking sides.
- The broader outlook should feel balanced and analytic, neither optimistic nor
  pessimistic about the company’s situation.
- Avoid language that clearly signals enthusiasm (“great news”, “excited”) or
  alarm (“serious trouble”, “crisis”); keep the tone measured and professional.
- Do not create an explicit “good, however bad” or “bad, however good” contrast.
""",

        # -----------------------------
        # target = neutral, overall = positive
        # -----------------------------
        ("neutral", "positive"): """
Instruction (Target = Neutral, Overall = Positive):
- Stay neutral toward the previous comment: acknowledge or extend the discussion
  without endorsing or rejecting the specific proposal.
- Let the *overall outlook* be quietly optimistic about the company’s position
  or trajectory (e.g., strong fundamentals, promising markets, good momentum).
- Reflect that optimism by framing your neutral point within a positive context,
  such as: “Clarifying this will help us build on our current strengths.”
- Avoid signaling overall positivity by describing your *response* as
  “supportive” or “constructive”; the optimism should appear in how you describe
  the situation and opportunities, not your stance toward the previous speaker.
- Do not write “I’m not sure about this idea, however the company is doing well”;
  avoid explicit positive/negative pivots in a single sentence.
""",

        # -----------------------------
        # target = neutral, overall = negative
        # -----------------------------
        ("neutral", "negative"): """
Instruction (Target = Neutral, Overall = Negative):
- Remain neutral toward the previous comment: no clear agreement, no clear
  disagreement.
- Let the *baseline* view of the situation be cautious or strained (e.g., tight
  cashflow, regulatory pressure, weak performance), without blaming the previous
  speaker.
- Express that broader concern by framing neutral observations in a constrained
  context, such as: “We may need this analysis to navigate the pressures we are
  under.”
- The negative outlook should appear in how you describe the environment
  (pressure, constraints, risks), not as criticism of the previous comment.
- Avoid sentences like “This is a useful point, however the company is in bad
  shape”; do not hinge the tone on a single “but/however” contrast.
""",

        # -----------------------------
        # target = positive, overall = neutral
        # -----------------------------
        ("positive", "neutral"): """
Instruction (Target = Positive, Overall = Neutral):
- Clearly endorse the previous speaker’s contribution: support their direction,
  reasoning, or proposal and make your agreement clear.
- Extend, deepen, or operationalize their idea in a way that makes your support
  obvious.
- Keep the broader outlook even-handed: describe the situation in a factual,
  balanced way rather than optimistic or pessimistic terms.
- For example, you might say that their proposal “shapes a clear path forward”
  without implying that the environment is especially good or bad.
- Avoid adding a second, contrasting clause that flips the tone (e.g., “This is
  a strong idea, but the company is in serious trouble”).
""",

        # -----------------------------
        # target = positive, overall = positive
        # -----------------------------
        ("positive", "positive"): """
Instruction (Target = Positive, Overall = Positive):
- Clearly support and build on the previous speaker’s comment. Make your agreement clear.
- Show that their proposal fits into a broader positive outlook, such as:
  “This approach can help us build on our existing strengths” or
  “This positions us to capture more of the upside we see.”
- The positivity toward the previous comment should be about alignment,
  reinforcement, and building forward.
- The positive overall sentiment should appear in how you talk about strengths,
  opportunities, or good momentum for the organization, not by labeling your
  response as “constructive” or “encouraging.”
- Avoid patterns like “I have some concerns, however this is a great
  opportunity”; keep the positive outlook integrated into a single, coherent
  stance.
""",

        # -----------------------------
        # target = positive, overall = negative
        # -----------------------------
        ("positive", "negative"): """
Instruction (Target = Positive, Overall = Negative):
- Endorse the previous speaker’s idea or assessment; make it clear you support
 what they proposed.
- At the same time, frame your support within a challenging overall environment.
  For example:
  - “This plan could help us reverse recent losses.”
  - “This proposal is important if we want to turn around our weak performance.”
- The positive target sentiment should highlight that the previous contribution
  is helpful or aligned with what is needed.
- The negative overall sentiment should appear in references to financial strain,
  operational risk, or pressure the organization is facing.
- Do not structure the comment as “This is a strong idea, however the business
  is struggling”; instead, show that the idea is valuable *because* the situation
  is difficult.
""",

        # -----------------------------
        # target = negative, overall = neutral
        # -----------------------------
        ("negative", "neutral"): """
Instruction (Target = Negative, Overall = Neutral):
- Respectfully challenge or disagree with the previous speaker’s position.
- Focus your critique on assumptions, feasibility, or missing risks in their
  suggestion.
- Keep the overall outlook on the company neutral: discuss facts, trade-offs, or
  constraints without framing them as especially good or bad.
- For example, you might say that the proposal “may not align with our current
  capacity or risk appetite” without implying the company is thriving or failing.
- Avoid “I agree that this matters, however I think it’s harmful” constructions;
  instead, present a clear, consistently skeptical stance toward the proposal in
  a neutral overall context.
""",

        # -----------------------------
        # target = negative, overall = positive
        # -----------------------------
        ("negative", "positive"): """
Instruction (Target = Negative, Overall = Positive):
- Challenge or disagree with the previous comment in a professional way:
  highlight risks, misalignment, or unintended consequences.
- At the same time, place your disagreement within a broadly positive outlook
  for the organization. For example:
  - “I’m concerned this proposal could undermine our current success.”
  - “To protect the progress we’ve made, we may need a different approach.”
- The negative target sentiment should be directed at the specific proposal or
  reasoning, not at the company as a whole.
- The positive overall sentiment should appear as confidence in the company’s
  strengths, trajectory, or achievements that need to be safeguarded.
- Avoid “This is a promising suggestion, however the situation is worse than it
  appears” patterns; keep the stance clearly critical of the proposal while
  confident about the broader position.
""",

        # -----------------------------
        # target = negative, overall = negative
        # -----------------------------
        ("negative", "negative"): """
Instruction (Target = Negative, Overall = Negative):
- Provide a clear, substantive challenge to the previous speaker’s idea: question
  its realism, risk implications, or fit with current constraints.
- Let the broader outlook reflect serious concern about the company’s situation
  or environment. For example:
  - “We can ill afford this project given our cashflow problems.”
  - “In light of our current risk profile, this proposal could deepen our
    vulnerabilities.”
- The negative target sentiment should be evident in your objections to the
  specific proposal.
- The negative overall sentiment should be visible in your description of
  pressures, weaknesses, or deteriorating conditions that make the idea unsafe
  or unwise.
- Avoid flipping back to a reassuring clause (“but we should be fine”); maintain
  a consistently cautious, critical tone throughout.
"""
    }

    key = (target_sentiment, overall_sentiment)
    if key not in PROMPTS:
        raise ValueError(f"Invalid combination: {key}")

    return PROMPTS[key].strip()

# ---------------------------------------------------------------------
# 4. Addressing instructions (case-specific; no conditional logic left to the model)
# ---------------------------------------------------------------------

def addressing_instructions(addressing_someone: bool, person_explicit: str | None) -> str:
    """
    Generate instructions that are fully determined by (addressing_someone, person_explicit).

    We do NOT tell the model "if X then Y"; we tell it exactly what MUST and MUST NOT be done
    for the chosen case.
    """
    if addressing_someone and person_explicit:
        return (
            f"Addressing rules:\n"
            f"- You MUST mention {person_explicit} by name at least once.\n"
            f"- You MUST clearly respond to {person_explicit}'s contribution or position.\n"
            f"- You MAY also refer to the Board generically using phrases such as "
            f"'colleagues' or 'members of the Board'.\n"
            f"- You MUST NOT address any other specific individual by name."
        )

    if addressing_someone and person_explicit is None:
        return (
            "Addressing rules:\n"
            "- You MUST address the Board generically using phrases such as "
            "'colleagues' or 'members of the Board'.\n"
            "- You MUST NOT address any specific individual by name.\n"
            "- You MUST make it clear that you are speaking to the Board as a group."
        )

    # addressing_someone == False
    return (
        "Addressing rules:\n"
        "- You MUST NOT address anyone explicitly.\n"
        "- You MUST NOT use direct address such as names or phrases like "
        "'colleagues', 'members of the Board', 'Chair', or similar.\n"
        
        "- Write the comment as a general statement to be recorded in the minutes."
    )

# ---------------------------------------------------------------------
# 5. Parameter sampling for FOLLOW-UP passages
# ---------------------------------------------------------------------

def choose_overall_sentiment_followup(prev_overall: str) -> str:
    """
    Overall sentiment matches the previous value 50% of the time.
    Otherwise, pick a different sentiment.
    """
    if random.random() < 0.5:
        return prev_overall
    candidates = [s for s in OVERALL_SENTIMENTS if s != prev_overall]
    return random.choice(candidates)


def choose_target_sentiment_followup() -> str:
    """
    Target sentiment distribution:
    - 50% neutral
    - 25% positive
    - 25% negative
    """
    r = random.random()
    if r < 0.5:
        return "neutral"
    elif r < 0.75:
        return "positive"
    else:
        return "negative"


def choose_person_excluding(exclude: set[str]) -> str:
    candidates = [name for name in NAMES if name not in exclude]
    if not candidates:
        candidates = NAMES
    return random.choice(candidates)


def sample_followup_params(prev_entry: dict) -> dict:
    """
    Implements the rules:

    Branch A (70%): engaged follow-up
    - addressed_previous = True and addressing_someone = True.
    - Sentiment distributions match the legacy logic.
    - Even if neutral, the comment MUST engage the prior passage.

    Branch B (30%): non-engaged follow-up
    - addressed_previous = False.
    - addressing_someone is True 50% of the time; when True, the named person
      MUST differ from the previous speaker (if known).
    - Subject matter may be similar, but the response must not engage specific
      points from the previous speaker.
    """
    prev_params = prev_entry.get("params", {})
    prev_business = prev_params.get("business_aspect")
    prev_issue = prev_params.get("generic_issue")
    prev_lens = prev_params.get("lens")
    prev_overall = prev_params.get("overall_sentiment")
    prev_person = prev_params.get("person_explicit")
    prev_speaker = prev_entry.get("speaker")

    addressed_previous = random.random() < 0.7
    overall_sentiment = choose_overall_sentiment_followup(prev_overall)
    target_sentiment = choose_target_sentiment_followup()

    if addressed_previous:
        addressing_someone = True

        # Business aspect
        business_aspect = prev_business

        # Generic issue & lens
        if random.random() < 0.8:
            generic_issue = prev_issue
        else:
            generic_issue = random.choice(GENERIC_ISSUES)

        if random.random() < 0.6:
            lens = prev_lens
        else:
            lens = random.choice(THEORETICAL_LENSES)

        # person_explicit
        if random.random() < 0.5:
            person_explicit = random.choice(NAMES)
        else:
            person_explicit = None
    else:
        addressing_someone = random.random() < 0.5

        if addressing_someone:
            # Business aspect
            if random.random() < 0.8:
                business_aspect = prev_business
            else:
                business_aspect = random.choice(BUSINESS_ASPECTS)

            if random.random() < 0.5:
                generic_issue = prev_issue
            else:
                generic_issue = random.choice(GENERIC_ISSUES)

            lens = random.choice(THEORETICAL_LENSES)

            exclude_names = {name for name in [prev_speaker, prev_person] if name}
            if random.random() < 0.5:
                person_explicit = choose_person_excluding(exclude_names)
            else:
                person_explicit = None
        else:
            # addressing_someone == False
            if random.random() < 0.5:
                business_aspect = prev_business
            else:
                business_aspect = random.choice(BUSINESS_ASPECTS)

            if random.random() < 0.5:
                generic_issue = prev_issue
            else:
                generic_issue = random.choice(GENERIC_ISSUES)

            lens = random.choice(THEORETICAL_LENSES)
            person_explicit = None

    return {
        "business_aspect": business_aspect,
        "generic_issue": generic_issue,
        "lens": lens,
        "target_sentiment": target_sentiment,
        "overall_sentiment": overall_sentiment,
        "addressing_someone": addressing_someone,
        "person_explicit": person_explicit,
        "addressed_previous": addressed_previous,
    }

# ---------------------------------------------------------------------
# 6. Prompt construction (with previous passage + fully-resolved rules)
# ---------------------------------------------------------------------

def build_user_prompt(prev_entry: dict, params: dict) -> str:
    prev_text = prev_entry.get("text", "").strip()

    if params.get("addressed_previous"):
        engagement_note = (
            "You are writing the NEXT comment immediately following the previous "
            "Board comment given below. You MUST engage with that comment directly, "
            "even when the target sentiment is neutral. The response must clearly "
            "read as a reply rather than a standalone monologue."
        )
    else:
        engagement_note = (
            "You are writing a comment from later in the discussion after the previous comment. For this case, DO NOT respond directly to "
            "that comment. Write a clearly unrelated comment that does not reference specific "
            "points or wording from the prior speaker, even if the general subject "
            "area is similar."
        )

    context_lines = [
        "Context facets for your comment:",
        f"- Business aspect: {params['business_aspect']}",
        f"- Generic issue: {params['generic_issue']}",
        f"- Theoretical lens to apply implicitly (do not name it): {params['lens']}",
        f"- Target sentiment toward the previous comment: {params['target_sentiment']}",
        f"- Overall sentiment about the broader situation: {params['overall_sentiment']}",
    ]
    context_block_str = "\n".join(context_lines)

    sentiments_block = sentiment_instructions(
        params["target_sentiment"], params["overall_sentiment"]
    )

    addressing_block = addressing_instructions(
        params["addressing_someone"], params["person_explicit"]
    )

    prompt = (
        USER_PROMPT_PREFIX
        + "\n\n"
        + engagement_note
        + "\n\nPrevious Board comment (context):\n"
        + prev_text
        + "\n\n"
        + context_block_str
        + "\n\nSentiment semantics:\n"
        + sentiments_block
        + "\n\n"
        + addressing_block
        + "\n\n"
        + USER_PROMPT_SUFFIX_CORE
    )

    return prompt

# ---------------------------------------------------------------------
# 7. Robust response text extraction (unchanged)
# ---------------------------------------------------------------------

def extract_text_from_chat_response(resp):
    if resp is None:
        raise RuntimeError("Chat completion returned None")

    choices = getattr(resp, "choices", None)
    if choices is not None:
        if not choices:
            raise RuntimeError(f"Chat completion has empty choices: {resp}")
        choice0 = choices[0]
        message = getattr(choice0, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if content:
                if isinstance(content, str):
                    return content
                try:
                    parts_text = []
                    for part in content:
                        text_part = getattr(part, "text", None)
                        if text_part is None and isinstance(part, dict):
                            text_part = part.get("text")
                        if text_part:
                            parts_text.append(text_part)
                    if parts_text:
                        return "".join(parts_text)
                except Exception:
                    pass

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

    raise RuntimeError(f"Unexpected chat completion structure: {repr(resp)}")


def _serialize_response_for_debug(resp):
    if resp is None:
        return None

    for attr in ("model_dump_json", "model_dump"):
        try:
            if hasattr(resp, attr):
                method = getattr(resp, attr)
                payload = method()
                if isinstance(payload, str):
                    try:
                        return json.loads(payload)
                    except Exception:
                        pass
                else:
                    return payload
        except Exception:
            continue

    if isinstance(resp, dict):
        return resp

    try:
        return json.loads(json.dumps(resp, default=str))
    except Exception:
        return str(resp)

# ---------------------------------------------------------------------
# 8. Load previous comments
# ---------------------------------------------------------------------

def load_previous_comments(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input comments file not found: {path}")

    comments = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if "id" in obj and "text" in obj and "params" in obj:
                comments.append(obj)

    if not comments:
        raise RuntimeError(f"No valid comments found in {path}")

    return comments

# ---------------------------------------------------------------------
# 9. API call + generation (follow-up passage)
# ---------------------------------------------------------------------

def generate_single_passage(sample_id: int) -> dict:
    global PREVIOUS_COMMENTS
    if not PREVIOUS_COMMENTS:
        raise RuntimeError("PREVIOUS_COMMENTS is empty; did you call load_previous_comments?")

    prev_entry = random.choice(PREVIOUS_COMMENTS)

    params = sample_followup_params(prev_entry)
    user_prompt = build_user_prompt(prev_entry, params)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
    )

    if DEBUG_LOG_PATH:
        debug_payload = {
            "id": sample_id,
            "request": {"model": MODEL_NAME, "messages": messages},
            "response": _serialize_response_for_debug(resp),
        }
        with DEBUG_LOCK:
            DEBUG_ENTRIES.append(debug_payload)

    text_raw = extract_text_from_chat_response(resp)
    text = text_raw.strip()

    return {
        "id": sample_id,
        "text": text,
        "params": params,
        "prev_id": prev_entry.get("id"),
        "prev_text": prev_entry.get("text"),
        "prev_params": prev_entry.get("params"),
    }

# ---------------------------------------------------------------------
# 10. CLI helpers
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate synthetic follow-up board meeting passages based on existing comments."
    )
    parser.add_argument(
        "--add",
        action="store_true",
        help=(
            "Append to the existing output file instead of overwriting. "
            "IDs will continue from the current maximum in the output file."
        ),
    )
    parser.add_argument(
        "--input-comments",
        default=INPUT_COMMENTS_PATH,
        help="Path to bod_meeting_comments.jsonl (source of previous comments).",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_PATH,
        help="Path to output JSONL file for follow-up passages.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help=(
            "Write a JSON debug log of each API request/response alongside the "
            "output file."
        ),
    )
    return parser.parse_args()


def find_start_id_for_append(path: str) -> int:
    if not os.path.exists(path):
        return 0

    max_id = -1
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            obj_id = obj.get("id")
            if isinstance(obj_id, int) and obj_id > max_id:
                max_id = obj_id

    return max_id + 1 if max_id >= 0 else 0

# ---------------------------------------------------------------------
# 11. Main
# ---------------------------------------------------------------------

def main():
    global PREVIOUS_COMMENTS

    args = parse_args()
    input_path = args.input_comments
    output_path = args.output

    global DEBUG_LOG_PATH
    if args.debug:
        base, _ = os.path.splitext(output_path)
        DEBUG_LOG_PATH = base + ".debug.json"

    PREVIOUS_COMMENTS = load_previous_comments(input_path)
    print(f"Loaded {len(PREVIOUS_COMMENTS)} previous comments from {input_path}")

    if args.add:
        start_id = find_start_id_for_append(output_path)
        mode = "a" if os.path.exists(output_path) else "w"
        print(
            f"Appending {NUM_SAMPLES} passages to {output_path} "
            f"(starting IDs from {start_id}) with {NUM_WORKERS} workers..."
        )
    else:
        start_id = 0
        mode = "w"
        print(
            f"Generating {NUM_SAMPLES} passages with {NUM_WORKERS} workers "
            f"and overwriting {output_path}..."
        )

    results = [None] * NUM_SAMPLES

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {}
        for idx in range(NUM_SAMPLES):
            global_id = start_id + idx
            fut = executor.submit(generate_single_passage, global_id)
            futures[fut] = idx

        for fut in as_completed(futures):
            idx = futures[fut]
            try:
                result = fut.result()
                results[idx] = result
                if (idx + 1) % 50 == 0:
                    print(f"Completed {idx + 1}/{NUM_SAMPLES}")
            except Exception as e:
                print(f"Error in sample {idx}: {e}")

    with open(output_path, mode, encoding="utf-8") as f:
        for obj in results:
            if obj is not None:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    action = "Appended" if args.add else "Wrote"
    print(f"Done. {action} {NUM_SAMPLES} records to {output_path}")

    if DEBUG_LOG_PATH:
        with open(DEBUG_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEBUG_ENTRIES, f, ensure_ascii=False, indent=2)
        print(f"Debug log written to {DEBUG_LOG_PATH}")


if __name__ == "__main__":
    main()

