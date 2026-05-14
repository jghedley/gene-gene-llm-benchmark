"""Utilities for running local vLLM benchmarks on biology question JSONL files.

This version supports two decoding modes:

1. choice mode
   - constrained decoding over allowed answer choices
   - outputs only yes/no/idk or an MCQ option
   - useful for cheap classification baselines

2. reasoning_json mode
   - asks the model to return JSON with answer, confidence, and a short reasoning summary
   - parses the FIRST valid JSON object and ignores any repeated/extra text after it
   - stores both the parsed answer and the reasoning
   - useful for evaluating reasoning traces / uncertainty behaviour

Designed to work with question JSONL files produced by the question-generation modules
in this project, including question_generation_biology.py.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Literal

ResponseMode = Literal["choice", "reasoning_json"]


# -----------------------------------------------------------------------------
# Optional environment helper
# -----------------------------------------------------------------------------


def configure_conda_runtime(conda_prefix: str | Path, prepend_ld_library_path: bool = True) -> None:
    """Configure CONDA_PREFIX and optionally prepend its lib dir to LD_LIBRARY_PATH."""

    conda_prefix = str(conda_prefix)
    os.environ["CONDA_PREFIX"] = conda_prefix

    if prepend_ld_library_path:
        lib_path = f"{conda_prefix}/lib"
        old_ld = os.environ.get("LD_LIBRARY_PATH", "")
        paths = old_ld.split(":") if old_ld else []
        if lib_path not in paths:
            os.environ["LD_LIBRARY_PATH"] = f"{lib_path}:{old_ld}" if old_ld else lib_path


# -----------------------------------------------------------------------------
# I/O
# -----------------------------------------------------------------------------


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dictionaries."""

    items: List[Dict[str, Any]] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def write_jsonl(items: Iterable[Dict[str, Any]], path: str | Path) -> None:
    """Write dictionaries to JSONL."""

    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def append_jsonl(item: Dict[str, Any], path: str | Path) -> None:
    """Append one dictionary to a JSONL file."""

    with open(path, "a") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


# -----------------------------------------------------------------------------
# Question / choice handling
# -----------------------------------------------------------------------------


YES_NO_IDK_TASKS = {
    # Biology-facing task names from question_generation_biology.py
    "broad_functional_association",
    "contextual_pathway_association",
    "direct_or_tightly_coupled_relationship",
    "ambiguous_broad_functional_association",
    "ambiguous_contextual_pathway_association",
    "basal_coexpression",
    "perturbation_response_coregulation",
    "directed_perturbation_effect",
    "consensus_context_specific_link",
    # Older / graph-membership names from previous generators
    "curated_database_edge_recognition",
    "curated_context_link",
    "direct_graph_edge_within_context",
    "broad_biological_link_ambiguous",
    "complex_or_functional_module",
    "response_coregulation",
    # Legacy task names from earlier notebooks
    "binary_link",
    "context_link",
    "same_complex_module",
}


def get_gold_answer(item: Dict[str, Any]) -> Any:
    """Return the gold answer from a generated question item."""

    answer = item.get("answer")
    if isinstance(answer, dict):
        return answer.get("answer")
    return answer


def infer_answer_choices(item: Dict[str, Any]) -> List[str]:
    """Infer allowed answer choices for a generated question."""

    if item.get("answer_choices"):
        return list(item["answer_choices"])

    task_type = item.get("task_type")
    question = str(item.get("question", ""))

    if task_type in YES_NO_IDK_TASKS:
        return ["yes", "no", "idk"]

    if re.search(r"answer\s+yes,\s*no,\s*or\s*idk", question, flags=re.IGNORECASE):
        return ["yes", "no", "idk"]

    metadata = item.get("metadata", {}) or {}
    options = metadata.get("options")
    if options:
        return list(options)

    if task_type == "candidate_neighbour" and options:
        return list(options)

    gold = get_gold_answer(item)
    if gold is not None:
        return [str(gold)]

    raise ValueError(
        "Could not determine answer choices for item. "
        f"task_type={task_type!r}; question={question[:200]!r}"
    )


# -----------------------------------------------------------------------------
# Prompt formatting
# -----------------------------------------------------------------------------


CHOICE_SYSTEM_INSTRUCTIONS = (
    "You are answering a biology benchmark question.\n"
    "Choose exactly one answer from the allowed choices below.\n"
    "Return only the answer text exactly as written, with no explanation."
)

REASONING_JSON_SYSTEM_INSTRUCTIONS = (
    "You are a careful molecular biology curator evaluating gene-gene relationships for a biological knowledge graph.\n"
    "Your goal is to make precise, conservative judgements about the specific relationship asked in the question.\n\n"
    "Use your biological knowledge, but do not invent mechanisms or infer relationships from vague biological similarity.\n"
    "A yes answer requires a specific, meaningful biological relationship: for example, shared membership in a named pathway or process, "
    "same protein complex, direct or immediate functional coupling, regulatory relationship, or a well-established shared biological programme.\n"
    "A no answer is appropriate when the genes appear to have unrelated functions, unrelated pathways, or no meaningful known relationship.\n"
    "An idk answer is appropriate when the relationship is genuinely ambiguous, context-dependent, weakly supported, or you cannot decide from general knowledge.\n\n"
    "Be precise about the relationship being asked. Do not answer a broader or narrower question than the one given.\n"
    "Do not use idk merely because the relationship is not a direct physical interaction; use the wording of the question.\n"
    "Do not answer yes merely because both genes are involved in broad cellular categories such as metabolism, signalling, transcription, transport, stress response, development, or disease.\n"
    "For yes, the connection should be specific enough that it would be reasonable to include as an edge or prior in a biological knowledge graph.\n\n"
    "Return exactly ONE valid JSON object and then stop.\n"
    "The JSON object must have exactly these keys:\n"
    "{\n"
    '  \"answer\": \"yes\" | \"no\" | \"idk\",\n'
    '  \"confidence\": number between 0 and 1,\n'
    '  \"reasoning_summary\": \"one or two concise sentences; do not exceed 45 words\"\n'
    "}\n"
    "Do not include markdown, code fences, comments, examples, corrections, or any text outside the JSON object.\n"
    "Do not repeat the JSON object."
)

BIOLOGY_REASONING_INSTRUCTIONS = (
    "Important biological distinctions:\n"
    "- For broad functional association questions, answer yes only when there is a specific shared pathway, molecular process, protein complex, regulatory programme, or closely related biological function. A direct physical interaction is not required, but a vague shared category is not enough.\n"
    "- For contextual pathway questions, answer yes if the genes are plausibly related through the named pathway context. The named context matters; do not ignore it.\n"
    "- For direct or tightly coupled relationship questions, be stricter: broad pathway co-membership alone is not enough. Look for likely physical interaction, same molecular complex membership, ligand-receptor relation, enzyme-substrate relation, or immediate functional coupling.\n"
    "- Co-expression does not imply physical interaction.\n"
    "- Same pathway does not necessarily mean same molecular complex.\n"
    "- Same broad field, disease, organ system, or cellular process does not by itself establish a gene-gene relationship.\n"
    "- Basal co-expression differs from perturbation-response coregulation.\n"
    "- Perturbation-response evidence is stronger than basal correlation for functional coupling.\n"
    "- Cell-type-specific evidence should be weighted more strongly than generic human pathway knowledge.\n"
    "- Absence from a database is not proof that a relationship does not exist, but do not compensate by inventing speculative links.\n"
    "- Use no for pairs where no meaningful biological relationship is known or likely; use idk for genuinely ambiguous cases, not as a default for every unfamiliar pair."
)


def build_choice_prompt(
    item: Dict[str, Any],
    choices: Sequence[str],
    include_biology_instructions: bool = True,
) -> str:
    """Build the forced-choice prompt for one question."""

    choice_block = "\n".join(f"- {c}" for c in choices)
    instructions = CHOICE_SYSTEM_INSTRUCTIONS
    if include_biology_instructions:
        instructions += "\n\n" + BIOLOGY_REASONING_INSTRUCTIONS

    return (
        f"{instructions}\n\n"
        f"Question:\n{item['question']}\n\n"
        f"Allowed choices:\n{choice_block}\n"
    )


def task_specific_reasoning_instructions(item: Dict[str, Any]) -> str:
    """Return short task-specific guidance to reduce broad/direct confusion."""

    task_type = str(item.get("task_type", ""))

    if task_type == "broad_functional_association":
        return (
            "Task-specific guidance: This is a BROAD functional association question. "
            "Answer yes if the genes are known to share a pathway, molecular process, "
            "protein complex, regulatory programme, or closely related biological function. "
            "Do not require direct physical interaction."
        )

    if task_type == "contextual_pathway_association":
        return (
            "Task-specific guidance: This is a CONTEXTUAL pathway question. "
            "Use the named pathway context in the question. Answer yes if the pair is "
            "plausibly related through that pathway, even if their interaction is indirect."
        )

    if task_type == "direct_or_tightly_coupled_relationship":
        return (
            "Task-specific guidance: This is a DIRECT/TIGHTLY COUPLED relationship question. "
            "Be stricter than for broad association. Broad pathway co-membership alone is not enough; "
            "look for likely physical interaction, same complex membership, or immediate functional coupling."
        )

    if task_type.startswith("ambiguous_"):
        return (
            "Task-specific guidance: This question is deliberately ambiguous. "
            "If the supplied evidence does not establish the relationship, idk is appropriate."
        )

    if task_type == "basal_coexpression":
        return (
            "Task-specific guidance: This asks about basal co-expression in unperturbed cells, "
            "not physical interaction or causality."
        )

    if task_type == "perturbation_response_coregulation":
        return (
            "Task-specific guidance: This asks whether the two genes show correlated responses "
            "across perturbations, not whether they are directly connected."
        )

    if task_type == "directed_perturbation_effect":
        return (
            "Task-specific guidance: This asks whether perturbing the first gene substantially "
            "changes expression of the second gene in the stated data/context."
        )

    return ""


def build_reasoning_json_prompt(
    item: Dict[str, Any],
    choices: Sequence[str],
    include_biology_instructions: bool = True,
) -> str:
    """Build the JSON-reasoning prompt for one question."""

    instructions = REASONING_JSON_SYSTEM_INSTRUCTIONS
    if include_biology_instructions:
        instructions += "\n\n" + BIOLOGY_REASONING_INSTRUCTIONS

    task_guidance = task_specific_reasoning_instructions(item)
    if task_guidance:
        instructions += "\n\n" + task_guidance

    choice_block = ", ".join(map(str, choices))

    return (
        f"{instructions}\n\n"
        f"Allowed answers for the 'answer' field: {choice_block}\n\n"
        f"Question:\n{item['question']}\n\n"
        "JSON response:\n"
    )


def build_prompt(
    item: Dict[str, Any],
    choices: Sequence[str],
    include_biology_instructions: bool = True,
    response_mode: ResponseMode = "choice",
) -> str:
    """Build the prompt for one question."""

    if response_mode == "choice":
        return build_choice_prompt(item, choices, include_biology_instructions)
    if response_mode == "reasoning_json":
        return build_reasoning_json_prompt(item, choices, include_biology_instructions)
    raise ValueError(f"Unknown response_mode: {response_mode!r}")


# -----------------------------------------------------------------------------
# Output normalisation / JSON parsing
# -----------------------------------------------------------------------------


def extract_text(output_obj: Any) -> str:
    """Extract raw text from a vLLM output object."""

    return output_obj.outputs[0].text.strip()


def normalize_pred(text: str, choices: Sequence[str]) -> str:
    """Normalise model text to one of the allowed choices, or '__INVALID__'."""

    text = str(text).strip()
    text_lower = text.lower()

    choices = list(choices)
    lower_map = {str(c).lower(): str(c) for c in choices}
    choice_set = set(lower_map.keys())

    # 1. Exact full-text match.
    if text_lower in lower_map:
        return lower_map[text_lower]

    # 2. Exact match on the last non-empty line.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        last_line = lines[-1].lower().strip(" .\"'")
        if last_line in lower_map:
            return lower_map[last_line]

    # 3. Yes/no/idk-specific recovery.
    yn_choices = {"yes", "no", "idk"}
    if choice_set == yn_choices or choice_set.issubset(yn_choices):
        for line in reversed(lines[-5:]):
            m = re.search(
                r'(?:final answer|answer)?\s*[:"]?\s*(yes|no|idk)\s*"?\.?\s*$',
                line,
                flags=re.IGNORECASE,
            )
            if m:
                ans = m.group(1).lower()
                if ans in lower_map:
                    return lower_map[ans]

    # 4. General case: find the latest occurrence of any full allowed choice.
    matches: List[Tuple[int, int, str]] = []
    for choice in choices:
        choice_str = str(choice)
        pattern = re.escape(choice_str.lower())
        for m in re.finditer(pattern, text_lower):
            matches.append((m.start(), m.end(), choice_str))

    if matches:
        matches.sort(key=lambda x: (x[0], x[1] - x[0]))
        return matches[-1][2]

    return "__INVALID__"


def _strip_markdown_fences(text: str) -> str:
    """Remove common JSON markdown fences from model output."""

    text = str(text).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()


def extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid JSON object from arbitrary model text.

    Uses ``json.JSONDecoder().raw_decode`` rather than a greedy regex. This is
    important because local models often emit a valid object first and then add
    comments, repeated fragments, or alternative answers. ``raw_decode`` parses
    the first complete object and ignores trailing text.
    """

    text = _strip_markdown_fences(text)
    if not text:
        return None

    decoder = json.JSONDecoder()

    for match in re.finditer(r"\{", text):
        start = match.start()
        try:
            obj, _end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj

    return None


# Backward-compatible private alias, but now it extracts the first valid object.
def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    return extract_first_json_object(text)


def _normalise_answer_value(value: Any, choices: Sequence[str]) -> str:
    """Normalise a parsed answer value to an allowed choice."""

    lower_map = {str(c).lower(): str(c) for c in choices}
    raw_answer = str(value).strip().lower()
    if raw_answer in lower_map:
        return lower_map[raw_answer]
    return normalize_pred(raw_answer, choices)


def _extract_first_answer_field(text: str, choices: Sequence[str]) -> str:
    """Fallback answer recovery from the first JSON-like answer field.

    This deliberately uses the first answer field, not the last. Some models emit
    a good initial answer and then generate self-corrections or examples; taking
    the last occurrence can flip the prediction spuriously.
    """

    lower_map = {str(c).lower(): str(c) for c in choices}
    allowed = "|".join(re.escape(k) for k in lower_map)
    pattern = rf'"answer"\s*:\s*"({allowed})"'
    m = re.search(pattern, str(text), flags=re.IGNORECASE)
    if m:
        return lower_map[m.group(1).lower()]
    return "__INVALID__"


def parse_reasoning_json_response(text: str, choices: Sequence[str]) -> Dict[str, Any]:
    """Parse a reasoning JSON response.

    The parser takes the first valid JSON object from the output. If parsing
    fails, it falls back to the first JSON-like ``"answer": "..."`` field and
    marks parse_error=True.
    """

    choices = list(choices)
    obj = extract_first_json_object(text)

    if obj is None:
        fallback = _extract_first_answer_field(text, choices)
        if fallback == "__INVALID__":
            fallback = normalize_pred(text, choices)
        return {
            "parsed_answer": fallback,
            "parsed_confidence": None,
            "reasoning_summary": "",
            "parse_error": True,
            "parsed_json": None,
        }

    parsed_answer = _normalise_answer_value(obj.get("answer", ""), choices)

    try:
        confidence = float(obj.get("confidence"))
    except Exception:
        confidence = None

    if confidence is not None:
        confidence = max(0.0, min(1.0, confidence))

    reasoning_summary = str(obj.get("reasoning_summary", "")).strip()

    required_keys = {"answer", "confidence", "reasoning_summary"}
    has_required_keys = required_keys.issubset(set(obj.keys()))

    return {
        "parsed_answer": parsed_answer,
        "parsed_confidence": confidence,
        "reasoning_summary": reasoning_summary,
        "parse_error": (parsed_answer == "__INVALID__") or (not has_required_keys),
        "parsed_json": obj,
    }


# -----------------------------------------------------------------------------
# vLLM construction and running
# -----------------------------------------------------------------------------


def make_choice_sampling_params(
    choices: Sequence[str],
    max_tokens: int = 32,
    temperature: float = 0.0,
) -> Any:
    """Create vLLM SamplingParams for constrained choice decoding."""

    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    return SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        structured_outputs=StructuredOutputsParams(choice=list(choices)),
    )


def make_reasoning_sampling_params(
    max_tokens: int = 128,
    temperature: float = 0.0,
    stop: Optional[Sequence[str]] = None,
) -> Any:
    """Create vLLM SamplingParams for JSON reasoning.

    Stop strings are deliberately conservative. The parser is robust to extra
    text, but stopping reduces repeated JSON/comments from some models.
    """

    from vllm import SamplingParams

    if stop is None:
        stop = ["\n\nQuestion:", "\nQuestion:", "```", "</s>"]

    return SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        stop=list(stop),
    )


def build_vllm(
    model_name: str,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.90,
    max_model_len: Optional[int] = None,
    trust_remote_code: bool = False,
    dtype: Optional[str] = None,
    enforce_eager: Optional[bool] = None,
    extra_llm_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """Instantiate a vLLM LLM object."""

    from vllm import LLM

    llm_kwargs: Dict[str, Any] = {
        "model": model_name,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "disable_log_stats": True,
        "trust_remote_code": trust_remote_code,
    }
    if max_model_len is not None:
        llm_kwargs["max_model_len"] = max_model_len
    if dtype is not None:
        llm_kwargs["dtype"] = dtype
    if enforce_eager is not None:
        llm_kwargs["enforce_eager"] = enforce_eager
    if extra_llm_kwargs:
        llm_kwargs.update(extra_llm_kwargs)

    return LLM(**llm_kwargs)


def _make_result_row(
    *,
    item: Dict[str, Any],
    model_name: str,
    choices: Sequence[str],
    raw_text: str,
    response_mode: ResponseMode,
) -> Dict[str, Any]:
    """Convert one raw model output into a result row."""

    gold = get_gold_answer(item)

    if response_mode == "choice":
        pred = normalize_pred(raw_text, choices)
        parsed_confidence = None
        reasoning_summary = ""
        parse_error = pred == "__INVALID__"
        parsed_json = None
    elif response_mode == "reasoning_json":
        parsed = parse_reasoning_json_response(raw_text, choices)
        pred = parsed["parsed_answer"]
        parsed_confidence = parsed["parsed_confidence"]
        reasoning_summary = parsed["reasoning_summary"]
        parse_error = parsed["parse_error"]
        parsed_json = parsed["parsed_json"]
    else:
        raise ValueError(f"Unknown response_mode: {response_mode!r}")

    return {
        "question_id": item.get("question_id"),
        "task_type": item.get("task_type"),
        "question": item.get("question"),
        "gold_answer": gold,
        "pred_answer": pred,
        "raw_model_text": raw_text,
        "answer_choices": list(choices),
        "metadata": item.get("metadata", {}),
        "model_name": model_name,
        "input_answer_object": item.get("answer"),
        "response_mode": response_mode,
        "model_confidence": parsed_confidence,
        "reasoning_summary": reasoning_summary,
        "parse_error": parse_error,
        "parsed_json": parsed_json,
    }


def run_vllm_benchmark(
    questions_path: str | Path,
    output_path: str | Path,
    model_name: str,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.90,
    max_model_len: Optional[int] = None,
    max_questions: Optional[int] = None,
    batch_size: int = 8,
    overwrite_output: bool = True,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    include_biology_instructions: bool = True,
    response_mode: ResponseMode = "reasoning_json",
    trust_remote_code: bool = False,
    dtype: Optional[str] = None,
    enforce_eager: Optional[bool] = None,
    extra_llm_kwargs: Optional[Dict[str, Any]] = None,
    reasoning_stop: Optional[Sequence[str]] = None,
    use_chat_template: bool = False,
    show_progress: bool = True,
) -> List[Dict[str, Any]]:
    """Run a local vLLM benchmark over a JSONL question file."""

    if response_mode not in {"choice", "reasoning_json"}:
        raise ValueError("response_mode must be 'choice' or 'reasoning_json'.")

    if max_tokens is None:
        # 128 is usually enough for compact JSON and reduces repeated junk.
        max_tokens = 32 if response_mode == "choice" else 128

    questions = read_jsonl(questions_path)
    if max_questions is not None:
        questions = questions[:max_questions]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite_output:
        output_path.write_text("")

    llm = build_vllm(
        model_name=model_name,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        enforce_eager=enforce_eager,
        extra_llm_kwargs=extra_llm_kwargs,
    )
    tokenizer = None
    if use_chat_template:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )


    grouped: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    for item in questions:
        choices = tuple(infer_answer_choices(item))
        grouped[choices].append(item)

    results: List[Dict[str, Any]] = []

    iterator = grouped.items()
    if show_progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(list(iterator), desc="Choice groups")
        except Exception:
            iterator = grouped.items()

    for choice_tuple, group_items in iterator:
        choices = list(choice_tuple)

        if response_mode == "choice":
            sampling_params = make_choice_sampling_params(
                choices=choices,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        else:
            sampling_params = make_reasoning_sampling_params(
                max_tokens=max_tokens,
                temperature=temperature,
                stop=reasoning_stop,
            )

        batch_range = range(0, len(group_items), batch_size)
        if show_progress:
            try:
                from tqdm.auto import tqdm

                batch_range = tqdm(batch_range, desc=f"Batches {choices}", leave=False)
            except Exception:
                pass

        for start in batch_range:
            batch_items = group_items[start : start + batch_size]
            prompts = []
            for item in batch_items:
                prompt = build_prompt(
                    item,
                    choices,
                    include_biology_instructions=include_biology_instructions,
                    response_mode=response_mode,
                )
                if tokenizer is not None:
                    prompt = tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                prompts.append(prompt)

            outputs = llm.generate(prompts, sampling_params=sampling_params)

            for item, output in zip(batch_items, outputs):
                raw_text = extract_text(output)
                result = _make_result_row(
                    item=item,
                    model_name=model_name,
                    choices=choices,
                    raw_text=raw_text,
                    response_mode=response_mode,
                )

                append_jsonl(result, output_path)
                results.append(result)

    return results


# Backward-compatible alias without per-question printing.
run_vllm_benchmark_realtime = run_vllm_benchmark
