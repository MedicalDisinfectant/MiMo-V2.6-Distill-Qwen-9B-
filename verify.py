#!/usr/bin/env python3
# MiMo-V2.6-Distill-Qwen-9B / BW1000 accuracy verification
#
# DEFAULT: NVIDIA / B300 PUBLIC-REFERENCE comparison (NOT official contest scoring).
# Fixed inputs: data/gsm8k_1319.jsonl + data/mmlu_1319.jsonl (1319 EACH).
# Real SGLang inference on all 2638 questions; score both datasets separately.
# Reference scores are used only if present and verifiably parsed from an actual
# user-provided JSON file in baselines/. No benchmark values are invented.
# Results: verify_result.json and verify_runs/nvidia_reference/<run_id>/*/answers.jsonl.
#
# For ORGANIZER verification when its actual issued baseline becomes available:
#   python3 verify.py --official
# Original official comparator/scoring remains unmodified for this mode.
# Original --diagnostic and --selfcheck remain available.

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
MODEL_ID_DEFAULT = "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B"
MODEL_NAME_DEFAULT = "mimo-v2.6-9b"
TOL = 0.02
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])[-−]?\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9])")
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + str(os.getpid())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def compare_score(got, metric):
    """`scale=100` -> at most 2 percentage-point drop for accuracy metrics."""
    ref = float(metric["ref"])
    scale = float(metric.get("scale", metric["ref"]))
    if scale <= 0:
        raise ValueError("Reference metric 'scale' must be > 0")
    worse = ((got - ref) if metric.get("lower_is_better", False)
             else (ref - got))
    allowance = TOL * scale
    return {
        "got": round(got, 4),
        "ref": ref,
        "worse": round(worse, 4),
        "tol": round(allowance, 4),
        "pass": bool(worse <= allowance + 1e-9),
    }


def to_num(value):
    clean = str(value).replace(",", "").replace("−", "-").strip()
    clean = clean.strip("$% \\t\\r\\n")
    try:
        return Decimal(clean)
    except (InvalidOperation, ValueError):
        return None


def last_number(value):
    nums = NUMBER_RE.findall(str(value))
    return to_num(nums[-1]) if nums else None


def gsm8k_truth(value):
    # Standard GSM8K: explanatory derivation + '#### 42', not float(value).
    source = str(value)
    if "####" in source:
        source = source.rsplit("####", 1)[-1]
    n = last_number(source)
    if n is None:
        raise ValueError(f"GSM8K reference answer cannot be parsed: {source[:80]!r}")
    return n


def final_parts(message):
    """Score the final assistant text only, never the thinking/reasoning field."""
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    if not isinstance(content, str):
        content = str(content)
    if not isinstance(reasoning, str):
        reasoning = str(reasoning)
    if "</think>" in content:
        before, content = content.rsplit("</think>", 1)
        if not reasoning:
            reasoning = before.replace("<think>", "", 1)
    elif "<think>" in content:
        # Unclosed thought; do NOT grade partial reasoning.
        if not reasoning:
            reasoning = content
        content = ""
    return content.strip(), reasoning.strip()


def extract_gsm8k(answer):
    if not answer:
        return None
    for pattern in (
        r"\\boxed\s*\{\s*([^{}]+)\s*\}",
        r"(?im)(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n\r]+)",
        r"(?m)####\s*([^\n\r]+)",
    ):
        found = re.findall(pattern, answer)
        if found:
            return last_number(found[-1])
    last_line = next((x.strip() for x in reversed(answer.splitlines()) if x.strip()), "")
    nums = NUMBER_RE.findall(last_line)
    # Conservative fallback: one number, not intermediate calculations.
    return to_num(nums[0]) if len(nums) == 1 else None


def extract_mmlu(answer):
    if not answer:
        return None
    for pattern in (
        r"(?im)(?:final\s+answer|answer)\s*(?:is|:|=)\s*\(?([ABCD])\b",
        r"\\boxed\s*\{\s*([ABCD])\s*\}",
        r"(?m)^\s*\(?([ABCD])\)?\s*[.)]?\s*$",
    ):
        matches = re.findall(pattern, answer)
        if matches:
            return matches[-1]
    return None


def grade(name, item, content, finish_reason):
    # Strict: an unfinished response is not a completed answer.
    if finish_reason == "length":
        return False, None, "truncated"
    if not content:
        return False, None, "no_final"
    if name == "gsm8k":
        value = extract_gsm8k(content)
        gold = gsm8k_truth(item["answer"])
        return (value == gold if value is not None else False,
                str(value) if value is not None else None,
                "parsed" if value is not None else "unparsed")
    if name == "mmlu":
        prediction = extract_mmlu(content)
        gold = str(item["answer"]).strip().upper()
        if gold in ("0", "1", "2", "3"):
            gold = "ABCD"[int(gold)]
        if gold not in "ABCD" or len(gold) != 1:
            raise ValueError(f"Invalid MMLU gold option {gold!r}")
        return (prediction == gold if prediction is not None else False,
                prediction,
                "parsed" if prediction is not None else "unparsed")
    raise ValueError(f"Unknown evaluator: {name}")


def format_prompt(name, item):
    if name == "gsm8k":
        return (str(item["question"]) +
                "\nPlease reason step by step, and put the final answer within \\boxed{}.")
    if name == "mmlu":
        options = item.get("choices")
        if not isinstance(options, list) or len(options) != 4:
            raise ValueError("MMLU row must provide exactly 4 choices")
        formatted = "\n".join(f"{k}. {v}" for k, v in zip("ABCD", options))
        return f"{item['question']}\n{formatted}\nAnswer with the option letter only."
    raise ValueError(f"Unknown evaluator: {name}")


def load_official_baseline(model_id):
    path = ROOT / "baselines" / f"{model_id.replace('/', '__')}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"OFFICIAL_BASELINE_MISSING: {path}\n"
            "Only the contest organizer can supply the official GPU baseline. "
            "The AxionML B300 *.public_reference.json is NOT a substitute. "
            "Official verification cannot pass without the real file.")
    base = json.loads(path.read_text(encoding="utf-8"))
    if base.get("official_competition_baseline") is False:
        raise ValueError(f"Non-official baseline explicitly rejected: {path}")
    metrics = base.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("Official baseline missing metrics")
    for name, metric in metrics.items():
        if name not in ("gsm8k", "mmlu"):
            raise ValueError(f"Missing organizer-issued evaluator for {name}")
        for field in ("subset", "n", "max_tokens", "ref"):
            if field not in metric or metric[field] is None:
                raise ValueError(f"Official {name} baseline missing required {field}")
        if not isinstance(metric["n"], int) or metric["n"] <= 0:
            raise ValueError(f"Invalid official n for {name}")
        if not isinstance(metric["max_tokens"], int) or metric["max_tokens"] < 1:
            raise ValueError(f"Invalid official max_tokens for {name}")
        float(metric["ref"])
    return path, base


def read_rows(name, path_text, expected_n):
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Missing fixed subset for {name}: {path}")
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    if len(records) != expected_n:
        raise ValueError(
            f"{name} subset count mismatch; official expects {expected_n}, found {len(records)}")
    for i, x in enumerate(records):
        if not isinstance(x, dict) or not {"question", "answer"} <= x.keys():
            raise ValueError(f"{name} row {i}: missing question/answer")
        if name == "mmlu" and not (
                isinstance(x.get("choices"), list) and len(x["choices"]) == 4):
            raise ValueError(f"{name} row {i}: missing four choices")
    meta_path = path.with_suffix(".meta.json")
    fingerprint = sha256(path)
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("file_sha256") != fingerprint:
            raise ValueError(f"{name} frozen subset SHA256 mismatch")
    return records, path, fingerprint


def request_one(name, index, item, args, request_settings):
    started = time.monotonic()
    result = {
        "index": index, "dataset": name,
        "ground_truth": str(item["answer"]),
        "source": item.get("_source"), "subject": item.get("subject"),
    }
    try:
        request_body = {
            "model": args.served_name,
            "messages": [{"role": "user", "content": format_prompt(name, item)}],
            "stream": False,
            "temperature": request_settings["temperature"],
            "max_tokens": request_settings["max_tokens"],
        }
        if request_settings.get("top_p") is not None:
            request_body["top_p"] = request_settings["top_p"]
        if request_settings.get("top_k") is not None:
            request_body["top_k"] = request_settings["top_k"]
        request_body.update(request_settings["extra_body"])
        uri = args.base_url.rstrip("/") + "/v1/chat/completions"
        req = urllib.request.Request(
            uri, json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
            {"Content-Type": "application/json"}, method="POST")
        err = None
        for attempt in range(args.retries + 1):
            try:
                with OPEN.open(req, timeout=args.timeout) as res:
                    body = json.load(res)
                err = None
                break
            except urllib.error.HTTPError as e:
                text = e.read(1024).decode("utf-8", errors="replace")
                err = f"HTTP {e.code}: {text}"
                if e.code not in (408, 429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                err = f"{type(e).__name__}: {e}"
            if attempt < args.retries:
                time.sleep(3 * (attempt + 1))
        if err:
            raise RuntimeError(err)
        selected = body["choices"][0]
        final, thought = final_parts(selected.get("message") or {})
        finished = selected.get("finish_reason")
        correct, pred, status = grade(name, item, final, finished)
        result.update(
            correct=bool(correct), prediction=pred, status=status,
            finish_reason=finished, final_content=final,
            reasoning_content=thought, usage=body.get("usage"), error=None)
    except Exception as e:
        result.update(
            correct=False, prediction=None, status="request_error",
            finish_reason=None, final_content="", reasoning_content="",
            usage=None, error=str(e))
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    result["time_utc"] = datetime.now(timezone.utc).isoformat()
    return result


def run_questions(name, rows, args, settings, log_path, diagnostic=False):
    """Bounded queue: at most `workers` inflight, save every response to JSONL."""
    count = len(rows)
    errors = 0
    finished = 0
    hits = 0
    states = Counter()
    durations = []
    log_path.parent.mkdir(parents=True, exist_ok=True)
    remaining = iter(enumerate(rows))
    pending = {}
    last_result = {}
    failure = None
    with log_path.open("w", encoding="utf-8") as log, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:

        def fill():
            while len(pending) < args.workers:
                try:
                    i, item = next(remaining)
                except StopIteration:
                    break
                pending[pool.submit(request_one, name, i, item, args, settings)] = i

        fill()
        while pending:
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                idx = pending.pop(future)
                row = future.result()
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                finished += 1
                last_result = row
                hits += int(row["correct"])
                states[row["status"]] += 1
                errors += int(row["error"] is not None)
                durations.append(row["elapsed_seconds"])
                if finished % 5 == 0 or finished == count:
                    print(f"[{name}] completed={finished}/{count} "
                          f"correct={hits} truncated={states['truncated']} "
                          f"no_final={states['no_final']} "
                          f"API_errors={errors} "
                          f"avg_last5_sec={sum(durations[-5:])/len(durations[-5:]):.1f}",
                          flush=True)
            if errors >= 3:
                failure = ("At least 3 inference API errors; stopping. "
                           "This is not a valid accuracy evaluation.")
            if diagnostic and finished >= 8:
                missing = states["truncated"] + states["no_final"] + states["unparsed"]
                if missing / finished >= 0.5:
                    failure = (f"{missing}/{finished} incomplete/unparseable responses. "
                               "Do not continue thousands of questions.")
            if failure:
                # Preserve anything already in-flight; no new requests are scheduled.
                for future in pending:
                    row = future.result()
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log.flush()
                break
            fill()

    if failure:
        raise RuntimeError(f"{name}: {failure} Saved log: {log_path}")
    if finished != count:
        raise RuntimeError(f"Only {finished}/{count} finished; not a valid official score")
    return {
        "n": count, "correct": hits, "accuracy_percent": 100.0 * hits / count,
        "status_counts": dict(states), "api_errors": errors,
        "answers_jsonl": str(log_path.relative_to(ROOT)),
    }


def diagnostic_settings(args):
    return {
        "temperature": args.temperature, "top_p": args.top_p,
        "top_k": args.top_k, "max_tokens": args.max_tokens,
        "extra_body": {"chat_template_kwargs": {
            "enable_thinking": args.thinking == "on"}},
    }


def official_settings(base, metric):
    """Only organizer values control the official accuracy protocol."""
    generation = base.get("generation", {})
    if not isinstance(generation, dict):
        raise ValueError("Official baseline `generation` must be a dict if present")
    # Consistent with organizer example: greedy unless baseline overrides.
    # If organizers specify `generation.temperature`, honor it instead.
    temperature = metric.get("temperature", generation.get("temperature", 0))
    top_p = metric.get("top_p", generation.get("top_p"))
    top_k = metric.get("top_k", generation.get("top_k"))
    extra = base.get("extra_body", {})
    if not isinstance(extra, dict):
        raise ValueError("Official extra_body must be a JSON object")
    return {
        "temperature": temperature, "top_p": top_p, "top_k": top_k,
        "max_tokens": metric["max_tokens"], "extra_body": extra
    }


def selfcheck():
    acc = {"ref": 80.0, "scale": 100}
    wer = {"ref": 5.0, "scale": 100, "lower_is_better": True}
    assert compare_score(77.9, acc)["pass"] is False, "Drop 2.1pt must fail"
    assert compare_score(78.0, acc)["pass"] is True, "Drop 2pt must pass"
    assert compare_score(85.0, acc)["pass"] is True, "Improvement must pass"
    assert compare_score(7.1, wer)["pass"] is False, "WER +2.1 must fail"
    assert compare_score(4.0, wer)["pass"] is True, "WER improvement must pass"
    assert gsm8k_truth("the working is 2+1. #### 3") == Decimal(3)
    assert grade("gsm8k", {"answer": "#### 3"}, r"\boxed{3}", "stop")[0]
    assert not grade("gsm8k", {"answer": "#### 3"}, r"\boxed{3}", "length")[0]
    assert grade("mmlu", {"answer": "B"}, "Answer: B", "stop")[0]
    assert not grade("mmlu", {"answer": "B"}, "Answer: C", "stop")[0]
    assert final_parts({"content": "<think>internal</think> Answer: B"}) == (
        "Answer: B", "internal")
    assert final_parts({"content": "<think>internal"})[0] == ""
    print("selfcheck OK")


def preflight(args):
    settings = diagnostic_settings(args)
    examples = [
        ("gsm8k", {"question": "What is 15% of 240?", "answer": "#### 36"}),
        ("mmlu", {"question": "What is 2 plus 2?",
                  "choices": ["3", "4", "5", "6"], "answer": "B"}),
    ]
    passed = True
    for name, sample in examples:
        row = request_one(name, -1, sample, args, settings)
        print(f"[preflight] {name}: correct={row['correct']}, "
              f"status={row['status']}, finish={row['finish_reason']}, "
              f"sec={row['elapsed_seconds']}, final={row['final_content'][:180]!r}")
        if not row["correct"]:
            passed = False
    if not passed:
        raise RuntimeError("Preflight failed; do not run 2638 questions")


def official(args):
    path, baseline = load_official_baseline(args.model_id)
    name = stamp()
    out = ROOT / "verify_runs" / "official" / name
    out.mkdir(parents=True, exist_ok=False)
    print("[official] source:", path)
    print("[official] baseline SHA256:", sha256(path))
    print("[official] run directory:", out)
    detail = {}
    for metric_name, metric in baseline["metrics"].items():
        items, subset_path, data_sha = read_rows(
            metric_name, metric["subset"], metric["n"])
        print(f"[official] {metric_name} {len(items)} questions "
              f"max_tokens={metric['max_tokens']} "
              f"dataset_sha256={data_sha}", flush=True)
        settings = official_settings(baseline, metric)
        # Official mode never imports already-scored results / `--limit`.
        scored = run_questions(
            metric_name, items, args, settings, out / metric_name / "answers.jsonl")
        decision = compare_score(scored["accuracy_percent"], metric)
        detail[metric_name] = {
            **scored, **decision,
            "subset": str(subset_path.relative_to(ROOT)),
            "subset_sha256": data_sha,
            "max_tokens": settings["max_tokens"],
            "generation": settings,
        }
        print(f"[official] {metric_name}: got={decision['got']:.2f}, "
              f"ref={decision['ref']:.2f}, tolerance={decision['tol']:.2f}, "
              f"PASS={decision['pass']}", flush=True)

    success = all(d["pass"] for d in detail.values())
    result = {
        "MODEL_ID": args.model_id,
        "CARD": os.getenv("CARD", "BW1000"),
        "FRAMEWORK": os.getenv("FRAMEWORK", "sglang"),
        "PRECISION": os.getenv("PRECISION", "bf16"),
        "baseline_file": str(path.relative_to(ROOT)),
        "baseline_sha256": sha256(path),
        "run_dir": str(out.relative_to(ROOT)),
        "detail": detail,
        "passed": bool(success),
        "completed": True,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
    }
    target = ROOT / "verify_result.json"
    if target.exists():
        archive = ROOT / "verify_runs" / "archive"
        archive.mkdir(parents=True, exist_ok=True)
        target.rename(archive / f"verify_result_{stamp()}.json")
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({"passed": success, "detail": {
        k: {item: v[item] for item in ("got", "ref", "worse", "tol", "pass")}
        for k, v in detail.items()}}, ensure_ascii=False, indent=2))
    if not success:
        raise RuntimeError("OFFICIAL_ACCURACY_FAILED: at least one metric deteriorated beyond 2% tolerance")



# --- NVIDIA PUBLIC REFERENCE (non-official, fixed 1319 + 1319) ---------------

FIXED_N = 1319
REFERENCE_DATASETS = ("gsm8k", "mmlu")


def candidate_nvidia_baselines():
    """Only real local reference files; never invent NVIDIA accuracy values."""
    folder = ROOT / "baselines"
    if not folder.is_dir():
        return []
    result = []
    for path in sorted(folder.glob("*.json")):
        filename = path.name.lower()
        if (filename.endswith(".public_reference.json")
                or any(token in filename for token in (
                    "nvidia", "b300", "b200", "h200", "h100", "a100", "axionml"))):
            result.append(path)
    return result


def load_nvidia_reference(selection):
    """Read exactly one existing user-provided NVIDIA reference, or fail clearly.

    The reference's format is not guaranteed; score fields that cannot be
    unambiguously parsed are reported as unavailable, NOT made up.
    """
    if selection:
        path = Path(selection).expanduser()
        if not path.is_absolute():
            path = ROOT / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"NVIDIA_REFERENCE_NOT_FOUND: {path}")
    else:
        candidates = candidate_nvidia_baselines()
        expected = (ROOT / "baselines" /
                    f"{MODEL_ID_DEFAULT.replace('/', '__')}.public_reference.json")
        if expected in candidates:
            # Prefer the exact model's named public reference when multiple
            # other (unrelated model) reference JSONs are also present.
            path = expected
        elif len(candidates) == 1:
            path = candidates[0]
        else:
            model_named = [p for p in candidates
                           if "mimo-v2.6-distill-qwen-9b" in p.name.lower()]
            if len(model_named) == 1:
                path = model_named[0]
            else:
                names = ", ".join(p.name for p in candidates) or "none"
                raise FileNotFoundError(
                    "NVIDIA_REFERENCE_SELECTION_REQUIRED: expected a "
                    "model-specific NVIDIA/B300 reference JSON under "
                    f"baselines/, found {len(candidates)} ({names}). "
                    "Specify --baseline baselines/<your_actual_filename>.json. "
                    "Do not rename other-model or official baseline files.")
    base = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("NVIDIA reference JSON root must be an object")
    # A reference for a different model must not silently be used.
    for key in ("model_id", "model", "model_name", "model_path"):
        model = base.get(key)
        if isinstance(model, str) and model.strip():
            expected = MODEL_ID_DEFAULT.lower().split("/")[-1]
            if expected not in model.lower() and MODEL_NAME_DEFAULT.lower() not in model.lower():
                raise ValueError(
                    f"Reference file {path.name} identifies a different model: "
                    f"{key}={model!r}")
    return path, base


def reference_metric_object(reference, name):
    """Locate a single named accuracy record under common reference schemas."""
    variants = (name, f"{name}_1319", f"{name}-1319")
    for parent in (reference, *(
            reference.get(k) for k in (
                "metrics", "results", "scores", "benchmarks", "evaluation",
                "evaluations", "accuracy", "eval_results"
            ))):
        if not isinstance(parent, dict):
            continue
        for variant in variants:
            if variant in parent:
                return parent[variant]
        # Match dataset names in nested maps (e.g. gsm8k_test / mmlu_1319).
        for key, value in parent.items():
            key_low = str(key).lower()
            if re.fullmatch(rf"{name}(?:[_-](?:test|eval|1319|accuracy))?", key_low):
                return value
    return None


def percent_from_reference(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value.endswith("%"):
            value = value[:-1].strip()
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    import math
    if not math.isfinite(number) or not (0 <= number <= 100):
        return None
    return number * 100.0 if 0 <= number <= 1 else number


def parse_reference_accuracy(metric):
    """Return score percentage or None. Never interpret throughput as accuracy."""
    if isinstance(metric, (float, int)) and not isinstance(metric, bool):
        return percent_from_reference(metric)
    if not isinstance(metric, dict):
        return None
    accuracy_keys = (
        "accuracy_percent", "accuracy_pct", "accuracy", "acc",
        "reference_accuracy", "baseline_accuracy", "reference_score",
        "score_percent", "baseline", "ref", "score", "value",
    )
    for key in accuracy_keys:
        if key not in metric:
            continue
        val = metric[key]
        if isinstance(val, dict):
            for key2 in ("accuracy_percent", "percent", "value", "score"):
                if key2 in val:
                    parsed = percent_from_reference(val[key2])
                    if parsed is not None:
                        return parsed
        else:
            parsed = percent_from_reference(val)
            if parsed is not None:
                return parsed
    return None


def reference_generation_settings(reference, metric, args):
    """Prefer explicit settings supplied by this local reference when present.

    Defaults are transparent/reproducible, but do not establish comparability
    to a NVIDIA run whose prompt or generation protocol is unknown.
    """
    general = reference.get("generation")
    if not isinstance(general, dict):
        general = {}
    specific = metric if isinstance(metric, dict) else {}
    temp = specific.get("temperature", general.get("temperature", 0))
    top_p = specific.get("top_p", general.get("top_p"))
    top_k = specific.get("top_k", general.get("top_k"))
    max_tokens = specific.get("max_tokens", general.get("max_tokens", args.max_tokens))
    if not isinstance(max_tokens, int) or not (1 <= max_tokens <= 32768):
        raise ValueError(f"Invalid reference max_tokens={max_tokens!r}")
    extra = reference.get("extra_body", {})
    if not isinstance(extra, dict):
        extra = {}
    extra = dict(extra)
    template_kw = extra.get("chat_template_kwargs")
    if isinstance(template_kw, dict):
        template_kw = dict(template_kw)
    else:
        template_kw = {}
    # Keep explicit reference setting if supplied; otherwise use --thinking.
    template_kw.setdefault("enable_thinking", args.thinking == "on")
    extra["chat_template_kwargs"] = template_kw
    return {
        "temperature": temp, "top_p": top_p, "top_k": top_k,
        "max_tokens": max_tokens, "extra_body": extra,
    }


def nvidia_reference_verify(args):
    """Default evaluation of 1319 GSM8K + 1319 MMLU questions.

    Never calls the official organizer-based verifier. It writes the usual
    verify_result.json with an explicit non-official result type, and keeps
    raw answers so the score can be independently audited.
    """
    path, reference = load_nvidia_reference(args.baseline)
    run_id = stamp()
    out = ROOT / "verify_runs" / "nvidia_reference" / run_id
    out.mkdir(parents=True, exist_ok=False)
    print("[nvidia-ref] MODE=PUBLIC_REFERENCE_DIAGNOSTIC_NOT_OFFICIAL", flush=True)
    print("[nvidia-ref] baseline:", path, flush=True)
    print("[nvidia-ref] baseline SHA256:", sha256(path), flush=True)
    print("[nvidia-ref] output:", out, flush=True)
    print("[nvidia-ref] datasets: GSM8K=1319, MMLU=1319, TOTAL=2638", flush=True)
    print("[nvidia-ref] request settings: temperature=0 by default; "
          "explicit reference settings override defaults.", flush=True)

    detail = {}
    reference_available = {}
    all_comparable = True
    for name in REFERENCE_DATASETS:
        subset = f"data/{name}_1319.jsonl"
        rows, subset_path, fingerprint = read_rows(name, subset, FIXED_N)
        metric = reference_metric_object(reference, name)
        ref_score = parse_reference_accuracy(metric)
        settings = reference_generation_settings(reference, metric, args)
        subset_digest_in_ref = None
        if isinstance(metric, dict):
            for key in ("subset_sha256", "file_sha256", "dataset_sha256"):
                if isinstance(metric.get(key), str):
                    subset_digest_in_ref = metric[key].lower().strip()
                    break
        same_subset_verified = bool(
            subset_digest_in_ref
            and subset_digest_in_ref == fingerprint.lower())

        print(f"[nvidia-ref] {name}: {len(rows)} questions "
              f"sha256={fingerprint} max_tokens={settings['max_tokens']} "
              f"public_reference={ref_score if ref_score is not None else 'UNAVAILABLE'}",
              flush=True)
        scored = run_questions(
            name, rows, args, settings, out / name / "answers.jsonl")
        accuracy = scored["accuracy_percent"]
        comparison = None
        if ref_score is not None:
            # These are REFERENCE statistics, not organizer pass/fail.
            difference = round(accuracy - ref_score, 4)
            comparison = {
                "nvidia_reference_accuracy_percent": ref_score,
                "gap_pp": difference,
                "within_2pp_reference": bool(difference >= -2.0 - 1e-9),
                "same_subset_sha256_verified": same_subset_verified,
                "comparison_status": (
                    "same_subset_verified_but_protocol_may_differ"
                    if same_subset_verified else
                    "exploratory_different_or_unknown_reference_subset"
                )
            }
            print(f"[nvidia-ref] {name}: accuracy={accuracy:.4f}% "
                  f"reference={ref_score:.4f}% gap={difference:+.4f}pp "
                  f"(NON-OFFICIAL)", flush=True)
        else:
            print(f"[nvidia-ref] WARNING: {name} accuracy field not found in "
                  f"{path.name}; reporting measured accuracy WITHOUT invented "
                  "reference score.", flush=True)
            all_comparable = False
        if not same_subset_verified:
            all_comparable = False
        reference_available[name] = ref_score is not None
        detail[name] = {
            **scored,
            "subset": str(subset_path.relative_to(ROOT)),
            "subset_sha256": fingerprint,
            "generation": settings,
            "reference_comparison": comparison,
        }

    result = {
        "MODEL_ID": args.model_id,
        "CARD": os.getenv("CARD", "BW1000"),
        "FRAMEWORK": os.getenv("FRAMEWORK", "sglang"),
        "PRECISION": os.getenv("PRECISION", "bf16"),
        "verification_mode": "nvidia_public_reference_1319_each",
        "official_competition_baseline": False,
        "official_verification_passed": None,
        "passed": None,
        "completed": True,
        "reference_comparison_only": True,
        "reference_file": str(path.relative_to(ROOT))
            if path.is_relative_to(ROOT) else str(path),
        "baseline_file": str(path.relative_to(ROOT))
            if path.is_relative_to(ROOT) else str(path),
        "baseline_sha256": sha256(path),
        "reference_accuracy_available": reference_available,
        "reference_same_subset_verified_for_all": all_comparable,
        "run_dir": str(out.relative_to(ROOT)),
        "detail": detail,
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "warning": (
            "NVIDIA/B300 third-party public reference comparison only; "
            "not an organizer-issued official baseline or an official PASS. "
            "Different subset, prompts or generation settings may not be "
            "directly comparable."
        ),
    }
    target = ROOT / "verify_result.json"
    if target.exists():
        archive = ROOT / "verify_runs" / "archive"
        archive.mkdir(parents=True, exist_ok=True)
        target.rename(archive / f"verify_result_{stamp()}.json")
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print("[nvidia-ref] SAVED:", target)
    print(json.dumps({
        "verification_mode": result["verification_mode"],
        "official_verification_passed": None,
        "completed": True,
        "accuracy_percent": {
            name: round(record["accuracy_percent"], 4)
            for name, record in detail.items()
        },
        "baseline_file": result["baseline_file"],
    }, ensure_ascii=False, indent=2))


def diagnostic(args):
    if args.limit < 1:
        raise ValueError("--diagnostic requires --limit 1..1319; never silently run 2638")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_id):
        raise ValueError("Unsafe diagnostic run-id")
    datasets = ["gsm8k", "mmlu"] if args.dataset == "both" else [args.dataset]
    out = ROOT / "verify_runs" / "diagnostic" / f"{args.run_id}_{stamp()}"
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for name in datasets:
        items, path, digest = read_rows(name, f"data/{name}_1319.jsonl", 1319)
        selected = items[:args.limit]
        settings = diagnostic_settings(args)
        print(f"[diagnostic] {name}: {len(selected)}/{len(items)} "
              f"thinking={args.thinking} max_tokens={args.max_tokens}")
        score = run_questions(
            name, selected, args, settings, out / name / "answers.jsonl",
            diagnostic=True)
        report[name] = {
            **score, "source_data_sha256": digest, "settings": settings,
            "WARNING": "Diagnostic only, NOT official GPU baseline compliance.",
        }
    dest = out / "diagnostic_result.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    print("[diagnostic] result:", dest)
    print("[diagnostic] This did NOT create or overwrite verify_result.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--diagnostic", action="store_true",
                    help="Preview/local diagnostics; never an official score")
    ap.add_argument("--official", action="store_true",
                    help="Original organizer-issued baseline mode (not NVIDIA); "
                         "requires real official baseline")
    ap.add_argument("--baseline", default=None,
                    help="NVIDIA public reference JSON path; auto-detects exactly "
                         "one B300/NVIDIA *.public_reference.json in baselines/")
    ap.add_argument("--model-id", default=os.getenv("MODEL_ID", MODEL_ID_DEFAULT))
    ap.add_argument("--served-name", default=os.getenv("SERVED_NAME", MODEL_NAME_DEFAULT))
    ap.add_argument("--base-url",
                    default=f"http://127.0.0.1:{os.getenv('PORT', '30000')}")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--retries", type=int, default=1)
    # All flags below apply ONLY to diagnostic mode, not official verification.
    ap.add_argument("--dataset", choices=["gsm8k", "mmlu", "both"], default="both")
    ap.add_argument("--run-id", default="probe")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()

    if args.selfcheck:
        selfcheck()
        return
    if not 1 <= args.workers <= 16:
        ap.error("--workers must be 1..16")
    if args.preflight_only:
        preflight(args)
    elif args.diagnostic:
        diagnostic(args)
    elif args.official:
        official(args)
    else:
        nvidia_reference_verify(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nVERIFY_INTERRUPTED: request results already written to verify_runs.")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as e:
        sys.exit(f"VERIFY_FAILED: {e}")
