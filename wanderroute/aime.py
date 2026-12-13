"""Local AIME data preparation, online routing, integer grading, and reporting."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from .calibration import Calibration, calibrate
from .cli import make_client, read_jsonl
from .detector import CWVE, DetectorConfig
from .routing import GenerationConfig, route, stream_small

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question to the best of your ability.\n\n"
    "Please put the final answer within \\boxed{}."
)


def digest(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def integer_answer(value) -> int:
    """Normalize a decimal integer in the AIME answer range [0, 999]."""
    text = str(value).strip()
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", text):
        raise ValueError(f"Expected an AIME integer answer, got {value!r}")
    number = int(text)
    if not 0 <= number <= 999:
        raise ValueError("AIME answers must be in [0, 999]")
    return number


def extract_answer(text: str) -> int | None:
    """Extract the last boxed integer or a standalone final answer line.

    Nested formatting braces are supported. Intermediate numbers in reasoning
    are excluded from the fallback. Raw thinking preceding </think> is skipped.
    """
    text = text.rsplit("</think>", 1)[-1].strip()
    boxes = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if boxes:
        start = boxes[-1].end()
        depth = 1
        end = start
        while end < len(text) and depth:
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
            end += 1
        if depth:
            return None
        value = text[start:end - 1].strip()
        while True:
            wrapped = re.fullmatch(r"\\(?:text|mathrm|mathbf|textbf)\s*\{(.*)\}", value)
            if not wrapped:
                break
            value = wrapped.group(1).strip()
    else:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return None
        value = re.sub(r"^(?:final\s+answer|answer)\s*:\s*", "", lines[-1], flags=re.I)
    value = value.strip().strip("$").strip()
    try:
        return integer_answer(value)
    except ValueError:
        return None


def load_data(path, year: int, allow_subset: bool = False) -> list[dict]:
    """Load local JSONL or Parquet with question/problem and answer/ground_truth."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as parquet
        except ImportError:
            raise RuntimeError("Parquet input requires pyarrow; JSONL uses the standard library") from None
        source = parquet.read_table(path).to_pylist()
    else:
        source = list(read_jsonl(path))
    items, ids, questions = [], set(), set()
    for index, row in enumerate(source):
        question = row.get("question", row.get("problem"))
        answer = row.get("answer", row.get("ground_truth"))
        if answer is None:
            answer = (row.get("reward_model") or {}).get("ground_truth")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Row {index + 1} needs a nonempty question or problem")
        if "year" in row and int(row["year"]) != year:
            raise ValueError(f"Row {index + 1} has a year other than {year}")
        identity = str(row.get("id", index + 1))
        prefix = f"aime{year}-"
        if not identity.startswith(prefix):
            identity = prefix + identity
        normalized = " ".join(question.split())
        if identity in ids or normalized in questions:
            raise ValueError(f"Duplicate AIME item: {identity}")
        ids.add(identity)
        questions.add(normalized)
        items.append({"id": identity, "year": year, "question": question,
                      "answer": integer_answer(answer)})
    if not items or (not allow_subset and len(items) != 30):
        raise ValueError(f"Expected 30 AIME {year} problems, got {len(items)}; "
                         "use --allow-subset only for a subset run")
    return items


def messages(item):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["question"]}]


def write_json(path, value):
    """Atomically replace a JSON report or checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def checkpoint(stage: Path, item: dict, binding: str, generate) -> dict:
    """Reuse a completed item only when its experiment binding matches."""
    path = stage / (digest(item["id"]) + ".json")
    if path.exists():
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("binding") != binding or value.get("id") != item["id"]:
            raise ValueError(f"Checkpoint configuration mismatch: {path}")
        return value["result"]
    result = generate()
    write_json(path, {"binding": binding, "id": item["id"], "result": result})
    return result


def grade(items: list[dict], predictions: list[dict]) -> tuple[list[dict], dict]:
    """Join predictions by ID and report integer exact match on the full input."""
    by_id = {row["id"]: row for row in predictions}
    if len(by_id) != len(predictions):
        raise ValueError("Prediction IDs must be unique")
    expected = {item["id"] for item in items}
    if set(by_id) != expected:
        raise ValueError("Prediction IDs must exactly match the evaluation data")
    scored = []
    for item in items:
        prediction = by_id[item["id"]]
        answer = extract_answer(prediction["answer"])
        scored.append({**prediction, "gold": item["answer"], "prediction": answer,
                       "correct": answer is not None and answer == item["answer"]})
    count = len(scored)
    summary = {"queries": count, "correct": sum(row["correct"] for row in scored),
               "accuracy": sum(row["correct"] for row in scored) / count,
               "unparsed": sum(row["prediction"] is None for row in scored),
               "truncated": sum(bool(row.get("truncated")) for row in scored)}
    if all("routed" in row for row in scored):
        summary["route_rate"] = sum(row["routed"] for row in scored) / count
    return scored, summary


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def full_completion(client, model, item, generation):
    response = client.chat.completions.create(
        model=model, messages=messages(item), **generation.kwargs())
    choice = response.choices[0]
    if not choice.message.content:
        raise ValueError("Baseline model returned no answer content")
    return {"answer": choice.message.content,
            "tokens": response.usage.completion_tokens if response.usage else None,
            "finish_reason": choice.finish_reason, "truncated": choice.finish_reason == "length"}


def run_seed(args, dev, test, seed, small, large):
    generation = GenerationConfig(args.max_tokens, args.temperature, args.top_p, seed,
                                  {"on": True, "off": False, "omit": None}[args.thinking])
    detector_config = DetectorConfig(args.w, args.c, args.kappa)
    config = {"protocol": "aime2024-dev-aime2025-test-v1", "seed": seed,
              "small_model": args.small_model, "large_model": args.large_model,
              "generation": asdict(generation), "detector": asdict(detector_config),
              "target": args.target, "prompt": SYSTEM_PROMPT,
              "development_sha256": digest(dev), "test_sha256": digest(test),
              "small_params": args.small_params, "large_params": args.large_params}
    folder = Path(args.out_dir) / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Experiment configuration changed; use a new --out-dir: {folder}")
    else:
        write_json(config_path, config)
    binding = digest(config)

    traces = []
    for item in dev:
        result = checkpoint(folder / "checkpoints" / "development", item, binding,
                            lambda: stream_small(small, args.small_model, messages(item),
                                                 CWVE(detector_config), generation, collect=True))
        if not result.get("logprobs"):
            raise ValueError(f"Missing development logprobs: {item['id']}")
        traces.append({"id": item["id"], **result})
    write_jsonl(folder / "development.jsonl", traces)
    fitted = calibrate((row["logprobs"] for row in traces), args.target, detector_config)
    calibration_path = folder / "calibration.json"
    artifact = {"binding": binding, "calibration": fitted.to_dict()}
    if calibration_path.exists():
        if json.loads(calibration_path.read_text(encoding="utf-8")) != artifact:
            raise ValueError("Saved calibration does not match development checkpoints")
    else:
        write_json(calibration_path, artifact)
    # Freeze the development cutoff before any test-model request.
    frozen = Calibration.from_dict(artifact["calibration"])

    predictions = []
    for item in test:
        result = checkpoint(folder / "checkpoints" / "route", item, binding,
                            lambda: route(small, large, args.small_model, args.large_model,
                                          messages(item), frozen, generation))
        predictions.append({"id": item["id"], **result})
    scored, metrics = grade(test, predictions)
    write_jsonl(folder / "predictions.jsonl", scored)
    report = {"seed": seed, "development_route_rate": fitted.development_route_rate,
              "threshold": fitted.threshold, "route": metrics}

    if args.baselines:
        baselines = {}
        for name, client, model in (("small_only", small, args.small_model),
                                     ("large_only", large, args.large_model)):
            rows = []
            for item in test:
                result = checkpoint(folder / "checkpoints" / name, item, binding,
                                    lambda: full_completion(client, model, item, generation))
                rows.append({"id": item["id"], **result})
            baseline_scored, baseline_metrics = grade(test, rows)
            write_jsonl(folder / f"{name}.jsonl", baseline_scored)
            baselines[name] = baseline_scored
            report[name] = baseline_metrics
        lengths = [row["tokens"] for row in baselines["large_only"]]
        routed_lengths = [row["large_tokens"] for row in scored]
        if all(value is not None for value in lengths + routed_lengths) and sum(lengths) > 0:
            cost = sum(row["small_tokens_observed"] * args.small_params +
                       row["large_tokens"] * args.large_params for row in scored)
            report["route"]["rcc_proxy"] = cost / (sum(lengths) * args.large_params)
        else:
            report["route"]["rcc_proxy"] = None
    write_json(folder / "metrics.json", report)
    print(json.dumps(report))
    return report


def run(args):
    dev = load_data(args.dev, 2024, args.allow_subset)
    test = load_data(args.test, 2025, args.allow_subset)
    if {" ".join(row["question"].split()) for row in dev} & {
            " ".join(row["question"].split()) for row in test}:
        raise ValueError("Development and test sets contain overlapping questions")
    if not math.isfinite(args.target) or not 0 <= args.target <= 1:
        raise ValueError("target must be in [0, 1]")
    for value in (args.small_params, args.large_params):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Model parameter counts must be finite and positive")
    seeds = [int(value) for value in args.seeds.split(",")]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct integer seeds")
    small = make_client(args.small_url, args.small_key_env)
    large = make_client(args.large_url, args.large_key_env)
    try:
        reports = [run_seed(args, dev, test, seed, small, large) for seed in seeds]
    finally:
        small.close()
        large.close()
    aggregate = {}
    for method in ("route", "small_only", "large_only"):
        for metric in ("accuracy", "route_rate", "rcc_proxy"):
            values = [row[method][metric] for row in reports
                      if method in row and row[method].get(metric) is not None]
            if values:
                aggregate[f"{method}.{metric}"] = {
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "seeds": len(values)}
    summary = {"seeds": seeds, "development_queries": len(dev), "test_queries": len(test),
               "subset": args.allow_subset, "per_seed": reports, "aggregate": aggregate}
    write_json(Path(args.out_dir) / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Normalize one local AIME dataset")
    prepare.add_argument("--source", required=True)
    prepare.add_argument("--year", type=int, choices=(2024, 2025), required=True)
    prepare.add_argument("--out", required=True)
    prepare.add_argument("--allow-subset", action="store_true")

    evaluate = commands.add_parser("score", help="Score saved AIME predictions")
    evaluate.add_argument("--data", required=True)
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--allow-subset", action="store_true")

    experiment = commands.add_parser("run", help="Calibrate on AIME 2024 and evaluate AIME 2025")
    experiment.add_argument("--dev", required=True)
    experiment.add_argument("--test", required=True)
    experiment.add_argument("--out-dir", required=True)
    experiment.add_argument("--small-url", required=True)
    experiment.add_argument("--large-url", required=True)
    experiment.add_argument("--small-model", default="Qwen3-1.7B")
    experiment.add_argument("--large-model", default="Qwen3-32B")
    experiment.add_argument("--small-key-env", default="SMALL_API_KEY")
    experiment.add_argument("--large-key-env", default="LARGE_API_KEY")
    experiment.add_argument("--seeds", default="0,1,2,3,4")
    experiment.add_argument("--target", type=float, default=.30)
    experiment.add_argument("--w", type=int, default=32)
    experiment.add_argument("--c", type=int, default=3)
    experiment.add_argument("--kappa", type=float, default=.10)
    experiment.add_argument("--max-tokens", type=int, default=32768)
    experiment.add_argument("--temperature", type=float, default=.6)
    experiment.add_argument("--top-p", type=float, default=.95)
    experiment.add_argument("--thinking", choices=("on", "off", "omit"), default="on")
    experiment.add_argument("--baselines", action="store_true", help="Also generate Small-only and Large-only")
    experiment.add_argument("--small-params", type=float, default=1.7, help="Small-model parameters in billions")
    experiment.add_argument("--large-params", type=float, default=32.0, help="Large-model parameters in billions")
    experiment.add_argument("--allow-subset", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args)
        return
    if args.command == "prepare":
        items = load_data(args.source, args.year, args.allow_subset)
        source = Path(args.source)
    else:
        items = load_data(args.data, 2025, args.allow_subset)
        source = Path(args.data)
    destination = Path(args.out)
    inputs = [source] + ([Path(args.predictions)] if args.command == "score" else [])
    if destination.exists() or any(destination.resolve() == path.resolve() for path in inputs):
        raise FileExistsError("Use an output path that does not exist")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        write_jsonl(destination, items)
        print(json.dumps({"year": args.year, "queries": len(items), "sha256": digest(items)}))
    else:
        scored, report = grade(items, list(read_jsonl(args.predictions)))
        write_jsonl(destination, scored)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
