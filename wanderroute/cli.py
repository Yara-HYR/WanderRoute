"""Collect development traces, calibrate a cutoff, and run or replay routing."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from .calibration import Calibration, calibrate
from .detector import CWVE, DetectorConfig
from .routing import GenerationConfig, route, stream_small


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{number}: expected a JSON object")
                yield value


def messages_for(item):
    if "messages" in item:
        messages = item["messages"]
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        return messages
    question = item["question"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    # Use an explicit messages list for task prompts and retrieved context.
    return [{"role": "user", "content": question}]


def load_calibration(path):
    return Calibration.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def open_output(path, inputs=()):
    output = Path(path)
    if any(output.resolve() == Path(source).resolve() for source in inputs):
        raise ValueError("Output path must differ from every input path")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects existing output files from overwriting.
    return output.open("x", encoding="utf-8")


def write_row(file, value):
    file.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    file.flush()


def make_client(url, key_env):
    from openai import OpenAI
    return OpenAI(base_url=url, api_key=os.environ.get(key_env, "EMPTY"))


def generation_from(args):
    thinking = {"on": True, "off": False, "omit": None}[args.thinking]
    return GenerationConfig(args.max_tokens, args.temperature, args.top_p,
                            args.seed, thinking)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fit = commands.add_parser("calibrate", help="Fit h using development logprobs only")
    fit.add_argument("--data", required=True, help="Development JSONL with logprobs arrays")
    fit.add_argument("--out", required=True)
    fit.add_argument("--target", type=float, default=0.30)
    fit.add_argument("--w", type=int, default=32)
    fit.add_argument("--c", type=int, default=3)
    fit.add_argument("--kappa", type=float, default=0.10)

    replay = commands.add_parser("replay", help="First crossings on saved test logprobs")
    replay.add_argument("--data", required=True)
    replay.add_argument("--calibration", required=True)
    replay.add_argument("--out", required=True)

    for name in ("collect", "run"):
        command = commands.add_parser(name, help=("Collect complete development trajectories"
                                                  if name == "collect" else "Online routing"))
        command.add_argument("--data", required=True, help="JSONL with question or messages")
        command.add_argument("--out", required=True)
        command.add_argument("--small-url", required=True)
        command.add_argument("--small-model", required=True)
        command.add_argument("--small-key-env", default="SMALL_API_KEY")
        command.add_argument("--max-tokens", type=int, default=32768)
        command.add_argument("--temperature", type=float, default=0.6)
        command.add_argument("--top-p", type=float, default=0.95)
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--thinking", choices=("on", "off", "omit"), default="on")
        if name == "run":
            command.add_argument("--large-url", required=True)
            command.add_argument("--large-model", required=True)
            command.add_argument("--large-key-env", default="LARGE_API_KEY")
            command.add_argument("--calibration", required=True)

    args = parser.parse_args(argv)
    if args.command == "calibrate":
        config = DetectorConfig(args.w, args.c, args.kappa)
        result = calibrate((row["logprobs"] for row in read_jsonl(args.data)),
                           args.target, config)
        with open_output(args.out, [args.data]) as output:
            write_row(output, result.to_dict())
        print(json.dumps(result.to_dict(), indent=2))
        return

    calibration = (load_calibration(args.calibration)
                   if args.command != "collect" else None)
    if args.command in ("run", "collect"):
        generation = generation_from(args)
        small = make_client(args.small_url, args.small_key_env)
        large = (make_client(args.large_url, args.large_key_env)
                 if args.command == "run" else None)

    n = n_routed = 0
    inputs = [args.data] + ([args.calibration] if calibration else [])
    with open_output(args.out, inputs) as output:
        for index, item in enumerate(read_jsonl(args.data)):
            if args.command == "replay":
                if not isinstance(item.get("logprobs"), list) or not item["logprobs"]:
                    raise ValueError("Replay trajectories must contain a nonempty logprobs array")
                detector = CWVE(calibration.detector, calibration.threshold)
                for lp in item["logprobs"]:
                    if detector.update(lp).crossed:
                        break
                result = {"routed": detector.first_crossing is not None,
                          "trigger_token": detector.first_crossing,
                          "small_tokens_observed": detector.tokens,
                          "score": detector.score, "peak": detector.peak}
            elif args.command == "collect":
                result = stream_small(small, args.small_model, messages_for(item),
                                      CWVE(), generation, collect=True)
                result.update(model=args.small_model, generation=asdict(generation))
            else:
                result = route(small, large, args.small_model, args.large_model,
                               messages_for(item), calibration, generation)
                result.update(generation=asdict(generation),
                              calibration=calibration.to_dict(),
                              small_model=args.small_model, large_model=args.large_model)
            write_row(output, {"id": item.get("id", index), **result})
            n += 1
            n_routed += int(result["routed"])
    print(json.dumps({"queries": n, "routed": n_routed,
                      "route_rate": n_routed / n if n else None, "output": args.out}))
