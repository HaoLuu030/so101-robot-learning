"""Train or fine-tune a LeRobot policy on a local export for a registered task."""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.storage import raw_path, resolve_export
from scripts.append_episodes import successful_episode_paths
from tasks.registry import DEFAULT_TASK, TASKS

DEFAULT_MODEL = "lerobot/smolvla_base"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def default_output_dir(model, task, episodes):
    name = f"so101_{model.split('/')[-1]}_{task}_{episodes}ep"
    base = Path("outputs/train") / name
    output = base
    suffix = 2
    while output.exists() or output.is_symlink():
        output = base.with_name(f"{name}_{suffix}")
        suffix += 1
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Raw batch directory or its LeRobot export")
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK,
                        help="Training task (default: %(default)s)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", help=f"Fine-tune a Hugging Face checkpoint (default: {DEFAULT_MODEL})")
    selection.add_argument("--policy.type", dest="policy_type", metavar="TYPE",
                           help="Train a LeRobot policy by type, for example act or diffusion")
    parser.add_argument("--output-dir", type=Path,
                        help="New run directory (default: outputs/train/so101_<model>_<task>_<episodes>ep)")
    parser.add_argument("--steps", type=positive_int, default=20_000)
    parser.add_argument("--batch-size", type=positive_int, default=4)
    parser.add_argument("--save-freq", type=positive_int, default=1_000)
    parser.add_argument("--seed", type=int, default=1000, help="Training random seed (default: %(default)s)")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="Check metadata and print the command")
    args = parser.parse_args()
    model = args.model if args.model is not None else DEFAULT_MODEL
    if args.model is not None and (not re.fullmatch(r"[\w.-]+/[\w.-]+", args.model) or any(
            part in {".", ".."} for part in args.model.split("/"))):
        parser.error("--model must be a Hugging Face model ID such as lerobot/smolvla_base")
    if args.policy_type is not None and not re.fullmatch(r"[\w-]+", args.policy_type):
        parser.error("--policy.type must be a LeRobot policy type such as act or diffusion")
    training = TASKS[args.task].training()

    root = resolve_export(args.dataset)
    try:
        info = json.loads((root / "meta" / "info.json").read_text())
        batch = raw_path(root)
        if batch and (batch / "episodes").is_dir():
            sources = successful_episode_paths(batch / "episodes")
            if len(sources) != info["total_episodes"]:
                parser.error(f"Outdated export. Run convert_to_lerobot.py --batch {batch} --refresh")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"Cannot read LeRobot metadata in {root}: {exc}")

    episodes = info.get("total_episodes")
    if info.get("codebase_version") != "v3.0" or type(episodes) is not int or episodes < 1:
        parser.error(f"{root} must be a nonempty LeRobot v3.0 export")
    required = {"observation.state", "action", *training.CAMERA_MAP}
    missing = required.difference(info.get("features", {}))
    if missing:
        parser.error(f"Dataset is missing features: {', '.join(sorted(missing))}")

    output_dir = (args.output_dir or default_output_dir(args.policy_type or model, args.task, episodes)).resolve()
    if output_dir.exists() or output_dir.is_relative_to(root):
        parser.error("--output-dir must be a new path outside the dataset export")

    command = [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
        f"--policy.type={args.policy_type}" if args.policy_type else f"--policy.path={model}",
        f"--policy.device={args.device}",
        "--policy.push_to_hub=false",
        "--save_checkpoint_to_hub=false",
        "--trackio.enable=false",
        f"--dataset.repo_id={training.DATASET_REPO_ID}",
        f"--dataset.root={root}",
        "--dataset.video_backend=pyav",
        *([] if args.policy_type else [f"--rename_map={json.dumps(training.CAMERA_MAP)}"]),
        f"--output_dir={output_dir}",
        f"--steps={args.steps}",
        f"--batch_size={args.batch_size}",
        f"--save_freq={args.save_freq}",
        f"--seed={args.seed}",
    ]
    if args.dry_run:
        print(shlex.join(command))
        return 0
    print(f"Training output: {output_dir}", flush=True)
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
