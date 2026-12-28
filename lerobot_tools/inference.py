"""Use ACT, Diffusion, or SmolVLA checkpoints to predict simulator joint targets."""

from pathlib import Path

import numpy as np

from tasks.registry import DEFAULT_TASK, TASKS

CAMERA_MAP = TASKS[DEFAULT_TASK].training().CAMERA_MAP

BASE_MODEL_ID = "lerobot/smolvla_base"


def resolve_checkpoint(path):
    if str(path) == BASE_MODEL_ID and not Path(path).exists():
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            repo_id=BASE_MODEL_ID, allow_patterns=["*.json", "*.safetensors"],
        )
    root = Path(path).resolve()
    if (root / "pretrained_model").is_dir():
        root /= "pretrained_model"
    required = ("config.json", "policy_preprocessor.json", "policy_postprocessor.json")
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Incomplete policy checkpoint at {root}: missing {', '.join(missing)}")
    if not any((root / name).is_file() for name in ("model.safetensors", "model.safetensors.index.json")):
        raise ValueError(f"No model weights found in {root}")
    return root


class PolicyInference:
    def __init__(self, checkpoint, device="cuda"):
        self.checkpoint = resolve_checkpoint(checkpoint)
        import torch
        from lerobot.common.control_utils import predict_action
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu or a CUDA-enabled environment.")

        config = PreTrainedConfig.from_pretrained(
            self.checkpoint, local_files_only=True, cli_overrides=[f"--device={device}"],
        )
        if config.type not in {"act", "diffusion", "smolvla"}:
            raise ValueError(f"Unsupported policy type {config.type!r}. Expected act, diffusion, or smolvla.")
        camera_map = CAMERA_MAP if config.type == "smolvla" else {}
        cameras = camera_map.values() if camera_map else CAMERA_MAP.keys()
        expected_inputs = {"observation.state", *cameras}
        if not expected_inputs.issubset(config.input_features or {}):
            raise ValueError("The checkpoint does not have the expected state and two camera features.")
        if tuple(config.input_features["observation.state"].shape) != (6,):
            raise ValueError("The checkpoint must use six robot state values.")
        if not config.output_features or "action" not in config.output_features or tuple(
            config.output_features["action"].shape
        ) != (6,):
            raise ValueError("The checkpoint must predict six robot action values.")

        # The checkpoint already contains the backbone weights.
        if config.type in {"act", "diffusion"}:
            config.pretrained_backbone_weights = None
        policy_class = get_policy_class(config.type)
        self.policy = policy_class.from_pretrained(self.checkpoint, config=config, local_files_only=True)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy.config,
            pretrained_path=self.checkpoint,
            preprocessor_overrides={
                "device_processor": {"device": str(self.device)},
                "rename_observations_processor": {"rename_map": camera_map},
            },
        )
        self.predict_action = predict_action

    def reset(self, seed=42):
        self.torch.manual_seed(seed)
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def select_action(self, observation, images, task_name):
        state = np.asarray(observation["agent_pos"], dtype=np.float32).reshape(-1)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("Expected six finite robot joint values.")
        frame = {"observation.state": state}
        for camera in ("front", "wrist"):
            image = np.asarray(images[camera])
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Expected an RGB uint8 image for {camera}, got {image.shape} {image.dtype}.")
            frame[f"observation.images.{camera}"] = np.ascontiguousarray(image)
        action = self.predict_action(
            frame, self.policy, self.device, self.preprocessor, self.postprocessor,
            use_amp=self.policy.config.use_amp, task=task_name, robot_type="so_follower",
        )
        if tuple(action.shape) not in ((6,), (1, 6)):
            raise ValueError(f"Expected one six-joint action, got {tuple(action.shape)}.")
        result = action.detach().cpu().float().numpy().reshape(6)
        if not np.isfinite(result).all():
            raise ValueError("The policy returned a non-finite action.")
        return result
