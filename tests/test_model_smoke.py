import json
from pathlib import Path

import torch

from lib.common.hand import HandModel
from lib.common.hand_skinning import _so3_exp_map
from lib.models.model_loader import load_pretrained_model
from lib.models.umetrack_model import InputFrameData, InputFrameDesc, InputSkeletonData

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_so3_exp_map_known_rotation() -> None:
    rotations = _so3_exp_map(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, torch.pi / 2]]))

    torch.testing.assert_close(rotations[0], torch.eye(3))
    torch.testing.assert_close(
        rotations[1],
        torch.tensor(
            [
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        atol=1e-5,
        rtol=1e-5,
    )


def test_pretrained_model_cpu_forward_is_finite() -> None:
    model = load_pretrained_model(
        str(REPO_ROOT / "pretrained_models" / "pretrained_weights.torch")
    ).eval()
    with (REPO_ROOT / "dataset" / "generic_hand_model.json").open() as fp:
        hand_dict = json.load(fp)
    hand_model = HandModel(
        **{
            key: torch.tensor(value) if isinstance(value, list) else value
            for key, value in hand_dict.items()
        }
    )

    intrinsics = torch.tensor([[[120.0, 0.0, 47.5], [0.0, 120.0, 47.5], [0.0, 0.0, 1.0]]] * 2)
    frame_data = InputFrameData(
        left_images=torch.rand(2, 96, 96),
        intrinsics=intrinsics,
        extrinsics_xf=torch.eye(4).repeat(2, 1, 1),
    )
    frame_desc = InputFrameDesc(
        sample_range=torch.tensor([[0, 2]]),
        memory_idx=torch.tensor([0]),
        use_memory=torch.tensor([False]),
        hand_idx=torch.tensor([0]),
    )
    skeleton = InputSkeletonData(
        joint_rotation_axes=hand_model.joint_rotation_axes,
        joint_rest_positions=hand_model.joint_rest_positions * 0.001,
    )

    with torch.inference_mode():
        result = model.regress_pose_use_skeleton(frame_data, frame_desc, skeleton)

    assert result.joint_angles.shape == (1, 22)
    assert result.wrist_xfs.shape == (1, 4, 4)
    assert torch.isfinite(result.joint_angles).all()
    assert torch.isfinite(result.wrist_xfs).all()
