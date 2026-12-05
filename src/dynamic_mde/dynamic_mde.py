import json
import types
import numpy
import PIL.Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import namedtuple
from pathlib import Path
from typing import Dict, Tuple, Union
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as safetensors_load
from torchvision.transforms import functional as TF

from moge.model.v2 import MoGeModel


ImageLike = Union[torch.Tensor, numpy.ndarray, PIL.Image.Image]
PlanarDrop = namedtuple("PlanarDrop", "idx source weight")


class TokenClassifier(nn.Module):
    def __init__(self, dim: int = 1024, hidden: int = 256, num_classes: int = 2) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, num_classes))

    def forward(self, x: torch.Tensor, grid=None) -> torch.Tensor:
        return self.mlp(x)


def diagonal_pattern(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    i = torch.arange(rows, device=device).unsqueeze(1)
    j = torch.arange(cols, device=device).unsqueeze(0)
    return ((i + j) % 2) != 0


def reduction_mask_checker(planar_mask: torch.Tensor, rows: int, cols: int, device: torch.device) -> torch.Tensor:
    return torch.logical_and(planar_mask, diagonal_pattern(rows, cols, device).reshape(-1))


def neighbors_planar_checker(drop_mask: torch.Tensor, merged: torch.Tensor, rows: int, cols: int) \
      -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    grid_drop = drop_mask.reshape(rows, cols)
    grid_merged = merged.reshape(rows, cols)
    index = torch.arange(rows * cols, device=drop_mask.device).reshape(1, 1, rows, cols)
    alive = (~grid_drop).float().reshape(1, 1, rows, cols)
    nonsky = (~grid_drop & ~grid_merged).float().reshape(1, 1, rows, cols)

    padded_index = F.pad(index, (1, 1, 1, 1), value=0)[0, 0]
    padded_alive = F.pad(alive, (1, 1, 1, 1), value=0.0)[0, 0]
    padded_nonsky = F.pad(nonsky, (1, 1, 1, 1), value=0.0)[0, 0]

    sources, alive_weight, nonsky_weight = [], [], []
    for r, c in ((0, 1), (2, 1), (1, 0), (1, 2)):
        sources.append(padded_index[r:r + rows, c:c + cols])
        alive_weight.append(padded_alive[r:r + rows, c:c + cols])
        nonsky_weight.append(padded_nonsky[r:r + rows, c:c + cols])

    drop_idx = drop_mask.nonzero(as_tuple=True)[0]
    source = torch.stack(sources, dim=-1).reshape(-1, 4)[drop_idx]
    alive_weight = torch.stack(alive_weight, dim=-1).reshape(-1, 4)[drop_idx]
    nonsky_weight = torch.stack(nonsky_weight, dim=-1).reshape(-1, 4)[drop_idx]

    weight = torch.where(nonsky_weight.sum(-1, keepdim=True) > 0, nonsky_weight, alive_weight)
    total = weight.sum(-1, keepdim=True)
    return drop_idx, source, weight / total


def token_binary_reduction_fn(classifier: nn.Module, injection_point: int):
    def _reduced(self, x, n=1):
        rows = x.shape[-2] // self.patch_size
        cols = x.shape[-1] // self.patch_size
        x = self.prepare_tokens_with_masks(x)
        patch_count = x.shape[1] - 1

        keep_idcs = planar_drop = None
        output = []
        block_count = len(self.blocks)
        output_block_idcs = range(block_count - n, block_count) if isinstance(n, int) else n
        for i, blk in enumerate(self.blocks):
            if i == injection_point:
                cls_prediction = classifier(x[:, 1:], (rows, cols))[0, ..., 0].to(x.device)

                planar_mask = cls_prediction > 0
                keep_mask = cls_prediction <= 0
                drop_mask = reduction_mask_checker(planar_mask, rows, cols, x.device)

                if drop_mask.any():
                    keep_idcs = (~drop_mask).nonzero(as_tuple=True)[0]
                    planar_drop = PlanarDrop(*neighbors_planar_checker(drop_mask, keep_mask, rows, cols))
                    x = torch.cat([x[:, :1], x[:, 1:][:, keep_idcs]], dim=1)

            x = blk(x)
            if i in output_block_idcs:
                if keep_idcs is None:
                    output.append(x)
                    continue

                full = torch.empty(1, patch_count, x.shape[-1], device=x.device, dtype=x.dtype)
                full[:, keep_idcs] = x[:, 1:1 + keep_idcs.numel()]
                if planar_drop is not None:
                    weight = planar_drop.weight.to(full.dtype).unsqueeze(-1)
                    full[:, planar_drop.idx] = (full[:, planar_drop.source] * weight).sum(dim=2)
                output.append(torch.cat([x[:, :1], full], dim=1))

        return output

    return _reduced


def load_classifier(repo: str, weight_file: str, config_file: str, device: torch.device) -> Tuple[nn.Module, dict]:
    weight_path = hf_hub_download(repo_id=repo, filename=weight_file)
    config_path = hf_hub_download(repo_id=repo, filename=config_file)
    config = json.loads(Path(config_path).read_text())
    head = TokenClassifier(**config["classifier"])
    head.load_state_dict(safetensors_load(weight_path))
    return head.to(device).eval(), config


def input_to_tensor(image: ImageLike) -> torch.Tensor:
    if isinstance(image, torch.Tensor):
        return image.float()
    if isinstance(image, PIL.Image.Image):
        return TF.pil_to_tensor(image).float() / 255.0
    tensor = torch.from_numpy(numpy.asarray(image)).permute(2, 0, 1).contiguous()
    return tensor.float() / 255.0 if tensor.dtype == torch.uint8 else tensor.float()


class DynamicMDE:
    def __init__(self, backbone: MoGeModel, classifier: TokenClassifier, inject_point: int) -> None:
        self._backbone = backbone
        self._classifier = classifier
        self._inject_point = inject_point
        bb = backbone.encoder.backbone
        bb._get_intermediate_layers_not_chunked = \
            types.MethodType(token_binary_reduction_fn(classifier, inject_point), bb)

    @classmethod
    def from_pretrained(cls, classifier_repo: str = "dtu-pcas/dynamic-mde", device: Union[str, torch.device, None] = None) -> "DynamicMDE":
        dev = torch.device(device) if device is not None else \
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        head, config = load_classifier(classifier_repo, "bincls-moge2-vitl-mlp-ip6.safetensors", "bincls-moge2-vitl-mlp-ip6.json", dev)
        backbone = MoGeModel.from_pretrained(config["backbone"]).to(dev).eval()
        return cls(backbone=backbone, classifier=head, inject_point=int(config["inject_point"]))

    def __call__(self, image: ImageLike) -> Dict[str, torch.Tensor]:
        tensor = input_to_tensor(image).to(self._backbone.device)
        return self._backbone.infer(tensor)
