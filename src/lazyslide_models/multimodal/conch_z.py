import torch
import torch.nn.functional as F

from lazyslide_models._model_registry import register
from lazyslide_models._utils import hf_access
from lazyslide_models.base import DenseTokens, ImageTextModel, ModelTask

_HF_HUB_ID = "MahmoodLab/CONCH-Z"


@register(
    key="conch-z",
    is_gated=True,
    task=ModelTask.multimodal,
    license="CC-BY-NC-ND-4.0",
    description=(
        "CONCH v1.5 vision encoder paired with a LIMIT-trained pathology text "
        "encoder for zero-shot classification"
    ),
    commercial=False,
    hf_url="https://huggingface.co/MahmoodLab/CONCH-Z",
    github_url="https://github.com/mahmoodlab/LIMIT",
    paper_url="https://arxiv.org/abs/2610.17233",
    bib_key="Shao2026-conchz",
    param_size="417.6M",
    encode_dim=768,
)
class CONCHZ(ImageTextModel):
    """CONCH-Z vision-language model for histopathology.

    Pairs the frozen CONCH v1.5 vision encoder (ViT-L/16 + attentional pooler)
    and its contrastive image projection with a 12-layer CoCa text encoder
    trained via LIMIT on clinical pathology reports, sharing a 768-d embedding
    space.
    """

    def __init__(self, model_path=None, token=None):
        from transformers import AutoModel, PreTrainedTokenizerFast

        repo = model_path or _HF_HUB_ID
        with hf_access(repo):
            self.model = AutoModel.from_pretrained(
                repo,
                token=token,
                trust_remote_code=True,
            ).eval()
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                repo,
                token=token,
            )
        self.context_length = self.model.config.context_length
        patch_embed = self.model.visual.trunk.patch_embed
        self.patch_size: tuple[int, int] = patch_embed.patch_size
        self.grid_size: tuple[int, int] = patch_embed.grid_size

    def get_transform(self):
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.v2 import (
            CenterCrop,
            Compose,
            Normalize,
            Resize,
            ToDtype,
            ToImage,
        )

        # vision_tower.py build_eval_transform(448): Resize(448, BILINEAR), CenterCrop(448), ImageNet stats
        return Compose(
            [
                ToImage(),
                Resize(448, interpolation=InterpolationMode.BILINEAR, antialias=True),
                CenterCrop(448),
                ToDtype(dtype=torch.float32, scale=True),
                Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    @torch.inference_mode()
    def encode_image_dense(self, image):
        if image.dim() == 3:
            image = image.unsqueeze(0)
        param = next(self.model.parameters())
        image = image.to(device=param.device, dtype=param.dtype)
        # visual.trunk is a timm VisionTransformer — forward_features returns [B, 1+N, D]
        trunk = self.model.visual.trunk
        out = trunk.forward_features(image)
        return DenseTokens(
            cls_token=out[:, 0],
            patch_tokens=out[:, trunk.num_prefix_tokens :],
        )

    @torch.inference_mode()
    def encode_image(self, image):
        if image.dim() == 3:
            image = image.unsqueeze(0)
        param = next(self.model.parameters())
        image = image.to(device=param.device, dtype=param.dtype)
        return self.model.encode_image(image, normalize=False)

    @torch.inference_mode()
    def project_image_features(self, features, normalize: bool = False):
        """Map precomputed CONCH v1.5 features ``(..., 768)`` into the shared space.

        Defaults to ``normalize=False`` to match ``encode_image`` in
        ``lazyslide-models`` (unlike upstream ``ConchZ.project_image_features``,
        which defaults to ``normalize=True``).
        """
        return self.model.project_image_features(features, normalize=normalize)

    def tokenize(self, text, *args, **kwargs):
        if isinstance(text, str):
            text = [text]
        tokens = self.tokenizer(
            text,
            max_length=self.context_length - 1,
            add_special_tokens=True,
            return_token_type_ids=False,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return F.pad(tokens["input_ids"], (0, 1), value=self.tokenizer.pad_token_id)

    @torch.inference_mode()
    def encode_text(self, text):
        input_ids = self.tokenize(text)
        device = next(self.model.parameters()).device
        return self.model.encode_text(input_ids.to(device), normalize=True)
