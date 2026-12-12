# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SigLIP pieces for Spyre, mirroring ``vllm.model_executor.models.siglip``.

``pad_siglip_heads`` widens the heads of an upstream SigLIP tower to the stick, so models other
than Granite 4 Vision that embed one can reuse it.

``SpyreSiglipEmbeddingModel`` serves ``SiglipModel`` (e.g. ``google/siglip-base-patch16-224``):
its text tower on the encoder backend and its vision tower, patch embedding through attention-
pooling head, on ``SpyreVisionEncoderMixin``. Only the ``"class"`` layout (``CLS`` pooling, the
default) is supported: each image is one token, held in a fixed slot of ``align_up(grid**2, 64)``
patches with its padding at the slot's tail. Unlike CLIP there is no class row; the pooling head's
probe query reads the whole slot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.layers.conv import Conv2dLayer
from vllm.model_executor.models.siglip import (
    SiglipAttention,
    SiglipEmbeddingModel,
    SiglipEncoderLayer,
    SiglipVisionTransformer,
    _get_vision_feature_select_strategy,
)
from vllm.model_executor.models.utils import maybe_prefix

from spyre_inference.custom_ops.head_pad import pad_input_end, pad_output_end
from spyre_inference.custom_ops.layer_norm import SpyreLayerNorm
from spyre_inference.custom_ops.utils import convert
from spyre_inference.models._vision_encoder import (
    MASK_MIN,
    SEGMENT_ITEMS,
    SpyreVisionEncoderMixin,
    VisionBuffer,
)
from spyre_inference.models.clip import (
    _has_mm,
    _pixel_values,
    _vision_layer_norm,
    has_text_tokens,
    merge_text_and_vision,
)
from spyre_inference.multimodal.utils import STICK, align_up, padded_sdpa
from spyre_inference.v1.pool.spyre_pooler import select_rows
from spyre_inference.v1.worker.spyre_shape_bucketer import encoder_dense_row_indices

if TYPE_CHECKING:
    from transformers import SiglipVisionConfig
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.quantization import QuantizationConfig


def pad_siglip_heads(tower: nn.Module) -> None:
    """Pad every SigLIP attention's Q/K/V/O projections from head_dim=72 to 128.

    ``tower`` is upstream's ``SiglipVisionTransformer`` (a ``SiglipVisionModel``'s
    ``vision_model``): anything with ``encoder.layers[*].self_attn`` built from vLLM's linears
    and ``MMEncoderAttention``.

    SigLIP so400m has head_dim=72 (not stick-aligned). Any on-device op that materialises a
    D=72 tensor triggers a restickify whose store index contains a fractional coefficient
    (9*c2/8), which torch-spyre's inductor cannot lower (torch-spyre#1353). Each head block of
    qkv_proj and out_proj is zero-extended to the stick-aligned width (mirroring hf-adapters'
    ``pad_attention_heads_linear``), and ``attn.head_size`` is set to match so
    ``SpyreMMEncoderAttention`` handles the attention natively on-device. It keeps the original
    scale, which ``MMEncoderAttention`` fixed at construction.

    The checkpoint is 72 wide, so this runs after loading. Each weight is pulled to the host
    before the slice-assignments (a strided slice-assign is silently wrong on Spyre) and moved
    back. A no-op for a head_dim that is already stick-aligned, and for a tower padded before.
    """
    for layer in tower.encoder.layers:  # ty: ignore[not-iterable, possibly-missing-attribute]
        attn = layer.self_attn  # ty: ignore[possibly-missing-attribute]
        if getattr(attn, "_spyre_head_dim_padded", False):
            continue
        orig = attn.head_dim
        pad = align_up(orig, STICK)
        if pad == orig:
            continue
        num_heads = attn.num_heads_per_partition

        # The weights are stored as Wᵀ (SpyreTransposedWeightMethod): qkv is [hidden, 3*H*D], so
        # its heads are on dim 1 (3*H of them, Q, K and V back to back); out is [H*D, hidden],
        # so its heads are on dim 0. Padded on the host, in the same layout.
        qkv, out = attn.qkv_proj, attn.out_proj
        qkv_w = cast(torch.Tensor, qkv.weight)
        dev = qkv_w.device
        qkv_pad = (3 * num_heads, orig, pad)
        qkv.weight = nn.Parameter(
            convert(pad_input_end(convert(qkv_w.detach(), device="cpu"), *qkv_pad), device=dev),
            requires_grad=False,
        )
        if qkv.bias is not None:
            qkv_b = cast(torch.Tensor, qkv.bias)
            qkv.bias = nn.Parameter(
                convert(
                    pad_output_end(convert(qkv_b.detach(), device="cpu"), *qkv_pad), device=dev
                ),
                requires_grad=False,
            )
        out_w = cast(torch.Tensor, out.weight)
        out.weight = nn.Parameter(
            convert(
                pad_output_end(convert(out_w.detach(), device="cpu"), num_heads, orig, pad),
                device=dev,
            ),
            requires_grad=False,
        )
        # out_proj bias is [hidden], the output dim, unchanged.
        attn.attn.head_size = pad
        attn._spyre_head_dim_padded = True


class SpyreSiglipAttention(SiglipAttention):
    """Upstream's vision attention with the stick-aligned SDPA under an additive mask.

    Takes the key-padding mask ``vision_embed`` builds once per encoder call, in place of
    upstream's host-masked ``attn``. ``padded_sdpa`` pads the head dim itself, so a head_dim of
    72 (so400m) needs no ``pad_siglip_heads``.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Upstream's host-masked attention: unused by forward, and weightless.
        del self.attn

    def forward(  # ty: ignore[invalid-method-override]
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        batch, patches, _ = x.shape
        qkv, _ = self.qkv_proj(x)
        q, k, v = (
            t.reshape(batch, patches, self.num_heads_per_partition, self.head_dim).transpose(1, 2)
            for t in qkv.chunk(3, dim=-1)
        )
        out = padded_sdpa(q, k, v, mask, scale=self.scale)
        out = out.transpose(1, 2).reshape(batch, patches, -1)
        out, _ = self.out_proj(out)
        return out


class SpyreSiglipEncoderLayer(SiglipEncoderLayer):
    """Upstream's pre-norm block with ``SpyreSiglipAttention``, called as ``(x, mask=...)``.

    Returns the tensor, not upstream's ``(hidden, None)``, so the mixin's default
    ``vision_call_block`` runs it. Vision tower only: the text tower keeps ``SiglipEncoderLayer``.
    """

    def __init__(self, config, quant_config=None, *, prefix: str = "", attn_cls) -> None:
        super().__init__(config, quant_config, prefix=prefix, attn_cls=attn_cls)
        self.self_attn = SpyreSiglipAttention(
            config, quant_config, prefix=f"{prefix}.self_attn", attn_cls=attn_cls
        )

    def forward(  # ty: ignore[invalid-method-override]
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        h = x + self.self_attn(self.layer_norm1(x), mask)
        return h + self.mlp(self.layer_norm2(h))


class SpyreSiglipEmbeddingModel(SpyreVisionEncoderMixin, SiglipEmbeddingModel):
    """SigLIP with its text tower on the encoder backend, its vision tower (patch embedding
    through the attention-pooling head) compiled per token budget, and correct mixed image and
    text steps. ``CLS`` pooling only."""

    vision_max_items_per_call = SEGMENT_ITEMS
    # An image is one token, so upstream's smallest budget would allow one per call.
    vision_items_limited_by_tokens = True

    _slot_key_pad: torch.Tensor

    # --- construction ---

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._spyre_mm_token_mask: torch.Tensor | None = None
        self._spyre_has_text_tokens = True
        # Host row order that moves each lane's last real token to its first row; set per
        # rectangular step by ``spyre_align_token_mask``.
        self._spyre_flip_rows: torch.Tensor | None = None
        # Built here, so the checkpoint loads into it by name: the boundary norm sits outside
        # every compiled graph, where plain LayerNorm crashes on the card (see SpyreLayerNorm).
        norm = self.text_model.final_layer_norm
        self.text_model.final_layer_norm = SpyreLayerNorm(norm.normalized_shape, eps=norm.eps)
        self._init_spyre_vision(prefix, vllm_config.quant_config)

    def _init_spyre_vision(
        self, prefix: str, quant_config: QuantizationConfig | None = None
    ) -> None:
        """Set the mixin's attributes and swap in the Spyre layers. Separate from ``__init__``
        so tests can run it on upstream modules without a full ``VllmConfig``."""
        vision = cast("SiglipVisionConfig", self.config.vision_config)
        pooling_type = self.pooler_config.seq_pooling_type
        assert pooling_type is not None
        if _get_vision_feature_select_strategy(pooling_type) != "class":
            raise NotImplementedError(
                f"SigLIP on Spyre supports CLS pooling only, got {pooling_type}"
            )
        self._patch_size: int = vision.patch_size
        self._image_size = cast(int, vision.image_size)
        grid = self._image_size // self._patch_size
        self._image_rows = grid * grid
        self._slot = align_up(self._image_rows)
        self.patches_per_token = self._slot
        self.out_hidden_size = cast(int, self.text_projection_size)
        self._patch_width = align_up(vision.num_channels * self._patch_size**2)
        self.vision_buffers = {"patches": VisionBuffer(self._patch_width)}
        # Every slot holds the same rows, so one key-padding row masks every image's tail.
        key_pad = torch.zeros(1, 1, 1, self._slot)
        key_pad[..., self._image_rows :] = MASK_MIN
        self.register_buffer("_slot_key_pad", key_pad, persistent=False)

        # With an image limit of 0, upstream leaves a placeholder instead of the tower.
        if not isinstance(self.vision_model, SiglipVisionTransformer):
            return
        if self.vision_model.head is None:
            raise NotImplementedError("SigLIP on Spyre needs the attention-pooling head")
        layers = self.vision_model.encoder.layers
        for i in range(len(layers)):
            layers[i] = SpyreSiglipEncoderLayer(
                vision,
                quant_config,
                prefix=maybe_prefix(prefix, f"vision_model.encoder.layers.{i}"),
                attn_cls=MMEncoderAttention,
            )

    def process_weights_after_loading(self) -> None:
        """Reshape the patch conv, position table and pooling attention for the vision graphs,
        on the host, before the runner moves the model to the card. Once only: a second call
        finds the conv already replaced."""
        if not isinstance(self.vision_model, SiglipVisionTransformer):
            return
        emb = self.vision_model.embeddings
        if not isinstance(emb.patch_embedding, Conv2dLayer):
            return
        conv = emb.patch_embedding
        weight = conv.weight.detach().flatten(1)
        weight_t = F.pad(weight, (0, self._patch_width - weight.shape[1])).t().contiguous()
        # A plain holder, not the conv layer: nothing runs the conv, so the runner must not
        # place a tiled conv copy of the weight on the card as well.
        holder = nn.Module()
        holder.weight = nn.Parameter(weight_t, requires_grad=False)
        holder.bias = nn.Parameter(conv.bias.detach().clone(), requires_grad=False)
        emb.patch_embedding = holder
        # The position table padded to a slot, so it adds to a slot of patches directly.
        table = emb.position_embedding.weight.detach()
        emb.position_embedding.weight = nn.Parameter(
            F.pad(table, (0, 0, 0, self._slot - table.shape[0])), requires_grad=False
        )

        # The pooling attention as plain transposed matmuls. Its query is the probe alone, the
        # same for every image, so its projection is computed once here.
        head = self.vision_model.head
        assert head is not None
        att = head.attention
        dim = att.embed_dim
        w, b = att.in_proj_weight.detach().float(), att.in_proj_bias.detach().float()
        dtype = weight.dtype
        pool = nn.Module()
        pool.num_heads = att.num_heads
        pool.q = nn.Parameter(
            (head.probe.detach().float()[0] @ w[:dim].t() + b[:dim]).to(dtype),
            requires_grad=False,
        )
        for name, rows in (("k", slice(dim, 2 * dim)), ("v", slice(2 * dim, 3 * dim))):
            setattr(pool, f"{name}_w", nn.Parameter(w[rows].t().contiguous().to(dtype), False))
            setattr(pool, f"{name}_b", nn.Parameter(b[rows].clone().to(dtype), False))
        pool.o_w = nn.Parameter(att.out_proj.weight.detach().t().contiguous(), requires_grad=False)
        pool.o_b = nn.Parameter(att.out_proj.bias.detach().clone(), requires_grad=False)
        head.attention = pool

    # --- protocol methods upstream SigLIP does not provide ---

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        return "image"

    def get_max_frames_per_video(self) -> int:
        return 1

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        images = _pixel_values(mm_kwargs)
        return {**mm_kwargs, "pixel_values": [images[i] for i in indices]}

    def get_encoder_cudagraph_budget_range(self, vllm_config: VllmConfig) -> tuple[int, int]:
        # An image is one token: cover a whole step, up to the items one call can hold.
        low = self.vision_patch_multiple // self.patches_per_token
        high = align_up(min(self.max_items_per_step, self.vision_max_items_per_call), low)
        return low, max(high, low)

    # Every image pads as a whole unit at the budget's tail.
    @property
    def vision_pad_groups(self) -> int:
        return 1

    # --- SpyreVisionEncoderMixin hooks ---

    def vision_item_tokens(self, mm_kwargs: dict[str, Any]) -> list[int]:
        return [1] * len(_pixel_values(mm_kwargs))

    def vision_inputs(self, mm_kwargs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Each image's slot: its patches in raster order, each flattened as ``(c, py, px)``
        like the conv weight, then the slot's padding rows."""
        p = self._patch_size
        tail = self._slot - self._image_rows
        flat_patches = []
        for img in _pixel_values(mm_kwargs):
            c, h, w = img.shape
            # Upstream's input schema checked this; the mixin's embed_multimodal bypasses it.
            if (h, w) != (self._image_size, self._image_size):
                raise ValueError(
                    f"expected {self._image_size}x{self._image_size} images, got {h}x{w}"
                )
            hp, wp = h // p, w // p
            patches = convert(img, device="cpu").reshape(c, hp, p, wp, p).permute(1, 3, 0, 2, 4)
            patches = patches.reshape(hp * wp, -1).to(torch.float16)
            flat_patches += [patches, patches.new_zeros(tail, patches.shape[1])]
        flat = torch.cat(flat_patches)
        return {"patches": F.pad(flat, (0, self._patch_width - flat.shape[1]))}

    def vision_embed(self, values: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, Any]]:
        emb = self.vision_model.embeddings
        # [patch width, D] and [D] since process_weights_after_loading.
        patch_weight_t = cast(torch.Tensor, emb.patch_embedding.weight)
        patch_bias = cast(torch.Tensor, emb.patch_embedding.bias)
        patches = values["patches"]
        # A batched matmul, not a 2-D one reshaped: it gives x the layout every block returns,
        # so layer 0 shares the block graph instead of compiling its own.
        if patches.shape[0] > self._slot:
            # [images, slot, D]: each image attends within its own slot, not to the others.
            patches = patches.reshape(-1, self._slot, patches.shape[-1])
        else:
            patches = patches.unsqueeze(0)
        x = torch.matmul(patches, patch_weight_t) + patch_bias + emb.position_embedding.weight
        return x, {"mask": self._slot_key_pad.to(x.dtype)}

    def vision_blocks(self) -> nn.ModuleList:
        return self.vision_model.encoder.layers

    def vision_project(self, x: torch.Tensor, taps: list[torch.Tensor]) -> torch.Tensor:
        """``post_layernorm``, then the attention-pooling head: the probe attends over each
        image's real patches (the slot's tail is masked), then norm, MLP and residual.
        Returns ``[images, D]``."""
        tower = self.vision_model
        if tower.post_layernorm is not None:
            x = _vision_layer_norm(x, tower.post_layernorm)
        head = tower.head
        pool = head.attention
        images, slot, dim = x.shape
        heads = pool.num_heads
        head_dim = dim // heads
        q = pool.q.reshape(1, 1, heads, head_dim).transpose(1, 2)
        k = (torch.matmul(x, pool.k_w) + pool.k_b).reshape(images, slot, heads, head_dim)
        v = (torch.matmul(x, pool.v_w) + pool.v_b).reshape(images, slot, heads, head_dim)
        # Not padded_sdpa: it reads one sequence length for q and k, and q's is 1.
        scores = torch.matmul(q, k.transpose(1, 2).transpose(2, 3)) * head_dim**-0.5
        probs = torch.softmax(scores + self._slot_key_pad.to(x.dtype), dim=-1)
        out = torch.matmul(probs, v.transpose(1, 2)).transpose(1, 2).reshape(images, 1, dim)
        h = torch.matmul(out, pool.o_w) + pool.o_b
        h = h + head.mlp(_vision_layer_norm(h, head.layernorm))
        return h.reshape(images, dim)

    # --- the text tower and the merge ---

    def _flip_sequences_by_position_ids(
        self, features: torch.Tensor, position_ids: torch.Tensor
    ) -> torch.Tensor:
        """Move each sequence's last token to its first row, for ``CLS`` pooling.

        On the encoder grid the rows come from the host-known query lengths, so padding stays
        at each lane's tail. A ragged step has no grid, so the rows come from the position ids,
        as upstream does, but on the host: upstream subtracts two offset slices of the int64
        positions on the card, which torch-spyre cannot lower (``copy_from_d2d`` of a view at a
        non-stick-aligned storage offset). Either way the rows gather through ``select_rows``.
        """
        rows = self._spyre_flip_rows
        if rows is None:
            rows = self._flip_rows_from_positions(convert(position_ids, device="cpu"))
        assert rows.shape[0] == features.shape[0], (rows.shape, features.shape)
        return select_rows(features, rows)

    @staticmethod
    def _flip_rows_from_positions(positions: torch.Tensor) -> torch.Tensor:
        """Each sequence's rows reversed in place; a sequence starts where positions stop rising.

        Host tensors only, built the way upstream does.
        """
        n = positions.shape[0]
        breaks = torch.where(positions[1:] <= positions[:-1])[0] + 1
        starts = torch.cat([torch.zeros(1, dtype=torch.int64), breaks])
        ends = torch.cat([starts[1:], torch.full((1,), n, dtype=torch.int64)])
        seq = torch.arange(starts.shape[0]).repeat_interleave(ends - starts)
        return starts[seq] + ends[seq] - 1 - torch.arange(n)

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        """Records the step's image rows for ``forward``, then the mixin's merge: the image
        rows are on the host, and the input embeddings ``text_projection_size`` wide."""
        mask = None
        if _has_mm(multimodal_embeddings) and is_multimodal is not None:
            # The one host copy per step: the runner's hook and the merge both read it.
            mask = convert(is_multimodal, device="cpu")
        self._spyre_mm_token_mask = mask
        self._spyre_has_text_tokens = has_text_tokens(multimodal_embeddings, mask)
        return super().embed_input_ids(
            input_ids, multimodal_embeddings, is_multimodal=is_multimodal
        )

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kw):
        # Not super().forward(): see the mixed-step note in models/clip.py.
        if intermediate_tensors is not None:
            raise RuntimeError("PP is not supported for this model")
        assert inputs_embeds is not None
        if not self._spyre_has_text_tokens:
            return inputs_embeds
        text_embeds = inputs_embeds
        if text_embeds.shape[1] > self.text_embed_dim:
            text_embeds = text_embeds[:, : self.text_embed_dim]
        text = self.get_text_features(input_ids, positions, text_embeds)
        return merge_text_and_vision(text, inputs_embeds, self._spyre_mm_token_mask)

    def spyre_align_token_mask(self, num_tokens: int, grid) -> None:
        """Called by the encoder runner each step: trim the image-row mask to the real rows
        and lay it out as the grid, and build the grid's flip rows for the text pooling."""
        mask = self._spyre_mm_token_mask
        if mask is not None:
            mask = mask[:num_tokens]
            self._spyre_has_text_tokens = bool((~mask).any())
            if grid is not None:
                extent, width, query_lens = grid
                grid_mask = torch.zeros(width * extent, dtype=torch.bool)
                grid_mask[encoder_dense_row_indices(query_lens, extent)] = mask
                mask = grid_mask
            self._spyre_mm_token_mask = mask
        if grid is None:
            self._spyre_flip_rows = None
            return
        extent, width, query_lens = grid
        rows: list[int] = []
        for lane in range(width):
            base = lane * extent
            length = query_lens[lane] if lane < len(query_lens) else 0
            rows.extend(base + length - 1 - i for i in range(length))
            rows.extend(range(base + length, base + extent))
        self._spyre_flip_rows = torch.tensor(rows, dtype=torch.int64)
