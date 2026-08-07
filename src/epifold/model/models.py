import torch
import torch.nn as nn
from collections import OrderedDict
from einops import rearrange
from .blocks import (
    Conv2dTower,
    Conv1dTower,
    SkipProjection,
    AttentionPool1d,
)
from .cross_attn import CrossAttentionTower
from grelu.model.layers import Activation
import grelu.model.blocks
from .layers import Symmetric2d
from ..utils import N_HG38_CHROM
from typing import Optional, List
import torch.nn.functional as F


class EpiFoldModel(nn.Module):
    """
    EpiFold model

    Args:
        input_seq_len: length of the input sequence, default is 4Mb
        input_channels: number of input channels, default is 4 for ATCG
        chunk_size: size of the chunk
        embedding_dim: size of the embedding for each chunk
        target_crop_size: bins cropped from each decoder-output edge.
        transformer_params: parameters for the transformer, passed to grelu.model.blocks.TransformerTower
        decoder_params: parameters for the decoder, passed to epifold.blocks.Conv2dTower
        encoder_params: may include ``skip_layers`` and ``skip_act_func``.
            Selected encoder block outputs are projected and added to the
            transformer output before pairwise 2D conversion.
        pair_feature_mode: pair representation passed to the 2D decoder.
            ``concat`` preserves the legacy [x_i, x_j] representation;
            ``mean_absdiff`` is symmetric by construction.
        inter_mode: if True, enables inter-chromosomal mode. Use forward_inter(x1, x2)
            for cross-chromosomal predictions. In inter_mode, relative positional
            embeddings are disabled and symmetric2d is not applied.
    """

    def __init__(
        self,
        input_seq_len: int = 4_000_000,  # length of the input sequence, default is 4Mb
        input_channels: int = 4,  # number of input channels, default is 4 for ATCG
        # chunk parameters
        chunk_size: int = 5_000,  # size of the chunk
        overlap_size: int = 0,  # overlap size (bp) on each side of the chunk for encoder context
        embedding_dim: int = 64,  # size of the embedding for each chunk
        target_crop_size: int = 0,
        n_tasks: int = 1,  # number of tasks, default is 1
        diagonal_offset: int = 0,  # offset for the diagonal, used to ignore the first n diagonals.
        use_symmetric2d: bool = True,  # whether to use symmetric2d layer
        pair_feature_mode: str = "concat",
        inter_mode: bool = False,  # whether to use inter-chromosomal mode
        rel_pos_dim: int = 0,  # pairwise relative-distance embedding dim (intra only)
        max_rel_dist: Optional[int] = None,  # defaults to input_seq_len // chunk_size
        num_1d_features: int = 0,  # number of auxiliary 1D targets
        # ---- inter-chrom positional embedding (per-axis) ----
        inter_pos_emb_dim: int = 0,  # 0 disables pairwise pos channels
            # (concatenated to outer product before decoder; raises decoder
            # in_channels by 2 * inter_pos_emb_dim).
        inter_pos_emb_add_dim: int = 0,  # 0 disables. If >0, a separate
            # learned per-axis embedding of this dim is *added* to chunk
            # embeddings before cross-attention (must equal embedding_dim for
            # element-wise add; dim 0 falls back to inter_pos_emb_dim only
            # when used as add). Recommended value: embedding_dim (e.g. 96).
        inter_max_bins: int = 128,  # max chunks per region (>= window/chunk)
        # ---- inter-chrom cross-attention ----
        inter_cross_attn_n_blocks: int = 0,  # 0 disables
        inter_cross_attn_n_heads: int = 8,
        inter_cross_attn_dropout: float = 0.05,
        inter_cross_attn_ff_dropout: float = 0.05,
        # Add elementwise product and absolute-difference channels to the
        # pairwise representation. These provide an explicit locus-pair
        # interaction in addition to the axis-separable concatenation.
        inter_pairwise_interactions: bool = False,
        # ---- inter-chrom chromosome-identity embeddings ----
        # Plan A: chunk-level chr embedding (added to chunk embeddings before
        # cross-attention so the cross-attn knows which chromosome each side
        # comes from). Must equal embedding_dim for element-wise add. 0
        # disables. Recommended: embedding_dim (e.g. 96).
        inter_chr_emb_dim: int = 0,
        # Plan C: pairwise chr-pair bias embedding (symmetric pair-lookup).
        # Concatenated to the pairwise tensor before decoder, so the decoder
        # can learn a per-(chr_a, chr_b) baseline. Symmetric: pair (a, b) and
        # (b, a) share the same embedding. Adds inter_chr_pair_emb_dim
        # channels to the decoder input. 0 disables. Recommended: 32.
        inter_chr_pair_emb_dim: int = 0,
        encoder_params: dict = {
            "n_blocks": 11,
            "stem_kernel_size": 15,
            "stem_channels": 96,
            "channel_init": 64,
            "kernel_size": 5,
            "norm": True,
            "pool_func": "max",
            "pool_size": 2,
            "residual": True,
            "act_func": "gelu",
            "order": "ACNDR",
            "skip_layers": [5, 7, 9],
            "skip_act_func": "gelu",
        },
        transformer_params: dict = {
            "n_blocks": 4,
            "n_heads": 8,
            "n_pos_features": 32,
            "key_len": 64,
            "value_len": 64,
            "pos_dropout": 0.01,
            "attn_dropout": 0.05,
            "ff_dropout": 0.05,
        },
        decoder_params: dict = {
            "n_blocks": 7,
            "stem_channels": 128,
            "stem_kernel_size": 3,
            "channel_init": 64,
            "kernel_size": 3,
            "dilation_mult": 2,
            "dilation_cycle": None,
            "norm": True,
            "residual": True,
            "act_func": "gelu",
            "order": "ACNDR",
        },
    ) -> None:
        super(EpiFoldModel, self).__init__()
        self.input_seq_len = input_seq_len
        self.input_channels = input_channels
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.embedding_dim = embedding_dim
        self.target_crop_size = target_crop_size
        self.n_tasks = n_tasks
        self.diagonal_offset = diagonal_offset
        self.use_symmetric2d = use_symmetric2d
        pair_channel_multipliers = {
            "concat": 2,
            "mean_absdiff": 2,
        }
        if pair_feature_mode not in pair_channel_multipliers:
            raise ValueError(
                "pair_feature_mode must be one of "
                f"{sorted(pair_channel_multipliers)}, "
                f"got {pair_feature_mode!r}."
            )
        self.pair_feature_mode = pair_feature_mode
        self.pair_channel_multiplier = pair_channel_multipliers[pair_feature_mode]
        self.inter_mode = inter_mode

        # Inter-chrom positional + cross-attention configuration
        self.inter_pos_emb_dim = inter_pos_emb_dim if inter_mode else 0
        # Pairwise-add embedding dim: defaults to embedding_dim if user
        # enabled pairwise pos but did not specify add dim, else int 0.
        if inter_mode and inter_pos_emb_add_dim > 0:
            self.inter_pos_emb_add_dim = inter_pos_emb_add_dim
        else:
            self.inter_pos_emb_add_dim = 0
        self.inter_max_bins = inter_max_bins
        self.inter_cross_attn_n_blocks = (
            inter_cross_attn_n_blocks if inter_mode else 0
        )
        self.inter_pairwise_interactions = (
            inter_pairwise_interactions if inter_mode else False
        )
        if self.pair_feature_mode != "concat" and self.inter_pairwise_interactions:
            raise ValueError(
                "inter_pairwise_interactions cannot be combined with "
                f"pair_feature_mode={self.pair_feature_mode!r} because "
                "interaction channels would be duplicated."
            )
        # Chromosome-identity embedding configuration.
        self.inter_chr_emb_dim = inter_chr_emb_dim if inter_mode else 0
        if self.inter_mode and self.inter_chr_emb_dim > 0:
            if self.inter_chr_emb_dim != embedding_dim:
                raise ValueError(
                    f"inter_chr_emb_dim ({self.inter_chr_emb_dim}) must equal "
                    f"embedding_dim ({embedding_dim}) for element-wise add."
                )
        self.inter_chr_pair_emb_dim = (
            inter_chr_pair_emb_dim if inter_mode else 0
        )
        # Symmetric pair-lookup: store N = number of chromosomes and
        # n_pairs = N*(N-1)//2 entries (a < b only). For N=24: 276 pairs.
        if self.inter_mode and self.inter_chr_pair_emb_dim > 0:
            self.n_chrom_pairs = N_HG38_CHROM * (N_HG38_CHROM - 1) // 2

        # Copy dicts to avoid mutating default arguments
        encoder_params = dict(encoder_params)
        transformer_params = dict(transformer_params)
        decoder_params = dict(decoder_params)

        skip_act_func = encoder_params.pop("skip_act_func", "gelu")
        self.skip_connection_enabled = bool(encoder_params.get("skip_layers"))

        # The encoder processes chunks of size chunk_size + 2*overlap_size.
        # The full encoder output (including overlap tokens) is flattened and
        # projected to embedding_dim by the proj layer.
        encoder_chunk_size = chunk_size + 2 * overlap_size

        encoder_params["in_channels"] = input_channels
        encoder_params["input_seq_len"] = encoder_chunk_size
        self.seq_encoder = Conv1dTower(**encoder_params)

        # Project selected encoder features into the transformer output space.
        if self.skip_connection_enabled:
            skip_channels = self.seq_encoder.get_skip_channels()
            self.skip_projections = nn.ModuleList(
                [SkipProjection(ch, embedding_dim) for ch in skip_channels]
            )
            self._skip_act_func = skip_act_func

        # Chunk embedding projection
        self.encoder_out_channels = self.seq_encoder.out_channels
        if self.skip_connection_enabled:
            # Skip-connection mode: attention pooling + linear projection
            self.pool = AttentionPool1d(self.encoder_out_channels)
            if self.encoder_out_channels != embedding_dim:
                self.proj = nn.Linear(self.encoder_out_channels, embedding_dim)
            else:
                self.proj = nn.Identity()
        else:
            # Default (Mar17): flatten encoder output + linear projection
            encoder_output_seq_len = self.seq_encoder.output_seq_len
            encoder_flat_dim = self.encoder_out_channels * encoder_output_seq_len
            self.proj = nn.Linear(encoder_flat_dim, embedding_dim)

        transformer_params["in_channels"] = embedding_dim
        self.transformer_tower = grelu.model.blocks.TransformerTower(
            **transformer_params
        )

        # symmetric 2d layer is applied in forward before and after
        if use_symmetric2d:
            self.symmetric2d = Symmetric2d()
        else:
            self.symmetric2d = nn.Identity()

        # Pairwise relative distance is meaningful only within a chromosome.
        self.rel_pos_dim = rel_pos_dim if not inter_mode else 0
        if self.rel_pos_dim > 0:
            self.max_rel_dist = (
                input_seq_len // chunk_size
                if max_rel_dist is None
                else max_rel_dist
            )
            if self.max_rel_dist <= 0:
                raise ValueError("max_rel_dist must be positive.")
            self.rel_pos_emb = nn.Embedding(self.max_rel_dist, self.rel_pos_dim)
        else:
            self.max_rel_dist = 0
            self.rel_pos_emb = None

        # ---- inter-chrom per-axis positional embeddings ----
        # Two distinct positional embeddings:
        # 1) `pos1_add_emb`/`pos2_add_emb` (dim = inter_pos_emb_add_dim,
        #    usually = embedding_dim): added element-wise to chunk
        #    embeddings before cross-attention. None if add_dim == 0.
        # 2) `pos1_cat_emb`/`pos2_cat_emb` (dim = inter_pos_emb_dim,
        #    usually 32): broadcast-concatenated to the pairwise tensor
        #    before the 2D decoder. None if pos_emb_dim == 0.
        if self.inter_mode and self.inter_pos_emb_add_dim > 0:
            self.pos1_add_emb = nn.Embedding(
                self.inter_max_bins, self.inter_pos_emb_add_dim
            )
            self.pos2_add_emb = nn.Embedding(
                self.inter_max_bins, self.inter_pos_emb_add_dim
            )
        else:
            self.pos1_add_emb = None
            self.pos2_add_emb = None

        if self.inter_mode and self.inter_pos_emb_dim > 0:
            self.pos1_cat_emb = nn.Embedding(
                self.inter_max_bins, self.inter_pos_emb_dim
            )
            self.pos2_cat_emb = nn.Embedding(
                self.inter_max_bins, self.inter_pos_emb_dim
            )
        else:
            self.pos1_cat_emb = None
            self.pos2_cat_emb = None

        # ---- inter-chrom chromosome-identity embeddings (v4) ----
        # Plan A: chunk-level chr embedding (added to chunk embeddings
        # before cross-attention so the cross-attn knows which chromosome
        # each side comes from).
        if self.inter_mode and self.inter_chr_emb_dim > 0:
            self.chr_emb = nn.Embedding(N_HG38_CHROM, self.inter_chr_emb_dim)
        else:
            self.chr_emb = None

        # Plan C: symmetric chr-pair bias (concatenated to the pairwise
        # tensor before decoder). Pair (a, b) and (b, a) share the same
        # embedding via upper-triangular index lookup.
        if self.inter_mode and self.inter_chr_pair_emb_dim > 0:
            self.chr_pair_emb = nn.Embedding(
                self.n_chrom_pairs, self.inter_chr_pair_emb_dim
            )
        else:
            self.chr_pair_emb = None

        # ---- inter-chrom cross-attention tower ----
        if self.inter_mode and self.inter_cross_attn_n_blocks > 0:
            self.cross_attn_tower = CrossAttentionTower(
                n_blocks=self.inter_cross_attn_n_blocks,
                d_model=embedding_dim,
                n_heads=inter_cross_attn_n_heads,
                dropout=inter_cross_attn_dropout,
                ff_dropout=inter_cross_attn_ff_dropout,
            )
        else:
            self.cross_attn_tower = None

        # Fuse projected encoder features with the transformer output.
        if self.skip_connection_enabled:
            self.skip_fusion_norm = nn.LayerNorm(embedding_dim)
            self.skip_fusion_act = Activation(self._skip_act_func)

        # decoder
        # In inter mode with pairwise-cat positional embeddings, the pairwise
        # The decoder receives 2*embedding_dim base pair channels
        # (axis concatenation or mean/absolute difference), optionally another
        # 2*embedding_dim product/difference channels in legacy inter mode,
        # 2*inter_pos_emb_dim positional channels, and an optional
        # inter_chr_pair_emb_dim chromosome-pair bias.
        decoder_in_channels = (
            embedding_dim * self.pair_channel_multiplier + self.rel_pos_dim
        )
        if self.inter_mode and self.inter_pairwise_interactions:
            decoder_in_channels += embedding_dim * 2
        if self.inter_mode and self.inter_pos_emb_dim > 0:
            decoder_in_channels += 2 * self.inter_pos_emb_dim
        if self.inter_mode and self.inter_chr_pair_emb_dim > 0:
            decoder_in_channels += self.inter_chr_pair_emb_dim
        decoder_params["in_channels"] = decoder_in_channels
        if self.skip_connection_enabled:
            # Skip-connection mode uses a separate tower and projection head.
            self.decoder_tower = Conv2dTower(**decoder_params)
            self.decoder_skip_enabled = len(self.decoder_tower.skip_layers) > 0
            if self.decoder_skip_enabled:
                skip_2d_channels = self.decoder_tower.get_skip_channels()
                head_in = self.decoder_tower.out_channels + sum(skip_2d_channels)
            else:
                head_in = self.decoder_tower.out_channels
            head_mid = head_in // 2
            self.decoder_head = nn.Sequential(
                nn.Conv2d(head_in, head_mid, kernel_size=1),
                nn.BatchNorm2d(head_mid),
                Activation("gelu"),
                nn.Conv2d(head_mid, n_tasks, kernel_size=1),
            )
        else:
            decoder_tower = Conv2dTower(**decoder_params)
            # Preserve legacy module names for checkpoint compatibility.
            self.decoder = nn.Sequential(
                OrderedDict(
                    [
                        ("tower", decoder_tower),
                        (
                            "head",
                            nn.Conv2d(
                                decoder_tower.out_channels,
                                n_tasks,
                                kernel_size=1,
                            ),
                        ),
                    ]
                )
            )

    def _apply_decoder(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the 2D decoder while preserving optional decoder skips."""
        if self.skip_connection_enabled:
            if self.decoder_skip_enabled:
                x, decoder_skips = self.decoder_tower(x)
                x = torch.cat([x] + decoder_skips, dim=1)
            else:
                x = self.decoder_tower(x)
            return self.decoder_head(x)
        return self.decoder(x)

    def _build_pair_features(
        self, x_i: torch.Tensor, x_j: torch.Tensor
    ) -> list[torch.Tensor]:
        """Build the shared intra/inter representation for a pair of loci."""
        if self.pair_feature_mode == "mean_absdiff":
            return [(x_i + x_j) * 0.5, torch.abs(x_i - x_j)]
        return [x_i, x_j]

    def forward(self, x) -> torch.Tensor:
        batch_size, _, length = x.shape  # (B, C, L)
        if length % self.chunk_size != 0:
            raise ValueError(
                f"Input length {length} is not divisible by chunk size {self.chunk_size}"
            )

        n_chunks = length // self.chunk_size

        # 1. split input sequence into chunks (with optional overlap)
        if self.overlap_size > 0:
            # Pad both ends with reflect padding to provide overlap context
            x = F.pad(x, (self.overlap_size, self.overlap_size), mode="reflect")
            # Use unfold to extract overlapping windows
            # window size = chunk_size + 2 * overlap_size, stride = chunk_size
            window_size = self.chunk_size + 2 * self.overlap_size
            # x: (B, C, L+2*overlap) -> unfold -> (B, C, n_chunks, window_size)
            x = x.unfold(dimension=2, size=window_size, step=self.chunk_size)
            # -> (B*n_chunks, C, window_size)
            x = rearrange(x, "b c n w -> (b n) c w")
        else:
            x = rearrange(
                x,
                "batch_size channels (n_chunk chunk_size) -> (batch_size n_chunk) channels chunk_size",
                chunk_size=self.chunk_size,
            )

        # 2. encode sequence chunks and optionally collect skip features.
        if self.skip_connection_enabled:
            x, skip_features = self.seq_encoder(x)
        else:
            x = self.seq_encoder(x)

        # 3. pool/flatten + project to embedding dim
        if self.skip_connection_enabled:
            x = self.pool(x)  # (B*n_chunks, out_channels)
        else:
            x = x.flatten(1)  # (B*n_chunks, out_channels * seq_len)
        x = x.view(batch_size, n_chunks, -1)  # (B, n_chunks, D)
        x = self.proj(x)  # (B, n_chunks, embedding_dim)

        # 4. transformer tower
        x = rearrange(
            x, "batch_size n_chunk embedding_dim -> batch_size embedding_dim n_chunk"
        )
        x = self.transformer_tower(x)  # (B, embedding_dim, n_chunk)

        # 4.5 Add projected encoder skip features to the transformer output.
        if self.skip_connection_enabled:
            for proj, skip_feat in zip(self.skip_projections, skip_features):
                x = x + proj(skip_feat, batch_size, n_chunks)
            # LayerNorm over embedding dim (permute to n_chunk last for LN)
            x = x.permute(0, 2, 1)  # (B, n_chunk, embedding_dim)
            x = self.skip_fusion_norm(x)
            x = x.permute(0, 2, 1)  # (B, embedding_dim, n_chunk)
            x = self.skip_fusion_act(x)

        # 5. generate feature pair embeddings, Optimized for GPU
        # Input: (batch, channels, length)
        B, C, L = x.shape
        # Create x_i (broadcast along rows): (batch, channels, length, 1) -> (batch, channels, length, length)
        x_i = x.reshape(B, C, L, 1).expand(B, C, L, L)
        # Create x_j (broadcast along columns): (batch, channels, 1, length) -> (batch, channels, length, length)
        x_j = x.reshape(B, C, 1, L).expand(B, C, L, L)

        pairwise_features = self._build_pair_features(x_i, x_j)
        if self.rel_pos_emb is not None:
            pos = torch.arange(L, device=x.device)
            rel_dist = torch.abs(pos.unsqueeze(0) - pos.unsqueeze(1))
            rel_dist = torch.clamp(rel_dist, max=self.max_rel_dist - 1)
            rel_pos_features = self.rel_pos_emb(rel_dist)
            rel_pos_features = rel_pos_features.permute(2, 0, 1).unsqueeze(0)
            pairwise_features.append(rel_pos_features.expand(B, -1, -1, -1))
        x = torch.cat(pairwise_features, dim=1)

        # 6. Optional Symmetric2d -> decoder -> optional Symmetric2d
        x = self.symmetric2d(x)
        x = self._apply_decoder(x)
        x = self.symmetric2d(x)

        # crop output
        if self.target_crop_size > 0:
            x = x[
                :,
                :,
                self.target_crop_size : -self.target_crop_size,
                self.target_crop_size : -self.target_crop_size,
            ]

        return x

    def _encode_to_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to chunk embeddings (shared by intra/inter modes).

        Args:
            x: (B, C, L) input tensor
        Returns:
            (B, n_chunks, embedding_dim) chunk embeddings
        """
        batch_size, _, length = x.shape
        if length % self.chunk_size != 0:
            raise ValueError(
                f"Input length {length} is not divisible by chunk size {self.chunk_size}"
            )

        n_chunks = length // self.chunk_size

        # Split into chunks (with optional overlap)
        if self.overlap_size > 0:
            x = F.pad(x, (self.overlap_size, self.overlap_size), mode="reflect")
            window_size = self.chunk_size + 2 * self.overlap_size
            x = x.unfold(dimension=2, size=window_size, step=self.chunk_size)
            x = rearrange(x, "b c n w -> (b n) c w")
        else:
            x = rearrange(
                x,
                "batch_size channels (n_chunk chunk_size) -> (batch_size n_chunk) channels chunk_size",
                chunk_size=self.chunk_size,
            )

        # Encode
        if self.skip_connection_enabled:
            x, skip_features = self.seq_encoder(x)
        else:
            x = self.seq_encoder(x)

        # Pool/flatten + project
        if self.skip_connection_enabled:
            x = self.pool(x)
        else:
            x = x.flatten(1)
        x = x.view(batch_size, n_chunks, -1)
        x = self.proj(x)  # (B, n_chunks, embedding_dim)

        # Transformer tower
        x = rearrange(
            x, "batch_size n_chunk embedding_dim -> batch_size embedding_dim n_chunk"
        )
        x = self.transformer_tower(x)

        # Encoder skip fusion
        if self.skip_connection_enabled:
            for proj, skip_feat in zip(self.skip_projections, skip_features):
                x = x + proj(skip_feat, batch_size, n_chunks)
            x = x.permute(0, 2, 1)
            x = self.skip_fusion_norm(x)
            x = x.permute(0, 2, 1)
            x = self.skip_fusion_act(x)

        # Rearrange back to (B, n_chunks, embedding_dim)
        x = x.permute(0, 2, 1)  # (B, n_chunks, embedding_dim)
        return x

    def _decode_pairwise(self, x: torch.Tensor) -> torch.Tensor:
        """Decode pairwise features to contact matrix.

        Args:
            x: (B, 2D, n1, n2) pairwise features
        Returns:
            (B, T, n1, n2) predicted contact matrix
        """
        # Skip symmetric2d for inter mode (matrix is not symmetric)
        if not self.inter_mode:
            x = self.symmetric2d(x)
        x = self._apply_decoder(x)
        if not self.inter_mode:
            x = self.symmetric2d(x)

        if self.target_crop_size > 0:
            x = x[
                :,
                :,
                self.target_crop_size : -self.target_crop_size,
                self.target_crop_size : -self.target_crop_size,
            ]

        return x

    def forward_inter(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        chr1_idx: Optional[torch.Tensor] = None,
        chr2_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Inter-chromosomal forward pass.

        Args:
            x1: (B, C, L) — region 1 input
            x2: (B, C, L) — region 2 input
            chr1_idx: (B,) LongTensor of chromosome indices for region 1
                (required when self.chr_emb or self.chr_pair_emb is not None).
            chr2_idx: (B,) LongTensor of chromosome indices for region 2
                (required when self.chr_emb or self.chr_pair_emb is not None).
        Returns:
            (B, T, n1, n2) — predicted inter-chromosomal contact matrix
        """
        # Encode both regions to chunk embeddings
        emb1 = self._encode_to_embeddings(x1)  # (B, n1, D)
        emb2 = self._encode_to_embeddings(x2)  # (B, n2, D)

        B, n1, D = emb1.shape
        _, n2, _ = emb2.shape

        # Plan A: chunk-level chromosome identity embedding (added before
        # cross-attention so the cross-attn knows each side's chromosome).
        if self.chr_emb is not None:
            if chr1_idx is None or chr2_idx is None:
                raise ValueError(
                    "chr1_idx and chr2_idx are required when inter_chr_emb_dim > 0"
                )
            # chr_emb(chr_idx) -> (B, D); add to every chunk of that region.
            emb1 = emb1 + self.chr_emb(chr1_idx).unsqueeze(1)
            emb2 = emb2 + self.chr_emb(chr2_idx).unsqueeze(1)

        # Add per-axis chunk-level positional embeddings (gives the
        # cross-attention explicit positional context).
        if self.pos1_add_emb is not None:
            device = emb1.device
            pos1 = self.pos1_add_emb(torch.arange(n1, device=device))
            pos2 = self.pos2_add_emb(torch.arange(n2, device=device))
            emb1 = emb1 + pos1.unsqueeze(0)  # broadcast over batch
            emb2 = emb2 + pos2.unsqueeze(0)

        # Cross-chromosome attention (bidirectional, symmetric).
        if self.cross_attn_tower is not None:
            emb1, emb2 = self.cross_attn_tower(emb1, emb2)

        # Cross-embedding: outer concatenation
        x_i = emb1.permute(0, 2, 1).unsqueeze(3).expand(B, D, n1, n2)
        x_j = emb2.permute(0, 2, 1).unsqueeze(2).expand(B, D, n1, n2)
        feats = self._build_pair_features(x_i, x_j)
        if self.inter_pairwise_interactions:
            feats.extend([x_i * x_j, torch.abs(x_i - x_j)])

        # Add per-axis pairwise positional embeddings by broadcast-concat.
        if self.pos1_cat_emb is not None:
            device = emb1.device
            P = self.inter_pos_emb_dim
            pos1 = self.pos1_cat_emb(torch.arange(n1, device=device))
            pos2 = self.pos2_cat_emb(torch.arange(n2, device=device))
            p1 = pos1.permute(1, 0).unsqueeze(0).unsqueeze(-1).expand(B, P, n1, n2)
            p2 = pos2.permute(1, 0).unsqueeze(0).unsqueeze(2).expand(B, P, n1, n2)
            feats.append(p1)
            feats.append(p2)

        # Plan C: symmetric chr-pair bias (broadcast over the whole n1 x n2
        # matrix; pair (a, b) and (b, a) share the same embedding).
        if self.chr_pair_emb is not None:
            if chr1_idx is None or chr2_idx is None:
                raise ValueError(
                    "chr1_idx and chr2_idx are required when "
                    "inter_chr_pair_emb_dim > 0"
                )
            Pc = self.inter_chr_pair_emb_dim
            a = torch.minimum(chr1_idx, chr2_idx)
            b = torch.maximum(chr1_idx, chr2_idx)
            # Upper-triangular index for (a, b) with a < b:
            #   idx = a * (2*N - a - 1) // 2 + (b - a - 1)
            # N = N_HG38_CHROM
            pair_idx = a * (2 * N_HG38_CHROM - a - 1) // 2 + (b - a - 1)
            chr_pair_feat = self.chr_pair_emb(pair_idx)  # (B, Pc)
            # Broadcast to (B, Pc, n1, n2)
            chr_pair_feat = chr_pair_feat.permute(1, 0).unsqueeze(-1).unsqueeze(-1)
            chr_pair_feat = chr_pair_feat.expand(Pc, B, n1, n2).permute(1, 0, 2, 3)
            feats.append(chr_pair_feat)

        x = torch.cat(feats, dim=1)  # (B, 2D + 2P + Pc, n1, n2)

        # Decode (no symmetric2d for inter-chromosomal)
        x = self._decode_pairwise(x)

        return x
