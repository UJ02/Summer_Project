import torch
import torch.nn as nn
import timm
import math


def get_sinusoidal_timestep_embedding(timesteps, embedding_dim):
    """
    Creates a sinusoidal timestep embedding.
    timesteps: [B] long tensor of integer diffusion timesteps
    """
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size)
        )

        # Adaptive Layer Norm conditioning
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
        # Zero-init the adaLN output so each block starts as an identity-ish
        # function and gradients can flow cleanly into the condition pathway
        # instead of the residual stream being dominated by random init noise.
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)

        # Attention with AdaLN
        x_norm1 = self.norm1(x) * (1 + scale_msa.unsqueeze(1)) + shift_msa.unsqueeze(1)
        attn_out, _ = self.attn(x_norm1, x_norm1, x_norm1)
        x = x + gate_msa.unsqueeze(1) * attn_out

        # MLP with AdaLN
        x_norm2 = self.norm2(x) * (1 + scale_mlp.unsqueeze(1)) + shift_mlp.unsqueeze(1)
        mlp_out = self.mlp(x_norm2)
        x = x + gate_mlp.unsqueeze(1) * mlp_out

        return x


class TwoStreamDiT(nn.Module):
    def __init__(self, action_dim=8, seq_length=16, hidden_size=256, depth=4, num_heads=8,
                 freeze_backbones=True):
        super().__init__()
        self.action_dim = action_dim
        self.seq_length = seq_length
        self.hidden_size = hidden_size

        # ------------------------------------------------------------------
        # Stream 1: Spatial ViT
        # ------------------------------------------------------------------
        print("Initializing Pre-trained Spatial ViT (Stream 1)...")
        self.spatial_stream = timm.create_model('vit_tiny_patch16_224', pretrained=True, num_classes=0)
        self.spatial_proj = nn.Linear(192, hidden_size)  # vit_tiny has dim 192

        # ------------------------------------------------------------------
        # Stream 2: Temporal VideoMAE
        # ------------------------------------------------------------------
        import transformers
        print("Initializing Pre-trained VideoMAE (Stream 2)...")
        self.temporal_stream = transformers.VideoMAEModel.from_pretrained('MCG-NJU/videomae-base')
        self.temporal_proj = nn.Linear(768, hidden_size)  # videomae-base hidden dim is 768

        # ------------------------------------------------------------------
        # FREEZE BACKBONES
        #
        # With only a few hundred training samples, finetuning an 86M+ param
        # VideoMAE and a 5.7M param ViT end-to-end will overfit/destroy the
        # pretrained features long before the tiny DiT head learns anything
        # useful. Freezing keeps the visual representations generic and
        # meaningful; only the projections + DiT blocks are trained.
        #
        # Set freeze_backbones=False later once you have a lot more data.
        # ------------------------------------------------------------------
        self.freeze_backbones = freeze_backbones
        if freeze_backbones:
            print("Freezing ViT and VideoMAE backbones (only projections + DiT blocks train).")
            for param in self.spatial_stream.parameters():
                param.requires_grad = False
            for param in self.temporal_stream.parameters():
                param.requires_grad = False
            self.spatial_stream.eval()
            self.temporal_stream.eval()
        else:
            # Gradient checkpointing only makes sense if VideoMAE is actually
            # being trained; keep it available behind the flag.
            self.temporal_stream.gradient_checkpointing_enable()

        # Learned weights to combine the three condition signals instead of
        # naive addition. This lets the model learn how much weight to give
        # vision vs. timestep instead of timestep dominating by default.
        self.cond_combine = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )

        # Time embedding for the diffusion timesteps
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )

        # Action projection into DiT
        self.action_proj = nn.Linear(action_dim, hidden_size)

        # DiT Blocks
        print(f"Initializing Diffusion Transformer (DiT) with {depth} blocks...")
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads) for _ in range(depth)
        ])

        # Final layer to predict the noise
        self.final_norm = nn.LayerNorm(hidden_size)
        self.final_proj = nn.Linear(hidden_size, action_dim)
        # Zero-init final projection: at init, predicted noise = 0, which is
        # a stable starting point for diffusion training.
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

        # Sinusoidal embedding dim must match hidden_size for time_mlp input
        self._t_emb_dim = hidden_size

    def encode_vision(self, image, video):
        """
        Runs the (possibly frozen) vision backbones. Split out as its own
        method so you can call it once and cache results if needed.
        """
        B = image.shape[0]

        # Resize image to 224x224 for ViT
        image_resized = torch.nn.functional.interpolate(
            image, size=(224, 224), mode='bilinear', align_corners=False
        )

        backbone_ctx = torch.no_grad() if self.freeze_backbones else torch.enable_grad()
        with backbone_ctx:
            spatial_features = self.spatial_stream(image_resized)  # [B, 192]

            T = video.shape[1]
            video_flat = video.reshape(B * T, 3, video.shape[3], video.shape[4])
            video_resized = torch.nn.functional.interpolate(
                video_flat, size=(224, 224), mode='bilinear', align_corners=False
            )
            video_resized = video_resized.view(B, T, 3, 224, 224)

            temporal_outputs = self.temporal_stream(pixel_values=video_resized)
            # Mean across patch/frame tokens -> single global temporal vector.
            temporal_features = temporal_outputs.last_hidden_state.mean(dim=1)  # [B, 768]

        # Projections are always trainable, even if the backbone is frozen,
        # so detach to be explicit that no gradient should leak into frozen
        # backbones (no-op if freeze_backbones, harmless otherwise).
        if self.freeze_backbones:
            spatial_features = spatial_features.detach()
            temporal_features = temporal_features.detach()

        c_spatial = self.spatial_proj(spatial_features)    # [B, hidden_size]
        c_temporal = self.temporal_proj(temporal_features)  # [B, hidden_size]
        return c_spatial, c_temporal

    def forward(self, image, video, noisy_actions, timesteps):
        """
        image: [B, C, H, W]
        video: [B, T, C, H_v, W_v]
        noisy_actions: [B, seq_length, action_dim]
        timesteps: [B] (long)
        """
        c_spatial, c_temporal = self.encode_vision(image, video)

        # Time embeddings
        t_emb = get_sinusoidal_timestep_embedding(timesteps, self._t_emb_dim)
        c_time = self.time_mlp(t_emb)  # [B, hidden_size]

        # Learned combination instead of naive sum, so the network can't
        # trivially let timestep dominate the conditioning signal.
        c = self.cond_combine(torch.cat([c_spatial, c_temporal, c_time], dim=1))  # [B, hidden_size]

        # Process noisy actions
        x = self.action_proj(noisy_actions)  # [B, seq_length, hidden_size]

        # Apply DiT Blocks
        for block in self.blocks:
            x = block(x, c)

        # Final Prediction
        x = self.final_norm(x)
        noise_pred = self.final_proj(x)  # [B, seq_length, action_dim]

        return noise_pred


if __name__ == "__main__":
    print("Testing Two-Stream DiT Architecture...")
    model = TwoStreamDiT(action_dim=8, seq_length=16)
    dummy_img = torch.randn(2, 3, 360, 640)
    dummy_video = torch.randn(2, 16, 3, 360, 640)
    dummy_actions = torch.randn(2, 16, 8)
    dummy_t = torch.randint(0, 100, (2,))

    out = model(dummy_img, dummy_video, dummy_actions, dummy_t)
    print("Forward Pass Successful!")
    print(f"Output Shape: {out.shape} (Should be [2, 16, 8])")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"Trainable params: {trainable:,} | Frozen params: {frozen:,}")