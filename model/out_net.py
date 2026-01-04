import torch
import torch.nn as nn
import torch.nn.functional as F

class MeshOffsetNetLite(nn.Module):
    def __init__(self, pose_dim=72, feat_dim=64,max_offset=0.003):
        super().__init__()
        self.max_offset = max_offset
        self.vert_encoder = nn.Sequential(
            nn.Linear(6, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU()
        )

        self.pose_encoder = nn.Sequential(
            nn.Linear(pose_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU()
        )

        self.mixer = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, 1)
        )

        # 初始化输出层为零，初始输出为0偏移
        nn.init.zeros_(self.mixer[-1].weight)
        nn.init.zeros_(self.mixer[-1].bias)

    def forward(self, verts, normals, pose):
        """
        verts: (B, N, 3)
        normals: (B, N, 3)
        pose: (B, 72)
        """
        B, N, _ = verts.shape
        x = torch.cat([verts, normals], dim=-1)  # (B, N, 6)
        v_feat = self.vert_encoder(x)            # (B, N, feat_dim)
        p_feat = self.pose_encoder(pose)         # (B, feat_dim)
        p_feat = p_feat.unsqueeze(1).expand(-1, N, -1)  # (B, N, feat_dim)

        fused = v_feat + p_feat                   # 融合局部和全局条件
        offsets = self.mixer(fused).squeeze(-1)   # (B, N)
        ##############

        # # # 计算每个 batch 中的最大绝对偏移
        # max_raw = offsets.abs().view(B, -1).max(dim=1)[0]  # (B,)
        # # 计算缩放因子，不超过 1
        # scale = (self.max_offset / (max_raw + 1e-6)).clamp(max=1.0)  # (B,)
        # scale = scale.view(B, 1)  # 方便广播到 N 维
        # # 统一缩放所有偏移
        # offsets = offsets * scale  # (B, N)
        return offsets
