'''
TransMorph model

Swin-Transformer code retrieved from:
https://github.com/SwinTransformer/Swin-Transformer-Semantic-Segmentation

Original paper:
Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., ... & Guo, B. (2021).
Swin transformer: Hierarchical vision transformer using shifted windows.
arXiv preprint arXiv:2103.14030.

Modified and tested by:
Junyu Chen
jchen245@jhmi.edu
Johns Hopkins University
'''

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
import torch.nn.functional as F
import numpy as np
import models.configs_MaxVIT as configs
from timm.models.layers import drop_path, trunc_normal_, to_3tuple, Mlp, DropPath
from torch.distributions.normal import Normal
from typing import Type, Callable, Tuple, Optional, Set, List, Union
from functools import partial


def create_act_layer(act_layer, inplace=None, **kwargs):
    if act_layer is None:
        return None
    if inplace is None:
        return act_layer(**kwargs)
    try:
        return act_layer(inplace=inplace, **kwargs)
    except TypeError:
        # recover if act layer doesn't have inplace arg
        return act_layer(**kwargs)

def num_groups(group_size, channels):
    if not group_size:  # 0 or None
        return 1  # normal conv with 1 group
    else:
        # NOTE group_size == 1 -> depthwise conv
        assert channels % group_size == 0
        return channels // group_size
    
class SqueezeExcite3D(nn.Module):
    """ Squeeze-and-Excitation w/ specific features for EfficientNet/MobileNet family

    Args:
        in_chs (int): input channels to layer
        rd_ratio (float): ratio of squeeze reduction
        act_layer (nn.Module): activation layer of containing block
        gate_layer (Callable): attention gate function
        force_act_layer (nn.Module): override block's activation fn if this is set/bound
        rd_round_fn (Callable): specify a fn to calculate rounding of reduced chs
    """

    def __init__(
            self, in_chs, rd_ratio=0.25, rd_channels=None, act_layer=nn.ReLU,
            gate_layer=nn.Sigmoid, force_act_layer=None, rd_round_fn=None):
        super(SqueezeExcite3D, self).__init__()
        if rd_channels is None:
            rd_round_fn = rd_round_fn or round
            rd_channels = rd_round_fn(in_chs * rd_ratio)
        act_layer = force_act_layer or act_layer
        self.conv_reduce = nn.Conv3d(in_chs, rd_channels, 1, bias=True)
        self.act1 = create_act_layer(act_layer, inplace=True)
        self.conv_expand = nn.Conv3d(rd_channels, in_chs, 1, bias=True)
        self.gate = create_act_layer(gate_layer)

    def forward(self, x):
        x_se = x.mean((2, 3, 4), keepdim=True)
        x_se = self.conv_reduce(x_se)
        x_se = self.act1(x_se)
        x_se = self.conv_expand(x_se)
        return x * self.gate(x_se)

class NormAct(nn.Module):
    def __init__(self, norm_layer, act_layer, in_chs, inplace=True, apply_act=True):
        super(NormAct, self).__init__()
        self.norm = norm_layer(in_chs)
        if act_layer == nn.GELU:
            self.activation = nn.GELU()
        else:
            self.activation = act_layer(inplace)
        self.apply_act = apply_act

    def forward(self, x):
        if self.apply_act:
            x = self.activation(self.norm(x))
        else:
            x = self.norm(x)
        return x
    
class DepthwiseSeparableConv3D(nn.Module):
    """ DepthwiseSeparable block
    Used for DS convs in MobileNet-V1 and in the place of IR blocks that have no expansion
    (factor of 1.0). This is an alternative to having a IR with an optional first pw conv.
    """
    def __init__(
            self, in_chs, out_chs, dw_kernel_size=3, stride=1, dilation=1, group_size=1, pad_type='',
            noskip=False, pw_kernel_size=1, pw_act=False, act_layer=nn.ReLU, norm_layer=nn.BatchNorm3d,
            se_layer=None, drop_path_rate=0.):
        super(DepthwiseSeparableConv3D, self).__init__()
        groups = num_groups(group_size, in_chs)
        self.has_skip = (stride == 1 and in_chs == out_chs) and not noskip
        self.has_pw_act = pw_act  # activation after point-wise conv

        self.conv_dw = nn.Conv3d(in_chs, in_chs, dw_kernel_size, stride=stride, 
                                 dilation=dilation, padding=1, groups=groups)
        self.bn1 = NormAct(norm_layer, act_layer, in_chs, inplace=True)

        # Squeeze-and-excitation
        self.se = se_layer(in_chs, act_layer=act_layer) if se_layer else nn.Identity()

        self.conv_pw = nn.Conv3d(in_chs, out_chs, pw_kernel_size)
        self.bn2 = NormAct(norm_layer, act_layer, out_chs, inplace=True, apply_act=self.has_pw_act)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate else nn.Identity()

    def feature_info(self, location):
        if location == 'expansion':  # after SE, input to PW
            return dict(module='conv_pw', hook_type='forward_pre', num_chs=self.conv_pw.in_channels)
        else:  # location == 'bottleneck', block output
            return dict(module='', num_chs=self.conv_pw.out_channels)

    def forward(self, x):
        shortcut = x
        x = self.conv_dw(x)
        x = self.bn1(x)
        x = self.se(x)
        x = self.conv_pw(x)
        x = self.bn2(x)
        if self.has_skip:
            x = self.drop_path(x) + shortcut
        return x

class MBConv(nn.Module):
    """ MBConv block as described in: https://arxiv.org/pdf/2204.01697.pdf.

        Without downsampling:
        x ← x + Proj(SE(DWConv(Conv(Norm(x)))))

        With downsampling:
        x ← Proj(Pool3D(x)) + Proj(SE(DWConv ↓(Conv(Norm(x))))).

        Conv is a 1 X 1 X 1 convolution followed by a Batch Normalization layer and a GELU activation.
        SE is the Squeeze-Excitation layer.
        Proj is the shrink 1 X 1 X 1 convolution.

        Note: This implementation differs slightly from the original MobileNet implementation!

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        downscale (bool, optional): If true downscale by a factor of two is performed. Default: False
        act_layer (Type[nn.Module], optional): Type of activation layer to be utilized. Default: nn.GELU
        norm_layer (Type[nn.Module], optional): Type of normalization layer to be utilized. Default: nn.BatchNorm3d
        drop_path (float, optional): Dropout rate to be applied during training. Default 0.
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            downscale: bool = False,
            act_layer: Type[nn.Module] = nn.GELU,
            norm_layer: Type[nn.Module] = nn.BatchNorm3d,
            drop_path: float = 0.,
            debug=False
    ) -> None:
        """ Constructor method """
        # Call super constructor
        super(MBConv, self).__init__()
        self.module_name = '[MBConv]'
        self.debug = debug
        # Save parameter
        self.drop_path_rate: float = drop_path
        # Check parameters for downscaling
        if not downscale:
            assert in_channels == out_channels, "If downscaling is utilized input and output channels must be equal."
        
        # Make main path
        self.main_path = nn.Sequential(
            norm_layer(in_channels),
            nn.Conv3d(in_channels=in_channels, out_channels=in_channels, kernel_size=1),
            DepthwiseSeparableConv3D(in_chs=in_channels, out_chs=out_channels, stride=2 if downscale else 1,
                                   act_layer=act_layer, norm_layer=norm_layer, drop_path_rate=drop_path),
            SqueezeExcite3D(in_chs=out_channels, rd_ratio=0.25),
            nn.Conv3d(in_channels=out_channels, out_channels=out_channels, kernel_size=1)
        )
        # Make skip path
        self.skip_path = nn.Sequential(
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),
            nn.Conv3d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
        ) if downscale else nn.Identity()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """ Forward pass.
        Args:
            input (torch.Tensor): Input tensor of the shape [B, C_in, D, H, W].
        Returns:
            output (torch.Tensor): Output tensor of the shape [B, C_out, D (// 2), H (// 2), W (// 2)] (downscaling is optional).
        """
        output = self.main_path(input)
        if self.drop_path_rate > 0.:
            output = drop_path(output, self.drop_path_rate, self.training)
        output = output + self.skip_path(input)
        return output


def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, L, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, window_size, C)
    """
    B, H, W, L, C = x.shape
    x = x.view(B, H // window_size[0], window_size[0], W // window_size[1], window_size[1], L // window_size[2], window_size[2], C)

    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, window_size[0], window_size[1], window_size[2], C)
    return windows


def window_reverse(windows, window_size, H, W, L):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
        L (int): Length of image
    Returns:
        x: (B, H, W, L, C)
    """
    B = int(windows.shape[0] / (H * W * L / window_size[0] / window_size[1] / window_size[2]))
    x = windows.view(B, H // window_size[0], W // window_size[1], L // window_size[2], window_size[0], window_size[1], window_size[2], -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, H, W, L, -1)
    return x


def grid_partition(x, grid_size):
    """
    Args:
        x: (B, H, W, L, C)
        grid_size (int): grid size
    Returns:
        grid: (num_grids*B, grid_size[0], grid_size[1], grid_size[2], C)
    """
    B, H, W, L, C = x.shape
    x = x.view(B, grid_size[0], H // grid_size[0],  grid_size[1], W // grid_size[1], grid_size[2], L // grid_size[2], C)

    grid = x.permute(0, 2, 4, 6, 1, 3, 5, 7).contiguous().view(-1, grid_size[0], grid_size[1], grid_size[2], C)
    return grid


def grid_reverse(grid, grid_size, H, W, L):
    """
    Args:
        grid: (num_grids*B, grid_size[0], grid_size[1], grid_size[2], C)
        grid_size (int): grid size
        H (int): Height of image
        W (int): Width of image
        L (int): Length of image
    Returns:
        x: (B, H, W, L, C)
    """
    B = int(grid.shape[0] / (H * W * L / grid_size[0] / grid_size[1] / grid_size[2]))
    x = grid.view(B, H // grid_size[0], W // grid_size[1], L // grid_size[2], grid_size[0], grid_size[1], grid_size[2], -1)
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous().view(B, H, W, L, -1)
    return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0., channels_first=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        Linear = partial(nn.Conv3d, kernel_size=1, padding=0) if channels_first else nn.Linear
        self.fc1 = Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    
class WindowAttention(nn.Module):
    """ Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.
    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, rpe=True, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1 * 2*Wt-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords_t = torch.arange(self.window_size[2])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w, coords_t], indexing='ij'))  # 3, Wh, Ww, Wt
        coords_flatten = torch.flatten(coords, 1)  # 3, Wh*Ww*Wt
        self.rpe = rpe
        if self.rpe:
            relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 3, Wh*Ww*Wt, Wh*Ww*Wt
            relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww*Wt, Wh*Ww*Wt, 3
            relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
            relative_coords[:, :, 1] += self.window_size[1] - 1
            relative_coords[:, :, 2] += self.window_size[2] - 1
            relative_coords[:, :, 0] *= (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
            relative_coords[:, :, 1] *= 2 * self.window_size[2] - 1
            relative_position_index = relative_coords.sum(-1)  # Wh*Ww*Wt, Wh*Ww*Wt
            self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """ Forward function.
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww, Wt*Ww) or None
        """
        B_, N, C = x.shape #(num_windows*B, Wh*Ww*Wt, C)
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        if self.rpe:
            relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1] * self.window_size[2],
                self.window_size[0] * self.window_size[1] * self.window_size[2], -1)  # Wh*Ww*Wt,Wh*Ww*Wt,nH
            relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww*Wt, Wh*Ww*Wt
            attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MaxViTTransformerBlock(nn.Module):
    r""" Swin Transformer Block.
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, 
                 partition_function,
                 reverse_function,
                 num_heads, window_size=(7, 7, 7), shift_size=(0, 0, 0),
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, rpe=True, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.partition_function = partition_function
        self.reverse_function = reverse_function
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= min(self.shift_size) < min(self.window_size), "shift_size must in 0-window_size, shift_sz: {}, win_size: {}".format(self.shift_size, self.window_size)

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, rpe=rpe, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.H = None
        self.W = None
        self.T = None


    def forward(self, x, mask_matrix):
        """ Forward pass.

        Args:
            input (torch.Tensor): Input tensor of the shape [B, H, W, T, C].

        Returns:
            output (torch.Tensor): Output tensor of the shape [B, H, W, T, C].
        """
        B, H, W, T, C = x.shape

        # pad feature maps to multiples of window size
        pad_l = pad_t = pad_f = 0
        pad_r = (self.window_size[0] - H % self.window_size[0]) % self.window_size[0]
        pad_b = (self.window_size[1] - W % self.window_size[1]) % self.window_size[1]
        pad_h = (self.window_size[2] - T % self.window_size[2]) % self.window_size[2]
        x = F.pad(x, (0, 0, pad_f, pad_h, pad_t, pad_b, pad_l, pad_r))
        _, Hp, Wp, Tp, _ = x.shape

        # cyclic shift
        if min(self.shift_size) > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        # partition windows
        x_windows = self.partition_function(shifted_x, self.window_size)  # nW*B, window_size, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size[0] * self.window_size[1] * self.window_size[2], C)  # nW*B, window_size*window_size*window_size, C
        shortcut = x_windows
        # W-MSA/SW-MSA
        attn_windows = self.attn(self.norm1(x_windows), mask=attn_mask)  # nW*B, window_size*window_size*window_size, C

        # FFN
        x = shortcut + self.drop_path(attn_windows)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        # merge windows
        x = x.view(-1, self.window_size[0], self.window_size[1], self.window_size[2], C)
        shifted_x = self.reverse_function(x, self.window_size, Hp, Wp, Tp)  # B H' W' L' C

        # reverse cyclic shift
        if min(self.shift_size) > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size[0], self.shift_size[1], self.shift_size[2]), dims=(1, 2, 3))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :T, :].contiguous()

        return x

class WindowCrossAttention(nn.Module):
    """ Window based multi-head cross attention (W-MCA) module with relative position bias.
    It supports both of shifted and non-shifted window.
    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1 * 2*Wt-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords_t = torch.arange(self.window_size[2])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w, coords_t], indexing='ij'))  # 3, Wh, Ww, Wt
        coords_flatten = torch.flatten(coords, 1)  # 3, Wh*Ww*Wt
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 3, Wh*Ww*Wt, Wh*Ww*Wt
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww*Wt, Wh*Ww*Wt, 3
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1
        relative_coords[:, :, 0] *= (2 * self.window_size[1] - 1) * (2 * self.window_size[2] - 1)
        relative_coords[:, :, 1] *= 2 * self.window_size[2] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww*Wt, Wh*Ww*Wt
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, y, mask=None):
        """ Forward function.
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww, Wt*Ww) or None
        """
        B_, N, C = x.shape  # (num_windows*B, Wh*Ww*Wt, C)
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        qkv2 = self.qkv(y).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q = qkv2[0]
        k, v = qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q.transpose(-2, -1)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1) 

        q = F.normalize(q, dim=1)
        k = F.normalize(k, dim=1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        # relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
        #     self.window_size[0] * self.window_size[1] * self.window_size[2],
        #     self.window_size[0] * self.window_size[1] * self.window_size[2], -1)  # Wh*Ww*Wt,Wh*Ww*Wt,nH
        # relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww*Wt, Wh*Ww*Wt
        # attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).permute(0, 3, 1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
    
class CrossTFBlock(nn.Module):
    r""" Cross Transformer Block.
    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, 
                 partition_function,
                 reverse_function,
                 num_heads, window_size=(7, 7, 7), shift_size=(0, 0, 0),
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, rpe=True, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.partition_function = partition_function
        self.reverse_function = reverse_function
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= min(self.shift_size) < min(self.window_size), "shift_size must in 0-window_size, shift_sz: {}, win_size: {}".format(self.shift_size, self.window_size)

        self.norm1 = norm_layer(dim)
        self.attn = WindowCrossAttention(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.H = None
        self.W = None
        self.T = None


    def forward(self, x, y, mask_matrix):
        """ Forward pass.

        Args:
            input (torch.Tensor): Input tensor of the shape [B, H, W, T, C].

        Returns:
            output (torch.Tensor): Output tensor of the shape [B, H, W, T, C].
        """
        B, H, W, T, C = x.shape

        # pad feature maps to multiples of window size
        pad_l = pad_t = pad_f = 0
        pad_r = (self.window_size[0] - H % self.window_size[0]) % self.window_size[0]
        pad_b = (self.window_size[1] - W % self.window_size[1]) % self.window_size[1]
        pad_h = (self.window_size[2] - T % self.window_size[2]) % self.window_size[2]
        x = F.pad(x, (0, 0, pad_f, pad_h, pad_t, pad_b, pad_l, pad_r))
        y = F.pad(y, (0, 0, pad_l, pad_r, pad_t, pad_b, pad_f, pad_h))
        _, Hp, Wp, Tp, _ = x.shape

        # cyclic shift
        if min(self.shift_size) > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]), dims=(1, 2, 3))
            shifted_y = torch.roll(y, shifts=(-self.shift_size[0], -self.shift_size[1], -self.shift_size[2]), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            shifted_y = y
            attn_mask = None

        # partition windows
        x_windows = self.partition_function(shifted_x, self.window_size)  # nW*B, window_size, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size[0] * self.window_size[1] * self.window_size[2], C)  # nW*B, window_size*window_size*window_size, C
        shortcut = x_windows
        y_windows = self.partition_function(shifted_y, self.window_size)  # nW*B, window_size, window_size, window_size, C
        y_windows = y_windows.view(-1, self.window_size[0] * self.window_size[1] * self.window_size[2], C)  # nW*B, window_size*window_size*window_size, C
        # W-MSA/SW-MSA
        attn_windows = self.attn(self.norm1(x_windows), self.norm1(y_windows), mask=attn_mask)  # nW*B, window_size*window_size*window_size, C

        # FFN
        x = shortcut + self.drop_path(attn_windows)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        # merge windows
        x = x.view(-1, self.window_size[0], self.window_size[1], self.window_size[2], C)
        shifted_x = self.reverse_function(x, self.window_size, Hp, Wp, Tp)  # B H' W' L' C

        # reverse cyclic shift
        if min(self.shift_size) > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size[0], self.shift_size[1], self.shift_size[2]), dims=(1, 2, 3))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :T, :].contiguous()

        return x
    
class PatchMerging(nn.Module):
    r""" Patch Merging Layer.
    Args:
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, norm_layer=nn.LayerNorm, reduce_factor=2):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Linear(8 * dim, (8//reduce_factor) * dim, bias=False)
        self.norm = norm_layer(8 * dim)


    def forward(self, x, H, W, T):
        """
        x: B, H*W*T, C
        """
        B, L, C = x.shape
        assert L == H * W * T, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0 and T % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, T, C)

        # padding
        pad_input = (H % 2 == 1) or (W % 2 == 1) or (T % 2 == 1)
        if pad_input:
            x = F.pad(x, (0, 0, 0, T % 2, 0, W % 2, 0, H % 2))

        x0 = x[:, 0::2, 0::2, 0::2, :]  # B H/2 W/2 T/2 C
        x1 = x[:, 1::2, 0::2, 0::2, :]  # B H/2 W/2 T/2 C
        x2 = x[:, 0::2, 1::2, 0::2, :]  # B H/2 W/2 T/2 C
        x3 = x[:, 0::2, 0::2, 1::2, :]  # B H/2 W/2 T/2 C
        x4 = x[:, 1::2, 1::2, 0::2, :]  # B H/2 W/2 T/2 C
        x5 = x[:, 0::2, 1::2, 1::2, :]  # B H/2 W/2 T/2 C
        x6 = x[:, 1::2, 0::2, 1::2, :]  # B H/2 W/2 T/2 C
        x7 = x[:, 1::2, 1::2, 1::2, :]  # B H/2 W/2 T/2 C
        x = torch.cat([x0, x1, x2, x3, x4, x5, x6, x7], -1)  # B H/2 W/2 T/2 8*C
        x = x.view(B, -1, 8 * C)  # B H/2*W/2*T/2 8*C

        x = self.norm(x)
        x = self.reduction(x)

        return x

class MaxViTBlock(nn.Module):
    """ MaxViT block composed of MBConv block, Block Attention, and Grid Attention.
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 num_heads,
                 downscale = False,
                 window_size=(7, 7, 7),
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 rpe=True,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer_mb=nn.BatchNorm3d,
                 norm_layer_trans=nn.LayerNorm):
        super().__init__()

        # Init MBConv block
        self.mb_conv = MBConv(
            in_channels=in_channels,
            out_channels=out_channels,
            downscale=downscale,
            act_layer=act_layer,
            norm_layer=norm_layer_mb,
            drop_path=drop_path)

        # Init Block and Grid Transformer
        self.block_transformer = MaxViTTransformerBlock(
            dim=out_channels,
            partition_function=window_partition,  # window_partition
            reverse_function=window_reverse,      # window_reverse
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            rpe=rpe,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            act_layer=act_layer,
            norm_layer=norm_layer_trans)
        
        self.grid_transformer = MaxViTTransformerBlock(
            dim=out_channels,
            partition_function=grid_partition, # grid_partition
            reverse_function=grid_reverse,     # grid_reverse
            num_heads=num_heads,
            window_size=window_size,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            rpe=rpe,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            mlp_ratio=mlp_ratio,
            act_layer=act_layer,
            norm_layer=norm_layer_trans)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """ Forward pass.

        Args:
            input (torch.Tensor): Input tensor of the shape [B, C_in, H, W, T]

        Returns:
            output (torch.Tensor): Output tensor of the shape [B, C_out, H // 2, W // 2, T//2] (downscaling is optional)
        """

        output = self.mb_conv(input)

        B, C, H, W, L = output.shape
        output = output.flatten(2).transpose(1, 2).contiguous().view(B, H, W, L, -1)
        output = self.block_transformer(output, None)
        output = self.grid_transformer(output, None)
        output = output.view(B, H*W*L, C).transpose(1, 2).contiguous().view(B, C, H, W, L)

        return output

class MaxViTCrossBlock(nn.Module):
    """ MaxViT block composed of MBConv block, Block Attention, and Grid Attention.
    """
    def __init__(self,
                 channels,
                 num_heads,
                 window_size=(7, 7, 7),
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 rpe=True,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer_trans=nn.LayerNorm):
        super().__init__()

        # Init Block and Grid Transformer
        self.block_transformer = CrossTFBlock(
            dim=channels,
            partition_function=window_partition,
            reverse_function=window_reverse,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            rpe=rpe,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            act_layer=act_layer,
            norm_layer=norm_layer_trans)
        
        self.grid_transformer = CrossTFBlock(
            dim=channels,
            partition_function=grid_partition,
            reverse_function=grid_reverse,
            num_heads=num_heads,
            window_size=window_size,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            rpe=rpe,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            mlp_ratio=mlp_ratio,
            act_layer=act_layer,
            norm_layer=norm_layer_trans)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """ Forward pass.

        Args:
            input (torch.Tensor): Input tensor of the shape [B, C_in, H, W, T]

        Returns:
            output (torch.Tensor): Output tensor of the shape [B, C_out, H // 2, W // 2, T//2] (downscaling is optional)
        """

        B, C, H, W, L = x.shape
        x = x.flatten(2).transpose(1, 2).contiguous().view(B, H, W, L, -1)
        y = y.flatten(2).transpose(1, 2).contiguous().view(B, H, W, L, -1)
        x = self.block_transformer(x, y, None)
        x = self.grid_transformer(x, y, None)
        output = x.view(B, H*W*L, C).transpose(1, 2).contiguous().view(B, C, H, W, L)

        return output 

class MaxViTStage(nn.Module):

    def __init__(
            self,
            depth: int,
            in_channels: int,
            out_channels: int,
            num_heads: int = 32,
            grid_window_size: Tuple[int, int] = (7, 7, 7),
            attn_drop: float = 0.,
            drop: float = 0.,
            drop_path: Union[List[float], float] = 0.,
            mlp_ratio: float = 4.,
            act_layer: Type[nn.Module] = nn.GELU,
            norm_layer: Type[nn.Module] = nn.BatchNorm3d,
            norm_layer_transformer: Type[nn.Module] = nn.LayerNorm
    ) -> None:
        """ Constructor method """
        # Call super constructor
        super(MaxViTStage, self).__init__()
        self.module_name = '[MaxViTStage]'

        # Init blocks
        self.blocks = nn.Sequential(*[
            MaxViTBlock(
                in_channels=in_channels if index == 0 else out_channels,
                out_channels=out_channels,
                downscale=index == 0,
                num_heads=num_heads,
                window_size=grid_window_size,
                attn_drop=attn_drop,
                drop=drop,
                drop_path=drop_path if isinstance(drop_path, float) else drop_path[index],
                mlp_ratio=mlp_ratio,
                act_layer=act_layer,
                norm_layer_mb=norm_layer,
                norm_layer_trans=norm_layer_transformer)
            for index in range(depth)
        ])

    def forward(self, input=torch.Tensor) -> torch.Tensor:
        """ Forward pass.

        Args:
            input (torch.Tensor): Input tensor of the shape [B, C_in, H, W, T].

        Returns:
            output (torch.Tensor): Output tensor of the shape [B, C_out, H // 2, W // 2, T // 2].
        """
        output = self.blocks(input)
        return output

class MaxViT(nn.Module):
    """ Implementation of the MaxViT proposed in:
        https://arxiv.org/pdf/2204.01697.pdf

    Args:
        in_channels (int, optional): Number of input channels to the convolutional stem. Default 3
        depths (Tuple[int, ...], optional): Depth of each network stage. Default (2, 2, 5, 2)
        channels (Tuple[int, ...], optional): Number of channels in each network stage. Default (64, 128, 256, 512)
        num_classes (int, optional): Number of classes to be predicted. Default 1000
        embed_dim (int, optional): Embedding dimension of the convolutional stem. Default 64
        num_heads (int, optional): Number of attention heads. Default 32
        grid_window_size (Tuple[int, int], optional): Grid/Window size to be utilized. Default (7, 7)
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        drop (float, optional): Dropout ratio of output. Default: 0.0
        drop_path (float, optional): Dropout ratio of path. Default: 0.0
        mlp_ratio (float, optional): Ratio of mlp hidden dim to embedding dim. Default: 4.0
        act_layer (Type[nn.Module], optional): Type of activation layer to be utilized. Default: nn.GELU
        norm_layer (Type[nn.Module], optional): Type of normalization layer to be utilized. Default: nn.BatchNorm2d
        norm_layer_transformer (Type[nn.Module], optional): Normalization layer in Transformer. Default: nn.LayerNorm
        global_pool (str, optional): Global polling type to be utilized. Default "avg"
    """

    def __init__(
            self,
            in_channels: int = 1,
            depths: Tuple[int, ...] = (2, 2, 4, 2),
            channels: Tuple[int, ...] = (64, 128, 256, 512),
            embed_dim: int = 64,
            num_heads: Tuple[int, ...] = (8, 8, 16, 32),
            grid_window_size: Tuple[int, int] = (7, 7, 7),
            attn_drop: float = 0.,
            drop=0.,
            drop_path=0.,
            mlp_ratio=4.,
            act_layer=nn.GELU,
            norm_layer=nn.BatchNorm3d,
            norm_layer_transformer=nn.LayerNorm,
            # global_pool: str = "avg"
            debug=False,
    ) -> None:
        """ Constructor method """
        # Call super constructor
        super(MaxViT, self).__init__()
        self.debug = debug
        # Check parameters
        assert len(depths) == len(channels), "For each stage a channel dimension must be given."
        # Init convolutional stem
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels=in_channels, out_channels=embed_dim, kernel_size=3, stride=2, padding=1),
            act_layer(),
            nn.Conv3d(in_channels=embed_dim, out_channels=embed_dim, kernel_size=3, stride=1, padding=1),
            act_layer(),
        )
        # Init blocks
        drop_path = torch.linspace(0.0, drop_path, sum(depths)).tolist()
        stages = []
        for index, (depth, channel) in enumerate(zip(depths, channels)):
            stages.append(
                MaxViTStage(
                    depth=depth,
                    in_channels=embed_dim if index == 0 else channels[index - 1],
                    out_channels=channel,
                    num_heads=num_heads[index],
                    grid_window_size=grid_window_size,
                    attn_drop=attn_drop,
                    drop=drop,
                    drop_path=drop_path[sum(depths[:index]):sum(depths[:index + 1])],
                    mlp_ratio=mlp_ratio,
                    act_layer=act_layer,
                    norm_layer=norm_layer,
                    norm_layer_transformer=norm_layer_transformer
                )
            )
        self.stages = nn.ModuleList(stages)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """ Forward pass

        Args:
            input (torch.Tensor): Input images of the shape [B, C, H, W, T].

        Returns:
            output (torch.Tensor): features.
        """
        outs = []
        x = self.stem(input)
        for i, stage in enumerate(self.stages):
            x = stage(x)
            outs.append(x)
        return outs
    
class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    Args:
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(self, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        patch_size = to_3tuple(patch_size)
        self.patch_size = patch_size

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        """Forward function."""
        # padding
        _, _, H, W, T = x.size()
        if T % self.patch_size[2] != 0:
            x = F.pad(x, (0, self.patch_size[2] - T % self.patch_size[2]))
        if W % self.patch_size[1] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[1] - W % self.patch_size[1]))
        if H % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, 0, 0, self.patch_size[0] - H % self.patch_size[0]))

        x = self.proj(x)  # B C Wh Ww Wt
        if self.norm is not None:
            Wh, Ww, Wt = x.size(2), x.size(3), x.size(4)
            x = x.flatten(2).transpose(1, 2)
            x = self.norm(x)
            x = x.transpose(1, 2).view(-1, self.embed_dim, Wh, Ww, Wt)
        return x

class SinusoidalPositionEmbedding(nn.Module):
    '''
    Rotary Position Embedding
    '''
    def __init__(self,):
        super(SinusoidalPositionEmbedding, self).__init__()

    def forward(self, x):
        batch_sz, n_patches, hidden = x.shape
        position_ids = torch.arange(0, n_patches).float().cuda()
        indices = torch.arange(0, hidden//2).float().cuda()
        indices = torch.pow(10000.0, -2 * indices / hidden)
        embeddings = torch.einsum('b,d->bd', position_ids, indices)
        embeddings = torch.stack([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        embeddings = torch.reshape(embeddings, (1, n_patches, hidden))
        return embeddings

class SinPositionalEncoding3D(nn.Module):
    def __init__(self, channels):
        """
        :param channels: The last dimension of the tensor you want to apply pos emb to.
        """
        super(SinPositionalEncoding3D, self).__init__()
        channels = int(np.ceil(channels/6)*2)
        if channels % 2:
            channels += 1
        self.channels = channels
        self.inv_freq = 1. / (10000 ** (torch.arange(0, channels, 2).float() / channels))
        #self.register_buffer('inv_freq', inv_freq)

    def forward(self, tensor):
        """
        :param tensor: A 5d tensor of size (batch_size, x, y, z, ch)
        :return: Positional Encoding Matrix of size (batch_size, x, y, z, ch)
        """
        tensor = tensor.permute(0, 2, 3, 4, 1)
        if len(tensor.shape) != 5:
            raise RuntimeError("The input tensor has to be 5d!")
        batch_size, x, y, z, orig_ch = tensor.shape
        pos_x = torch.arange(x, device=tensor.device).type(self.inv_freq.type())
        pos_y = torch.arange(y, device=tensor.device).type(self.inv_freq.type())
        pos_z = torch.arange(z, device=tensor.device).type(self.inv_freq.type())
        sin_inp_x = torch.einsum("i,j->ij", pos_x, self.inv_freq)
        sin_inp_y = torch.einsum("i,j->ij", pos_y, self.inv_freq)
        sin_inp_z = torch.einsum("i,j->ij", pos_z, self.inv_freq)
        emb_x = torch.cat((sin_inp_x.sin(), sin_inp_x.cos()), dim=-1).unsqueeze(1).unsqueeze(1)
        emb_y = torch.cat((sin_inp_y.sin(), sin_inp_y.cos()), dim=-1).unsqueeze(1)
        emb_z = torch.cat((sin_inp_z.sin(), sin_inp_z.cos()), dim=-1)
        emb = torch.zeros((x,y,z,self.channels*3),device=tensor.device).type(tensor.type())
        emb[:,:,:,:self.channels] = emb_x
        emb[:,:,:,self.channels:2*self.channels] = emb_y
        emb[:,:,:,2*self.channels:] = emb_z
        emb = emb[None,:,:,:,:orig_ch].repeat(batch_size, 1, 1, 1, 1)
        return emb.permute(0, 4, 1, 2, 3)

class FlowAttenBlock(nn.Module):
    """
    Specific convolutional block followed by leakyrelu for unet.
    """

    def __init__(self, kernel_size=3):
        super().__init__()
        self.sigma = 1e-7
        self.conv = nn.Conv3d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, f, x):
        shortcut = x
        c = x.shape[1]
        g = torch.norm(f, dim=1)
        g_max = torch.max(g)
        g_min = torch.min(g)
        g = (g - g_min + self.sigma) / (g_max - g_min + self.sigma)
        g = torch.unsqueeze(g, 1)
        g = self.conv(g)
        g = g.repeat(1, c, 1, 1, 1)
        out = x*g + shortcut
        return out
    
class Conv3dReLU(nn.Sequential):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            padding=0,
            stride=1,
            use_batchnorm=True,
    ):
        conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        relu = nn.LeakyReLU(inplace=True)
        if not use_batchnorm:
            nm = nn.InstanceNorm3d(out_channels)
        else:
            nm = nn.BatchNorm3d(out_channels)

        super(Conv3dReLU, self).__init__(conv, nm, relu)

class DecoderBlock(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            skip_channels=0,
            use_batchnorm=True,
    ):
        super().__init__()
        self.conv1 = Conv3dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.conv2 = Conv3dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.filed_atten = FlowAttenBlock()

    def forward(self, x, skip=None, flow=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
            if flow is not None:
                x = self.filed_atten(self.up(flow), x)

        x = self.conv1(x)
        x = self.conv2(x)
        return x

class RegistrationAttenHead(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.conv3d.weight = nn.Parameter(Normal(0, 1e-5).sample(self.conv3d.weight.shape))
        self.conv3d.bias = nn.Parameter(torch.zeros(self.conv3d.bias.shape))
        self.filed_atten = FlowAttenBlock()

    def forward(self, x, flow):
        x = self.filed_atten(flow, x)
        x = self.conv3d(x)
        return x
    
class RegistrationHead(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, upsampling=1):
        conv3d = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        conv3d.weight = nn.Parameter(Normal(0, 1e-5).sample(conv3d.weight.shape))
        conv3d.bias = nn.Parameter(torch.zeros(conv3d.bias.shape))
        super().__init__(conv3d)

class SpatialTransformer(nn.Module):
    """
    N-D Spatial Transformer
    Obtained from https://github.com/voxelmorph/voxelmorph
    """
    def __init__(self, mode='bilinear'):
        super().__init__()
        self.mode = mode

    def forward(self, src, flow):
        # new locations
        shape = flow.shape[2:]

        vectors = [torch.arange(0, s) for s in shape]
        grids = torch.meshgrid(vectors, indexing='ij')
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)
        grid = grid.to(flow.device)

        new_locs = grid + flow
        # need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # move channels dim to last position
        # also not sure why, but the channels need to be reversed
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        tr_src = F.grid_sample(src, new_locs, align_corners=False, mode=self.mode)
        return tr_src

class ResizeTransformer_block(nn.Module):

    def __init__(self, resize_factor, mode='trilinear'):
        super().__init__()
        self.factor = resize_factor
        self.mode = mode

    def forward(self, x):
        if self.factor < 1:
            # resize first to save memory
            x = F.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)
            x = self.factor * x

        elif self.factor > 1:
            # multiply first to save memory
            x = self.factor * x
            x = F.interpolate(x, align_corners=True, scale_factor=self.factor, mode=self.mode)

        return x

class Conv_block(nn.Module):

    def __init__(self, 
                 in_channels: int, 
                 out_channels:int , 
                 use_checkpoint: bool = False,
                 flow_atten: bool = False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        
        self.Conv_1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding='same')
        self.norm_1 = nn.InstanceNorm3d(out_channels)
        
        self.Conv_2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding='same')
        self.norm_2 = nn.InstanceNorm3d(out_channels)
        
        self.LeakyReLU = nn.LeakyReLU(0.2)
        self.flow_atten = flow_atten
        if flow_atten:
            self.f_atten1 = FlowAttenBlock()
            self.f_atten2 = FlowAttenBlock()
        
    def Conv_forward(self, x_in, flow=None):
        x = x_in
        if self.flow_atten:
            x = self.f_atten1(flow, x)
        x = self.Conv_1(x)
        x = self.LeakyReLU(x)
        x = self.norm_1(x)
        
        if self.flow_atten:
            x = self.f_atten2(flow, x)
        x = self.Conv_2(x)
        x = self.LeakyReLU(x)
        x_out = self.norm_2(x)
        
        return x_out
    
    def forward(self, x_in, flow=None):
        
        if self.use_checkpoint and x_in.requires_grad:
            x_out = checkpoint.checkpoint(self.Conv_forward, x_in, flow)
        else:
            x_out = self.Conv_forward(x_in, flow)
        
        return x_out

class Conv_encoder(nn.Module):
    
    def __init__(self, 
                 in_channels: int,
                 channel_num: int, 
                 use_checkpoint: bool = False):
        super().__init__()
        
        self.Convblock_1 = nn.Sequential(
            nn.Conv3d(in_channels=in_channels, out_channels=channel_num, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.InstanceNorm3d(channel_num),
            nn.Conv3d(in_channels=channel_num, out_channels=channel_num, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.InstanceNorm3d(channel_num),
        )
        self.Convblock_2 = Conv_block(channel_num, channel_num*2, use_checkpoint)
        self.Convblock_3 = Conv_block(channel_num*2, channel_num*4, use_checkpoint)
        self.Convblock_4 = Conv_block(channel_num*4, channel_num*8, use_checkpoint)
        self.downsample = nn.AvgPool3d(2, stride=2)

    def forward(self, x_in):
        
        x_1 = self.Convblock_1(x_in)
        x = self.downsample(x_1)
        x_2 = self.Convblock_2(x)
        x = self.downsample(x_2)
        x_3 = self.Convblock_3(x)
        x = self.downsample(x_3)
        x_4 = self.Convblock_4(x)
        
        return [x_1, x_2, x_3, x_4]
    
class MaxViT_CNN_NICE(nn.Module):
    def __init__(self, config):
        '''
        MaxViT CNN Model for Registration
        '''
        super(MaxViT_CNN_NICE, self).__init__()
        if_convskip = config.if_convskip
        self.if_convskip = if_convskip
        if_transskip = config.if_transskip
        self.if_transskip = if_transskip
        self.use_checkpoint = config.use_checkpoint
        embed_dim = config.embed_dim
        self.downsample = nn.AvgPool3d(2, stride=2)
        self.conv_0 = Conv_block(1,  embed_dim, use_checkpoint=config.use_checkpoint)
        self.Encoder = MaxViT(in_channels=config.in_chans,
                              depths= config.depths,
                              channels=(embed_dim*2, embed_dim*4, embed_dim*8),
                              embed_dim=config.embed_dim,
                              num_heads=config.num_heads,
                              grid_window_size=config.window_size)

        self.backdim_1 = nn.Conv3d(embed_dim*2+embed_dim*2, embed_dim, kernel_size=1, stride=1, padding='same')
        self.backdim_2 = nn.Conv3d(embed_dim*4+embed_dim*4, embed_dim*2, kernel_size=1, stride=1, padding='same')
        self.backdim_3 = nn.Conv3d(embed_dim*8+embed_dim*8, embed_dim*4, kernel_size=1, stride=1, padding='same')
        self.backdim_4 = nn.Conv3d(embed_dim*16, embed_dim*8, kernel_size=1, stride=1, padding='same')
        
        self.conv_1 = Conv_block(embed_dim,   embed_dim)
        self.conv_2 = Conv_block(embed_dim*2, embed_dim*2)
        self.conv_3 = Conv_block(embed_dim*4, embed_dim*4)
        self.conv_4 = Conv_block(embed_dim*8, embed_dim*8)
        
        self.reghead_1 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_2 = RegistrationHead(embed_dim*2, 3, 3)
        self.reghead_3 = RegistrationHead(embed_dim*4, 3, 3)
        self.reghead_4 = RegistrationHead(embed_dim*8, 3, 3)

        self.upsample = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2, mode='trilinear')
        self.SpatialTransformer = SpatialTransformer(mode='bilinear')

    def encoder(self, moving, fixed):
        x_mov_1 = self.conv_0(self.downsample(moving))
        x_fix_1 = self.conv_0(self.downsample(fixed))
        x_mov_list = self.Encoder(moving)
        x_fix_list = self.Encoder(fixed)

        return [x_mov_1] + x_mov_list, [x_fix_1] + x_fix_list

    def decoder(self, x_mov, x_fix):
        x_mov_1, x_mov_2, x_mov_3, x_mov_4 = x_mov
        x_fix_1, x_fix_2, x_fix_3, x_fix_4 = x_fix

        # Step 1
        x = torch.cat([x_fix_4, x_mov_4], dim=1)
        x = self.backdim_4(x)
        x_4 = self.conv_4(x)
        flow_4 = self.reghead_4(x_4)

        # Step 2
        flow_4_up = self.ResizeTransformer(flow_4)
        x_mov_3 = self.SpatialTransformer(x_mov_3, flow_4_up)
        
        x = self.upsample(x_4)
        x = torch.cat([x_fix_3, x, x_mov_3], dim=1)
        x = self.backdim_3(x)
        x_3 = self.conv_3(x)
        
        x = self.reghead_3(x_3)
        flow_3 = x + flow_4_up
        
        # Step 3
        flow_3_up = self.ResizeTransformer(flow_3)
        x_mov_2 = self.SpatialTransformer(x_mov_2, flow_3_up)
        
        x = self.upsample(x_3)
        x = torch.cat([x_fix_2, x, x_mov_2], dim=1)
        x = self.backdim_2(x)
        x_2 = self.conv_2(x)
        
        x = self.reghead_2(x_2)
        flow_2 = x + flow_3_up

        # Step 4
        flow_2_up = self.ResizeTransformer(flow_2)
        x_mov_1 = self.SpatialTransformer(x_mov_1, flow_2_up)
        
        x = self.upsample(x_2)
        x = torch.cat([x_fix_1, x, x_mov_1], dim=1)
        x = self.backdim_1(x)
        x_1 = self.conv_1(x)
        
        x = self.reghead_1(x_1)
        flow_1 = x + flow_2_up

        flow = self.ResizeTransformer(flow_1)

        return flow

    def forward(self, moving, fixed):
        if self.use_checkpoint:
            f_mov, f_fix  = checkpoint.checkpoint(self.encoder, moving, fixed, use_reentrant=False)
            # flow = checkpoint.checkpoint(self.decoder, f_mov, f_fix , use_reentrant=False)
        else:
            f_mov, f_fix = self.encoder(moving, fixed)
        flow = self.decoder(f_mov, f_fix)
                
        out = self.SpatialTransformer(moving, flow)
        return out, flow


def dsconv_3x3(in_channel, out_channel):
    return nn.Sequential(
        nn.Conv3d(in_channel, in_channel, kernel_size=3, stride=1, padding=1, groups=in_channel),
        nn.Conv3d(in_channel, out_channel, kernel_size=1, stride=1, padding=0, groups=1),
        nn.InstanceNorm3d(out_channel),
        nn.LeakyReLU(inplace=True)
    )

def conv_1x1(in_channel, out_channel):
    return nn.Sequential(
        nn.Conv3d(in_channel, out_channel, kernel_size=1, stride=1, padding=0, bias=False),
        nn.InstanceNorm3d(out_channel),
        nn.LeakyReLU(inplace=True)
    )

class SqueezeAxialPositionalEmbedding(nn.Module):
    def __init__(self, dim, shape):
        super().__init__()
        
        self.pos_embed = nn.Parameter(torch.randn([1, dim, shape]))

    def forward(self, x):
        B, C, N = x.shape
        x = x + F.interpolate(self.pos_embed, size=(N), mode='linear', align_corners=False)
        
        return x

class CrossSpatialFusion(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.catconvA = dsconv_3x3(in_channel * 2, in_channel)
        self.catconvB = dsconv_3x3(in_channel * 2, in_channel)
        self.catconv = dsconv_3x3(in_channel * 2, out_channel)
        self.convA = nn.Conv3d(in_channel, 1, 1)
        self.convB = nn.Conv3d(in_channel, 1, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, xA, xB):
        x_diff = xA - xB

        x_diffA = self.catconvA(torch.cat([x_diff, xA], dim=1))
        x_diffB = self.catconvB(torch.cat([x_diff, xB], dim=1))

        A_weight = self.sigmoid(self.convA(x_diffA))
        B_weight = self.sigmoid(self.convB(x_diffB))

        xA = A_weight * xA
        xB = B_weight * xB

        x = self.catconv(torch.cat([xA, xB], dim=1))

        return x

class CrossSpatial_maxCA(nn.Module):
    def __init__(self, in_channel, out_channel, num_heads, window_size):
        super().__init__()
        self.catconvA = dsconv_3x3(in_channel * 2, in_channel)
        self.catconvB = dsconv_3x3(in_channel * 2, in_channel)
        self.catconv = dsconv_3x3(in_channel * 2, out_channel)
        self.convA = nn.Conv3d(in_channel, 1, 1)
        self.convB = nn.Conv3d(in_channel, 1, 1)
        self.sigmoid = nn.Sigmoid()
        self.crossAtten = MaxViTCrossBlock(channels=in_channel,
                                           num_heads=num_heads,
                                           window_size=window_size)


    def forward(self, xA, xB):
        x_diff = xA - xB

        x_diffA = self.catconvA(torch.cat([x_diff, xA], dim=1))
        x_diffB = self.catconvB(torch.cat([x_diff, xB], dim=1))

        A_weight = self.sigmoid(self.convA(x_diffA))
        B_weight = self.sigmoid(self.convB(x_diffB))

        xA = self.crossAtten(xA, xB) 
        xB = self.crossAtten(xB, xA)

        x = self.catconv(torch.cat([A_weight * xA, B_weight * xB], dim=1))

        return x


class CrossScaleFusion(nn.Module):
    def __init__(self, channels_l, channels_h):
        super().__init__()
        self.channels_l = channels_l
        self.channels_h = channels_h
        self.cross_size = 8
        self.cross_kv = nn.Sequential(
            nn.InstanceNorm3d(channels_l),
            nn.AdaptiveMaxPool3d(output_size=(self.cross_size, self.cross_size, self.cross_size)),
            nn.Conv3d(channels_l, 2 * channels_h, 1, 1, 0)
        )

        self.conv = conv_1x1(channels_l, channels_h)
        self.norm = nn.InstanceNorm3d(channels_h)
        
        self.mlp_l = Mlp(in_features=channels_l, out_features=channels_l,
                         act_layer=nn.LeakyReLU, channels_first=True)
        self.mlp_h = Mlp(in_features=channels_h, out_features=channels_h,
                         act_layer=nn.LeakyReLU, channels_first=True)

    def _act_sn(self, x):
        _, _, T, H, W = x.shape
        inner_channel = self.cross_size * self.cross_size
        x = x.reshape([-1, inner_channel, T, H, W]) * (inner_channel**-0.5)
        x = F.softmax(x, dim=1)
        x = x.reshape([1, -1, T, H, W])
        return x
    
    def attn_h(self, x_h, cross_k, cross_v):
        B, _, T, H, W = x_h.shape
        x_h = self.norm(x_h)
        x_h = x_h.reshape([1, -1, T, H, W])  # n,c_in,h,w -> 1,n*c_in,h,w
        x_h = F.conv3d(x_h, cross_k, bias=None, stride=1, padding=0, groups=B)  # 1,n*c_in,h,w -> 1,n*144,h,w  (group=B)
        x_h = self._act_sn(x_h)
        x_h = F.conv3d(x_h, cross_v, bias=None, stride=1, padding=0, groups=B)  # 1,n*144,h,w -> 1, n*c_in,h,w  (group=B)
        x_h = x_h.reshape([-1, self.channels_h, T, H, W])  # 1, n*c_in,h,w -> n,c_in,h,w  (c_in = c_out)

        return x_h

    def forward(self, x_l, x_h):
        x_l = x_l + self.mlp_l(x_l)
        x_l_conv = self.conv(x_l)
        x_h = x_h + F.interpolate(x_l_conv, size=x_h.shape[2:], mode='trilinear')

        cross_kv = self.cross_kv(x_l)
        cross_k, cross_v = cross_kv.split(self.channels_h, 1)
        cross_k = cross_k.permute(0, 2, 3, 4, 1).reshape([-1, self.channels_h, 1, 1, 1])  # n*144,channels_h,1,1
        cross_v = cross_v.reshape([-1, self.cross_size**3, 1, 1, 1])  # n*channels_h,144,1,1

        x_h = x_h + self.attn_h(x_h, cross_k, cross_v) # [4, 40, 128, 128]
        x_h = x_h + self.mlp_h(x_h)

        return x_h
    
class Min_MaxViT_Conv_Conv(nn.Module):
    def __init__(self, config):
        '''
        MaxViT CNN Model for Registration
        '''
        super(Min_MaxViT_Conv_Conv, self).__init__()
        if_convskip = config.if_convskip
        self.if_convskip = if_convskip
        if_transskip = config.if_transskip
        self.if_transskip = if_transskip
        self.use_checkpoint = config.use_checkpoint
        embed_dim = config.embed_dim

        self.LeakyReLU = nn.LeakyReLU(0.2)
        self.conv_1 = nn.Conv3d(config.in_chans, embed_dim, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm_1 = nn.InstanceNorm3d(embed_dim)

        self.encoder = Conv_encoder(in_channels=config.in_chans,
                                    channel_num=embed_dim,
                                    use_checkpoint=config.use_checkpoint)

        self.fusion0 = CrossSpatialFusion(embed_dim, embed_dim)
        self.fusion1 = CrossSpatialFusion(embed_dim*2, embed_dim*2)
        self.fusion2 = CrossSpatialFusion(embed_dim*4, embed_dim*4)
        self.fusion3 = CrossSpatialFusion(embed_dim*8, embed_dim*8)

        self.LH0 = CrossScaleFusion(embed_dim*2, embed_dim)
        self.LH1 = CrossScaleFusion(embed_dim*4, embed_dim*2)
        self.LH2 = CrossScaleFusion(embed_dim*8, embed_dim*4)

        self.backdim_0 = dsconv_3x3(embed_dim, embed_dim)
        self.backdim_1 = dsconv_3x3(embed_dim*2, embed_dim)
        self.backdim_2 = dsconv_3x3(embed_dim*4, embed_dim)
        self.backdim_3 = dsconv_3x3(embed_dim*8, embed_dim)
        
        self.reghead_0 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_1 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_2 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_3 = RegistrationHead(embed_dim, 3, 3)

        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2, mode='trilinear')
        self.SpatialTransformer = SpatialTransformer(mode='bilinear')

    def decoder(self, x_mov, x_fix):

        x_diff_3 = self.fusion3(x_mov[3], x_fix[3])   # [c*8,   2,  8,  8]
        flow_3 = self.reghead_3(self.backdim_3(x_diff_3))
        flow_3_up = self.ResizeTransformer(flow_3)
        x_mov_2 = self.SpatialTransformer(x_mov[2], flow_3_up)

        x_diff_2 = self.fusion2(x_mov_2, x_fix[2])    # [c*4,   4, 16, 16]
        x_f_2 = self.LH2(x_diff_3, x_diff_2)
        flow_2 = self.reghead_2(self.backdim_2(x_f_2)) + flow_3_up
        flow_2_up = self.ResizeTransformer(flow_2)
        x_mov_1 = self.SpatialTransformer(x_mov[1], flow_2_up)


        x_diff_1 = self.fusion1(x_mov_1, x_fix[1])    # [c*2,     8, 32, 32]
        x_f_1 = self.LH1(x_f_2, x_diff_1)
        flow_1 = self.reghead_1(self.backdim_1(x_f_1)) + flow_2_up
        flow_1_up = self.ResizeTransformer(flow_1)
        x_mov_0 = self.SpatialTransformer(x_mov[0], flow_1_up)

        x_diff_0 = self.fusion0(x_mov_0, x_fix[0])         # [c, 16, 64, 64]
        x_f_0 = self.LH0(x_f_1, x_diff_0)
        flow_0 = self.reghead_0(self.backdim_0(x_f_0)) + flow_1_up 
        flow = self.ResizeTransformer(flow_0)

        return flow

    def forward(self, moving, fixed):
        if self.use_checkpoint:
            f_mov = self.encoder(moving)
            f_fix = self.encoder(fixed)
            flow = checkpoint.checkpoint(self.decoder, f_mov, f_fix , use_reentrant=False)
        else:
            f_mov = self.encoder(moving)
            f_fix = self.encoder(fixed)
            flow = self.decoder(f_mov, f_fix)
                
        out = self.SpatialTransformer(moving, flow)
        return out, flow

class Min_MaxViT_Conv_lwca(nn.Module):
    def __init__(self, config):
        '''
        MaxViT CNN Model for Registration
        '''
        super(Min_MaxViT_Conv_lwca, self).__init__()
        if_convskip = config.if_convskip
        self.if_convskip = if_convskip
        if_transskip = config.if_transskip
        self.if_transskip = if_transskip
        self.use_checkpoint = config.use_checkpoint
        embed_dim = config.embed_dim

        self.LeakyReLU = nn.LeakyReLU(0.2)
        self.conv_1 = nn.Conv3d(config.in_chans, embed_dim, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm_1 = nn.InstanceNorm3d(embed_dim)

        self.encoder = Conv_encoder(in_channels=config.in_chans,
                                    channel_num=embed_dim,
                                    use_checkpoint=config.use_checkpoint)

        self.fusion0 = CrossSpatial_maxCA(embed_dim, embed_dim, 4, config.window_size)
        self.fusion1 = CrossSpatial_maxCA(embed_dim*2, embed_dim*2, 4, config.window_size)
        self.fusion2 = CrossSpatial_maxCA(embed_dim*4, embed_dim*4, 8, config.window_size)
        self.fusion3 = CrossSpatial_maxCA(embed_dim*8, embed_dim*8, 8, config.window_size)

        self.LH0 = CrossScaleFusion(embed_dim*2, embed_dim)
        self.LH1 = CrossScaleFusion(embed_dim*4, embed_dim*2)
        self.LH2 = CrossScaleFusion(embed_dim*8, embed_dim*4)

        self.backdim_0 = dsconv_3x3(embed_dim, embed_dim)
        self.backdim_1 = dsconv_3x3(embed_dim*2, embed_dim)
        self.backdim_2 = dsconv_3x3(embed_dim*4, embed_dim)
        self.backdim_3 = dsconv_3x3(embed_dim*8, embed_dim)
        
        self.reghead_0 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_1 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_2 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_3 = RegistrationHead(embed_dim, 3, 3)

        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2, mode='trilinear')
        self.SpatialTransformer = SpatialTransformer(mode='bilinear')

    def decoder(self, x_mov, x_fix):
        x_diff_3 = self.fusion3(x_mov[3], x_fix[3])   # [c*8,   2,  8,  8]
        flow_3 = self.reghead_3(self.backdim_3(x_diff_3))
        flow_3_up = self.ResizeTransformer(flow_3)
        x_mov_2 = self.SpatialTransformer(x_mov[2], flow_3_up)

        x_diff_2 = self.fusion2(x_mov_2, x_fix[2])    # [c*4,   4, 16, 16]
        x_f_2 = self.LH2(x_diff_3, x_diff_2)
        flow_2 = self.reghead_2(self.backdim_2(x_f_2)) + flow_3_up
        flow_2_up = self.ResizeTransformer(flow_2)
        x_mov_1 = self.SpatialTransformer(x_mov[1], flow_2_up)


        x_diff_1 = self.fusion1(x_mov_1, x_fix[1])    # [c*2,     8, 32, 32]
        x_f_1 = self.LH1(x_f_2, x_diff_1)
        flow_1 = self.reghead_1(self.backdim_1(x_f_1)) + flow_2_up
        flow_1_up = self.ResizeTransformer(flow_1)
        x_mov_0 = self.SpatialTransformer(x_mov[0], flow_1_up)

        x_diff_0 = self.fusion0(x_mov_0, x_fix[0])         # [c, 16, 64, 64]
        x_f_0 = self.LH0(x_f_1, x_diff_0)
        flow_0 = self.reghead_0(self.backdim_0(x_f_0)) + flow_1_up 
        flow = self.ResizeTransformer(flow_0)

        return flow
    
    def forward(self, moving, fixed):
    # def forward(self, inputs):
    #     moving = inputs[:, 0:1]
    #     fixed = inputs[:, 1:2]

        if self.use_checkpoint:
            f_mov = self.encoder(moving)
            f_fix = self.encoder(fixed)
            flow = checkpoint.checkpoint(self.decoder, f_mov, f_fix , use_reentrant=False)
        else:
            f_mov = self.encoder(moving)
            f_fix = self.encoder(fixed)
            flow = self.decoder(f_mov, f_fix)
                
        out = self.SpatialTransformer(moving, flow)
        return out, flow

class Min_MaxViT_maxVit_Conv(nn.Module):
    def __init__(self, config):
        '''
        MaxViT CNN Model for Registration
        '''
        super(Min_MaxViT_maxVit_Conv, self).__init__()
        if_convskip = config.if_convskip
        self.if_convskip = if_convskip
        if_transskip = config.if_transskip
        self.if_transskip = if_transskip
        self.use_checkpoint = config.use_checkpoint
        embed_dim = config.embed_dim

        self.LeakyReLU = nn.LeakyReLU(0.2)
        self.conv_1 = nn.Conv3d(config.in_chans, embed_dim, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm_1 = nn.InstanceNorm3d(embed_dim)

        self.Encoder = MaxViT(in_channels=config.in_chans,
                              depths= config.depths,
                              channels=(embed_dim*2, embed_dim*4, embed_dim*8),
                              embed_dim=config.embed_dim,
                              num_heads=config.num_heads,
                              grid_window_size=config.window_size)

        self.fusion0 = CrossSpatialFusion(embed_dim, embed_dim)
        self.fusion1 = CrossSpatialFusion(embed_dim*2, embed_dim*2)
        self.fusion2 = CrossSpatialFusion(embed_dim*4, embed_dim*4)
        self.fusion3 = CrossSpatialFusion(embed_dim*8, embed_dim*8)

        self.LH0 = CrossScaleFusion(embed_dim*2, embed_dim)
        self.LH1 = CrossScaleFusion(embed_dim*4, embed_dim*2)
        self.LH2 = CrossScaleFusion(embed_dim*8, embed_dim*4)

        self.backdim_0 = dsconv_3x3(embed_dim, embed_dim)
        self.backdim_1 = dsconv_3x3(embed_dim*2, embed_dim)
        self.backdim_2 = dsconv_3x3(embed_dim*4, embed_dim)
        self.backdim_3 = dsconv_3x3(embed_dim*8, embed_dim)
        
        self.reghead_0 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_1 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_2 = RegistrationHead(embed_dim, 3, 3)
        self.reghead_3 = RegistrationHead(embed_dim, 3, 3)

        self.ResizeTransformer = ResizeTransformer_block(resize_factor=2, mode='trilinear')
        self.SpatialTransformer = SpatialTransformer(mode='bilinear')

    def encoder(self, moving, fixed):
        x_mov_1 = self.LeakyReLU(self.norm_1(self.conv_1(moving)))
        x_fix_1 = self.LeakyReLU(self.norm_1(self.conv_1(fixed)))
        x_mov_list = self.Encoder(moving)
        x_fix_list = self.Encoder(fixed)

        return [x_mov_1] + x_mov_list, [x_fix_1] + x_fix_list

    def decoder(self, x_mov, x_fix):

        x_diff_3 = self.fusion3(x_mov[3], x_fix[3])   # [c*8,   2,  8,  8]
        flow_3 = self.reghead_3(self.backdim_3(x_diff_3))
        flow_3_up = self.ResizeTransformer(flow_3)
        x_mov_2 = self.SpatialTransformer(x_mov[2], flow_3_up)

        x_diff_2 = self.fusion2(x_mov_2, x_fix[2])    # [c*4,   4, 16, 16]
        x_f_2 = self.LH2(x_diff_3, x_diff_2)
        flow_2 = self.reghead_2(self.backdim_2(x_f_2)) + flow_3_up
        flow_2_up = self.ResizeTransformer(flow_2)
        x_mov_1 = self.SpatialTransformer(x_mov[1], flow_2_up)


        x_diff_1 = self.fusion1(x_mov_1, x_fix[1])    # [c*2,     8, 32, 32]
        x_f_1 = self.LH1(x_f_2, x_diff_1)
        flow_1 = self.reghead_1(self.backdim_1(x_f_1)) + flow_2_up
        flow_1_up = self.ResizeTransformer(flow_1)
        x_mov_0 = self.SpatialTransformer(x_mov[0], flow_1_up)

        x_diff_0 = self.fusion0(x_mov_0, x_fix[0])         # [c, 16, 64, 64]
        x_f_0 = self.LH0(x_f_1, x_diff_0)
        flow_0 = self.reghead_0(self.backdim_0(x_f_0)) + flow_1_up 
        flow = self.ResizeTransformer(flow_0)

        return flow

    def forward(self, moving, fixed):
        if self.use_checkpoint:
            f_mov, f_fix  = checkpoint.checkpoint(self.encoder, moving, fixed, use_reentrant=False)
            flow = checkpoint.checkpoint(self.decoder, f_mov, f_fix , use_reentrant=False)
        else:
            f_mov, f_fix = self.encoder(moving, fixed)
            flow = self.decoder(f_mov, f_fix)
                
        out = self.SpatialTransformer(moving, flow)
        return out, flow
     
CONFIGS = {
    'MaxVIT': configs.get_3DTransMorph_config(),
    'TransMorph-No-Conv-Skip': configs.get_3DTransMorphNoConvSkip_config(),
    'TransMorph-No-Trans-Skip': configs.get_3DTransMorphNoTransSkip_config(),
    'TransMorph-No-Skip': configs.get_3DTransMorphNoSkip_config(),
    'TransMorph-Lrn': configs.get_3DTransMorphLrn_config(),
    'TransMorph-Sin': configs.get_3DTransMorphSin_config(),
    'TransMorph-No-RelPosEmbed': configs.get_3DTransMorphNoRelativePosEmbd_config(),
    'TransMorph-Large': configs.get_3DTransMorphLarge_config(),
    'TransMorph-Small': configs.get_3DTransMorphSmall_config(),
    'TransMorph-Tiny': configs.get_3DTransMorphTiny_config(),
}
