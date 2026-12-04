import torch

def ycbcr_to_rgb(y, cb, cr):

    ycbcr = torch.cat([y, cb, cr], dim=1)
    B, C, H, W = ycbcr.shape

    im_flat = ycbcr.permute(0, 2, 3, 1).reshape(-1, 3)

    mat = torch.tensor([
        [1.0, 0.0, 1.402],
        [1.0, -0.34414, -0.71414],
        [1.0, 1.772, 0.0]
    ]).to(y.device)

    bias = torch.tensor([0.0, -0.5, -0.5]).to(y.device)

    temp = (im_flat + bias).mm(mat.t())

    out = temp.reshape(B, H, W, 3).permute(0, 3, 1, 2)
    return out.clamp(0, 1.0)


def rgb_2_ycbcr(rgb_image):
    R = rgb_image[:, 0:1, :, :]
    G = rgb_image[:, 1:2, :, :]
    B = rgb_image[:, 2:3, :, :]

    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5

    Y = Y.clamp(0.0, 1.0)
    Cr = Cr.clamp(0.0, 1.0)
    Cb = Cb.clamp(0.0, 1.0)

    return Y, Cb, Cr
