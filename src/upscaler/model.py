import torch
from torch import nn
import torch.nn.functional as F


class UpscaleModel(nn.Module):
    """
    FSRCNN that takes in all 3 channels with a pixel shuffle layer at the end to upscale.

    Degradation conditioning: a small MLP maps a degradation vector (e.g. blur sigma,
    noise level, JPEG quality) to per-channel FiLM parameters (gamma, beta) that
    modulate the feature maps after every conv. If no vector is given, the model
    behaves as an unconditioned FSRCNN (FiLM starts as an identity).
    """

    def __init__(
        self,
        num_channels=3,
        d=56,
        s=16,
        m=4,
        scale_factor=2,
        cond_dim=3,
        cond_hidden=64,
        base="bilinear",
        arch="fsrcnn",
    ):
        super().__init__()
        assert base in ("bilinear", "bicubic"), base
        self.base = base  # interpolation used for the skip path the network adds to
        self.scale_factor = scale_factor
        self.cond_dim = cond_dim

        # feature extraction
        self.fe_conv = nn.Conv2d(num_channels, d, kernel_size=5, padding=5 // 2)
        self.fe_act = nn.PReLU(d)

        # shrinking
        self.shrink_conv = nn.Conv2d(d, s, kernel_size=1)
        self.shrink_act = nn.PReLU(s)

        # mapping
        self.map_convs = nn.ModuleList(
            [nn.Conv2d(s, s, kernel_size=3, padding=3 // 2) for _ in range(m)]
        )
        self.map_acts = nn.ModuleList([nn.PReLU(s) for _ in range(m)])

        # expanding
        self.expand_conv = nn.Conv2d(s, d, kernel_size=1)
        self.expand_act = nn.PReLU(d)

        # upscale with conv + pixel shuffle
        out_channels = num_channels * scale_factor**2
        self.upscale = nn.Sequential(
            nn.Conv2d(d, out_channels, kernel_size=1),
            nn.PixelShuffle(scale_factor),
        )

        # degradation conditioning (FiLM)
        # one (gamma, beta) pair per modulated layer: fe, shrink, m mapping layers, expand
        self.film_channels = [d, s] + [s] * m + [d]
        self.cond_net = nn.Sequential(
            nn.Linear(cond_dim, cond_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(cond_hidden, cond_hidden),
            nn.ReLU(inplace=True),
        )
        self.film_head = nn.Linear(cond_hidden, 2 * sum(self.film_channels))

        self._initialize_weights()
        print(f"number of parameters in model: {self.calculate_num_params()}")

    def _film(self, feat, gamma, beta):
        # gamma/beta: (B, C) -> (B, C, 1, 1)
        return feat * (1 + gamma[..., None, None]) + beta[..., None, None]

    def forward(self, x, cond=None):
        """
        x:    (B, C, H, W) low-res image
        cond: (B, cond_dim) degradation vector, ideally normalised to roughly [0, 1].
              If None, a zero vector is used.
        """
        if cond is None:
            cond = x.new_zeros(x.shape[0], self.cond_dim)

        baseline = F.interpolate(
            x,
            scale_factor=self.scale_factor,
            mode=self.base,
            align_corners=False,
        )

        # FiLM parameters for every layer
        film = self.film_head(self.cond_net(cond))
        gammas_betas = film.split(self.film_channels + self.film_channels, dim=1)
        n = len(self.film_channels)
        gammas, betas = gammas_betas[:n], gammas_betas[n:]
        i = 0

        f = self._film(self.fe_conv(x), gammas[i], betas[i])
        f = self.fe_act(f)
        i += 1

        f = self._film(self.shrink_conv(f), gammas[i], betas[i])
        f = self.shrink_act(f)
        i += 1

        for conv, act in zip(self.map_convs, self.map_acts):
            f = self._film(conv(f), gammas[i], betas[i])
            f = act(f)
            i += 1

        f = self._film(self.expand_conv(f), gammas[i], betas[i])
        f = self.expand_act(f)

        residual = self.upscale(f)
        return baseline + residual

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Kaiming Normal balances variance across un-normalized deep structures
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_in", nonlinearity="leaky_relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.cond_net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        # zero-init the FiLM head so gamma=beta=0 at start -> identity modulation
        nn.init.zeros_(self.film_head.weight)
        nn.init.zeros_(self.film_head.bias)
        # small init on the final conv so the model starts at the bilinear baseline
        # instead of adding a large random residual on top of it
        nn.init.normal_(self.upscale[0].weight, std=1e-3)
        nn.init.zeros_(self.upscale[0].bias)

    def calculate_num_params(self):
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params
