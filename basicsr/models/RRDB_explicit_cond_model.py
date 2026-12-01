from collections import OrderedDict

import torch
from torch import nn
from basicsr.models.sr_model import SRModel
from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY
import lpips
from src.utils.metrics import loss_fn_fft


@MODEL_REGISTRY.register()
class RRDBExplicitCondModel(SRModel):
    def feed_data(self, data):

        self.lq = data["lq"].to(self.device)
        self.gt = data["gt"].to(self.device)

        degradation = data["degradation"].to(self.device)

        # "normalize" the degradation parameters so that they are roughly in the same range as each other (roughly 0 to 1)
        self.degradation = torch.stack(
            [
                torch.div(degradation[:, 0], 1.5),
                torch.div(degradation[:, 1], 10),
                torch.div((torch.sub(degradation[:, 2], 60)), 40),
                # torch.div(degradation[:, 3], 4),
            ],
            1,
        )

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq, self.degradation, current_iter)

        loss_combined = 0
        loss_dict = OrderedDict()

        loss_lpips = self.loss_fn_lpips.forward(self.output * 2 - 1, self.gt * 2 - 1).mean()
        loss_pixel = self.loss_fn_pixel(self.output, self.gt) * 3
        loss_fft = self.loss_fn_fft(self.output, self.gt) * 50

        loss_dict["l_lpips"] = loss_lpips
        loss_dict["l_l1_pixel"] = loss_pixel
        loss_dict["l_fft"] = loss_fft

        # current_batch_size = X.size(0)
        # loss_l1_pixel_sum += loss_pixel.detach() * current_batch_size
        # loss_lpips_sum += loss_lpips.detach() * current_batch_size
        # loss_fft_sum += loss_fft.detach() * current_batch_size
        # num_samples += current_batch_size

        loss_combined = loss_lpips + loss_pixel + loss_fft

        # backpropagation
        loss_combined.backward()
        self.optimizer_g.step()

        net_g = self.get_bare_model(self.net_g)
        if current_iter % 100 == 0:
            for module_name in (["conv_first", "body", "conv_body", "conv_up1", "conv_hr", "conv_last"]):
                module = getattr(net_g, module_name)

                for name, layer in module.named_modules():
                    if isinstance(layer, (nn.Conv2d, nn.Linear)):
                        grad = layer.weight.grad

                        logger = get_root_logger()
                        logger.info(
                            f"Iteration {current_iter}, "
                            f"{module_name}.{name}: "
                            f"weight={layer.weight.abs().mean().item():.6f}, "
                            f"grad={grad.abs().mean().item() if grad is not None else 0:.8f}"
                        )

            for module_name in (["frequency_head"]):
                module = getattr(net_g, module_name)

                for name, layer in module.named_modules():
                    if isinstance(layer, (nn.Conv2d, nn.Linear)):
                        grad = layer.weight.grad

                        logger = get_root_logger()
                        logger.info(
                            f"Iteration {current_iter}, "
                            f"{module_name}.{name}: "
                            f"weight={layer.weight.abs().mean().item():.6f}, "
                            f"grad={grad.abs().mean().item() if grad is not None else 0:.8f}"
                        )


        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

    def test(self):
        if hasattr(self, "net_g_ema"):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self.net_g_ema(self.lq)
        else:
            self.net_g.eval()
            with torch.no_grad():
                self.output = self.net_g(self.lq, self.degradation)
            self.net_g.train()

    def init_training_settings(self):
        # # freeze generator parameters
        # self.net_g.requires_grad_(False)

        # # unfreeze conditioning components
        # for name, param in self.net_g.named_parameters():
        #     if name.startswith(
        #         ("degradation_encoder.", "film.", "c1.", "c2.", "upsampler.")
        #     ):
        #         param.requires_grad_(True)

        super().init_training_settings()
        self.loss_fn_lpips = lpips.LPIPS(net="vgg").to(self.device).eval()
        self.loss_fn_pixel = nn.L1Loss().to(self.device)
        self.loss_fn_fft = loss_fn_fft

    def setup_optimizers(self):
        train_opt = self.opt["train"]

        conditioning_params = []
        reconstruction_params = []
        backbone_params = []

        net_g = self.get_bare_model(self.net_g)
        for name, param in net_g.named_parameters():
            if not param.requires_grad:
                continue

            if name.startswith(("degradation_encoder.", "frequency_head.")):
                conditioning_params.append(param)

            else:
                backbone_params.append(param)

        optim_params = [
            {"params": conditioning_params, "lr": 1e-5},
            # {"params": reconstruction_params, "lr": 1e-5},
            {"params": backbone_params, "lr": 1e-6},
        ]

        optim_type = train_opt["optim_g"].pop("type")

        self.optimizer_g = self.get_optimizer(
            optim_type, optim_params, **train_opt["optim_g"]
        )

        self.optimizers.append(self.optimizer_g)
