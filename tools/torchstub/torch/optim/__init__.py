"""`torch.optim` slice (test-only stub).  Optimizers are inert no-ops."""


class Optimizer(object):
    def __init__(self, params, **kwargs):
        self.param_groups = [{"params": list(params)}]

    def zero_grad(self, *args, **kwargs):
        return None

    def step(self, *args, **kwargs):
        return None

    def state_dict(self):
        return {}


class SGD(Optimizer):
    pass


class Adam(Optimizer):
    pass


class AdamW(Optimizer):
    pass


class _LRScheduler(object):
    def __init__(self, optimizer=None, **kwargs):
        self.optimizer = optimizer

    def step(self, *args, **kwargs):
        return None

    def get_last_lr(self):
        return [0.0]


class CosineAnnealingLR(_LRScheduler):
    pass


class StepLR(_LRScheduler):
    pass


lr_scheduler = type("lr_scheduler", (), {"LambdaLR": _LRScheduler})
