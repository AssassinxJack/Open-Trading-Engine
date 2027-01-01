"""Device selection and provenance for Compass LightGBM training."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LightGBMBackend:
    requested_device: str
    device: str

    @property
    def provenance(self):
        return {
            "library": "lightgbm",
            "requested_device": self.requested_device,
            "device": self.device,
            "cpu_fallback": self.requested_device != self.device,
        }

    def train(self, params, train_set, **kwargs):
        import lightgbm

        params = dict(params)
        params.pop("device", None)
        params["device_type"] = self.device
        return lightgbm.train(params, train_set, **kwargs)


def resolve_backend(device="cpu", allow_cpu_fallback=False):
    if device == "cpu":
        return LightGBMBackend(device, device)
    if device in ("gpu", "cuda"):
        if allow_cpu_fallback:
            return LightGBMBackend(device, "cpu")
        raise ValueError(f"Compass LightGBM device {device!r} is unavailable in this build")
    raise ValueError(f"Unknown Compass LightGBM device {device!r}")
