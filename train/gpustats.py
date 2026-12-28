"""GPU temperature / clocks / memory for the logs (thermal throttling risk on the long run)."""


class GPUStats:
    def __init__(self, index: int = 0):
        try:
            import pynvml

            pynvml.nvmlInit()
            self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(index)
        except Exception:
            self.nv = None

    def read(self) -> dict:
        if self.nv is None:
            return {}
        nv, h = self.nv, self.h
        return {
            "gpu/temp_c": nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
            "gpu/sm_clock_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
            "gpu/power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000,
            "gpu/util_pct": nv.nvmlDeviceGetUtilizationRates(h).gpu,
        }
