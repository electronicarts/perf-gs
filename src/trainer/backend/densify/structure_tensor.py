# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Per-view structure-tensor field (Sxx, Sxy, Syy) for SAD-GS densification: a finest-scale
Sobel tensor re-integrated per DoG band, weighted by band energy^gamma * frequency^2."""

from __future__ import annotations

import math

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.compute.passes import ComputePass

NUM_LEVELS = 4
SIGMA_BASE = 1.5        # sigma_l = SIGMA_BASE ** l
RHO_FACTOR = 3.0        # integration scale rho_l = RHO_FACTOR * sigma_l
GAMMA = 3.0             # band-energy sharpness
# Frequency 1 / sigma_l, unscaled: SADGS's eta > 1 threshold assumes it (wavelength ~0.25x).
OMEGA_CALIBRATION = 1.0
# Energy floor of the aggregation denominator: flat regions fall to ~0 (no split).
MIN_ENERGY = 1e-6

_SHADER = "structure/structure_tensor.slang"
_TRUNCATE = 4.0         # scipy.ndimage.gaussian_filter's default kernel truncation
_SCENE_CHUNK = 16       # views per submit when building a whole scene
_TEXTURE_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access


def _blur_radius(sigma: float) -> int:
    return int(_TRUNCATE * float(sigma) + 0.5)


class StructureTensor(ComputePass):
    """GPU builder of the field for one resolution; reuse it for every view.

    Not thread-safe: the scratch textures are shared across calls.
    """

    KERNELS = {
        "blur_h": (_SHADER, "blurH"),
        "blur_v": (_SHADER, "blurV"),
        "sobel_tensor": (_SHADER, "sobelTensor"),
        "clear_max_trace": (_SHADER, "clearMaxTrace"),
        "reduce_max_trace": (_SHADER, "reduceMaxTrace"),
        "normalize_base": (_SHADER, "normalizeBase"),
        "dog_band": (_SHADER, "dogBand"),
        "clear_accum": (_SHADER, "clearAccum"),
        "accumulate_level": (_SHADER, "accumulateLevel"),
        "finalize": (_SHADER, "finalize"),
    }

    def __init__(self, device: spy.Device, width: int, height: int,
                 num_levels: int = NUM_LEVELS, sigma_base: float = SIGMA_BASE,
                 rho_factor: float = RHO_FACTOR, gamma: float = GAMMA, *,
                 commands: CommandRecorder | None = None,
                 kernels: KernelLibrary | None = None) -> None:
        if commands is None:
            commands = CommandRecorder(GpuRuntime(device))
        if kernels is None:
            kernels = KernelLibrary(device)
        super().__init__(commands, kernels)
        self._kernels = kernels
        self._masked_k = None
        self.device = device
        self.runtime = commands.runtime
        self.width = int(width)
        self.height = int(height)
        self.num_levels = int(num_levels)
        self.sigma_base = float(sigma_base)
        self.rho_factor = float(rho_factor)
        self.gamma = float(gamma)
        self._dim = spy.uint2(self.width, self.height)
        self._threads = [self.width, self.height, 1]
        self.image = self._texture("img")           # input sRGB in .xyz
        self._scratch = self._texture("scratchA")   # separable-blur intermediate
        self._smoothed = self._texture("scratchB")
        self._base = self._texture("base")          # normalized finest-scale tensor
        self._integrated = self._texture("int")     # base tensor re-integrated per level
        self._band = self._texture("band")          # DoG band response in .x
        self._cascade = (self._texture("smooth0"), self._texture("smooth1"))
        self._accum = self._texture("accum")        # (weighted tensor.xyz, weight.w)
        self.output = self._texture("out")
        self._max_trace = spy.NDBuffer(
            device=device, dtype="uint", shape=(1,),
            usage=spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access)

    def _texture(self, label: str) -> spy.Texture:
        return self.device.create_texture(
            type=spy.TextureType.texture_2d, format=spy.Format.rgba32_float,
            width=self.width, height=self.height, usage=_TEXTURE_USAGE, label=f"st_{label}")

    def _dispatch_2d(self, kernel, marker: str, threads: list[int], **kwargs) -> None:
        self._dispatch(kernel, marker, thread_count=threads, **kwargs)

    def _variant(self, masked: bool):
        if not masked:
            return self._k
        if self._masked_k is None:
            self._masked_k = self._kernels.load({
                name: ("structure/structure_tensor_masked.slang", entry)
                for name, (_, entry) in self.KERNELS.items()
            })
        return self._masked_k

    def _blur(self, src: spy.Texture, dst: spy.Texture, sigma: float,
              dim: spy.uint2, threads: list[int], masked: bool = False) -> None:
        """Separable Gaussian (scipy ``mode='nearest'``); in place is fine."""
        radius = _blur_radius(sigma)
        k = self._variant(masked)
        self._dispatch_2d(k.blur_h, "st_blur_h", threads, src=src, dst=self._scratch,
                          dim=dim, sigma=float(sigma), radius=int(radius))
        self._dispatch_2d(k.blur_v, "st_blur_v", threads, src=self._scratch, dst=dst,
                          dim=dim, sigma=float(sigma), radius=int(radius))

    def record(self, src: spy.Texture, dst: spy.Texture, *,
               width: int | None = None, height: int | None = None,
               masked: bool = False) -> None:
        """Record the field of the sRGB image in ``src`` into ``dst``; no submit."""
        w = self.width if width is None else int(width)
        h = self.height if height is None else int(height)
        if not (1 <= w <= self.width and 1 <= h <= self.height):
            raise ValueError(
                f"structure tensor region {w}x{h} exceeds allocated {self.width}x{self.height}")
        dim = spy.uint2(w, h)
        threads = [w, h, 1]
        k = self._variant(masked)
        with self._marker_group("structure_tensor"):
            self._blur(src, self._smoothed, self.sigma_base, dim, threads, masked)
            self._dispatch_2d(k.sobel_tensor, "st_sobel_tensor", threads,
                              smoothed=self._smoothed, tensorOut=self._base, dim=dim)
            self._blur(self._base, self._base, 1.0, dim, threads, masked)
            self._dispatch(k.clear_max_trace, "st_clear_max_trace",
                           thread_count=[1, 1, 1], maxTrace=self._max_trace.storage)
            self._dispatch_2d(k.reduce_max_trace, "st_reduce_max_trace", threads,
                              tensorIn=self._base, maxTrace=self._max_trace.storage, dim=dim,
                              **(dict(validity_image=src) if masked else {}))
            self._dispatch_2d(k.normalize_base, "st_normalize_base", threads,
                              tensor=self._base, maxTrace=self._max_trace.storage, dim=dim)

            self._dispatch_2d(k.clear_accum, "st_clear_accum", threads, accum=self._accum, dim=dim)
            current, sigma_accum = src, 0.0
            for level in range(self.num_levels):
                target_sigma = self.sigma_base ** level
                sigma_inc = math.sqrt(max(1e-6, target_sigma ** 2 - sigma_accum ** 2))
                freq_sq = (OMEGA_CALIBRATION / target_sigma) ** 2
                following = self._cascade[level % 2]
                self._blur(current, following, sigma_inc, dim, threads, masked)
                self._dispatch_2d(k.dog_band, "st_dog_band", threads, cur=current, nxt=following,
                                  bandOut=self._band, dim=dim)
                if level > 0:
                    self._blur(self._band, self._band, target_sigma * 2.0, dim, threads, masked)
                self._blur(self._base, self._integrated, self.rho_factor * target_sigma, dim, threads, masked)
                self._dispatch_2d(k.accumulate_level, "st_accumulate_level", threads,
                                  band=self._band, intTensor=self._integrated, accum=self._accum,
                                  dim=dim, gamma=float(self.gamma), freq_sq=float(freq_sq))
                current, sigma_accum = following, target_sigma
            self._dispatch_2d(k.finalize, "st_finalize", threads, accum=self._accum,
                              fieldOut=dst, dim=dim, min_energy=float(MIN_ENERGY))

    def compute(self, image_srgb: np.ndarray) -> np.ndarray:
        """``(H, W, 3)`` float32 (Sxx, Sxy, Syy) of an ``(H, W, >=3)`` raw sRGB image."""
        image = np.asarray(image_srgb, dtype=np.float32)
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError(f"expected (H, W, >=3) image, got {image.shape}")
        height, width = image.shape[:2]
        if (width, height) != (self.width, self.height):
            raise ValueError(
                f"image {width}x{height} != instance {self.width}x{self.height}; "
                "build a StructureTensor per resolution")
        rgba = np.zeros((height, width, 4), dtype=np.float32)
        rgba[..., :3] = image[..., :3]
        self.image.copy_from_numpy(np.ascontiguousarray(rgba))
        with self._commands.recording("structure_tensor"):
            self.record(self.image, self.output)
        self.runtime.wait_for_idle()
        return np.ascontiguousarray(self.output.to_numpy()[..., :3].astype(np.float32))

    def build_textures(self, targets: dict[int, spy.Texture], *,
                       masked_indices: set[int] | None = None) -> dict[int, spy.Texture]:
        """One rgba16_float field texture per target texture, all on the GPU."""
        fields = {index: self.device.create_texture(
            type=spy.TextureType.texture_2d, format=spy.Format.rgba16_float,
            width=int(targets[index].width), height=int(targets[index].height),
            usage=_TEXTURE_USAGE, label=f"structure_tensor_{index}") for index in targets}
        indices = list(targets)
        for start in range(0, len(indices), _SCENE_CHUNK):
            with self._commands.recording("structure_tensor_scene"):
                for index in indices[start:start + _SCENE_CHUNK]:
                    src = targets[index]
                    self.record(src, fields[index], width=int(src.width), height=int(src.height),
                                masked=masked_indices is not None and index in masked_indices)
            self.runtime.wait_for_idle()
        return fields
