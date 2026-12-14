# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Ground-truth target images: upload, selection, and the streamed structure texture."""

from __future__ import annotations

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder

_TEXTURE_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access


def srgb01_to_u8(rgba: np.ndarray) -> np.ndarray:
    """Quantize [0, 1] sRGB to contiguous uint8 (round to nearest); uint8 passes through."""
    if rgba.dtype == np.uint8:
        return np.ascontiguousarray(rgba)
    u8 = np.clip(np.rint(rgba.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(u8)


class TargetImages:
    """The rgba8_unorm (8-bit sRGB) target the next loss compares against.

    A pre-uploaded texture is bound by reference; a packed host image streams into the
    owned texture inside the next recorded step.
    """

    def __init__(self, device: spy.Device, commands: CommandRecorder,
                 owned: spy.Texture, width: int, height: int) -> None:
        self._device = device
        self._commands = commands
        self._owned = owned
        self.width = width
        self.height = height
        self.active: spy.Texture = owned
        self.masked = False
        self._pending: np.ndarray | None = None
        self._staging: np.ndarray | None = None
        self._structure: spy.Texture | None = None

    def _validate_size(self, h: int, w: int) -> None:
        if not (1 <= w <= self.width and 1 <= h <= self.height):
            raise ValueError(
                f"target size {(w, h)} exceeds pipeline canvas {(self.width, self.height)}"
            )

    def _stage_to_canvas(self, packed: np.ndarray) -> np.ndarray:
        """Copy an off-size ``(h, w, 4)`` uint8 view into the top-left of the canvas staging array."""
        h, w = packed.shape[:2]
        if (w, h) == (self.width, self.height):
            return packed
        if self._staging is None:
            self._staging = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self._staging[:h, :w] = packed
        return self._staging

    def set_image(self, rgb: np.ndarray) -> None:
        """Upload ``(H, W, 3)`` sRGB into the owned target and make it active."""
        assert rgb.ndim == 3 and rgb.shape[2] == 3, (
            f"target shape {rgb.shape} != (H, W, 3)")
        self._validate_size(rgb.shape[0], rgb.shape[1])
        packed = srgb01_to_u8(self._with_alpha(rgb))
        self._owned.copy_from_numpy(self._stage_to_canvas(packed))
        self.active = self._owned
        self.masked = False
        self._pending = None

    def pack(self, image: np.ndarray) -> np.ndarray:
        """CPU half of :meth:`create` (pure numpy, so it can run on a thread pool)."""
        if image.ndim == 3 and image.shape[2] == 4:
            self._validate_size(image.shape[0], image.shape[1])
            return srgb01_to_u8(image)
        assert image.ndim == 3 and image.shape[2] == 3, (
            f"target shape {image.shape} != (H, W, 3)")
        self._validate_size(image.shape[0], image.shape[1])
        return srgb01_to_u8(self._with_alpha(image))

    def upload(self, packed: np.ndarray) -> spy.Texture:
        """GPU half of :meth:`create`; must run on the device's thread."""
        h, w = int(packed.shape[0]), int(packed.shape[1])
        self._validate_size(h, w)
        texture = self._device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba8_unorm,
            width=w, height=h,
            usage=_TEXTURE_USAGE,
            label="target_image_cached",
        )
        texture.copy_from_numpy(packed)
        return texture

    def create(self, image: np.ndarray) -> spy.Texture:
        """A new target texture from ``(H, W, 3)`` RGB or ``(H, W, 4)`` RGBA."""
        return self.upload(self.pack(image))

    def select(self, target: spy.Texture | np.ndarray, *, masked: bool = False) -> None:
        """Bind a pre-uploaded texture, or stream a packed image with the next loss."""
        self.masked = masked
        if isinstance(target, np.ndarray):
            self._pending = target
            self.active = self._owned
        else:
            self._pending = None
            self.active = target

    def flush(self) -> None:
        """Upload a streamed target into the owned texture (inside the active batch)."""
        if self._pending is not None:
            self._commands.upload_texture(self._owned, self._stage_to_canvas(self._pending))
            self._pending = None

    def structure_texture(self, builder, *,
                          width: int | None = None,
                          height: int | None = None) -> spy.Texture:
        """Structure field of the streamed active target, derived on the GPU by
        ``builder.record(source, destination)``."""
        if self._structure is None:
            self._structure = self._device.create_texture(
                type=spy.TextureType.texture_2d, format=spy.Format.rgba16_float,
                width=self.width, height=self.height, usage=_TEXTURE_USAGE,
                label="structure_tensor_streamed")
        if builder.commands is self._commands:
            builder.record(self.active, self._structure, width=width, height=height, masked=self.masked)
        else:
            with builder.commands.attached(self._commands.batch):
                builder.record(self.active, self._structure, width=width, height=height, masked=self.masked)
        return self._structure

    def _with_alpha(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        return np.concatenate([rgb, np.ones((h, w, 1), rgb.dtype)], axis=-1)
