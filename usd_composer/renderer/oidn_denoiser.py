"""Intel Open Image Denoise (OIDN) CUDA / CPU AVX2 Hybrid Denoiser for RTX Mode."""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional, Tuple
import numpy as np

_LOGGER = logging.getLogger(__name__)


class OIDNDenoiser:
    """Asynchronous Intel OIDN 2.x denoiser preferring CUDA GPU with automatic CPU fallback."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._worker: Optional[threading.Thread] = None
        self._stop_flag: bool = False

        self._device = None
        self._filter = None
        self._buf_color = None
        self._buf_albedo = None
        self._buf_normal = None
        self._buf_output = None
        self._buf_w: int = 0
        self._buf_h: int = 0
        self._shared_filter = None
        self._shared_bufs: Optional[tuple] = None
        self._shared_key: Optional[tuple] = None
        self._is_cuda: bool = False
        self._init_attempted: bool = False
        self.is_available: bool = False
        self.backend_label: str = "Unavailable"
        self.last_denoise_ms: float = 0.0

        self._generation: int = 0
        self._busy: bool = False
        self._pending_job: Optional[tuple] = None
        self._ready_result: Optional[tuple] = None

    def _ensure_device(self, force_cpu: bool = False) -> bool:
        if force_cpu and self._is_cuda and self._device is not None:
            self._release_filter_and_buffers()
            try:
                self._device.release()
            except Exception as _exc:
                _LOGGER.debug("OIDN CUDA device release for CPU fallback: %s", _exc)
            self._device = None
            self._is_cuda = False
            self._init_attempted = False
            self.is_available = False
        if self._init_attempted:
            return self.is_available
        self._init_attempted = True
        try:
            import pyoidn
        except Exception as e:
            self.backend_label = f"Unavailable ({e})"
            self.is_available = False
            return False

        dev = None
        is_cuda = False
        if not force_cpu:
            try:
                if pyoidn.Device.is_cuda_available():
                    cand = pyoidn.Device(pyoidn.OIDN_DEVICE_TYPE_CUDA)
                    cand.commit()
                    if cand.get_error() is None:
                        dev = cand
                        is_cuda = True
                    else:
                        cand.release()
            except Exception:
                dev = None
                is_cuda = False

        if dev is None:
            try:
                if pyoidn.Device.is_cpu_available():
                    cand = pyoidn.Device(pyoidn.OIDN_DEVICE_TYPE_CPU)
                    cand.commit()
                    if cand.get_error() is None:
                        dev = cand
                        is_cuda = False
                    else:
                        cand.release()
            except Exception:
                dev = None

        if dev is None:
            self.backend_label = "OIDN Init Failed"
            self.is_available = False
            return False

        self._device = dev
        self._is_cuda = is_cuda
        self.is_available = True
        self.backend_label = "OIDN CUDA" if is_cuda else "OIDN CPU"
        return True

    def release_cuda_workspace(self) -> None:
        """Releases CUDA OIDN buffers and device arena cleanly without shutting down the worker thread."""
        with self._lock:
            self._release_filter_and_buffers()
            if self._device is not None and self._is_cuda:
                try:
                    self._device.release()
                except Exception as _exc:
                    _LOGGER.debug("OIDN CUDA release error: %s", _exc)
                self._device = None
                self._is_cuda = False
                self._init_attempted = False
                self.is_available = False

    def _release_filter_and_buffers(self):
        for attr in ("_buf_color", "_buf_albedo", "_buf_normal", "_buf_output", "_filter", "_shared_filter"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.release()
                except Exception as _exc:
                    _LOGGER.debug("OIDN %s release error: %s", attr, _exc)
                setattr(self, attr, None)
        if self._shared_bufs is not None:
            for b in self._shared_bufs:
                if b is not None:
                    try:
                        b.release()
                    except Exception as _exc:
                        _LOGGER.debug("OIDN shared buffer release error: %s", _exc)
            self._shared_bufs = None
        self._shared_key = None
        self._buf_w = 0
        self._buf_h = 0

    def is_cuda_shared_supported(self) -> bool:
        if not self._ensure_device():
            return False
        if not self._is_cuda:
            return False
        try:
            import pyoidn
            return hasattr(pyoidn.Buffer, "shared")
        except Exception:
            return False

    def denoise_cuda_shared_sync(
        self,
        col_ptr: int,
        alb_ptr: int,
        nrm_ptr: int,
        out_ptr: int,
        w: int,
        h: int,
    ) -> bool:
        """Zero-copy GPU OIDN denoise directly from CUDA device pointers (0% CPU readback)."""
        if not self.is_cuda_shared_supported() or w <= 0 or h <= 0:
            return False
        import pyoidn

        key = (int(col_ptr), int(alb_ptr), int(nrm_ptr), int(out_ptr), int(w), int(h))
        nbytes = int(w) * int(h) * 3 * 4
        with self._lock:
            t0 = time.perf_counter()
            created_shared = []
            try:
                if self._shared_key != key or self._shared_filter is None:
                    if self._shared_filter is not None:
                        try:
                            self._shared_filter.release()
                        except Exception as _exc:
                            _LOGGER.debug("OIDN shared filter release error: %s", _exc)
                        self._shared_filter = None
                    if self._shared_bufs is not None:
                        for b in self._shared_bufs:
                            if b is not None:
                                try:
                                    b.release()
                                except Exception as _exc:
                                    _LOGGER.debug("OIDN shared buffer cleanup error: %s", _exc)
                        self._shared_bufs = None

                    b_col = pyoidn.Buffer.shared(self._device, int(col_ptr), nbytes)
                    created_shared.append(b_col)
                    b_alb = pyoidn.Buffer.shared(self._device, int(alb_ptr), nbytes)
                    created_shared.append(b_alb)
                    b_nrm = pyoidn.Buffer.shared(self._device, int(nrm_ptr), nbytes)
                    created_shared.append(b_nrm)
                    b_out = pyoidn.Buffer.shared(self._device, int(out_ptr), nbytes)
                    created_shared.append(b_out)
                    flt = pyoidn.Filter(self._device, pyoidn.OIDN_FILTER_TYPE_RT)
                    created_shared.append(flt)
                    flt.set_bool("hdr", True)
                    flt.set_bool("cleanAux", False)
                    flt.set_image("color", b_col, pyoidn.OIDN_FORMAT_FLOAT3, width=int(w), height=int(h))
                    flt.set_image("albedo", b_alb, pyoidn.OIDN_FORMAT_FLOAT3, width=int(w), height=int(h))
                    flt.set_image("normal", b_nrm, pyoidn.OIDN_FORMAT_FLOAT3, width=int(w), height=int(h))
                    flt.set_image("output", b_out, pyoidn.OIDN_FORMAT_FLOAT3, width=int(w), height=int(h))
                    flt.commit()
                    err = self._device.get_error()
                    if err is not None:
                        raise RuntimeError(str(err))
                    self._shared_bufs = (b_col, b_alb, b_nrm, b_out)
                    self._shared_filter = flt
                    self._shared_key = key
                    created_shared.clear()

                self._shared_filter.execute()
                self._device.wait()
                err = self._device.get_error()
                if err is not None:
                    return False
                self.last_denoise_ms = max(0.05, (time.perf_counter() - t0) * 1000.0)
                self.backend_label = "OIDN CUDA (Zero-Copy)"
                return True
            except Exception as _exc:
                _LOGGER.warning("OIDN CUDA shared denoise failed: %s", _exc)
                for obj in reversed(created_shared):
                    try:
                        obj.release()
                    except Exception as _rel_exc:
                        _LOGGER.debug("OIDN cleanup error: %s", _rel_exc)
                self._shared_key = None
                return False

    def _ensure_buffers(self, w: int, h: int) -> bool:
        if not self._ensure_device():
            return False
        if self._filter is not None and self._buf_w == w and self._buf_h == h:
            return True
        import pyoidn

        self._release_filter_and_buffers()
        nbytes = int(w) * int(h) * 3 * 4
        storage = pyoidn.OIDN_STORAGE_DEVICE if self._is_cuda else pyoidn.OIDN_STORAGE_HOST
        created_objs = []
        try:
            b_col = pyoidn.Buffer(self._device, nbytes, storage)
            created_objs.append(b_col)
            b_alb = pyoidn.Buffer(self._device, nbytes, storage)
            created_objs.append(b_alb)
            b_nrm = pyoidn.Buffer(self._device, nbytes, storage)
            created_objs.append(b_nrm)
            b_out = pyoidn.Buffer(self._device, nbytes, storage)
            created_objs.append(b_out)
            flt = pyoidn.Filter(self._device, pyoidn.OIDN_FILTER_TYPE_RT)
            created_objs.append(flt)
            flt.set_bool("hdr", True)
            flt.set_bool("cleanAux", False)
            flt.set_image("color", b_col, pyoidn.OIDN_FORMAT_FLOAT3, width=int(w), height=int(h))
            flt.set_image("albedo", b_alb, pyoidn.OIDN_FORMAT_FLOAT3, width=int(w), height=int(h))
            flt.set_image("normal", b_nrm, pyoidn.OIDN_FORMAT_FLOAT3, width=int(w), height=int(h))
            flt.set_image("output", b_out, pyoidn.OIDN_FORMAT_FLOAT3, width=int(w), height=int(h))
            flt.commit()
            err = self._device.get_error()
            if err is not None:
                raise RuntimeError(str(err))
            self._buf_color = b_col
            self._buf_albedo = b_alb
            self._buf_normal = b_nrm
            self._buf_output = b_out
            self._filter = flt
            self._buf_w = int(w)
            self._buf_h = int(h)
            created_objs.clear()
            return True
        except Exception as _exc:
            _LOGGER.warning("OIDN buffer allocation failed (%dx%d): %s", w, h, _exc)
            for obj in reversed(created_objs):
                try:
                    obj.release()
                except Exception as _rel_exc:
                    _LOGGER.debug("OIDN cleanup error: %s", _rel_exc)
            self._release_filter_and_buffers()
            return False

    def denoise_sync(
        self,
        accum_rgba: np.ndarray,
        albedo_rgba: np.ndarray,
        gbuf_rgba: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Synchronously denoises HDR image buffers and returns an (H, W, 4) float32 RGBA array."""
        if accum_rgba is None or accum_rgba.ndim != 3:
            return None
        h, w = int(accum_rgba.shape[0]), int(accum_rgba.shape[1])
        if w <= 0 or h <= 0:
            return None

        col_rgb, alb_rgb, nrm_rgb = self._prepare_aov_arrays(accum_rgba, albedo_rgba, gbuf_rgba)

        with self._lock:
            if not self._ensure_buffers(w, h):
                return None
            t0 = time.perf_counter()
            nbytes = col_rgb.nbytes
            self._buf_color.write(0, nbytes, col_rgb)
            self._buf_albedo.write(0, nbytes, alb_rgb)
            self._buf_normal.write(0, nbytes, nrm_rgb)
            self._filter.execute()
            self._device.wait()
            err = self._device.get_error()
            if err is not None:
                return None
            out_rgb = np.empty((h, w, 3), dtype=np.float32)
            self._buf_output.read(0, nbytes, out_rgb)
            self.last_denoise_ms = max(0.05, (time.perf_counter() - t0) * 1000.0)

        out_rgba = np.ones((h, w, 4), dtype=np.float32)
        out_rgba[..., :3] = np.maximum(out_rgb, 0.0)
        return np.ascontiguousarray(out_rgba, dtype=np.float32)

    @staticmethod
    def _prepare_aov_arrays(
        accum_rgba: np.ndarray,
        albedo_rgba: np.ndarray,
        gbuf_rgba: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Prepares clean contiguous float32 RGB Beauty, Albedo, and World Normal buffers for OIDN."""
        col_rgb = np.nan_to_num(accum_rgba[..., :3], nan=0.0, posinf=65504.0, neginf=0.0)
        col_rgb = np.ascontiguousarray(np.maximum(col_rgb, 0.0), dtype=np.float32)

        cov = np.clip(albedo_rgba[..., 3:4], 0.0, 1.0)
        alb_raw = np.clip(np.nan_to_num(albedo_rgba[..., :3], nan=0.0), 0.0, 1.0)
        alb_rgb = np.ascontiguousarray(np.where(cov > 0.02, alb_raw, 0.0), dtype=np.float32)

        valid_depth = gbuf_rgba[..., 3:4] > 0.0
        nrm_raw = np.nan_to_num(gbuf_rgba[..., :3] * 2.0 - 1.0, nan=0.0)
        nrm_len = np.linalg.norm(nrm_raw, axis=-1, keepdims=True)
        nrm_unit = np.where(nrm_len > 1e-4, nrm_raw / np.maximum(nrm_len, 1e-4), 0.0)
        nrm_rgb = np.ascontiguousarray(np.where(valid_depth, nrm_unit, 0.0), dtype=np.float32)
        return col_rgb, alb_rgb, nrm_rgb

    def _ensure_worker_started(self):
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_flag = False
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="OIDNDenoiseWorker")
        self._worker.start()

    def _worker_loop(self):
        while True:
            with self._lock:
                while self._pending_job is None and not self._stop_flag:
                    self._cond.wait()
                if self._stop_flag:
                    return
                job = self._pending_job
                self._pending_job = None
                self._busy = True

            gen_id, sample_count, accum_rgba, albedo_rgba, gbuf_rgba = job
            out_rgba = None
            try:
                # Bail early if camera moved or scene invalidated before GPU execution
                if gen_id == self._generation:
                    out_rgba = self.denoise_sync(accum_rgba, albedo_rgba, gbuf_rgba)
            except Exception:
                out_rgba = None

            with self._lock:
                if out_rgba is not None and gen_id == self._generation:
                    h, w = int(out_rgba.shape[0]), int(out_rgba.shape[1])
                    self._ready_result = (gen_id, w, h, int(sample_count), out_rgba)
                if self._pending_job is None:
                    self._busy = False

    def submit_async(
        self,
        generation: int,
        sample_count: int,
        accum_rgba: np.ndarray,
        albedo_rgba: np.ndarray,
        gbuf_rgba: np.ndarray,
        force_cpu: bool = False,
    ) -> bool:
        """Queues non-blocking background OIDN execution, dropping stale intermediate frames."""
        with self._lock:
            if not self._ensure_device(force_cpu=force_cpu):
                return False
            self._ensure_worker_started()
            self._generation = int(generation)
            self._pending_job = (int(generation), int(sample_count), accum_rgba, albedo_rgba, gbuf_rgba)
            self._busy = True
            self._cond.notify_all()
        return True

    def invalidate(self) -> int:
        """Cancels pending/stale results cleanly after camera move or scene reset."""
        with self._lock:
            self._generation += 1
            self._pending_job = None
            self._ready_result = None
            return self._generation

    def is_busy(self) -> bool:
        with self._lock:
            return bool(self._busy or self._pending_job is not None)

    def consume_ready(self, expected_generation: int, w: int, h: int) -> Optional[Tuple[int, np.ndarray]]:
        """Pops latest completed result matching current generation and viewport dimensions."""
        with self._lock:
            res = self._ready_result
            if res is None:
                return None
            self._ready_result = None
        gen_id, rw, rh, smp, out_rgba = res
        if gen_id != int(expected_generation) or rw != int(w) or rh != int(h):
            return None
        return smp, out_rgba

    def destroy(self):
        with self._lock:
            self._stop_flag = True
            self._pending_job = None
            self._ready_result = None
            self._cond.notify_all()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
        self._worker = None
        with self._lock:
            self._release_filter_and_buffers()
            if self._device is not None:
                try:
                    self._device.release()
                except Exception:
                    pass
                self._device = None
            self._init_attempted = False
            self.is_available = False
