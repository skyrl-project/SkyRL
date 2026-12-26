"""Self-retiring LIBFABRIC shim for Ray RDT on EFA fabrics.

Ray <= 2.56 hardcodes NIXL's UCX backend (``nixl_agent_config(backends=["UCX"])``),
which has no working EFA data path. Upstream fixed this with auto-selection
(ray-project/ray#62339, post-2.56); until SkyRL's pin includes it, this shim
patches ``NixlTensorTransport.get_nixl_agent`` to select LIBFABRIC when EFA
devices are present. It is a no-op when the installed Ray already has the
upstream fix (``_is_efa_available`` on the module) or on non-EFA nodes.

Call ``ensure_ray_rdt_libfabric()`` in every process type that creates a NIXL
agent: the RDT producer server and the vLLM inference workers.

The same call logs a warning when the node's libfabric is older than 2.6.0amzn1.0
(see ``warn_if_libfabric_completes_reads_early``). That check does not retire.
"""

import ctypes
import glob
import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

# ``enum fi_type`` value that makes ``fi_tostr`` return the library's build version, e.g. "2.4.0amzn1.0".
_FI_TYPE_VERSION = 18
_warned_libfabric = False


def _efa_present() -> bool:
    if glob.glob("/sys/class/net/efa*"):
        return True
    for ib_dev in glob.glob("/sys/class/infiniband/*"):
        try:
            driver = os.path.realpath(os.path.join(ib_dev, "device", "driver"))
        except OSError:
            continue
        if os.path.basename(driver) == "efa":
            return True
    return False


def libfabric_version() -> Optional[str]:
    """The build version of the ``libfabric.so.1`` the loader resolves (the one NIXL's LIBFABRIC plugin loads), or
    ``None`` when it cannot be read. ``fi_tostr`` only formats a string; it does not initialize a provider."""
    try:
        lib = ctypes.CDLL("libfabric.so.1")
        lib.fi_tostr.restype = ctypes.c_char_p
        lib.fi_tostr.argtypes = [ctypes.c_void_p, ctypes.c_int]
        unused = ctypes.c_int(0)  # fi_tostr rejects a NULL data pointer, also for the version
        raw = lib.fi_tostr(ctypes.byref(unused), _FI_TYPE_VERSION)
    except (OSError, AttributeError):
        return None
    text = raw.decode(errors="replace").strip() if raw else ""
    return text if re.match(r"\d+\.\d+\.\d+", text) else None


def libfabric_has_async_cuda_ipc_copy(version: str) -> bool:
    """Whether this libfabric completes a same-host CUDA read only after its copy has finished
    (ofiwg/libfabric#12451): upstream from 2.7.0, the AWS fork (``amzn`` builds) from 2.6.0amzn1.0.

    Every later release counts as fixed. Upstream 2.6.0 does not have the change, so a 2.6.x build with no ``amzn``
    suffix counts as not fixed."""
    match = re.match(r"(\d+)\.(\d+)\.\d+(.*)", version)
    if not match:
        return False
    release = (int(match.group(1)), int(match.group(2)))
    if release == (2, 6):
        return "amzn" in match.group(3)
    return release >= (2, 7)


def warn_if_libfabric_completes_reads_early() -> None:
    """Log a warning, one time per process, when a ``sharded_rdt`` pull on this node can return before its bytes
    have arrived.

    libfabric before 2.6.0amzn1.0 hands a read between two processes on one EFA host to its shm provider, which
    reports the read complete while its GPU-to-GPU copy still runs. NIXL then reports DONE, Ray's wait returns, and
    the engine scatters a receive slot that still holds old bytes: the engine ends up with wrong weights and no
    error (https://github.com/skyrl-project/SkyRL/issues/2850). ``FI_EFA_ENABLE_SHM_TRANSFER=0`` keeps same-host
    reads off the shm provider, so the warning is not logged with it.
    """
    global _warned_libfabric
    if _warned_libfabric or not _efa_present():
        return
    if os.environ.get("FI_EFA_ENABLE_SHM_TRANSFER", "").strip() == "0":
        return
    version = libfabric_version()
    if version is None or libfabric_has_async_cuda_ipc_copy(version):
        return
    _warned_libfabric = True
    logger.warning(
        f"[sharded_rdt] libfabric {version} on this node can report a same-host GPU read complete before its bytes "
        "arrive. An inference engine on the same host as its trainer rank can then load wrong weights, with no "
        "error (https://github.com/skyrl-project/SkyRL/issues/2850). Fix: install aws-efa-installer >= 1.50.0 "
        "(libfabric >= 2.6.0amzn1.0) in the node image. Workaround: export FI_EFA_ENABLE_SHM_TRANSFER=0 before "
        "the training command; SkyRL forwards it to the trainer and inference engine workers."
    )


def ensure_ray_rdt_libfabric() -> None:
    try:
        import ray.experimental.rdt.nixl_tensor_transport as t
    except Exception:  # noqa: BLE001 - no ray/rdt in this process
        return
    warn_if_libfabric_completes_reads_early()
    if hasattr(t, "_is_efa_available"):
        return  # upstream #62339 present (or file already patched)
    cls = t.NixlTensorTransport
    if getattr(cls, "_skyrl_libfabric_shim", False):
        return
    if not _efa_present():
        return

    def get_nixl_agent(self):  # mirrors Ray 2.56's method, backend swapped
        if self._nixl_agent is not None:
            return self._nixl_agent
        import uuid

        import ray
        from nixl._api import nixl_agent, nixl_agent_config

        actor_id = ray.get_runtime_context().get_actor_id() or f"RAY-DRIVER-{uuid.uuid4()}"
        self._nixl_agent = nixl_agent(actor_id, nixl_agent_config(backends=["LIBFABRIC"]))
        print("[rdt-libfabric-shim] NIXL agent created with LIBFABRIC backend", flush=True)
        return self._nixl_agent

    cls.get_nixl_agent = get_nixl_agent
    cls._skyrl_libfabric_shim = True
    logger.info("[rdt-libfabric-shim] patched Ray RDT NIXL backend to LIBFABRIC (EFA)")
