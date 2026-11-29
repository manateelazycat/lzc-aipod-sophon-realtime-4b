"""Keep preparation read-only; release explicitly approved resources at startup."""
import re
import time

from fastapi import HTTPException

_INFRA = re.compile(r"traefik|caddy|postgres|lzc[-_]?ai[-_]?agent|serviceforward|service[-_]?forward|network|cluster|oom|thermal|monitor|jtop", re.I)


def parse_auto_start(value, default=True):
    if value is None:
        return bool(default)
    if type(value) is bool:
        return value
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower == "":
            return bool(default)
        if lower in ("true", "1"):
            return True
        if lower in ("false", "0"):
            return False
    raise HTTPException(400, "Invalid autoStart value")


def authorization(body):
    body = body or {}
    for key in ("stopExisting", "stopProtected"):
        if key in body and type(body[key]) is not bool:
            raise HTTPException(400, "Invalid stop confirmation")
    ids = body.get("protectedProcessIds", [])
    if not isinstance(ids, list) or len(ids) > 100 or any(
        not isinstance(v, str) or not v or len(v) > 200 or any(ord(c) < 32 for c in v) for v in ids
    ):
        raise HTTPException(400, "Invalid protected process identifiers")
    return {"stopProtected": body.get("stopProtected", False), "protectedProcessIds": sorted(set(ids))}


def assess(req, uid, serial, host, device_path, own_service, auto_start=True):
    req = dict(req)
    resources = req.get("resources", {})
    status = req.pop("_processStatus", None)
    if status is None:
        status = host(uid, "GET", device_path(serial) + "/process/status")
    services = status.get("services", {})
    physical = max(0, int(resources.get("memoryAvailableBytes", req.get("availableMemoryBytes", 0))))
    own_memory = max(0, int(services.get(own_service, {}).get("memoryUsage", 0)))
    available = max(int(req.get("availableMemoryBytes", 0)), physical + own_memory)
    total = int(resources.get("memoryTotalBytes", 0))
    if total:
        available = min(total, available)
    required = int(req.get("requiredMemoryBytes", 0))
    insufficient = available < required
    prefix = own_service.rsplit("-", 1)[0] + "-"
    endpoint = {name for name in services if name != own_service and name.startswith(prefix)}
    candidates = {name for name in services if name != own_service and not _INFRA.search(name)}
    candidates.update(p["pkgId"] for p in status.get("ollamaPs", []) if p.get("pkgId") and not _INFRA.search(p["pkgId"]))
    selected = sorted(endpoint | (candidates if insufficient else set())) if auto_start else []
    disk_bad = resources.get("diskAvailableKnown", False) and int(req.get("availableDiskBytes", 0)) < int(req.get("requiredDiskBytes", 0))
    impossible = bool(total and total < required)
    intrinsic = [reason for reason in req.get("blockReasons", []) if not any(token in reason.lower() for token in ("insufficient available memory", "insufficient available disk", "occupies this endpoint"))]
    if not auto_start:
        blocked = disk_bad or impossible or bool(intrinsic)
        reasons = list(intrinsic)
        if impossible:
            reasons.append("Insufficient total device memory capacity")
        if disk_bad:
            reasons.append("Insufficient available disk space")
        req.update(blocked=blocked, requiresStop=False, requiresConfirmation=False,
                   protectedProcessIds=[], blockReasons=reasons, insufficientMemory=impossible,
                   availableMemoryBytes=available, physicalAvailableMemoryBytes=physical, ownServiceMemoryReuseBytes=own_memory,
                   resourceReleaseStage="starting", physicalCapacityInsufficient=impossible, preparationBlocked=bool(intrinsic))
        return req
    blocked = insufficient or bool(endpoint) or disk_bad or impossible or bool(intrinsic)
    reasons = list(intrinsic)
    if insufficient:
        reasons.append("Insufficient available memory; release confirmed model services before startup")
    if endpoint:
        reasons.append("Another model deployment occupies this endpoint")
    if disk_bad:
        reasons.append("Insufficient available disk space")
    req.update(blocked=blocked, requiresStop=bool(selected), requiresConfirmation=bool(selected) and not disk_bad and not impossible and not intrinsic,
               protectedProcessIds=selected, blockReasons=reasons, insufficientMemory=insufficient,
               availableMemoryBytes=available, physicalAvailableMemoryBytes=physical, ownServiceMemoryReuseBytes=own_memory,
               resourceReleaseStage="starting", physicalCapacityInsufficient=impossible, preparationBlocked=bool(intrinsic))
    return req


def authorize(req, approval):
    if not req.get("blocked"):
        return req
    ids = set(req.get("protectedProcessIds", []))
    if not req.get("requiresConfirmation") or not ids or not approval.get("stopProtected") or not ids.issubset(approval.get("protectedProcessIds", [])):
        raise HTTPException(409, req)
    return req


def release(uid, serial, params, approval, requirements, host, device_path, check, event, update, rid):
    check(event)
    req = dict(requirements(uid, serial, params))
    # Disk preparation has completed. Do not demand the same staging space twice.
    req["blocked"] = req.get("insufficientMemory", False) or bool(req.get("protectedProcessIds")) or req.get("physicalCapacityInsufficient", False) or req.get("preparationBlocked", False)
    req["requiresConfirmation"] = bool(req.get("protectedProcessIds")) and not req.get("physicalCapacityInsufficient", False) and not req.get("preparationBlocked", False)
    authorize(req, approval)
    ids = req.get("protectedProcessIds", [])
    if not ids:
        return req
    caps = host(uid, "GET", "/capabilities")
    if not caps.get("capabilities", {}).get("selectiveProcessStop"):
        raise RuntimeError("Selective process stopping is required")
    check(event)
    update(rid, message="Preparation complete; releasing confirmed model resources before startup")
    host(uid, "POST", device_path(serial) + "/process/stop", {"packageIds": ids})
    deadline = time.monotonic() + 120
    while True:
        check(event)
        status = host(uid, "GET", device_path(serial) + "/process/status")
        running = set(status.get("services", {})) | {p.get("pkgId") for p in status.get("ollamaPs", [])}
        resources = host(uid, "GET", device_path(serial) + "/resources")
        own_memory = max(0, int(status.get("services", {}).get(approval.get("serviceId", ""), {}).get("memoryUsage", 0)))
        if not set(ids) & running and int(resources.get("memoryAvailableBytes", 0)) + own_memory >= int(req.get("requiredMemoryBytes", 0)):
            return req
        if time.monotonic() >= deadline:
            raise RuntimeError("Confirmed services stopped but memory is still insufficient")
        if event.wait(1):
            check(event)
