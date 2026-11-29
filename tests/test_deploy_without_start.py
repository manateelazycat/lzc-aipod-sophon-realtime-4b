import copy
import threading
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

from control import app
from control import deployment_resources as resources


class DeployWithoutStartTests(unittest.TestCase):
    def test_deploy_without_start_contract_on_orin_and_thor(self):
        self.assertTrue(app.descriptor()["capabilities"]["deployWithoutStart"])
        host_busy = Mock(return_value={"services": {"other-model": {}, "own-456": {}, "traefik": {}}})
        for profile, total_mem in (("AGX Orin", 64 << 30), ("AGX Thor", 128 << 30)):
            with self.subTest(device=profile):
                base = {
                    "requiredMemoryBytes": 9 << 30,
                    "availableMemoryBytes": 0,
                    "requiredDiskBytes": 10 << 30,
                    "availableDiskBytes": 100 << 30,
                    "resources": {
                        "memoryAvailableBytes": 0,
                        "memoryTotalBytes": total_mem,
                        "diskAvailableKnown": True,
                    },
                }
                req = resources.assess(base, "u", "s", host_busy, lambda s: "/devices/" + s, "own-123", auto_start=False)
                self.assertFalse(req["blocked"])
                self.assertFalse(req["requiresConfirmation"])
                self.assertEqual(req["protectedProcessIds"], [])

                rid = f"nostart-{profile.lower().replace(' ', '-')}"
                record = {
                    "id": rid, "userId": "u", "serialNumber": "s",
                    "parameters": app.settings({}), "autoStart": False,
                    "hasService": False, "serviceId": "svc-test",
                    "status": "queued", "logs": [],
                }
                host_mock = Mock(return_value={
                    "artifactDownloader": "aria2",
                    "capabilities": {"artifactDownload": True, "selectiveProcessStop": True},
                    "ready": True, "diskUsageBytes": 5 << 30, "reclaimableBytes": 5 << 30,
                })
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(app.RECORDS, {rid: record}))
                    stack.enter_context(patch.object(app, "persist"))
                    stack.enter_context(patch.object(app, "requirements", return_value={"blocked": False}))
                    stack.enter_context(patch.object(app, "host", host_mock))
                    stack.enter_context(patch.object(app, "device", return_value={"model": f"NVIDIA Jetson {profile}", "name": profile, "ip": "192.0.2.1"}))
                    stack.enter_context(patch.object(app, "runtime", return_value={"image": "runtime", "size": 2 << 30, "tier": "standard"}))
                    stack.enter_context(patch.object(app, "files", return_value={}))
                    stack.enter_context(patch.object(app, "import_image"))
                    if hasattr(app, "compose"):
                        stack.enter_context(patch.object(app, "compose", return_value={}))
                    upl = stack.enter_context(patch.object(app, "upload_model", return_value="/model/root"))
                    rel = stack.enter_context(patch.object(app, "release_resources"))
                    dep = stack.enter_context(patch.object(app, "deploy_service"))
                    app.run(rid, threading.Event())
                    upl.assert_called_once()
                    rel.assert_not_called()
                    dep.assert_not_called()
                    self.assertEqual(app.RECORDS[rid]["status"], "stopped")
                    self.assertEqual(app.RECORDS[rid]["progress"], 100)
                    self.assertTrue(app.RECORDS[rid]["hasService"])
                    self.assertTrue(bool(app.RECORDS[rid].get("apiUrl")))
                    self.assertFalse(app.RECORDS[rid]["apiAccessible"])
                self.assertFalse(any(
                    c.args[1] == "POST" and (c.args[2].endswith("/process/stop") or c.args[2].endswith("/services/deploy"))
                    for c in host_mock.call_args_list
                ))


if __name__ == "__main__":
    unittest.main()
