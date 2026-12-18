"""Offline upgrade contracts. Docker and the GPU kernel are simulated."""
import ast
import hashlib
import tempfile
import json
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import deploy as d
import offline_upgrade as u
import launch
import check_api

try:
    import torch
except ImportError:
    torch = None


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        self.lock = d.vendor_check()
        self.src = "sha256:" + "1" * 64
        self.new = "sha256:" + "2" * 64
        self.cid = "3" * 64
        self.calls = []
        self.images = {u.BASES[0]: self.info(False), self.new: self.info(True)}

    def info(self, patched):
        labels = {"deployment.recipe.revision": self.lock["commit"]}
        if patched:
            labels.update({"deployment.bundle.sha256": d.recipe_hash(),
                           "deployment.sm120.prefill": self.lock["files"][u.RUNTIME]["commit"]})
        return {"Id": self.new if patched else self.src, "Os": "linux", "Architecture": "amd64",
                "Config": {"Entrypoint": ["python3", "-u", "/opt/dsv41/launch.py"], "Labels": labels,
                           "Env": [f"{k}={v}" for k, v in d.load_profile().items()]}}

    def run_upgrade(self, fail=None, **kwargs):
        def docker(cmd):
            self.calls.append(cmd)
            if cmd[1] == fail:
                raise d.DeployError("test failure")
            return types.SimpleNamespace(stdout={"create": self.cid, "commit": self.new}.get(cmd[1], ""))
        with mock.patch.object(d, "run", side_effect=docker), mock.patch.object(
                d, "inspect_image", side_effect=self.images.get), mock.patch.object(d, "log"):
            u.upgrade(**kwargs)

    def test_no_registry_no_live_container_no_old_tag_write(self):
        self.run_upgrade()
        self.assertEqual([c[1] for c in self.calls], ["run", "create", "cp", "cp", "cp",
                                                     "commit", "rm", "run", "image"])
        for cmd in self.calls:
            if cmd[1] in ("run", "create"):
                self.assertIn("--pull=never", cmd)
                self.assertIn("--network=none", cmd)
                self.assertNotIn("--gpus", cmd)
            if cmd[1] == "cp":
                self.assertTrue(cmd[-1].startswith(self.cid + ":"))
        self.assertEqual(self.calls[1][-1], self.src)
        self.assertEqual(self.calls[-1], ["docker", "image", "tag", self.new, d.IMAGE])
        self.assertIn(self.lock["files"][u.RUNTIME]["previous_sha256"], self.calls[0][-1])
        self.assertIn(self.lock["files"][u.RUNTIME]["sha256"], self.calls[-2][-1])

    def test_failure_cleanup_and_no_tag(self):
        for failed in ("cp", "commit"):
            self.calls.clear()
            with self.assertRaises(d.DeployError):
                self.run_upgrade(fail=failed)
            self.assertEqual(self.calls[-1], ["docker", "rm", "-v", self.cid])
        self.images[self.new]["Config"]["Env"] = []
        with self.assertRaises(d.DeployError):
            self.run_upgrade()
        self.assertFalse(any("tag" in cmd for cmd in self.calls))

    def test_checks_and_repeats_are_read_only(self):
        self.run_upgrade(check_only=True)
        self.images[d.IMAGE] = self.info(True)
        self.run_upgrade()
        self.assertEqual([c[1] for c in self.calls], ["run", "run"])
        self.images[d.IMAGE] = self.info(False)
        with self.assertRaises(d.DeployError):
            self.run_upgrade()
        self.images.clear()
        with self.assertRaises(d.DeployError):
            self.run_upgrade()

    def test_model_manifest_and_rendered_backend(self):
        files = json.loads((ROOT / "checkpoint-1214.json").read_bytes())
        self.assertEqual(len(files), 53)
        shards = [v for k, v in files.items() if k.endswith(".safetensors")]
        self.assertEqual(len(shards), 48)
        self.assertEqual(sum(v["size"] for v in shards), 510296712944)
        self.assertEqual(files["model.safetensors.index.json"]["sha256"],
                         "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e")
        self.assertEqual(launch.file_digest(ROOT / u.RUNTIME), self.lock["files"][u.RUNTIME]["sha256"])
        model = json.loads((ROOT / "gpustack/model.json").read_bytes())
        self.assertEqual(model["model_scope_model_id"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.assertEqual(model["env"], d.load_profile())
        with self.assertRaisesRegex(ValueError, "48"):
            launch.check_checkpoint(ROOT)

    def test_fast_and_full_checks_detect_different_failures(self):
        # A minimal snapshot with real Engram dimensions and tiny synthetic shard data.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = [f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)]
            index = {str(i): shards[i % 48] for i in range(96085 - 4)}
            for name in shards:
                (root / name).write_bytes(b"12345678")
            for name, layer, rows in ((shards[46], 1, 384006168), (shards[47], 14, 384016682)):
                prefix = f"layers.{layer}.engram.embed."
                index[prefix + "weight"] = index[prefix + "scale"] = name
                header = json.dumps({prefix + "weight": {"shape": [rows, 256], "dtype": "F8_E4M3"},
                                     prefix + "scale": {"shape": [rows, 8], "dtype": "F8_E8M0"}}).encode()
                (root / name).write_bytes(len(header).to_bytes(8, "little") + header)
            idx = root / "model.safetensors.index.json"
            idx.write_bytes(json.dumps({"weight_map": index}).encode())
            data = {f.name: {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
                             "size": f.stat().st_size} for f in root.iterdir()}
            (root / "checkpoint-1214.json").write_bytes(json.dumps(data).encode())
            with mock.patch.object(launch, "__file__", str(root / "launch.py")), mock.patch("builtins.print"):
                self.assertGreater(launch.check_checkpoint(root, True), 0)
                (root / shards[0]).write_bytes(b"87654321")
                self.assertGreater(launch.check_checkpoint(root), 0)
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch: model-00001"):
                    launch.check_checkpoint(root, True)
                idx.write_bytes(b" " * idx.stat().st_size)
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch: model.safetensors.index"):
                    launch.check_checkpoint(root)

    def test_long_prefill_must_pass(self):
        api = mock.Mock()
        def reply(n, content="42"):
            return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": n}}
        for r in (reply(64), reply(112, "42garbage"), reply(None)):
            api.request.side_effect = [reply(15), r]
            with self.assertRaises(d.DeployError):
                d.smoke_test(api, d.MODEL)
        api.request.side_effect = [reply(15), reply(65)]
        self.assertEqual(d.smoke_test(api, d.MODEL)["prompt_tokens"], [15, 65])

    def test_api_check_uses_fake_tool_results(self):
        def send(history, **kwargs):
            if "tools" in kwargs:
                if len(history) == 1:
                    return {"tool_calls": [{"id": name, "function": {"name": "get_count",
                            "arguments": json.dumps({"warehouse": name})}} for name in ("B", "A")]}, 170
                self.assertEqual([json.loads(x["content"])["count"] for x in history[-2:]], [17, 24])
                return {"content": "41"}, 240
            if history[0]["role"] == "system":
                return {"content": '{"ok":true}'}, 18
            return {"content": "ABCDEF12"}, 200
        with mock.patch.object(check_api.secrets, "token_hex", return_value="ABCDEF12"), mock.patch("builtins.print"):
            self.assertEqual(check_api.run(send), 0)


@unittest.skipIf(torch is None, "Optional PyTorch CPU test")
class MaskTests(unittest.TestCase):
    def test_primary_and_extra_lanes_are_masked_before_page_split_and_attention(self):
        # Execute the shipped function itself, substituting only page conversion and CUDA kernel.
        source = (ROOT / u.RUNTIME).read_bytes()
        tree = ast.parse(source)
        fn = next(f for f in tree.body if getattr(f, "name", "") == "_flash_mla_sm120_prefill")
        splitter, kernel = mock.Mock(side_effect=lambda data, *a, **kw: data), mock.Mock()
        env = dict(torch=torch, _split_kv_pages_to_64=splitter, _PBS_DST=64, _PBS_SRC=256)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), u.RUNTIME, "exec"), env)
        n = 65
        q = torch.empty((n, 1, 2, 8))
        idx = torch.arange(4, dtype=torch.int32).expand(n, 1, 4).clone() + 4
        lengths = torch.tensor([0, 2, 4, 1, 3] * 13, dtype=torch.int32)
        original = idx.clone()
        kv = torch.zeros((1, 256, 1, 8), dtype=torch.uint8)
        fake = types.SimpleNamespace(_sparse_mla_sm120_paged_attention=kernel)
        with mock.patch.dict(sys.modules, {"flashinfer.mla._sparse_mla_sm120": fake}):
            env[fn.name](q, kv, idx, lengths, None, 8, 1, kv, idx, 4 - lengths)
            for i, count in enumerate((lengths, 4 - lengths)):
                got = splitter.call_args_list[i].kwargs["touched_indices"]
                passed = kernel.call_args.kwargs["extra_indices"] if i else kernel.call_args.args[2]
                self.assertEqual(got.tolist(), [list(range(4, 4 + k)) + [-1] * (4 - k)
                                                for k in count.tolist()])
                self.assertTrue(torch.equal(got, passed))
            self.assertTrue(torch.equal(original, idx))
            env[fn.name](q, kv, idx.squeeze(1), None, None, 8, 1, None, None, None)
            self.assertTrue(torch.equal(kernel.call_args.args[2], idx.squeeze(1)))
            self.assertIsNone(kernel.call_args.kwargs["extra_indices"])


if __name__ == "__main__":
    unittest.main()
