"""Protocol tests that need no PyTorch: run with `python -m pytest` or
`python test_worker.py`."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "worker.py")


def run(lines):
    p = subprocess.run([sys.executable, "-I", "-u", WORKER], input="\n".join(json.dumps(l) for l in lines) + "\n",
                       capture_output=True, text=True, timeout=60)
    return [json.loads(x) for x in p.stdout.splitlines() if x.strip()]


class ProtocolTests(unittest.TestCase):
    def test_ready_hello_unknown_shutdown(self):
        out = run([{"id": "1", "method": "hello"}, {"id": "2", "method": "nope"}, {"id": "3", "method": "shutdown"}])
        self.assertEqual(out[0]["event"], "ready")
        hello = next(o for o in out if o.get("id") == "1")
        self.assertEqual(hello["result"]["protocol"], 1)
        self.assertEqual(next(o for o in out if o.get("id") == "2")["error"]["kind"], "unknown_method")
        self.assertTrue(next(o for o in out if o.get("id") == "3")["result"]["ok"])

    def test_hello_reports_cuda_fields(self):
        out = run([{"id": "1", "method": "hello"}, {"id": "2", "method": "shutdown"}])
        r = next(o for o in out if o.get("id") == "1")["result"]
        # Keys must always exist; values are None when torch is absent or CPU-only.
        for k in ("cuda", "cuda_device", "torch_cuda_build", "cuda_capability", "cuda_self_test", "cuda_error"):
            self.assertIn(k, r)
        # "cuda" is only true when a real kernel ran on the GPU.
        if r["cuda"]:
            self.assertIs(r["cuda_self_test"], True)

    def test_cuda_never_reported_when_self_test_fails(self):
        sys.path.insert(0, HERE)
        import worker

        class FakeCuda:
            @staticmethod
            def synchronize():
                raise RuntimeError("no kernel image is available for execution on the device")

        class FakeTensor:
            def __matmul__(self, o): return self
            def to(self, d): return self

        class FakeGen:
            def manual_seed(self, s): return self

        class FakeTorch:
            cuda = FakeCuda
            Generator = FakeGen
            @staticmethod
            def randn(*a, **k): return FakeTensor()

        err = worker.cuda_self_test(FakeTorch)
        self.assertIn("no kernel image", err)

    def test_unsupported_devices_are_rejected(self):
        sys.path.insert(0, HERE)
        import worker

        class T:
            class cuda:
                @staticmethod
                def is_available(): return False

        for dev in ("directml", "mps", "xpu"):
            with self.assertRaises(worker.WorkerError):
                worker.pick_device(T, dev)
        with self.assertRaises(worker.WorkerError):
            worker.pick_device(T, "cuda")
        self.assertEqual(worker.pick_device(T, "cpu"), "cpu")

    def test_code_hash_and_trust_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "modeling_x.py"), "w") as f:
                f.write("print('hi')\n")
            out = run([{"id": "h", "method": "code_hash", "params": {"model_dir": d}}, {"id": "s", "method": "shutdown"}])
            h = next(o for o in out if o.get("id") == "h")["result"]["sha256"]
            self.assertEqual(len(h), 64)
            sys.path.insert(0, HERE)
            import worker  # noqa: E402
            self.assertTrue(worker.resolve_trust({"model_dir": d, "approved_code_hash": h}))
            self.assertFalse(worker.resolve_trust({"model_dir": d}))
            with open(os.path.join(d, "modeling_x.py"), "a") as f:
                f.write("import os\n")
            with self.assertRaises(worker.WorkerError):
                worker.resolve_trust({"model_dir": d, "approved_code_hash": h})

    def test_pickle_detection(self):
        sys.path.insert(0, HERE)
        import worker  # noqa: E402
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(worker.has_pickle_weights(d))
            open(os.path.join(d, "pytorch_model.bin"), "wb").close()
            self.assertTrue(worker.has_pickle_weights(d))

    def test_bad_json(self):
        p = subprocess.run([sys.executable, "-I", "-u", WORKER], input="{oops\n", capture_output=True, text=True, timeout=60)
        lines = [json.loads(x) for x in p.stdout.splitlines()]
        self.assertEqual(lines[1]["error"]["kind"], "bad_json")


if __name__ == "__main__":
    unittest.main()
