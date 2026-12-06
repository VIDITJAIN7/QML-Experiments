"""Check the accelerated clean circuit against the original PennyLane QNode."""
import unittest

import torch

import experiment_common as experiment
from clean_readout import CleanReadout


class CleanReadoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        experiment.runtime(experiment.resolve_cult(), threads=1)

    def test_expectations_and_both_gradients(self):
        for dtype in (torch.float32, torch.float64):
            for device in (("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)):
                for batch in (1, 31):
                    with self.subTest(dtype=dtype, device=device, batch=batch):
                        torch.manual_seed(31 + batch)
                        layer = experiment.mnist.QNet().q_layer.to(dtype=dtype)
                        fast = CleanReadout(experiment.mnist.QNet().q_layer.to(dtype=dtype)).to(device)
                        fast.load_state_dict(layer.state_dict())
                        x = torch.randn(batch, 4, dtype=dtype, requires_grad=True)
                        x_device = x.detach().to(device).requires_grad_()
                        probe = torch.randn_like(x)
                        expected = layer(x)
                        actual = fast(x_device)
                        grads = torch.autograd.grad(expected, (x, layer.weights), probe)
                        fast_grads = torch.autograd.grad(actual, (x_device, fast.weights), probe.to(device))
                        tolerance = 2e-5 if dtype == torch.float32 else 1e-10
                        for a, b in zip((expected, *grads), (actual, *fast_grads)):
                            torch.testing.assert_close(a, b.cpu(), atol=tolerance, rtol=tolerance)
                        self.assertEqual(list(fast.state_dict()), ["weights"])


if __name__ == "__main__":
    unittest.main()
