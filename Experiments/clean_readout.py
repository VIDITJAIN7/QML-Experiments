"""Batched analytic Z readout for the clean MNIST RX/CNOT circuit."""
from functools import lru_cache

import pennylane as qml
import torch


@lru_cache(maxsize=1)
def _phase_differences(qnode, wires, weight_shape):
    # Give each angle a distinct index, then read the actual PennyLane tape.
    # In the X basis RX contributes a phase and CNOT permutes bit strings.
    inputs = torch.arange(wires)
    weights = torch.arange(wires, wires + weight_shape.numel()).reshape(weight_shape)
    tape = qnode.construct((inputs, weights), {}).expand(
        depth=3, stop_at=lambda op: op.name in {"RX", "CNOT"})
    if (len(tape.measurements) != wires or any(
        not isinstance(m, qml.measurements.ExpectationMP) or m.obs.name != "PauliZ"
        or list(m.wires) != [wire] for wire, m in enumerate(tape.measurements)
    )):
        raise ValueError("Analytic readout requires one Z expectation per data wire.")
    paths = torch.arange(2 ** wires)
    phases = torch.zeros(len(paths), wires + weights.numel(), dtype=torch.float64)
    for gate in reversed(tape.operations):
        if gate.name == "CNOT":
            control, target = gate.wires
            paths = paths ^ (((paths >> target) & 1) << control)
        elif gate.name == "RX":
            phases[:, int(gate.data[0])] += (1 - 2 * ((paths >> gate.wires[0]) & 1)) / 2
        else:
            raise ValueError(f"Unsupported gate for analytic clean readout: {gate.name}")
    # Z flips one X-basis bit. Conjugate pairs of paths contribute a cosine
    # of their phase difference. The other half of the pairs is redundant.
    words = torch.arange(len(paths))
    differences = []
    for wire in range(wires):
        low = words[(words & (1 << wire)) == 0]
        differences.append(phases[low] - phases[low ^ (1 << wire)])
    return torch.cat(differences).T.contiguous()


class CleanReadout(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.weights = layer.weights
        self.wires = self.weights.shape[-1]
        matrix = _phase_differences(layer.qnode, self.wires, self.weights.shape)
        # The optimizer and checkpoints use the original q_layer.weights.
        self.register_buffer("input_phases", matrix[:self.wires], persistent=False)
        self.register_buffer("weight_phases", matrix[self.wires:], persistent=False)

    def forward(self, inputs):
        phases = inputs.to(self.input_phases.dtype) @ self.input_phases
        phases = phases + self.weights.flatten().to(self.weight_phases.dtype) @ self.weight_phases
        return phases.cos().unflatten(-1, (self.wires, -1)).mean(-1).to(inputs.dtype)
