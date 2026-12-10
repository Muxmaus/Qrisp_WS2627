# ********************************************************************************
# * Copyright (c) 2026 the Qrisp authors
# *
# * This program and the accompanying materials are made available under the
# * terms of the Eclipse Public License 2.0 which is available at
# * http://www.eclipse.org/legal/epl-2.0.
# *
# * This Source Code may also be made available under the following Secondary
# * Licenses when the conditions for such availability set forth in the Eclipse
# * Public License, v. 2.0 are satisfied: GNU General Public License, version 2
# * with the GNU Classpath Exception which is
# * available at https://www.gnu.org/software/classpath/license.html.
# *
# * SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
# ********************************************************************************

"""CG-0666: The ``unitary`` method of the ``QuantumCircuit`` class shall append a
gate defined by a given 2x2 unitary matrix to the specified qubit."""

import numpy as np
import pytest
from scipy.stats import unitary_group

from qrisp.circuit.quantum_circuit import QuantumCircuit


def test_random_unitary_is_reproduced_exactly():
    """A random 2x2 unitary is reproduced exactly, including its global phase."""
    u = unitary_group.rvs(2, random_state=42)
    qc = QuantumCircuit(1)
    qc.unitary(u, 0)
    assert np.allclose(qc.get_unitary(), u, atol=1e-6)


def test_gate_acts_only_on_specified_qubit():
    """The gate acts on the specified qubit and leaves the others untouched."""
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    qc = QuantumCircuit(3)
    qc.unitary(x_mat, 1)
    reference = QuantumCircuit(3)
    reference.x(1)
    assert qc.compare_unitary(reference, ignore_gphase=True)


@pytest.mark.xfail(
    reason="Finding CG-0666-1: real-valued matrices with det = -1 yield NaN "
    "because unitary() takes np.sqrt of a negative float.",
    strict=True,
)
def test_real_valued_hadamard_matrix_creates_equal_superposition():
    """A real-valued Hadamard matrix maps |0> to an equal superposition.

    Currently fails: it only works if the matrix is passed with dtype=complex.
    """
    h_mat = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    qc = QuantumCircuit(1)
    qc.unitary(h_mat, 0)
    probs = np.abs(qc.statevector_array()) ** 2
    assert np.allclose(probs, [0.5, 0.5], atol=1e-6)


def test_two_qubit_matrix_is_not_supported():
    """A 4x4 matrix on two qubits raises an error: only single-qubit gates work."""
    cnot_mat = np.eye(4)[[0, 1, 3, 2]]
    qc = QuantumCircuit(2)
    with pytest.raises(ValueError):
        qc.unitary(cnot_mat, [0, 1])
