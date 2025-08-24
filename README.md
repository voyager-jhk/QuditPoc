# QuDit Quantum Circuit Simulator

This repository contains a lightweight, JAX-based quantum circuit simulator designed to simulate `d`-dimensional quantum systems, known as qudits.

The purpose of this project is not to build a comprehensive library, but to serve as a **proof-of-concept** that demonstrates core competencies in high-performance scientific computing and quantum mechanics. It's a personal deep dive into tensor-based quantum state simulation, showcasing the ability to translate complex theoretical concepts into efficient, working code.

---

### Key Features & Technical Highlights

* **JAX for High Performance:** The simulator leverages the **JAX** library for its Just-in-Time (JIT) compilation and automatic differentiation, ensuring a high-performance backend for computationally intensive tensor operations.
* **Arbitrary Dimensions:** The code is designed to handle quantum systems of any dimension `d`, not just the standard `d=2` for qubits. This allows for the simulation of qutrits (`d=3`), ququarts (`d=4`), and beyond.
* **Elegant Gate Application via `einsum`:** The core of the simulator lies in the `apply_gate` function. It uses **Einstein Summation Convention** (`jnp.einsum`) to apply a single-qudit gate to a multi-qudit state tensor. This technique is a powerful demonstration of a deep understanding of multi-dimensional array manipulation.
* **Built-in Verification:** The code includes verification checks for gate properties (e.g., unitarity) and algorithmic behavior (e.g., applying the `X` gate `d` times returns the state to its original configuration), ensuring correctness and reliability.

---

### How to Run

1.  **Install JAX:**
    ```bash
    pip install jax jaxlib
    ```
2.  **Run the script:**
    ```bash
    python qudit_poc.py
    ```

### Code Overview

The project is contained in a single file for clarity and simplicity. The key components are:

* **Gate Definitions:** Functions like `generalized_hadamard_matrix` and `generalized_x_matrix` construct the unitary matrices for the gates.
* **`apply_gate` function:** The central function that uses `jnp.einsum` to apply a gate to a specified qudit within the state tensor. This is the most technically complex and valuable part of the code.
* **`main` function:** Demonstrates the entire simulation flow, including state initialization, gate application, and final verification.

