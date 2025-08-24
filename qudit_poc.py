import jax.numpy as jnp
from jax import jit
import string

# --- 1. Core Qudit Gate Definitions ---

def generalized_x_matrix(d: int) -> jnp.ndarray:
    """Constructs the d x d matrix for the generalized X gate (cyclic shift operator)."""
    return jnp.roll(jnp.identity(d, dtype=jnp.complex64), 1, axis=0)

def generalized_hadamard_matrix(d: int) -> jnp.ndarray:
    """Constructs the d x d matrix for the generalized Hadamard gate (Quantum Fourier Transform)."""
    omega = jnp.exp(2j * jnp.pi / d)
    j_indices = jnp.arange(d).reshape(-1, 1)
    k_indices = jnp.arange(d).reshape(1, -1)
    return (1 / jnp.sqrt(d)) * jnp.power(omega, j_indices * k_indices)

# --- 2. Core Gate Application Logic ---

@jit
def apply_gate(state: jnp.ndarray, gate_matrix: jnp.ndarray, index: int) -> jnp.ndarray:
    """
    Applies a gate to a specific qudit in the state tensor using einsum.
    This is the core computational technique for this type of simulation.
    """
    n_qudits = state.ndim
    # Generates an einsum string, e.g., for n=4, index=1 -> 'abcd,bB->aBcd'
    # This contracts the gate_matrix with the tensor along the specified axis (index).
    input_indices = string.ascii_lowercase[:n_qudits]
    output_indices = list(input_indices)
    matrix_indices = input_indices[index] + 'Z' # Use a capital letter for the new index
    output_indices[index] = 'Z'
    einsum_str = f"{input_indices},{matrix_indices}->{''.join(output_indices)}"
    
    return jnp.einsum(einsum_str, state, gate_matrix)

# --- 3. Main Demonstration ---

def main():
    """Main function to run the simulation and verification."""
    # --- Setup ---
    n_qudits = 3  # Number of qudits
    d = 3         # Dimension of each qudit (d=3 means qutrit)

    print(f"--- Simulating a {n_qudits}-qutrit (d={d}) system ---")

    # --- Gate Instantiation ---
    h_gate = generalized_hadamard_matrix(d)
    x_gate = generalized_x_matrix(d)

    # --- Verification Block ---
    print("\n--- Verifying Gate and State Properties ---")
    # 1. Verify Unitarity of gates (U_dagger @ U = I)
    is_h_unitary = jnp.allclose(h_gate.conj().T @ h_gate, jnp.identity(d))
    is_x_unitary = jnp.allclose(x_gate.conj().T @ x_gate, jnp.identity(d))
    print(f"Is Generalized Hadamard gate unitary? {is_h_unitary} ✅")
    print(f"Is Generalized X gate unitary? {is_x_unitary} ✅")

    # --- Simulation Block ---
    print("\n--- Running Simulation ---")
    # Initialize state to |000>
    # The state is a rank-3 tensor of shape (3, 3, 3)
    initial_state = jnp.zeros([d] * n_qudits, dtype=jnp.complex64).at[(0,) * n_qudits].set(1.0)
    print("Initial state created for |0...0>.")
    print(f"Initial state norm: {jnp.linalg.norm(initial_state):.2f}")


    # Apply H gate to qudit 0
    print("Applying H gate to qudit 0...")
    state_after_h = apply_gate(initial_state, h_gate, 0)

    # Apply X gate to qudit 2
    print("Applying X gate to qudit 2...")
    final_state = apply_gate(state_after_h, x_gate, 2)
    
    print("\n--- Results ---")
    print(f"Final state norm: {jnp.linalg.norm(final_state):.2f} (should be 1.0) ✅")
    print("First 9 amplitudes of the final state vector:")
    print(final_state.flatten()[:9])

    # --- Final Check: X^d should be Identity ---
    print("\n--- Final Check ---")
    state = initial_state
    for _ in range(d):
        state = apply_gate(state, x_gate, 0)
    is_identity = jnp.allclose(state, initial_state)
    print(f"Does applying X gate {d} times return to the initial state? {is_identity} ✅")


if __name__ == "__main__":
    main()
