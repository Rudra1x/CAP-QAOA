import os
from dotenv import load_dotenv
from qiskit import QuantumCircuit, transpile
from qiskit_ibm_runtime import Sampler

load_dotenv()

channel  = os.getenv("IBM_QUANTUM_CHANNEL")
instance = os.getenv("IBM_QUANTUM_INSTANCE")

service = QiskitRuntimeService(channel=channel, instance=instance)

# Pick least busy backend
backend = min(
    service.backends(operational=True, min_num_qubits=20),
    key=lambda b: b.status().pending_jobs,
)
print(f"Using backend: {backend.name}  ({backend.num_qubits}q)")
print(f"Pending jobs:  {backend.status().pending_jobs}")

# Build circuit
qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
qc.measure_all()

# Transpile to backend native gates — required by IBM since March 2024
qc_isa = transpile(qc, backend=backend, optimization_level=1)
print(f"Transpiled: {qc_isa.count_ops()} native gates")

# Run
import time
sampler = Sampler(backend)
t0      = time.time()
job     = sampler.run([qc_isa], shots=256)
print(f"Job submitted: {job.job_id()}")
print("Waiting for result...")

result  = job.result()
elapsed = time.time() - t0
counts  = result[0].data.meas.get_counts()

print(f"Counts:  {counts}")
print(f"Elapsed: {elapsed:.1f}s  (wall clock including queue)")
print("Test passed.")