import os
from dotenv import load_dotenv
from qiskit_ibm_runtime import QiskitRuntimeService

load_dotenv()

token    = os.getenv("IBM_QUANTUM_TOKEN")
channel  = os.getenv("IBM_QUANTUM_CHANNEL")
instance = os.getenv("IBM_QUANTUM_INSTANCE")

QiskitRuntimeService.save_account(
    channel  = channel,
    token    = token,
    instance = instance,
    overwrite = True,
)
print("Account saved.")

service  = QiskitRuntimeService(channel=channel, instance=instance)
backends = service.backends(operational=True)
print(f"Connected. {len(backends)} backends available:")
for b in sorted(backends, key=lambda b: b.num_qubits):
    print(f"  {b.name:<30} {b.num_qubits}q  "
          f"pending: {b.status().pending_jobs} jobs")