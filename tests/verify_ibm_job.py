import os, sys
from pathlib import Path
from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
load_dotenv()

from qiskit_ibm_runtime import QiskitRuntimeService

channel  = os.getenv("IBM_QUANTUM_CHANNEL")
instance = os.getenv("IBM_QUANTUM_INSTANCE")
service  = QiskitRuntimeService(channel=channel, instance=instance)

# Use one known n5 job ID from your saved results
JOB_ID = "db47meslf4us73c2bec0"  # replace with any of your saved job IDs

job    = service.job(JOB_ID)
status = job.status()
result = job.result()
counts = result[0].data.meas.get_counts()

print(f"Job ID:     {JOB_ID}")
print(f"Status:     {status}")
print(f"Total shots:{sum(counts.values())}")
print(f"Unique bitstrings: {len(counts)}")
print(f"Top 5 most frequent:")
for bs, cnt in sorted(counts.items(), key=lambda x: -x[1])[:5]:
    print(f"  {bs}: {cnt} shots")