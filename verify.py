"""Check attachment integrity without importing simulation dependencies."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'MANIFEST.json').read_text())
errors=[]
for item in manifest['files']:
 p=root/item['path']
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:errors.append(item['path'])
if errors:raise SystemExit('Mismatch: '+', '.join(errors))
print(f"PASS: {len(manifest['files'])} attachment files verified")
