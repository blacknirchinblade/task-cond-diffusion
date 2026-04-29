$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$env:TMP = "C:\tmp\torchinductor"
$env:TEMP = "C:\tmp\torchinductor"
$env:TRITON_CACHE_DIR = "C:\tmp\torchinductor"

$python = "C:\Users\naman\.conda\envs\aip_diffusion\python.exe"

Write-Host "`n=== Testing torch.compile with conda env ===" -ForegroundColor Cyan

& $python -c @"
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')

model = torch.nn.Linear(10, 10).cuda()
print('Compiling with reduce-overhead mode...')
compiled = torch.compile(model, mode='reduce-overhead')
print('torch.compile: SUCCESS')

x = torch.randn(4, 10, device='cuda')
y = compiled(x)
print(f'Execution: OK (output shape: {y.shape})')
print('ALL TESTS PASSED')
"@
