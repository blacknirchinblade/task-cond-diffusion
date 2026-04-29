$env:Path = "C:\msys64\ucrt64\bin;" + $env:Path
$env:TMP = "C:\tmp\torchinductor"
$env:TEMP = "C:\tmp\torchinductor"
$env:TRITON_CACHE_DIR = "C:\tmp\torchinductor"

Write-Host "`n=== Testing torch.compile with GCC ===" -ForegroundColor Cyan

python -c @"
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
compile_available = hasattr(torch, 'compile')
print(f'torch.compile available: {compile_available}')

if torch.cuda.is_available():
    print('Creating simple model...')
    model = torch.nn.Linear(10, 10).cuda()
    print('Compiling with reduce-overhead...')
    compiled = torch.compile(model, mode='reduce-overhead')
    print('torch.compile: SUCCESS')
    x = torch.randn(4, 10, device='cuda')
    y = compiled(x)
    print(f'Execution: OK (output shape: {y.shape})')
"@
