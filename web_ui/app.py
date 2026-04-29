"""TaskCondDiff Professional Web Interface.

Flask-based web application for:
- Model inference (image restoration)
- Training monitoring
- Results visualization
- Dataset exploration

Usage:
    python web_ui/app.py --port 5000
    # Then open http://localhost:5000 in browser
"""

from __future__ import annotations

import os
import sys
import uuid
import json
import logging
import subprocess
import signal
import threading
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

from flask import Flask, render_template, request, jsonify, send_file, url_for
from werkzeug.utils import secure_filename

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import torch
import numpy as np
from PIL import Image
from omegaconf import OmegaConf

from models.unet.unet import ConditionalUNet
from models.unet.task_conditioned_unet import TaskConditionedUNet
from models.conditioning.confidence_head import ConfidenceHead
from diffusion.adaptive_sampler import AdaptiveSampler
from diffusion.schedule import DiffusionSchedule
from diffusion.reverse_process import ReverseDiffusion
from training.ema import EMA

# Initialize Flask app
app = Flask(__name__,
            template_folder='templates',
            static_folder='static')

app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max
app.config['UPLOAD_FOLDER'] = Path(__file__).parent / 'uploads'
app.config['UPLOAD_FOLDER'].mkdir(exist_ok=True)
app.config['INFERENCE_HISTORY_FILE'] = app.config['UPLOAD_FOLDER'] / 'inference_history.jsonl'
app.config['INFERENCE_HISTORY_LIMIT'] = 500

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}
TASK_ORDER = ["denoise", "deblur", "superres", "lowlight"]
DEFAULT_AUTO_DDIM_STEPS = {
    "denoise": 80,
    "deblur": 120,
    "superres": 160,
    "lowlight": 100,
}
MIN_DDIM_STEPS = 10
MAX_DDIM_STEPS = 200

# Global model cache
_model_cache = {
    'model': None,
    'config': None,
    'schedule': None,
    'reverse_diffusion': None,
    'adaptive_sampler': None,
    'adaptive_enabled': False,
    'device': None,
    'checkpoint_path': None,
}
_model_cache_lock = threading.Lock()

# Global training state
_training_state: Dict[str, Any] = {
    'status': 'idle',  # idle, running, completed, error
    'process': None,
    'experiment': None,
    'start_time': None,
    'log_file': None,
}
_training_state_lock = threading.Lock()
_history_lock = threading.Lock()

logger = logging.getLogger(__name__)


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _resolve_sampling_steps(
    task_key: str,
    sampling_method: str,
    sampling_steps_raw: str,
    auto_steps: bool,
) -> int:
    """Resolve DDIM steps from manual input or task-aware auto policy."""
    if sampling_method != "ddim":
        return 0

    if auto_steps:
        return int(DEFAULT_AUTO_DDIM_STEPS.get(task_key, 100))

    try:
        parsed = int(sampling_steps_raw)
    except (TypeError, ValueError):
        raise ValueError("sampling_steps must be an integer when auto_steps=false")
    return max(MIN_DDIM_STEPS, min(MAX_DDIM_STEPS, parsed))


def _run_restore(
    model: torch.nn.Module,
    reverse_diffusion: ReverseDiffusion,
    adaptive_sampler: Optional[AdaptiveSampler],
    input_tensor: torch.Tensor,
    task_id: torch.Tensor,
    sampling_method: str,
    sampling_steps: int,
    use_confidence_adaptive: bool = False,
    confidence_threshold: Optional[float] = None,
) -> tuple[torch.Tensor, int]:
    """Run reverse diffusion for a single task."""
    if use_confidence_adaptive:
        if sampling_method != "ddim":
            raise ValueError("Confidence-adaptive stopping is only supported with DDIM sampling")
        if adaptive_sampler is None:
            raise ValueError(
                "Selected checkpoint does not support confidence-adaptive stopping. "
                "Use a checkpoint trained with model.confidence_head.enabled=true and "
                "diffusion.adaptive_sampling.enabled=true."
            )
        if confidence_threshold is not None:
            if not (0.0 < confidence_threshold < 1.0):
                raise ValueError("confidence_threshold must be in (0, 1)")
            adaptive_sampler.confidence_threshold = confidence_threshold
        output, steps_used = adaptive_sampler.adaptive_sample(
            model=model,
            confidence_model=adaptive_sampler.confidence_model,
            shape=input_tensor.shape,
            condition=input_tensor,
            task_id=task_id,
        )
        return output, int(steps_used)

    with torch.inference_mode():
        if sampling_method == "ddim":
            output = reverse_diffusion.ddim_sample(
                model,
                input_tensor.shape,
                input_tensor,
                task_id=task_id,
                steps=sampling_steps,
                progress=False,
            )
            return output, int(sampling_steps)
        output = reverse_diffusion.p_sample_loop(
            model,
            input_tensor.shape,
            input_tensor,
            task_id=task_id,
            progress=False,
        )
        return output, 0


def _append_inference_history(entry: Dict[str, Any]) -> None:
    """Append a single inference history entry and keep file size bounded."""
    history_file = app.config['INFERENCE_HISTORY_FILE']
    max_entries = int(app.config['INFERENCE_HISTORY_LIMIT'])
    history_file.parent.mkdir(parents=True, exist_ok=True)

    with _history_lock:
        with history_file.open('a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=True) + '\n')

        # Keep recent entries only to avoid unbounded growth.
        with history_file.open('r', encoding='utf-8') as f:
            lines = [line for line in f if line.strip()]
        if len(lines) > max_entries:
            with history_file.open('w', encoding='utf-8') as f:
                f.writelines(lines[-max_entries:])


def _load_inference_history(limit: int = 20) -> list[Dict[str, Any]]:
    """Return most recent inference history records first."""
    history_file = app.config['INFERENCE_HISTORY_FILE']
    if not history_file.exists():
        return []

    with _history_lock:
        with history_file.open('r', encoding='utf-8') as f:
            lines = [line.strip() for line in f if line.strip()]

    records: list[Dict[str, Any]] = []
    for line in reversed(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(records) >= limit:
            break
    return records


def load_config() -> OmegaConf:
    """Load merged base config."""
    base_dir = PROJECT_ROOT / "configs" / "base"
    configs = []
    for name in ("model", "training", "data", "dataset", "diffusion", "loss", "losses"):
        path = base_dir / f"{name}.yaml"
        if path.exists():
            configs.append(OmegaConf.load(str(path)))
    return OmegaConf.merge(*configs)


def load_model(checkpoint_path: str, device: torch.device) -> tuple:
    """Load model from checkpoint with thread-safe caching."""
    global _model_cache

    # Fast path: check cache without lock
    if _model_cache['checkpoint_path'] == checkpoint_path:
        return (_model_cache['model'], _model_cache['config'],
                _model_cache['schedule'], _model_cache['reverse_diffusion'],
                _model_cache['adaptive_sampler'], _model_cache['adaptive_enabled'])

    with _model_cache_lock:
        # Double-check after acquiring lock
        if _model_cache['checkpoint_path'] == checkpoint_path:
            return (_model_cache['model'], _model_cache['config'],
                    _model_cache['schedule'], _model_cache['reverse_diffusion'],
                    _model_cache['adaptive_sampler'], _model_cache['adaptive_enabled'])

        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config = OmegaConf.create(state.get('config', {}))

        # Merge with base config for missing keys
        base_config = load_config()
        config = OmegaConf.merge(base_config, config)

        # Build model
        if config.model.task_conditioning.get("enabled", False):
            model = TaskConditionedUNet(config)
        else:
            model = ConditionalUNet(config)

        # Load weights (prefer EMA)
        if "ema_state_dict" in state:
            ema = EMA(model)
            ema.load_state_dict(state["ema_state_dict"])
            ema.apply_shadow(model)
        else:
            model.load_state_dict(state["model_state_dict"])

        model = model.to(device)
        model.eval()

        # Build diffusion
        schedule = DiffusionSchedule(config).to(device)
        reverse_diffusion = ReverseDiffusion(schedule, config)
        adaptive_cfg = config.get("diffusion", {}).get("adaptive_sampling", {})
        adaptive_enabled = bool(adaptive_cfg.get("enabled", False))
        confidence_ready = bool(
            config.get("model", {}).get("confidence_head", {}).get("enabled", False)
            and hasattr(model, "confidence_head")
            and isinstance(getattr(model, "confidence_head"), ConfidenceHead)
        )
        adaptive_sampler: Optional[AdaptiveSampler] = None
        if adaptive_enabled and confidence_ready:
            adaptive_sampler = AdaptiveSampler(
                reverse_diffusion=reverse_diffusion,
                config=config,
                confidence_model=model.confidence_head,
            )

        # Cache
        _model_cache = {
            'model': model,
            'config': config,
            'schedule': schedule,
            'reverse_diffusion': reverse_diffusion,
            'adaptive_sampler': adaptive_sampler,
            'adaptive_enabled': adaptive_sampler is not None,
            'device': device,
            'checkpoint_path': checkpoint_path,
        }

        return model, config, schedule, reverse_diffusion, adaptive_sampler, adaptive_sampler is not None


def preprocess_image(image_path: str, config: OmegaConf) -> torch.Tensor:
    """Load and preprocess image for inference."""
    img = Image.open(image_path).convert('RGB')

    # Resize to patch_size if needed — try data.patch_size, fallback 256
    patch_size = (
        config.get("data", {}).get("patch_size", None)
        or config.get("dataset", {}).get("augmentation", {}).get("random_crop_size", 256)
        or 256
    )
    if img.size[0] != patch_size or img.size[1] != patch_size:
        img = img.resize((patch_size, patch_size), Image.LANCZOS)

    # Convert to tensor [-1, 1]
    arr = np.array(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)  # HWC -> CHW

    value_range = config.get("data", {}).get("value_range", [-1.0, 1.0])
    vmin, vmax = value_range[0], value_range[1]
    tensor = tensor * (vmax - vmin) + vmin

    return tensor.unsqueeze(0)  # Add batch dim


def postprocess_image(tensor: torch.Tensor, config: OmegaConf) -> Image.Image:
    """Convert model output tensor to PIL Image."""
    value_range = config.get("data", {}).get("value_range", [-1.0, 1.0])
    vmin, vmax = value_range[0], value_range[1]
    tensor = (tensor - vmin) / (vmax - vmin)
    tensor = torch.clamp(tensor, 0, 1)

    arr = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()  # CHW -> HWC
    arr = (arr * 255).astype(np.uint8)

    return Image.fromarray(arr)


@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/inference')
def inference_page():
    """Inference page."""
    checkpoints = list((PROJECT_ROOT / 'results').rglob('*.pt'))
    checkpoints = [str(p.relative_to(PROJECT_ROOT)) for p in checkpoints]
    return render_template('inference.html', checkpoints=checkpoints)


@app.route('/training')
def training_page():
    """Training monitor page."""
    return render_template('training.html')


@app.route('/results')
def results_page():
    """Results visualization page."""
    return render_template('results.html')


@app.route('/api/inference', methods=['POST'])
def api_inference():
    """Run inference on uploaded image."""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400

        checkpoint = request.form.get('checkpoint', '')
        task = request.form.get('task', 'denoise')
        run_mode = request.form.get('run_mode', 'single')
        sampling_method = request.form.get('sampling_method', 'ddim')
        sampling_steps_raw = request.form.get('sampling_steps', '100')
        auto_steps = request.form.get('auto_steps', 'false').strip().lower() in {'1', 'true', 'yes', 'on'}
        use_confidence_adaptive = request.form.get('use_confidence_adaptive', 'false').strip().lower() in {'1', 'true', 'yes', 'on'}
        confidence_threshold_raw = request.form.get('confidence_threshold', '').strip()
        confidence_threshold = None
        if confidence_threshold_raw:
            confidence_threshold = float(confidence_threshold_raw)

        if sampling_method not in {'ddim', 'ddpm'}:
            return jsonify({'error': "sampling_method must be either 'ddim' or 'ddpm'"}), 400
        if run_mode not in {'single', 'all_tasks'}:
            return jsonify({'error': "run_mode must be either 'single' or 'all_tasks'"}), 400

        if not checkpoint:
            return jsonify({'error': 'No checkpoint selected'}), 400

        checkpoint_path = PROJECT_ROOT / checkpoint
        if not checkpoint_path.exists():
            return jsonify({'error': f'Checkpoint not found: {checkpoint}'}), 400

        # Save uploaded file
        filename = secure_filename(file.filename)
        unique_id = str(uuid.uuid4())[:8]
        input_path = app.config['UPLOAD_FOLDER'] / f"{unique_id}_input_{filename}"
        file.save(str(input_path))

        # Load model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model, config, schedule, reverse_diffusion, adaptive_sampler, adaptive_enabled = load_model(str(checkpoint_path), device)
        if use_confidence_adaptive and not adaptive_enabled:
            return jsonify({
                'error': (
                    "This checkpoint is not adaptive-ready. "
                    "Need model.confidence_head.enabled=true and diffusion.adaptive_sampling.enabled=true."
                )
            }), 400

        # Preprocess
        input_tensor = preprocess_image(str(input_path), config).to(device)

        # Task ID mapping (config-driven with safe default)
        task_ids_cfg = config.get("dataset", {}).get("task_ids", {})
        task_ids = {
            str(name).lower(): int(task_id)
            for name, task_id in dict(task_ids_cfg).items()
        } if task_ids_cfg else {
            "denoise": 0,
            "deblur": 1,
            "superres": 2,
            "lowlight": 3,
        }
        task_key = str(task).lower()
        if task_key not in task_ids and run_mode == "single":
            return jsonify({
                'error': f"Unknown task '{task}'. Available: {sorted(task_ids.keys())}"
            }), 400

        # Also save input as PNG for comparison
        input_image = postprocess_image(input_tensor, config)
        input_png_path = app.config['UPLOAD_FOLDER'] / f"{unique_id}_input.png"
        input_image.save(str(input_png_path))

        input_url = f'/uploads/{unique_id}_input.png'
        tasks_to_run = [task_key] if run_mode == "single" else [name for name in TASK_ORDER if name in task_ids]

        task_results = []
        for current_task in tasks_to_run:
            steps_used = _resolve_sampling_steps(
                current_task,
                sampling_method=sampling_method,
                sampling_steps_raw=sampling_steps_raw,
                auto_steps=auto_steps,
            )
            current_task_id = torch.tensor([task_ids[current_task]], device=device)
            output, effective_steps = _run_restore(
                model=model,
                reverse_diffusion=reverse_diffusion,
                adaptive_sampler=adaptive_sampler,
                input_tensor=input_tensor,
                task_id=current_task_id,
                sampling_method=sampling_method,
                sampling_steps=steps_used,
                use_confidence_adaptive=use_confidence_adaptive,
                confidence_threshold=confidence_threshold,
            )
            output_image = postprocess_image(output, config)
            output_name = (
                f"{unique_id}_output.png"
                if run_mode == "single"
                else f"{unique_id}_{current_task}_output.png"
            )
            output_path = app.config['UPLOAD_FOLDER'] / output_name
            output_image.save(str(output_path))
            task_results.append({
                'task': current_task,
                'output_url': f'/uploads/{output_name}',
                'sampling_steps_used': effective_steps,
            })

        output_url = task_results[0]['output_url']

        if run_mode == "all_tasks":
            output_urls = {result['task']: result['output_url'] for result in task_results}
            preview_url = output_urls.get(task_key, output_url)
            steps_used = {result['task']: result['sampling_steps_used'] for result in task_results}
            _append_inference_history({
                'id': unique_id,
                'timestamp': datetime.now().isoformat(),
                'mode': 'all_tasks',
                'task': task_key,
                'checkpoint': Path(checkpoint).name,
                'checkpoint_path': checkpoint,
                'sampling_method': sampling_method,
                'auto_steps': auto_steps,
                'adaptive_mode': 'confidence' if use_confidence_adaptive else 'fixed',
                'confidence_threshold': confidence_threshold if use_confidence_adaptive else None,
                'sampling_steps': sampling_steps_raw,
                'sampling_steps_used': steps_used,
                'input_filename': filename,
                'input_url': input_url,
                'preview_output_url': preview_url,
                'output_urls': output_urls,
            })
            return jsonify({
                'success': True,
                'mode': 'all_tasks',
                'input_url': input_url,
                'selected_task': task_key,
                'sampling_method': sampling_method,
                'auto_steps': auto_steps,
                'adaptive_mode': 'confidence' if use_confidence_adaptive else 'fixed',
                'confidence_threshold': confidence_threshold if use_confidence_adaptive else None,
                'task_results': task_results,
            })

        _append_inference_history({
            'id': unique_id,
            'timestamp': datetime.now().isoformat(),
            'mode': 'single',
            'task': task_key,
            'checkpoint': Path(checkpoint).name,
            'checkpoint_path': checkpoint,
            'sampling_method': sampling_method,
            'auto_steps': auto_steps,
            'adaptive_mode': 'confidence' if use_confidence_adaptive else 'fixed',
            'confidence_threshold': confidence_threshold if use_confidence_adaptive else None,
            'sampling_steps': sampling_steps_raw,
            'sampling_steps_used': task_results[0]['sampling_steps_used'],
            'input_filename': filename,
            'input_url': input_url,
            'output_url': output_url,
        })

        return jsonify({
            'success': True,
            'mode': 'single',
            'input_url': input_url,
            'output_url': output_url,
            'task': task_key,
            'sampling_method': sampling_method,
            'auto_steps': auto_steps,
            'adaptive_mode': 'confidence' if use_confidence_adaptive else 'fixed',
            'confidence_threshold': confidence_threshold if use_confidence_adaptive else None,
            'sampling_steps_used': task_results[0]['sampling_steps_used'],
        })

    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.exception("Inference failed")
        return jsonify({'error': str(e)}), 500


@app.route('/api/checkpoints')
def api_checkpoints():
    """List available checkpoints."""
    checkpoints = []
    results_dir = PROJECT_ROOT / 'results'

    if results_dir.exists():
        for ckpt in results_dir.rglob('*.pt'):
            rel_path = str(ckpt.relative_to(PROJECT_ROOT))
            stat = ckpt.stat()
            checkpoints.append({
                'path': rel_path,
                'name': ckpt.name,
                'experiment': ckpt.parent.parent.name,
                'size_mb': round(stat.st_size / (1024 * 1024), 2),
                'modified': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                'modified_ts': stat.st_mtime,
            })

    checkpoints.sort(key=lambda x: x.get('modified_ts', 0), reverse=True)
    for item in checkpoints:
        item.pop('modified_ts', None)
    return jsonify({'checkpoints': checkpoints})


@app.route('/api/inference/history')
def api_inference_history():
    """List recent inference records."""
    limit = request.args.get('limit', default=20, type=int)
    limit = max(1, min(limit, 100))
    return jsonify({'history': _load_inference_history(limit=limit)})


@app.route('/api/training_status')
def api_training_status():
    """Get current training status from WandB or logs."""
    # Check for active training by looking at recent log files
    logs = []
    results_dir = PROJECT_ROOT / 'results'

    if results_dir.exists():
        for exp_dir in results_dir.iterdir():
            if exp_dir.is_dir():
                log_dir = exp_dir / 'logs'
                ckpt_dir = exp_dir / 'checkpoints'

                # Get latest checkpoint info
                latest_ckpt = None
                if ckpt_dir.exists():
                    ckpts = sorted(ckpt_dir.glob('*.pt'), key=lambda p: p.stat().st_mtime)
                    if ckpts:
                        latest_ckpt = ckpts[-1]

                logs.append({
                    'experiment': exp_dir.name,
                    'latest_checkpoint': str(latest_ckpt.name) if latest_ckpt else None,
                    'last_modified': datetime.fromtimestamp(exp_dir.stat().st_mtime).isoformat() if exp_dir.exists() else None,
                })

    return jsonify({'experiments': logs})


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded/generated files with path traversal protection."""
    full_path = (app.config['UPLOAD_FOLDER'] / filename).resolve()
    upload_base = app.config['UPLOAD_FOLDER'].resolve()
    if not str(full_path).startswith(str(upload_base)):
        return jsonify({'error': 'Invalid path'}), 400
    if not full_path.exists():
        return jsonify({'error': 'File not found'}), 404
    return send_file(str(full_path))


@app.route('/api/health')
def health_check():
    """Health check endpoint."""
    gpu_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if gpu_available else 0
    gpus = [torch.cuda.get_device_name(i) for i in range(gpu_count)]

    return jsonify({
        'status': 'healthy',
        'gpu_available': gpu_available,
        'gpu_count': gpu_count,
        'gpus': gpus,
        'project_root': str(PROJECT_ROOT),
    })


@app.route('/api/datasets')
def api_datasets():
    """Return dataset availability status for all tasks."""
    IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.PNG'}

    def count(path: Path) -> int:
        if not path.exists():
            return 0
        return sum(1 for f in path.rglob('*') if f.suffix in IMAGE_EXTS)

    d = PROJECT_ROOT / 'datasets'
    return jsonify({
        'denoise': {
            'BSD400_train':    count(d / 'denoise/BSD400/train'),
            'SIDD_train':      count(d / 'denoise/SIDD/train'),
            'SIDD_val_clean':  count(d / 'denoise/SIDD/val_clean'),
        },
        'deblur': {
            'GoPro_train':     count(d / 'deblur/GoPro/train/sharp'),
            'HIDE_train':      count(d / 'deblur/HIDE/train/sharp'),
            'RSBlur_train':    count(d / 'deblur/RSBlur/train/sharp'),
        },
        'superres': {
            'DIV2K_train':     count(d / 'superres/DIV2K/train'),
            'DIV2K_val':       count(d / 'superres/DIV2K/val'),
            'Flickr2K':        count(d / 'superres/Flickr2K/train'),
            'OST':             count(d / 'superres/OST/train'),
        },
        'lowlight': {
            'LOL_train':       count(d / 'lowlight/LOL/train/low'),
            'SID_train':       count(d / 'lowlight/SID/train/low'),
            'LOLv2_real':      count(d / 'lowlight/LOLv2/Real_captured/train/low'),
            'LOLv2_syn':       count(d / 'lowlight/LOLv2/Synthetic/train/low'),
            'VE_LOL_Cap':      count(d / 'lowlight/VE-LOL-L/Cap/train/low'),
            'VE_LOL_Syn':      count(d / 'lowlight/VE-LOL-L/Syn/train/low'),
            'LSRW':            count(d / 'lowlight/LSRW/train/low'),
            'MIT':             count(d / 'lowlight/MIT/train/low'),
        },
    })


@app.route('/api/experiments')
def api_experiments():
    """List available experiment configs."""
    experiments = []
    exp_dir = PROJECT_ROOT / 'configs' / 'experiments'

    if exp_dir.exists():
        for cfg_file in exp_dir.glob('*.yaml'):
            experiments.append({
                'name': cfg_file.stem,
                'path': str(cfg_file.relative_to(PROJECT_ROOT)),
            })

    return jsonify({'experiments': sorted(experiments, key=lambda x: x['name'])})


@app.route('/api/training/start', methods=['POST'])
def api_training_start():
    """Start training process with thread-safe state management."""
    global _training_state

    with _training_state_lock:
        if _training_state['status'] == 'running':
            return jsonify({'error': 'Training already in progress'}), 400

        data = request.json
        experiment = data.get('experiment')
        num_gpus = data.get('num_gpus', 1)
        resume_checkpoint = data.get('resume_checkpoint')
        overrides = data.get('overrides', [])

        if not experiment:
            return jsonify({'error': 'No experiment config specified'}), 400

        exp_path = PROJECT_ROOT / experiment
        if not exp_path.exists():
            return jsonify({'error': f'Experiment config not found: {experiment}'}), 400

        # Build command
        if num_gpus > 1:
            cmd = [
                'torchrun',
                f'--nproc_per_node={num_gpus}',
                str(PROJECT_ROOT / 'scripts' / 'train.py'),
                '--config', str(exp_path),
            ]
        else:
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / 'scripts' / 'train.py'),
                '--config', str(exp_path),
            ]

        if resume_checkpoint:
            cmd.extend(['--resume', resume_checkpoint])

        for override in overrides:
            if '=' in override:
                cmd.extend(['--override', override])

        # Create log file
        log_dir = PROJECT_ROOT / 'results' / 'web_logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f'train_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

        try:
            with open(log_file, 'w') as f:
                # Cross-platform process group handling
                if os.name == 'nt':
                    # Windows: use CREATE_NEW_PROCESS_GROUP to isolate process
                    process = subprocess.Popen(
                        cmd,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        cwd=str(PROJECT_ROOT),
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                    )
                else:
                    # Unix: use process group for clean termination
                    process = subprocess.Popen(
                        cmd,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        cwd=str(PROJECT_ROOT),
                        preexec_fn=os.setsid,
                    )

            _training_state = {
                'status': 'running',
                'process': process,
                'experiment': experiment,
                'start_time': datetime.now().isoformat(),
                'log_file': str(log_file),
                'pid': process.pid,
            }

            return jsonify({
                'success': True,
                'pid': process.pid,
                'experiment': experiment,
                'log_file': str(log_file),
            })

        except Exception as e:
            logger.exception("Failed to start training")
            return jsonify({'error': str(e)}), 500


@app.route('/api/training/stop', methods=['POST'])
def api_training_stop():
    """Stop training process with thread-safe state management."""
    global _training_state

    with _training_state_lock:
        if _training_state['status'] != 'running':
            return jsonify({'error': 'No training in progress'}), 400

        process = _training_state.get('process')
        if process:
            try:
                if os.name == 'nt':
                    # Windows: terminate process tree via taskkill
                    subprocess.run(
                        ['taskkill', '/F', '/T', '/PID', str(process.pid)],
                        capture_output=True, timeout=10
                    )
                else:
                    # Unix: kill process group
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)

                process.wait(timeout=10)
            except Exception as e:
                logger.warning(f"Error stopping process: {e}")
                try:
                    process.kill()
                except Exception:
                    pass

        _training_state['status'] = 'stopped'
        _training_state['process'] = None

    return jsonify({'success': True, 'message': 'Training stopped'})


@app.route('/api/training/status')
def api_training_status_live():
    """Get live training status with thread-safe state access."""
    global _training_state

    with _training_state_lock:
        # Check if process is still running
        process = _training_state.get('process')
        if process and _training_state['status'] == 'running':
            poll = process.poll()
            if poll is not None:
                _training_state['status'] = 'completed' if poll == 0 else 'error'
                _training_state['exit_code'] = poll

        result = {
            'status': _training_state['status'],
            'experiment': _training_state.get('experiment'),
            'start_time': _training_state.get('start_time'),
            'log_file': _training_state.get('log_file'),
        }

        # Read last lines of log for progress info
        log_file = _training_state.get('log_file')

    if log_file and Path(log_file).exists():
        try:
            with open(log_file, 'r') as f:
                lines = f.readlines()
                result['log_tail'] = ''.join(lines[-50:])

                # Parse progress from logs
                for line in reversed(lines):
                    if 'Epoch' in line and 'Loss' in line:
                        result['last_progress'] = line.strip()
                        break
        except Exception:
            pass

    return jsonify(result)


@app.route('/api/training/log')
def api_training_log():
    """Get training log contents."""
    log_file = _training_state.get('log_file')
    offset = request.args.get('offset', 0, type=int)

    if not log_file or not Path(log_file).exists():
        return jsonify({'log': '', 'offset': 0})

    try:
        with open(log_file, 'r') as f:
            f.seek(offset)
            content = f.read()
            new_offset = f.tell()

        return jsonify({'log': content, 'offset': new_offset})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/results/experiments')
def api_results_experiments():
    """List experiments with results."""
    experiments = []
    results_dir = PROJECT_ROOT / 'results'

    if results_dir.exists():
        for exp_dir in results_dir.iterdir():
            if exp_dir.is_dir() and exp_dir.name != 'web_logs':
                metrics_file = exp_dir / 'metrics.json'
                has_results = metrics_file.exists() or (exp_dir / 'checkpoints').exists()

                if has_results:
                    stat = exp_dir.stat()
                    experiments.append({
                        'name': exp_dir.name,
                        'path': str(exp_dir.relative_to(PROJECT_ROOT)),
                        'date': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M'),
                        'has_metrics': metrics_file.exists(),
                    })

    return jsonify({'experiments': sorted(experiments, key=lambda x: x['date'], reverse=True)})


@app.route('/api/results/compare')
def api_results_compare():
    """Compare results between experiments."""
    exp1 = request.args.get('exp1')
    exp2 = request.args.get('exp2')
    task_filter = request.args.get('task', 'all')

    if not exp1:
        return jsonify({'error': 'exp1 parameter required'}), 400

    result = {
        'exp1_name': Path(exp1).name if exp1 else None,
        'exp2_name': Path(exp2).name if exp2 else None,
        'exp1_metrics': None,
        'exp2_metrics': None,
        'exp1_history': None,
        'exp2_history': None,
        'samples': [],
    }

    # Load exp1 metrics
    exp1_metrics = load_experiment_metrics(exp1, task_filter)
    if exp1_metrics:
        result['exp1_metrics'] = exp1_metrics['metrics']
        result['exp1_history'] = exp1_metrics['history']

    # Load exp2 metrics if provided
    if exp2:
        exp2_metrics = load_experiment_metrics(exp2, task_filter)
        if exp2_metrics:
            result['exp2_metrics'] = exp2_metrics['metrics']
            result['exp2_history'] = exp2_metrics['history']

    # Load sample images
    samples = load_comparison_samples(exp1, exp2, task_filter)
    result['samples'] = samples

    return jsonify(result)


def load_experiment_metrics(exp_path: str, task_filter: str = 'all') -> Optional[Dict]:
    """Load metrics from experiment directory."""
    exp_dir = PROJECT_ROOT / exp_path

    metrics_file = exp_dir / 'metrics.json'
    if not metrics_file.exists():
        return None

    try:
        with open(metrics_file, 'r') as f:
            data = json.load(f)

        # Filter by task if needed
        metrics = data.get('final_metrics', {})
        if task_filter != 'all' and task_filter in metrics:
            metrics = {task_filter: metrics[task_filter]}

        # Load training history
        history = {
            'epochs': list(range(1, len(data.get('train_loss', [])) + 1)),
            'loss': data.get('train_loss', []),
            'val_loss': data.get('val_loss', []),
            'psnr': data.get('val_psnr', []),
            'ssim': data.get('val_ssim', []),
        }

        return {'metrics': metrics, 'history': history}

    except Exception as e:
        logger.warning(f"Failed to load metrics from {exp_path}: {e}")
        return None


def load_comparison_samples(exp1: str, exp2: Optional[str], task_filter: str) -> list:
    """Load sample images for visual comparison."""
    samples = []
    exp1_dir = PROJECT_ROOT / exp1 / 'samples'

    if not exp1_dir.exists():
        return samples

    # Find sample images
    for img_path in sorted(exp1_dir.glob('*.png'))[:10]:
        sample = {
            'name': img_path.stem,
            'input_url': None,
            'gt_url': None,
            'exp1_output_url': f'/api/results/image?path={exp1}/samples/{img_path.name}',
            'exp1_metrics': {},
        }

        # Check for input/gt images
        input_path = exp1_dir / f'{img_path.stem}_input.png'
        gt_path = exp1_dir / f'{img_path.stem}_gt.png'

        if input_path.exists():
            sample['input_url'] = f'/api/results/image?path={exp1}/samples/{input_path.name}'
        if gt_path.exists():
            sample['gt_url'] = f'/api/results/image?path={exp1}/samples/{gt_path.name}'

        # Add exp2 if provided
        if exp2:
            exp2_dir = PROJECT_ROOT / exp2 / 'samples'
            exp2_img = exp2_dir / img_path.name
            if exp2_img.exists():
                sample['exp2_output_url'] = f'/api/results/image?path={exp2}/samples/{img_path.name}'
                sample['exp2_metrics'] = {}

        samples.append(sample)

    return samples


@app.route('/api/results/image')
def api_results_image():
    """Serve result image with path traversal protection."""
    path = request.args.get('path')
    if not path:
        return jsonify({'error': 'path parameter required'}), 400

    full_path = (PROJECT_ROOT / path).resolve()
    results_base = (PROJECT_ROOT / 'results').resolve()
    try:
        full_path.relative_to(results_base)
    except ValueError:
        return jsonify({'error': 'Invalid path'}), 400

    if not full_path.exists():
        return jsonify({'error': 'Image not found'}), 404

    return send_file(str(full_path))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='TaskCondDiff Web UI')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host address')
    parser.add_argument('--port', type=int, default=5000, help='Port number')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()

    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║              TaskCondDiff Web Interface                          ║
║══════════════════════════════════════════════════════════════════║
║  Open in browser: http://localhost:{args.port}                       ║
║  API Health: http://localhost:{args.port}/api/health                 ║
╚══════════════════════════════════════════════════════════════════╝
    """)

    app.run(host=args.host, port=args.port, debug=args.debug)
