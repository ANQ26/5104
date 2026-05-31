import argparse
import logging
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

logger = logging.getLogger("NeuralCinema")


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None
) -> logging.Logger:
    logger.setLevel(getattr(logging, log_level.upper()))
    
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def handle_exceptions(func: Callable) -> Callable:
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except FileNotFoundError as e:
            logger.error(f"文件不存在: {e}")
            logger.info("请检查文件路径是否正确")
            sys.exit(1)
        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"CUDA内存不足: {e}")
            logger.info("建议: 减小batch_size或使用CPU运行")
            sys.exit(1)
        except PermissionError as e:
            logger.error(f"权限错误: {e}")
            logger.info("请检查文件/目录权限")
            sys.exit(1)
        except ValueError as e:
            logger.error(f"参数错误: {e}")
            sys.exit(1)
        except KeyboardInterrupt:
            logger.warning("用户中断执行")
            sys.exit(0)
        except Exception as e:
            logger.error(f"发生意外错误: {e}")
            logger.debug(traceback.format_exc())
            sys.exit(1)
    return wrapper


def validate_file_path(path: str, must_exist: bool = True, file_type: str = "文件") -> Path:
    path_obj = Path(path)
    
    if must_exist:
        if not path_obj.exists():
            raise FileNotFoundError(f"{file_type}不存在: {path}")
        if not path_obj.is_file() and file_type != "目录":
            raise ValueError(f"路径不是有效的{file_type}: {path}")
    
    return path_obj


def validate_directory_path(path: str, create_if_missing: bool = True) -> Path:
    path_obj = Path(path)
    
    if not path_obj.exists():
        if create_if_missing:
            path_obj.mkdir(parents=True, exist_ok=True)
            logger.info(f"创建目录: {path_obj}")
        else:
            raise FileNotFoundError(f"目录不存在: {path}")
    
    if not path_obj.is_dir():
        raise ValueError(f"路径不是有效的目录: {path}")
    
    return path_obj


def validate_device(device: Optional[str]) -> str:
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
            logger.info(f"自动选择设备: CUDA (GPU: {torch.cuda.get_device_name(0)})")
        else:
            device = "cpu"
            logger.info("自动选择设备: CPU (CUDA不可用)")
    else:
        device = device.lower()
        if device == "cuda":
            if not torch.cuda.is_available():
                logger.warning("CUDA不可用，回退到CPU")
                device = "cpu"
            else:
                logger.info(f"使用指定设备: CUDA (GPU: {torch.cuda.get_device_name(0)})")
        elif device == "cpu":
            logger.info("使用指定设备: CPU")
        else:
            raise ValueError(f"不支持的设备类型: {device}，请使用 'cuda' 或 'cpu'")
    
    return device


def validate_positive_int(value: Any, name: str, min_value: int = 1, max_value: Optional[int] = None) -> int:
    if not isinstance(value, (int, float)):
        raise ValueError(f"{name}必须是数字类型")
    
    value = int(value)
    
    if value < min_value:
        raise ValueError(f"{name}必须大于等于 {min_value}")
    
    if max_value is not None and value > max_value:
        raise ValueError(f"{name}必须小于等于 {max_value}")
    
    return value


def load_configuration(config_path: str) -> Dict[str, Any]:
    config_file = validate_file_path(config_path, must_exist=True, file_type="配置文件")
    
    logger.info(f"加载配置文件: {config_file}")
    
    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        
        if config is None:
            config = {}
        
        logger.debug(f"配置内容: {config}")
        return config
        
    except yaml.YAMLError as e:
        raise ValueError(f"配置文件格式错误: {e}")


def validate_config(config: Dict[str, Any]) -> List[str]:
    errors = []

    required_sections = ["eeg", "model", "training", "data", "inference"]
    for section in required_sections:
        if section not in config:
            errors.append(f"缺少必需配置节: '{section}'")

    if "eeg" in config:
        eeg = config["eeg"]
        eeg_fields = {
            "sampling_rate": (int, float),
            "n_channels": (int,),
            "epoch_length": (int, float),
        }
        for field, types in eeg_fields.items():
            if field not in eeg:
                errors.append(f"eeg 节缺少字段: '{field}'")
            elif not isinstance(eeg[field], types):
                errors.append(f"eeg.{field} 类型错误，期望数值类型")
            elif eeg[field] <= 0:
                errors.append(f"eeg.{field} 必须为正数，当前值: {eeg[field]}")

    if "model" in config:
        model = config["model"]
        if "eeg_encoder" not in model:
            errors.append("model 节缺少 'eeg_encoder' 配置")
        else:
            encoder = model["eeg_encoder"]
            for field in ["hidden_dim", "num_layers", "num_heads"]:
                if field in encoder and (not isinstance(encoder[field], int) or encoder[field] <= 0):
                    errors.append(f"model.eeg_encoder.{field} 必须为正整数")
        if "diffusion" not in model:
            errors.append("model 节缺少 'diffusion' 配置")
        else:
            diffusion = model["diffusion"]
            if "timesteps" in diffusion and (not isinstance(diffusion["timesteps"], int) or diffusion["timesteps"] <= 0):
                errors.append("model.diffusion.timesteps 必须为正整数")
            if "image_size" in diffusion and (not isinstance(diffusion["image_size"], int) or diffusion["image_size"] <= 0):
                errors.append("model.diffusion.image_size 必须为正整数")

    if "training" in config:
        training = config["training"]
        if "batch_size" in training and (not isinstance(training["batch_size"], int) or training["batch_size"] <= 0):
            errors.append("training.batch_size 必须为正整数")
        if "learning_rate" in training and (not isinstance(training["learning_rate"], (int, float)) or training["learning_rate"] <= 0):
            errors.append("training.learning_rate 必须为正数")
        if "epochs" in training and (not isinstance(training["epochs"], int) or training["epochs"] <= 0):
            errors.append("training.epochs 必须为正整数")

    if "inference" in config:
        inference = config["inference"]
        if "output_dir" not in inference:
            errors.append("inference 节缺少 'output_dir' 字段")

    return errors


def run_config_check(config_path: str) -> Tuple[bool, Dict[str, Any]]:
    logger.info("正在检查配置文件...")

    config_file = Path(config_path)
    if not config_file.exists():
        logger.error(f"配置文件不存在: {config_path}")
        return False, {}

    if not config_file.suffix in (".yaml", ".yml"):
        logger.error(f"配置文件格式不支持: {config_file.suffix}，请使用 .yaml 或 .yml")
        return False, {}

    try:
        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        logger.error(f"配置文件YAML格式错误: {e}")
        return False, {}

    if config is None:
        logger.error("配置文件为空")
        return False, {}

    errors = validate_config(config)

    if errors:
        logger.error(f"配置检查发现 {len(errors)} 个问题:")
        for i, err in enumerate(errors, 1):
            logger.error(f"  [{i}] {err}")
        return False, config

    logger.info("配置文件检查通过 ✓")
    return True, config


ALLOWED_CLEAN_EXTENSIONS = {
    "images": {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif", ".webp"},
    "videos": {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv"},
    "logs": {".log"},
}

PROTECTED_FILE_PATTERNS = {
    "config.yaml", "config.yml", "requirements.txt",
    "README.md", "LICENSE", ".gitignore", "main.py",
}

PROTECTED_EXTENSIONS = {
    ".py", ".yaml", ".yml", ".toml", ".cfg", ".ini",
    ".md", ".rst", ".txt", ".sh", ".bat",
}

PROTECTED_DIRECTORIES = {
    "neural_cinema", ".git", "__pycache__", "data",
    ".venv", "venv", "env", "node_modules",
}


def is_safe_output_directory(output_dir: Path) -> Tuple[bool, str]:
    resolved = output_dir.resolve()
    project = project_root.resolve()

    if resolved == project:
        return False, "输出目录不能是项目根目录"

    for protected in PROTECTED_DIRECTORIES:
        protected_path = (project / protected).resolve()
        if resolved == protected_path or str(resolved).startswith(str(protected_path) + os.sep):
            return False, f"输出目录不能是受保护目录: {protected}"

    return True, ""


def is_protected_file(file_path: Path) -> bool:
    name = file_path.name
    suffix = file_path.suffix.lower()

    if name in PROTECTED_FILE_PATTERNS:
        return True

    if suffix in PROTECTED_EXTENSIONS:
        return True

    if name.startswith(".") and suffix not in {".log"}:
        return True

    if "checkpoint" in name and suffix == ".pt":
        return True

    return False


def clean_output_directory(
    output_dir: str,
    file_types: Optional[List[str]] = None,
    dry_run: bool = False,
    force: bool = False,
) -> Dict[str, Any]:
    output_path = Path(output_dir)

    result = {
        "deleted": {"images": 0, "videos": 0, "logs": 0},
        "skipped": {"protected": 0, "unrecognized": 0},
        "errors": [],
    }

    if not output_path.exists():
        logger.info(f"输出目录不存在，无需清理: {output_dir}")
        return result

    if not output_path.is_dir():
        result["errors"].append(f"路径不是目录: {output_dir}")
        logger.error(f"路径不是目录: {output_dir}")
        return result

    safe, reason = is_safe_output_directory(output_path)
    if not safe:
        result["errors"].append(reason)
        logger.error(f"安全检查未通过: {reason}")
        return result

    if file_types is None:
        file_types = ["images", "videos", "logs"]

    target_exts = set()
    for ft in file_types:
        target_exts.update(ALLOWED_CLEAN_EXTENSIONS.get(ft, set()))

    try:
        all_files = list(output_path.rglob("*"))
    except PermissionError as e:
        result["errors"].append(f"无权限遍历目录: {e}")
        logger.error(f"无权限遍历目录: {e}")
        return result

    files_to_delete = []
    for f in all_files:
        if not f.is_file():
            continue

        suffix = f.suffix.lower()

        if is_protected_file(f):
            result["skipped"]["protected"] += 1
            logger.debug(f"跳过受保护文件: {f.name}")
            continue

        if suffix not in target_exts:
            result["skipped"]["unrecognized"] += 1
            continue

        category = None
        for ft in file_types:
            if suffix in ALLOWED_CLEAN_EXTENSIONS.get(ft, set()):
                category = ft
                break

        if category:
            files_to_delete.append((f, category))

    frame_dirs_to_delete = []
    if "videos" in file_types:
        try:
            for d in output_path.glob("*_frames"):
                if d.is_dir():
                    frame_dirs_to_delete.append(d)
        except PermissionError:
            result["errors"].append("无权限扫描帧目录")

    if not dry_run and not force and (files_to_delete or frame_dirs_to_delete):
        total_count = len(files_to_delete)
        for d in frame_dirs_to_delete:
            try:
                total_count += len(list(d.iterdir()))
            except PermissionError:
                pass

        logger.warning(f"即将删除 {total_count} 个文件，目录: {output_path}")
        try:
            confirm = input("确认删除? (输入 yes 确认，其他取消): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            confirm = ""

        if confirm not in ("yes", "y"):
            logger.info("用户取消操作，未删除任何文件")
            return result

    for f, category in files_to_delete:
        if dry_run:
            result["deleted"][category] += 1
            continue
        try:
            f.unlink()
            result["deleted"][category] += 1
        except PermissionError:
            result["errors"].append(f"无权限删除: {f}")
            logger.warning(f"无权限删除文件: {f}")
        except OSError as e:
            result["errors"].append(f"删除失败 {f}: {e}")
            logger.warning(f"删除文件失败: {f} - {e}")

    if "videos" in file_types:
        for d in frame_dirs_to_delete:
            try:
                frame_count = len(list(d.iterdir()))
            except PermissionError:
                frame_count = 0

            if dry_run:
                result["deleted"]["videos"] += frame_count
                continue
            try:
                shutil.rmtree(d)
                result["deleted"]["videos"] += frame_count
            except PermissionError:
                result["errors"].append(f"无权限删除帧目录: {d}")
                logger.warning(f"无权限删除帧目录: {d}")
            except OSError as e:
                result["errors"].append(f"删除帧目录失败 {d}: {e}")
                logger.warning(f"删除帧目录失败: {d} - {e}")

    return result


def get_eeg_config(config: Dict[str, Any]) -> Dict[str, Any]:
    eeg_config = config.get("eeg", {})
    return {
        "sampling_rate": eeg_config.get("sampling_rate", 250),
        "n_channels": eeg_config.get("n_channels", 32),
        "epoch_length": eeg_config.get("epoch_length", 30),
        "overlap": eeg_config.get("overlap", 0.5),
        "low_freq": eeg_config.get("low_freq", 0.5),
        "high_freq": eeg_config.get("high_freq", 40.0),
        "notch_freq": eeg_config.get("notch_freq", 50.0),
    }


def get_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
    model_config = config.get("model", {})
    eeg_encoder = model_config.get("eeg_encoder", {})
    diffusion = model_config.get("diffusion", {})
    pretrained_bridge = model_config.get("pretrained_bridge", {})
    lora = model_config.get("lora", {})
    rendering = model_config.get("rendering", {})

    return {
        "eeg_encoder": {
            "hidden_dim": eeg_encoder.get("hidden_dim", 256),
            "num_layers": eeg_encoder.get("num_layers", 4),
            "num_heads": eeg_encoder.get("num_heads", 8),
            "dropout": eeg_encoder.get("dropout", 0.1),
        },
        "diffusion": {
            "timesteps": diffusion.get("timesteps", 1000),
            "image_size": diffusion.get("image_size", 256),
            "channels": diffusion.get("channels", 3),
            "beta_start": diffusion.get("beta_start", 0.0001),
            "beta_end": diffusion.get("beta_end", 0.02),
            "schedule": diffusion.get("schedule", "linear"),
        },
        "pretrained_bridge": {
            "enabled": pretrained_bridge.get("enabled", False),
            "backbone": pretrained_bridge.get("backbone", "clip-vit-base"),
            "hidden_dim": pretrained_bridge.get("hidden_dim", 768),
            "num_layers": pretrained_bridge.get("num_layers", 12),
            "num_heads": pretrained_bridge.get("num_heads", 12),
            "mlp_dim": pretrained_bridge.get("mlp_dim", 3072),
            "patch_size": pretrained_bridge.get("patch_size", 50),
            "freeze_backbone": pretrained_bridge.get("freeze_backbone", True),
        },
        "lora": {
            "enabled": lora.get("enabled", False),
            "rank": lora.get("rank", 8),
            "alpha": lora.get("alpha", 16),
            "target_modules": lora.get("target_modules", ["qkv", "proj", "q_proj", "v_proj"]),
            "dropout": lora.get("dropout", 0.0),
        },
        "rendering": {
            "freq_loss_weight": rendering.get("freq_loss_weight", 0.1),
            "detail_attention": rendering.get("detail_attention", False),
            "temporal_coherence_weight": rendering.get("temporal_coherence_weight", 0.05),
            "motion_compensation": rendering.get("motion_compensation", False),
            "advanced_optimization": rendering.get("advanced_optimization", False),
            "refinement_enabled": rendering.get("refinement_enabled", True),
            "refiner_hidden_channels": rendering.get("refiner_hidden_channels", 64),
            "refiner_num_blocks": rendering.get("refiner_num_blocks", 4),
            "enable_deblur": rendering.get("enable_deblur", True),
            "enable_denoise": rendering.get("enable_denoise", True),
            "enable_antiflicker": rendering.get("enable_antiflicker", True),
            "enable_lighting": rendering.get("enable_lighting", True),
            "enable_texture": rendering.get("enable_texture", True),
            "optimization_loss_weight": rendering.get("optimization_loss_weight", 0.1),
        }
    }


def get_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
    training_config = config.get("training", {})
    return {
        "batch_size": training_config.get("batch_size", 16),
        "learning_rate": training_config.get("learning_rate", 1e-4),
        "epochs": training_config.get("epochs", 100),
        "gradient_accumulation_steps": training_config.get("gradient_accumulation_steps", 4),
        "mixed_precision": training_config.get("mixed_precision", "fp16"),
        "save_every": training_config.get("save_every", 10),
        "eval_every": training_config.get("eval_every", 5),
    }


def get_inference_config(config: Dict[str, Any]) -> Dict[str, Any]:
    inference_config = config.get("inference", {})
    return {
        "device": inference_config.get("device", "cuda"),
        "output_dir": inference_config.get("output_dir", "./outputs"),
        "fps": inference_config.get("fps", 24),
        "duration": inference_config.get("duration", 10),
    }


def load_real_eeg_data(
    data_path: str,
    n_channels: int = 32,
    sampling_rate: int = 250
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    data_file = validate_file_path(data_path, must_exist=True, file_type="EEG数据文件")
    
    logger.info(f"加载EEG数据: {data_file}")
    
    if data_file.suffix == ".npz":
        data = np.load(data_file)
        if "eeg" in data:
            eeg_data = data["eeg"]
            logger.info(f"从NPZ文件加载EEG数据，形状: {eeg_data.shape}")
            
            if eeg_data.ndim == 2:
                eeg_data = eeg_data[np.newaxis, ...]
            
            rem_labels = data["rem_labels"] if "rem_labels" in data else None
            return eeg_data.astype(np.float32), rem_labels
        else:
            raise ValueError(f"NPZ文件中未找到'eeg'数组，可用键: {list(data.keys())}")
    
    elif data_file.suffix == ".npy":
        eeg_data = np.load(data_file).astype(np.float32)
        logger.info(f"从NPY文件加载EEG数据，形状: {eeg_data.shape}")
        
        if eeg_data.ndim == 2:
            eeg_data = eeg_data[np.newaxis, ...]
        
        return eeg_data, None
    
    elif data_file.suffix == ".csv":
        import pandas as pd
        df = pd.read_csv(data_file)
        eeg_data = df.values.astype(np.float32)
        logger.info(f"从CSV文件加载EEG数据，形状: {eeg_data.shape}")
        
        if eeg_data.shape[0] == n_channels:
            eeg_data = eeg_data[np.newaxis, ...]
        elif eeg_data.shape[1] == n_channels:
            eeg_data = eeg_data.T[np.newaxis, ...]
        else:
            raise ValueError(f"CSV数据形状 {eeg_data.shape} 与预期通道数 {n_channels} 不匹配")
        
        return eeg_data, None
    
    else:
        raise ValueError(f"不支持的文件格式: {data_file.suffix}，支持的格式: .npz, .npy, .csv")


def load_checkpoint_safely(
    checkpoint_path: str,
    model: torch.nn.Module,
    device: str,
    model_name: str = "模型"
) -> Tuple[bool, Dict[str, Any]]:
    checkpoint_file = validate_file_path(checkpoint_path, must_exist=True, file_type="检查点文件")
    
    logger.info(f"加载{model_name}检查点: {checkpoint_file}")
    
    try:
        checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=False)
        
        state_dict_key = None
        if "eeg_encoder_state_dict" in checkpoint:
            state_dict_key = "eeg_encoder_state_dict"
        elif "diffusion_state_dict" in checkpoint:
            state_dict_key = "diffusion_state_dict"
        elif "state_dict" in checkpoint:
            state_dict_key = "state_dict"
        
        if state_dict_key:
            model.load_state_dict(checkpoint[state_dict_key])
            logger.info(f"{model_name}状态字典加载成功")
        
        return True, checkpoint
        
    except Exception as e:
        logger.warning(f"加载检查点失败: {e}")
        logger.info("将使用随机初始化的权重继续")
        return False, {}


def print_banner(title: str):
    width = 60
    logger.info("=" * width)
    logger.info(f"{title:^{width}}")
    logger.info("=" * width)


def print_section(title: str):
    logger.info("")
    logger.info("-" * 40)
    logger.info(f"[{title}]")
    logger.info("-" * 40)


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}秒"
    elif seconds < 3600:
        return f"{seconds/60:.1f}分钟"
    else:
        return f"{seconds/3600:.1f}小时"


def create_models(config: Dict[str, Any]) -> Tuple[Any, Any]:
    from neural_cinema.eeg import EEGEncoder
    from neural_cinema.generative import DreamDiffuser

    print_section("初始化模型")

    model_config = config.get("model", {})
    bridge_config = model_config.get("pretrained_bridge", {})
    lora_config = model_config.get("lora", {})
    rendering_config = model_config.get("rendering", {})

    eeg_encoder = EEGEncoder(config)
    diffusion_model = DreamDiffuser(config)

    eeg_params = sum(p.numel() for p in eeg_encoder.parameters())
    diffusion_params = sum(p.numel() for p in diffusion_model.parameters())

    logger.info(f"EEG编码器参数数量: {eeg_params:,}")
    logger.info(f"扩散模型参数数量: {diffusion_params:,}")
    logger.info(f"总参数数量: {(eeg_params + diffusion_params):,}")

    if bridge_config.get("enabled", False):
        logger.info(f"  [已启用] 预训练语义桥接 (backbone={bridge_config.get('backbone', 'clip-vit-base')})")
    if lora_config.get("enabled", False):
        logger.info(f"  [已启用] LoRA微调 (rank={lora_config.get('rank', 8)}, alpha={lora_config.get('alpha', 16)})")
    if rendering_config.get("detail_attention", False):
        logger.info("  [已启用] 细节增强注意力")
    if rendering_config.get("freq_loss_weight", 0) > 0:
        logger.info(f"  [已启用] 频率感知损失 (权重={rendering_config.get('freq_loss_weight')})")
    if rendering_config.get("advanced_optimization", False):
        logger.info("  [已启用] 高级渲染优化器")
        if rendering_config.get("enable_deblur", True):
            logger.info("    - 自适应去模糊")
        if rendering_config.get("enable_denoise", True):
            logger.info("    - 小波去噪 + 非局部均值去噪")
        if rendering_config.get("enable_antiflicker", True):
            logger.info("    - 时序防闪烁")
        if rendering_config.get("enable_lighting", True):
            logger.info("    - 光照归一化 + 阴影高光恢复")
        if rendering_config.get("enable_texture", True):
            logger.info("    - 多尺度纹理增强")
        if rendering_config.get("optimization_loss_weight", 0) > 0:
            logger.info(f"    - 优化损失 (权重={rendering_config.get('optimization_loss_weight')})")

    return eeg_encoder, diffusion_model


def create_data_module(
    config: Dict[str, Any],
    use_synthetic: bool = True,
    synthetic_samples: int = 1000,
    data_path: Optional[str] = None
) -> Any:
    from neural_cinema.data import DataModule
    
    print_section("初始化数据模块")
    
    data_module = DataModule(config)
    
    if use_synthetic:
        logger.info(f"使用合成数据，样本数: {synthetic_samples}")
        data_module.setup(
            use_synthetic=True,
            synthetic_samples=synthetic_samples
        )
    elif data_path:
        logger.info(f"使用真实数据，路径: {data_path}")
        data_module.setup(
            use_synthetic=False,
            data_path=data_path
        )
    else:
        raise ValueError("必须指定 use_synthetic=True 或提供 data_path")
    
    if data_module.train_dataset:
        logger.info(f"训练集大小: {len(data_module.train_dataset)}")
    if data_module.val_dataset:
        logger.info(f"验证集大小: {len(data_module.val_dataset)}")
    if data_module.test_dataset:
        logger.info(f"测试集大小: {len(data_module.test_dataset)}")
    
    return data_module


@handle_exceptions
def train_command(args):
    print_banner("神经电影机 - 训练模式")

    start_time = time.time()

    valid, config = run_config_check(args.config)
    if not valid:
        logger.error("配置文件检查未通过，请修复后重试")
        sys.exit(1)
    
    args.device = validate_device(args.device)
    args.samples = validate_positive_int(args.samples, "样本数", min_value=1, max_value=100000)
    if args.epochs is not None:
        args.epochs = validate_positive_int(args.epochs, "训练轮数", min_value=1, max_value=10000)
        config["training"]["epochs"] = args.epochs
    
    if args.resume:
        validate_file_path(args.resume, must_exist=True, file_type="检查点文件")
    
    if not args.use_synthetic and args.data_path:
        validate_file_path(args.data_path, must_exist=True, file_type="数据文件")
    elif not args.use_synthetic:
        raise ValueError("使用真实数据时必须提供 --data-path 参数")
    
    if args.output_dir:
        validate_directory_path(args.output_dir, create_if_missing=True)
        config["inference"]["output_dir"] = args.output_dir
    
    data_module = create_data_module(
        config,
        use_synthetic=args.use_synthetic,
        synthetic_samples=args.samples,
        data_path=args.data_path if not args.use_synthetic else None
    )
    
    train_loader, val_loader, _ = data_module.get_dataloaders()
    
    eeg_encoder, diffusion_model = create_models(config)
    
    print_section("初始化训练器")
    
    from neural_cinema.trainer import Trainer
    
    trainer = Trainer(config, device=args.device)
    trainer.setup(eeg_encoder, diffusion_model, train_loader, val_loader)
    
    if args.resume:
        logger.info(f"从检查点恢复训练: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    print_section("开始训练")
    trainer.fit()
    
    duration = time.time() - start_time
    logger.info("")
    logger.info("=" * 60)
    logger.info("训练完成!")
    logger.info(f"总耗时: {format_duration(duration)}")
    logger.info(f"最佳验证损失: {trainer.best_val_loss:.4f}")
    logger.info("=" * 60)


@handle_exceptions
def infer_command(args):
    print_banner("神经电影机 - 推理模式")

    start_time = time.time()

    valid, config = run_config_check(args.config)
    if not valid:
        logger.error("配置文件检查未通过，请修复后重试")
        sys.exit(1)
    
    args.device = validate_device(args.device)
    args.frames = validate_positive_int(args.frames, "视频帧数", min_value=1, max_value=1000)
    
    if args.checkpoint:
        validate_file_path(args.checkpoint, must_exist=True, file_type="检查点文件")
    
    if args.output_dir:
        validate_directory_path(args.output_dir, create_if_missing=True)
        config["inference"]["output_dir"] = args.output_dir
    
    eeg_encoder, diffusion_model = create_models(config)
    
    print_section("初始化推理引擎")

    from neural_cinema.inference import InferenceEngine

    inference_engine = InferenceEngine(config, device=args.device)
    inference_engine.load_models(eeg_encoder, diffusion_model)

    if inference_engine.rendering_optimizer is not None:
        logger.info("  [已加载] 高级渲染优化器 (去模糊/去噪/光影/纹理/防闪烁)")
    if inference_engine.refiner is not None:
        logger.info("  [已加载] 梦境精炼器 (图像精炼+时序精炼)")
    if hasattr(eeg_encoder, 'semantic_bridge') and eeg_encoder.semantic_bridge is not None:
        logger.info("  [已加载] 预训练语义桥接 (Transformer 大模型特征提取)")

    if args.checkpoint:
        logger.info(f"加载检查点: {args.checkpoint}")
        inference_engine._load_checkpoint(args.checkpoint)
    
    print_section("准备EEG数据")
    
    eeg_config = get_eeg_config(config)
    n_channels = eeg_config["n_channels"]
    sampling_rate = eeg_config["sampling_rate"]
    epoch_length = eeg_config["epoch_length"]
    n_timepoints = int(sampling_rate * epoch_length)
    
    if args.eeg_file:
        eeg_data, _ = load_real_eeg_data(
            args.eeg_file,
            n_channels=n_channels,
            sampling_rate=sampling_rate
        )
        eeg = torch.from_numpy(eeg_data[0:1])
        logger.info(f"使用外部EEG文件: {args.eeg_file}")
    else:
        logger.info("生成示例EEG数据...")
        eeg = torch.randn(1, n_channels, n_timepoints)
    
    logger.info(f"EEG数据形状: {eeg.shape}")
    
    print_section("运行梦境生成管道")
    
    results = inference_engine.run_pipeline(
        eeg,
        generate_video=args.video,
        num_frames=args.frames,
        save_output=True
    )
    
    duration = time.time() - start_time
    
    logger.info("")
    logger.info("=" * 60)
    logger.info("生成结果:")
    logger.info(f"  图像输出: {results.get('image_path', '未保存')}")
    if args.video:
        logger.info(f"  视频输出: {results.get('video_path', '未保存')}")
    logger.info(f"总耗时: {format_duration(duration)}")
    logger.info("=" * 60)


@handle_exceptions
def process_command(args):
    print_banner("神经电影机 - EEG处理模式")

    start_time = time.time()

    valid, config = run_config_check(args.config)
    if not valid:
        logger.error("配置文件检查未通过，请修复后重试")
        sys.exit(1)

    eeg_config = get_eeg_config(config)
    
    print_section("初始化EEG处理器")
    
    from neural_cinema.eeg import EEGProcessor, REMDetector
    
    processor = EEGProcessor(
        sampling_rate=eeg_config["sampling_rate"],
        n_channels=eeg_config["n_channels"],
        low_freq=eeg_config["low_freq"],
        high_freq=eeg_config["high_freq"],
        notch_freq=eeg_config["notch_freq"]
    )
    
    rem_detector = REMDetector(
        sampling_rate=eeg_config["sampling_rate"],
        eog_threshold=eeg_config.get("rem_detection", {}).get("eog_threshold", 1.5),
        emg_threshold=eeg_config.get("rem_detection", {}).get("emg_threshold", 0.3)
    )
    
    logger.info(f"采样率: {eeg_config['sampling_rate']} Hz")
    logger.info(f"通道数: {eeg_config['n_channels']}")
    logger.info(f"频段: {eeg_config['low_freq']}-{eeg_config['high_freq']} Hz")
    
    print_section("准备EEG数据")
    
    n_channels = eeg_config["n_channels"]
    sampling_rate = eeg_config["sampling_rate"]
    
    if args.eeg_file:
        eeg_data, rem_labels = load_real_eeg_data(
            args.eeg_file,
            n_channels=n_channels,
            sampling_rate=sampling_rate
        )
        eeg_data = eeg_data[0]
        logger.info(f"使用外部EEG文件: {args.eeg_file}")
    else:
        logger.info("生成示例EEG数据...")
        duration = 60
        n_samples = int(sampling_rate * duration)
        eeg_data = np.random.randn(n_channels, n_samples).astype(np.float32)
    
    logger.info(f"EEG数据形状: {eeg_data.shape}")
    logger.info(f"数据时长: {eeg_data.shape[1] / sampling_rate:.1f}秒")
    
    print_section("预处理EEG数据")
    
    processed = processor.preprocess(eeg_data)
    logger.info(f"  原始形状: {eeg_data.shape}")
    logger.info(f"  处理后形状: {processed.shape}")
    logger.info(f"  处理后范围: [{processed.min():.3f}, {processed.max():.3f}]")
    
    print_section("提取频段")
    
    bands = processor.extract_bands(processed)
    for name, band_data in bands.items():
        power = np.mean(np.abs(band_data))
        logger.info(f"  {name} 波段: 形状={band_data.shape}, 平均功率={power:.4f}")
    
    print_section("检测REM睡眠")
    
    epochs = processor.epochs_to_samples(
        processed,
        epoch_length=eeg_config["epoch_length"],
        overlap=eeg_config["overlap"]
    )
    logger.info(f"  分割为 {epochs.shape[0]} 个时间窗 (每窗 {eeg_config['epoch_length']}秒)")
    
    rem_count = 0
    for i in range(min(5, epochs.shape[0])):
        result = rem_detector.detect_rem(
            eeg_data=epochs[i],
            epoch_index=i,
            timestamp=i * eeg_config["epoch_length"]
        )
        if result.is_rem:
            rem_count += 1
        logger.info(
            f"  时间窗 {i}: "
            f"REM={'是' if result.is_rem else '否'}, "
            f"置信度={result.confidence:.2f}, "
            f"睡眠阶段={result.stage_label}"
        )
    
    if epochs.shape[0] > 5:
        logger.info(f"  ... (共 {epochs.shape[0]} 个时间窗)")
    
    duration = time.time() - start_time
    
    logger.info("")
    logger.info("=" * 60)
    logger.info("EEG处理完成!")
    logger.info(f"检测到 {rem_count}/{min(5, epochs.shape[0])} 个REM时间窗")
    logger.info(f"总耗时: {format_duration(duration)}")
    logger.info("=" * 60)


@handle_exceptions
def clean_command(args):
    print_banner("神经电影机 - 清理输出目录")

    valid, config = run_config_check(args.config)
    if not valid:
        logger.error("配置文件检查未通过，请修复配置后再执行清理")
        sys.exit(1)

    output_dir = args.output_dir or config.get("inference", {}).get("output_dir", "./outputs")

    file_types = []
    if args.images:
        file_types.append("images")
    if args.videos:
        file_types.append("videos")
    if args.logs:
        file_types.append("logs")
    if not file_types:
        file_types = ["images", "videos", "logs"]

    logger.info(f"目标目录: {Path(output_dir).resolve()}")
    logger.info(f"清理类型: {', '.join(file_types)}")
    logger.info(f"安全保护: 自动跳过代码文件、配置文件、检查点文件")

    if args.dry_run:
        logger.info("[预览模式] 不会实际删除文件")

    result = clean_output_directory(
        output_dir,
        file_types=file_types,
        dry_run=args.dry_run,
        force=args.force,
    )

    deleted = result["deleted"]
    skipped = result["skipped"]
    errors = result["errors"]
    total_deleted = sum(deleted.values())
    total_skipped = sum(skipped.values())

    logger.info("")
    logger.info("=" * 60)
    if args.dry_run:
        logger.info("预览结果 (未实际删除):")
    else:
        logger.info("清理完成:")
    logger.info(f"  已删除图片: {deleted['images']} 个")
    logger.info(f"  已删除视频: {deleted['videos']} 个")
    logger.info(f"  已删除日志: {deleted['logs']} 个")
    logger.info(f"  删除总计: {total_deleted} 个")
    if total_skipped > 0:
        logger.info(f"  安全跳过: {skipped['protected']} 个受保护文件, "
                    f"{skipped['unrecognized']} 个非目标文件")
    if errors:
        logger.warning(f"  操作异常: {len(errors)} 个")
        for err in errors:
            logger.warning(f"    - {err}")
    logger.info("=" * 60)


@handle_exceptions
def check_command(args):
    print_banner("神经电影机 - 配置检查")

    valid, config = run_config_check(args.config)

    if valid:
        logger.info("")
        logger.info("配置概要:")
        eeg = config.get("eeg", {})
        logger.info(f"  EEG: {eeg.get('n_channels', '?')} 通道, {eeg.get('sampling_rate', '?')} Hz")
        model = config.get("model", {})
        encoder = model.get("eeg_encoder", {})
        diffusion = model.get("diffusion", {})
        logger.info(f"  编码器: {encoder.get('hidden_dim', '?')}d, {encoder.get('num_layers', '?')} 层")
        logger.info(f"  扩散模型: {diffusion.get('timesteps', '?')} 步, {diffusion.get('image_size', '?')}px")
        training = config.get("training", {})
        logger.info(f"  训练: {training.get('epochs', '?')} 轮, batch={training.get('batch_size', '?')}, lr={training.get('learning_rate', '?')}")
    else:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="神经电影机 - 梦境可视化系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 训练模式
  python main.py train --samples 1000 --epochs 50
  python main.py train --use-synthetic False --data-path ./data/eeg_data.npz
  python main.py train --resume ./outputs/checkpoint_best.pt

  # 推理模式
  python main.py infer --checkpoint ./outputs/checkpoint_best.pt
  python main.py infer --video --frames 32 --eeg-file ./data/my_eeg.npz

  # EEG处理模式
  python main.py process
  python main.py process --eeg-file ./data/eeg_data.npz

  # 清理输出目录
  python main.py clean
  python main.py clean --images --videos
  python main.py clean --dry-run
  python main.py clean --force

  # 检查配置文件
  python main.py check
  python main.py check --config custom_config.yaml
        """
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="配置文件路径 (默认: config.yaml)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu", None],
        help="计算设备 (cuda/cpu, 默认: 自动选择)"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录 (默认: ./outputs)"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别 (默认: INFO)"
    )
    
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="日志文件路径 (可选)"
    )
    
    subparsers = parser.add_subparsers(dest="mode", help="运行模式")
    
    train_parser = subparsers.add_parser("train", help="训练模式")
    train_parser.add_argument(
        "--use-synthetic",
        action="store_true",
        default=True,
        help="使用合成数据 (默认: True)"
    )
    train_parser.add_argument(
        "--samples",
        type=int,
        default=1000,
        help="合成数据样本数 (默认: 1000)"
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="训练轮数 (覆盖配置文件)"
    )
    train_parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="从检查点恢复训练"
    )
    train_parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="真实EEG数据路径 (当 use-synthetic=False 时使用)"
    )
    
    infer_parser = subparsers.add_parser("infer", help="推理模式")
    infer_parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="模型检查点路径"
    )
    infer_parser.add_argument(
        "--video",
        action="store_true",
        help="生成视频"
    )
    infer_parser.add_argument(
        "--frames",
        type=int,
        default=16,
        help="视频帧数 (默认: 16)"
    )
    infer_parser.add_argument(
        "--eeg-file",
        type=str,
        default=None,
        help="外部EEG数据文件路径 (支持 .npz, .npy, .csv)"
    )
    
    process_parser = subparsers.add_parser("process", help="EEG处理模式")
    process_parser.add_argument(
        "--eeg-file",
        type=str,
        default=None,
        help="外部EEG数据文件路径 (支持 .npz, .npy, .csv)"
    )

    clean_parser = subparsers.add_parser("clean", help="清理输出目录")
    clean_parser.add_argument(
        "--images",
        action="store_true",
        help="清理图片文件 (.png, .jpg, .bmp 等)"
    )
    clean_parser.add_argument(
        "--videos",
        action="store_true",
        help="清理视频文件 (.mp4, .avi 等)"
    )
    clean_parser.add_argument(
        "--logs",
        action="store_true",
        help="清理日志文件 (.log)"
    )
    clean_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="预览模式，只显示将被删除的文件数量，不实际删除"
    )
    clean_parser.add_argument(
        "--force",
        action="store_true",
        help="跳过二次确认，直接执行清理"
    )

    subparsers.add_parser("check", help="检查配置文件")

    args = parser.parse_args()
    
    setup_logging(log_level=args.log_level, log_file=args.log_file)
    
    if args.mode is None:
        parser.print_help()
        return
    
    if args.mode == "train":
        train_command(args)
    elif args.mode == "infer":
        infer_command(args)
    elif args.mode == "process":
        process_command(args)
    elif args.mode == "clean":
        clean_command(args)
    elif args.mode == "check":
        check_command(args)


if __name__ == "__main__":
    main()
