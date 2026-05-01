import argparse
import os
import sys
from pathlib import Path

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from neural_cinema.config import load_config, get_config
from neural_cinema.eeg import EEGProcessor, REMDetector, FeatureExtractor, EEGEncoder
from neural_cinema.generative import DreamDiffuser, VideoGenerator
from neural_cinema.data import DataModule
from neural_cinema.trainer import Trainer
from neural_cinema.inference import InferenceEngine


def train(args):
    print("=" * 60)
    print("神经电影机 - 训练模式")
    print("=" * 60)
    
    config = load_config(args.config)
    
    print("\n初始化数据模块...")
    data_module = DataModule(config)
    data_module.setup(
        use_synthetic=args.use_synthetic,
        synthetic_samples=args.samples
    )
    train_loader, val_loader, _ = data_module.get_dataloaders()
    print(f"训练集大小: {len(data_module.train_dataset)}")
    print(f"验证集大小: {len(data_module.val_dataset)}")
    
    print("\n初始化模型...")
    eeg_encoder = EEGEncoder(config)
    diffusion_model = DreamDiffuser(config)
    
    print(f"EEG编码器参数数量: {sum(p.numel() for p in eeg_encoder.parameters()):,}")
    print(f"扩散模型参数数量: {sum(p.numel() for p in diffusion_model.parameters()):,}")
    
    print("\n初始化训练器...")
    trainer = Trainer(config, device=args.device)
    trainer.setup(eeg_encoder, diffusion_model, train_loader, val_loader)
    
    if args.resume:
        print(f"\n从检查点恢复: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    print("\n开始训练...")
    trainer.fit()
    
    print("\n训练完成!")


def infer(args):
    print("=" * 60)
    print("神经电影机 - 推理模式")
    print("=" * 60)
    
    config = load_config(args.config)
    
    print("\n初始化模型...")
    eeg_encoder = EEGEncoder(config)
    diffusion_model = DreamDiffuser(config)
    
    print("\n初始化推理引擎...")
    inference_engine = InferenceEngine(config, device=args.device)
    inference_engine.load_models(eeg_encoder, diffusion_model)
    
    if args.checkpoint:
        print(f"加载检查点: {args.checkpoint}")
        inference_engine._load_checkpoint(args.checkpoint)
    
    print("\n生成示例EEG数据...")
    import torch
    import numpy as np
    
    n_channels = config.get("eeg", {}).get("n_channels", 32)
    sampling_rate = config.get("eeg", {}).get("sampling_rate", 250)
    epoch_length = config.get("eeg", {}).get("epoch_length", 30)
    n_timepoints = int(sampling_rate * epoch_length)
    
    eeg = torch.randn(1, n_channels, n_timepoints)
    
    print("\n运行梦境生成管道...")
    results = inference_engine.run_pipeline(
        eeg,
        generate_video=args.video,
        num_frames=args.frames,
        save_output=True
    )
    
    print("\n" + "=" * 60)
    print("生成结果:")
    print(f"  图像输出: {results.get('image_path', '未保存')}")
    if args.video:
        print(f"  视频输出: {results.get('video_path', '未保存')}")
    print("=" * 60)


def process_eeg(args):
    print("=" * 60)
    print("神经电影机 - EEG处理模式")
    print("=" * 60)
    
    config = load_config(args.config)
    eeg_config = config.get("eeg", {})
    
    print("\n初始化EEG处理器...")
    processor = EEGProcessor(
        sampling_rate=eeg_config.get("sampling_rate", 250),
        n_channels=eeg_config.get("n_channels", 32),
        low_freq=eeg_config.get("low_freq", 0.5),
        high_freq=eeg_config.get("high_freq", 40.0),
        notch_freq=eeg_config.get("notch_freq", 50.0)
    )
    
    rem_detector = REMDetector(
        sampling_rate=eeg_config.get("sampling_rate", 250),
        eog_threshold=eeg_config.get("rem_detection", {}).get("eog_threshold", 1.5),
        emg_threshold=eeg_config.get("rem_detection", {}).get("emg_threshold", 0.3)
    )
    
    print("\n生成示例EEG数据...")
    import numpy as np
    
    n_channels = eeg_config.get("n_channels", 32)
    sampling_rate = eeg_config.get("sampling_rate", 250)
    duration = 60
    n_samples = int(sampling_rate * duration)
    
    eeg_data = np.random.randn(n_channels, n_samples).astype(np.float32)
    
    print("\n预处理EEG数据...")
    processed = processor.preprocess(eeg_data)
    print(f"  原始形状: {eeg_data.shape}")
    print(f"  处理后形状: {processed.shape}")
    
    print("\n提取频段...")
    bands = processor.extract_bands(processed)
    for name, band_data in bands.items():
        print(f"  {name} 波段形状: {band_data.shape}")
    
    print("\n检测REM睡眠...")
    epochs = processor.epochs_to_samples(
        processed,
        epoch_length=eeg_config.get("epoch_length", 30),
        overlap=eeg_config.get("overlap", 0.5)
    )
    print(f"  分割为 {epochs.shape[0]} 个时间窗")
    
    for i in range(min(3, epochs.shape[0])):
        result = rem_detector.detect_rem(
            eeg_data=epochs[i],
            epoch_index=i,
            timestamp=i * 30
        )
        print(f"  时间窗 {i}: REM={result.is_rem}, 置信度={result.confidence:.2f}, 阶段={result.stage_label}")
    
    print("\n" + "=" * 60)
    print("EEG处理完成!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="神经电影机 - 梦境可视化系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python main.py train --samples 1000 --epochs 50
  python main.py infer --video --frames 32
  python main.py process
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
        help="计算设备 (cuda/cpu, 默认: 自动选择)"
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
    
    process_parser = subparsers.add_parser("process", help="EEG处理模式")
    
    args = parser.parse_args()
    
    if args.mode is None:
        parser.print_help()
        return
    
    if args.mode == "train":
        train(args)
    elif args.mode == "infer":
        infer(args)
    elif args.mode == "process":
        process_eeg(args)


if __name__ == "__main__":
    main()
