import torch

print("=" * 60)
print("PyTorch GPU 环境检查")
print("=" * 60)

# 检查 CUDA 是否可用
print(f"CUDA 可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    # GPU 信息
    print(f"GPU 数量: {torch.cuda.device_count()}")
    print(f"当前 GPU: {torch.cuda.current_device()}")
    print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
    
    # CUDA 版本
    print(f"PyTorch 内置 CUDA 版本: {torch.version.cuda}")
    
    # 测试 GPU 计算
    print("\n测试 GPU 计算:")
    x = torch.rand(1000, 1000).cuda()
    y = torch.rand(1000, 1000).cuda()
    z = torch.matmul(x, y)
    print(f"✅ GPU 矩阵运算成功！结果形状: {z.shape}")
    
    # cuDNN 检查
    print(f"\ncuDNN 可用: {torch.backends.cudnn.enabled}")
    print(f"cuDNN 版本: {torch.backends.cudnn.version()}")
else:
    print("❌ CUDA 不可用，将使用 CPU")

print("=" * 60)