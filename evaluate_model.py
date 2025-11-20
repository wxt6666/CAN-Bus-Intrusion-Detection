import torch
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
import joblib
import argparse
import logging
import os

# 从你的主脚本中导入必要的类和函数
# 这可以避免代码重复，并确保使用相同的模型结构和预处理逻辑
from CAN_Bus_Intrusion_Detection_System import CANIDS, CANDataset, hex_to_int, parse_timestamp, format_metrics, plot_confusion_matrix

# 配置日志
logging.basicConfig(
   level=logging.INFO,
   format='%(asctime)s - %(levelname)s - %(message)s',
   datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def evaluate(data_path, model_path, scaler_path, sequence_length=5, batch_size=128):
    """
    加载预训练模型，对指定数据集进行评估，并生成详细性能报告。
    """
    # 1. 检查依赖文件是否存在
    if not os.path.exists(model_path):
        logger.error(f"Model file not found at '{model_path}'. Please train the model first.")
        return
    if not os.path.exists(scaler_path):
        logger.error(f"Scaler file not found at '{scaler_path}'. Please train the model first.")
        return
    if not os.path.exists(data_path):
        logger.error(f"Data file for evaluation not found at '{data_path}'.")
        return

    # 2. 设置设备并加载模型和Scaler
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    logger.info("Loading model and scaler...")
    scaler = joblib.load(scaler_path)
    model = CANIDS(input_dim=10).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()  # 切换到评估模式

    # 3. 加载并预处理评估数据
    logger.info(f"Loading and preprocessing data from '{data_path}'...")
    try:
        columns = ['Timestamp', 'CAN_ID', 'DLC'] + [f'DATA{i}' for i in range(8)] + ['Flag']
        df = pd.read_csv(data_path, sep=r'\s+', names=columns, on_bad_lines='skip')
    except Exception as e:
        logger.error(f"Failed to read data file: {e}")
        return

    features = []
    for _, row in df.iterrows():
        data = [hex_to_int(row[f'DATA{i}']) for i in range(8)]
        features.append(data + [parse_timestamp(row['Timestamp']), hex_to_int(row['DLC'])])

    # 关键：使用加载的 scaler 进行 transform (不能用 fit)
    X_scaled = scaler.transform(features)
    X_scaled = np.clip(X_scaled, -3, 3)
    y_true_full = (df['Flag'] == 'T').astype(int).values

    # 生成序列
    sequences, labels = [], []
    for i in range(len(X_scaled) - sequence_length + 1):
        sequences.append(X_scaled[i:i + sequence_length])
        labels.append(1 if any(y_true_full[i:i + sequence_length]) else 0)
    
    if not sequences:
        logger.warning("Not enough data to form any sequences.")
        return

    # 4. 创建 DataLoader 并进行预测
    eval_dataset = CANDataset(np.array(sequences), np.array(labels))
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    logger.info("Running model for prediction...")
    all_preds = []
    all_true = []
    with torch.no_grad():
        for X_batch, y_batch in eval_loader:
            X_batch = X_batch.to(device)
            output = model(X_batch)
            
            all_preds.extend((output > 0.5).cpu().numpy().flatten())
            all_true.extend(y_batch.cpu().numpy())

    # 5. 计算并展示性能指标
    logger.info("Evaluation complete. Calculating metrics...")
    
    # 分类报告
    report_dict = classification_report(all_true, all_preds, target_names=['Normal', 'Attack'], output_dict=True)
    logger.info(format_metrics(report_dict)) # 使用主脚本中的格式化函数

    # 错误率
    accuracy = report_dict['accuracy']
    error_rate = 1 - accuracy
    logger.info(f"Error Rate: {error_rate:.4f}")

    # 混淆矩阵
    cm = confusion_matrix(all_true, all_preds)
    logger.info("\nConfusion Matrix:")
    logger.info(f"[[TN={cm[0][0]:<6} FP={cm[0][1]:<6}]")
    logger.info(f" [FN={cm[1][0]:<6} TP={cm[1][1]:<6}]]")
    
    # 绘制并保存混淆矩阵图
    plot_confusion_matrix(cm, save_dir='plots')
    logger.info("Confusion matrix plot saved to 'plots/confusion_matrix.png'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a pre-trained CAN IDS model.")
    parser.add_argument('--data_file', type=str, required=True,
                        help="Path to the labeled data file for evaluation (e.g., a test set).")
    parser.add_argument('--model_path', type=str, default='best_model.pth',
                        help="Path to the saved model file.")
    parser.add_argument('--scaler_path', type=str, default='scaler.pkl',
                        help="Path to the saved scaler file.")
    
    args = parser.parse_args()
    
    evaluate(args.data_file, args.model_path, args.scaler_path)