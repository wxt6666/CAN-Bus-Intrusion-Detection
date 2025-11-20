import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import OneCycleLR
import time
from collections import deque
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import torch.nn.init as init
import joblib 
# configure logging
logging.basicConfig(
   level=logging.INFO,
   format='%(asctime)s - %(levelname)s - %(message)s',
   datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# plots directory
os.makedirs('plots', exist_ok=True)

# focal Loss
class FocalLoss(nn.Module):
   def __init__(self, alpha=0.25, gamma=2.0):
       super().__init__()
       self.alpha = alpha
       self.gamma = gamma
   
   def forward(self, predictions, targets):
       bce_loss = F.binary_cross_entropy(predictions, targets, reduction='none')
       pt = torch.exp(-bce_loss)
       focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
       return focal_loss.mean()
#残差块
class ResidualBlock(nn.Module):
   def __init__(self, channels):
       super().__init__()
       self.conv = nn.Sequential(
           nn.Linear(channels, channels),
           nn.BatchNorm1d(channels),
           nn.ReLU(),
           nn.Linear(channels, channels),
           nn.BatchNorm1d(channels)
       )
       
   def forward(self, x):
       return F.relu(x + self.conv(x))

class CANDataset(Dataset):
   def __init__(self, X, y):
       self.X = torch.FloatTensor(X)
       self.y = torch.FloatTensor(y)
       
   def __len__(self):
       return len(self.X)
   
   def __getitem__(self, idx):
       return self.X[idx], self.y[idx]
#注意力层
class AttentionLayer(nn.Module):
   def __init__(self, hidden_dim):
       super().__init__()
       self.attention = nn.Sequential(
           nn.Linear(hidden_dim, hidden_dim),
           nn.Tanh(),
           nn.Linear(hidden_dim, 1),
           nn.Softmax(dim=1)
       )
       self._init_weights()
   
   def _init_weights(self):
       for m in self.modules():
           if isinstance(m, nn.Linear):
               init.xavier_uniform_(m.weight)
               if m.bias is not None:
                   init.zeros_(m.bias)
   
   def forward(self, x):
       weights = self.attention(x)
       return torch.sum(weights * x, dim=1)
#完整模型zi
#CANIDS模型 模型结构（类似多层安检流程）：
    # 1. 双向LSTM → 分析数据的时间规律
    # 2. 注意力层 → 找出异常数据帧
    # 3. 全连接层 → 综合判断是否遭受攻击
class CANIDS(nn.Module):
   def __init__(self, input_dim, hidden_dim=128):
       super().__init__()
       # 双向LSTM层
       self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=3, 
                          batch_first=True, bidirectional=True, dropout=0.4)
         # 注意力层
       self.attention = AttentionLayer(hidden_dim * 2)
        
       self.fc = nn.Sequential(
           nn.Linear(hidden_dim * 2, hidden_dim),
           nn.BatchNorm1d(hidden_dim),
           ResidualBlock(hidden_dim),
           nn.Dropout(0.4),
           nn.Linear(hidden_dim, 64),
           nn.BatchNorm1d(64),
           ResidualBlock(64),
           nn.Dropout(0.4),
           nn.Linear(64, 32),
           nn.BatchNorm1d(32),
           ResidualBlock(32),
           nn.Linear(32, 1),
           nn.Sigmoid()
       )
       self._init_weights()
   
   def _init_weights(self):
       for name, param in self.lstm.named_parameters():
           if 'weight' in name:
               init.xavier_uniform_(param)
           elif 'bias' in name:
               init.zeros_(param)
       
       for m in self.fc.modules():
           if isinstance(m, nn.Linear):
               init.xavier_uniform_(m.weight)
               if m.bias is not None:
                   init.zeros_(m.bias)
   
   def forward(self, x):
       lstm_out, _ = self.lstm(x)
       attended = self.attention(lstm_out)
       return self.fc(attended)

def save_sample_data(df, filename='sample_data.json'):
   sample_data = {
       'normal': df[df['Attack_Type'] == 'Normal'].sample(n=100).to_dict('records'),
       'dos': df[df['Attack_Type'] == 'DoS'].sample(n=100).to_dict('records'),
       'fuzzy': df[df['Attack_Type'] == 'Fuzzy'].sample(n=100).to_dict('records'),
       'gear': df[df['Attack_Type'] == 'Gear'].sample(n=100).to_dict('records'),
       'rpm': df[df['Attack_Type'] == 'RPM'].sample(n=100).to_dict('records')
   }
   with open(filename, 'w') as f:
       json.dump(sample_data, f)

def plot_training_history(train_losses, val_losses, metrics_history, save_dir='plots'):
   os.makedirs(save_dir, exist_ok=True)
   
   # loss plot
   plt.figure(figsize=(10, 6))
   plt.plot(train_losses, label='Training Loss', marker='o')
   plt.plot(val_losses, label='Validation Loss', marker='o')
   plt.title('Training and Validation Loss')
   plt.xlabel('Epoch')
   plt.ylabel('Loss')
   plt.legend()
   plt.grid(True)
   plt.savefig(f'{save_dir}/loss_curve.png')
   plt.close()
   
   # Accuracy plot
   plt.figure(figsize=(10, 6))
   plt.plot(metrics_history['accuracy'], label='Accuracy', marker='o')
   plt.title('Model Accuracy over Epochs')
   plt.xlabel('Epoch')
   plt.ylabel('Accuracy')
   plt.legend()
   plt.grid(True)
   plt.savefig(f'{save_dir}/accuracy.png')
   plt.close()
   
   # metrics plot
   plt.figure(figsize=(10, 6))
   for metric in ['precision', 'recall', 'f1']:
       plt.plot(metrics_history[metric], label=metric.capitalize(), marker='o')
   plt.title('Training Metrics')
   plt.xlabel('Epoch')
   plt.ylabel('Score')
   plt.legend()
   plt.grid(True)
   plt.savefig(f'{save_dir}/metrics.png')
   plt.close()

def plot_confusion_matrix(cm, save_dir='plots'):
   plt.figure(figsize=(8, 6))
   sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
   plt.title('Confusion Matrix')
   plt.ylabel('True Label')
   plt.xlabel('Predicted Label')
   plt.savefig(f'{save_dir}/confusion_matrix.png')
   plt.close()

#8.16看到这里
def format_metrics(metrics):
    """
    一个更智能的格式化函数，能自动识别分类标签。
    """
    # 自动从字典中找出分类标签 (排除 'accuracy', 'macro avg', 'weighted avg')
    class_labels = [label for label in metrics.keys() if label not in ['accuracy', 'macro avg', 'weighted avg']]
    
    # 假设第一个标签是 'Normal' (或 '0.0')，第二个是 'Attack' (或 '1.0')
    # 你可以根据需要调整这里的逻辑，但通常按字母顺序或数字顺序即可
    normal_label = class_labels[0]
    attack_label = class_labels[1]

    total_support = metrics[normal_label]['support'] + metrics[attack_label]['support']
    
    return (
        f"\n{'='*60}\n"
        f"{'Class':>10} {'Precision':>12} {'Recall':>10} {'F1-Score':>10} {'Support':>10}\n"
        f"{'-'*60}\n"
        f"{normal_label:>10} {metrics[normal_label]['precision']:>12.4f} {metrics[normal_label]['recall']:>10.4f} "
        f"{metrics[normal_label]['f1-score']:>10.4f} {int(metrics[normal_label]['support']):>10}\n"
        f"{attack_label:>10} {metrics[attack_label]['precision']:>12.4f} {metrics[attack_label]['recall']:>10.4f} "
        f"{metrics[attack_label]['f1-score']:>10.4f} {int(metrics[attack_label]['support']):>10}\n"
        f"{'-'*60}\n"
        f"{'Total':>10} {'':<12} {'':>10} {'':>10} {int(total_support):>10}\n"
        f"{'Accuracy':>10} {'':<12} {'':>10} {metrics['accuracy']:>10.4f}\n"
        f"{'Macro Avg':>10} {metrics['macro avg']['precision']:>12.4f} "
        f"{metrics['macro avg']['recall']:>10.4f} {metrics['macro avg']['f1-score']:>10.4f}\n"
        f"{'Wtd Avg':>10} {metrics['weighted avg']['precision']:>12.4f} "
        f"{metrics['weighted avg']['recall']:>10.4f} {metrics['weighted avg']['f1-score']:>10.4f}\n"
        f"{'='*60}\n"
    )

def hex_to_int(x):
   try:
       if isinstance(x, str):
           if x in ['R', 'T']:
               return 0
           return int(x, 16) if 'x' not in x.lower() else int(x, 16)
       return int(x)
   except:
       return 0

def parse_timestamp(ts):
   try:
       if isinstance(ts, str) and any(c.isalpha() for c in ts):
           return float(int(ts, 16))
       return float(ts)
   except:
       return 0.0

def process_data(df, sequence_length=5):
   #处理数据并生成特征序列和标签
   #特征提取、转换data数值为int
   features = []
   for _, row in df.iterrows():
       data = [hex_to_int(row[f'DATA{i}']) for i in range(8)]
       features.append(data + [parse_timestamp(row['Timestamp']), hex_to_int(row['DLC'])])
   #标准化数据、方差为1
   scaler = StandardScaler()
   X = scaler.fit_transform(features)
   X = np.clip(X, -3, 3)
   #标签生成
   y = (df['Flag'] == 'T').astype(int).values
   #滑动窗口
   sequences = []
   labels = []
   for i in range(len(X) - sequence_length + 1):
       sequences.append(X[i:i + sequence_length])
       labels.append(1 if any(y[i:i + sequence_length]) else 0)
   
   return np.array(sequences), np.array(labels), scaler #返回scaler以便后续使用

def train_model(model, train_loader, val_loader, class_weights, epochs=20, patience=5):
   criterion = FocalLoss()
   optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
   scheduler = OneCycleLR(optimizer, max_lr=0.002, epochs=epochs, 
                         steps_per_epoch=len(train_loader))
   device = next(model.parameters()).device
   
   train_losses = []
   val_losses = []
   metrics_history = {
       'accuracy': [], 'precision': [], 'recall': [], 'f1': []
   }
   
   best_val_loss = float('inf')
   patience_counter = 0
   
   for epoch in range(epochs):
       model.train()
       train_loss = 0
       for X_batch, y_batch in train_loader:
           # 将数据移动到GPU上
           X_batch, y_batch = X_batch.to(device), y_batch.to(device)
           # 梯度清零
           optimizer.zero_grad()
           # 前向传播
           output = model(X_batch).squeeze()
           # 计算损失函数
           loss = criterion(output, y_batch)
           # 反向传播与优化
           loss.backward()
           # 梯度裁剪
           torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
           # 更新参数
           optimizer.step()
           scheduler.step()
           # 累积训练损失
           train_loss += loss.item()
       
       model.eval()
       val_loss = 0
       val_preds = []
       val_true = []
       # 验证集评估模型
       with torch.no_grad():
           for X_batch, y_batch in val_loader:
               X_batch, y_batch = X_batch.to(device), y_batch.to(device)
               output = model(X_batch).squeeze()
               loss = criterion(output, y_batch)
               val_loss += loss.item()
               #收集预测结果和真实标签
               val_preds.extend((output > 0.5).cpu().numpy())
               val_true.extend(y_batch.cpu().numpy())
       
       train_loss /= len(train_loader)
       val_loss /= len(val_loader)
       
       train_losses.append(train_loss)
       val_losses.append(val_loss)
       
       metrics = classification_report(val_true, val_preds, zero_division=1, output_dict=True)
       metrics_history['accuracy'].append(metrics['accuracy'])
       metrics_history['precision'].append(metrics['macro avg']['precision'])
       metrics_history['recall'].append(metrics['macro avg']['recall'])
       metrics_history['f1'].append(metrics['macro avg']['f1-score'])
       
       logger.info(f"\nEpoch {epoch+1}/{epochs}")
       logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
       logger.info(format_metrics(metrics))
       
       plot_training_history(train_losses, val_losses, metrics_history)
       
       if val_loss < best_val_loss:
           best_val_loss = val_loss
           patience_counter = 0
           torch.save({
               'epoch': epoch,
               'model_state_dict': model.state_dict(),
               'optimizer_state_dict': optimizer.state_dict(),
               'train_loss': train_loss,
               'val_loss': val_loss,
           }, 'best_model.pth')
       else:
           patience_counter += 1
           if patience_counter >= patience:
               logger.info("Early stopping triggered")
               break
   
   return train_losses, val_losses, metrics_history

# ...existing code...
def predict_new_data(csv_file_path, model_path='best_model.pth', scaler_path='scaler.pkl', sequence_length=5):
    """
    加载训练好的模型和Scaler，对新数据进行检测
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Starting inference on {csv_file_path} using {device}")

    # 1. 加载 Scaler
    if not os.path.exists(scaler_path):
        logger.error("Scaler file not found! You must train the model first.")
        return
    scaler = joblib.load(scaler_path)

    # 2. 加载模型
    if not os.path.exists(model_path):
        logger.error("Model file not found! You must train the model first.")
        return
    
    # 初始化模型结构
    model = CANIDS(input_dim=10).to(device)
    # 加载权重
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval() # 切换到评估模式

    # 3. 读取和预处理新数据
    columns = ['Timestamp', 'CAN_ID', 'DLC'] + [f'DATA{i}' for i in range(8)] + ['Flag']
    # 注意：实际场景中新数据可能没有 'Flag' 列，这里假设格式一致
    df = pd.read_csv(csv_file_path, names=columns) # 根据实际情况调整读取参数
    
    features = []
    for _, row in df.iterrows():
        data = [hex_to_int(row[f'DATA{i}']) for i in range(8)]
        features.append(data + [parse_timestamp(row['Timestamp']), hex_to_int(row['DLC'])])
    
    # 关键：使用加载的 scaler 进行 transform (不要 fit!)
    X = scaler.transform(features)
    X = np.clip(X, -3, 3)

    # 生成序列
    sequences = []
    for i in range(len(X) - sequence_length + 1):
        sequences.append(X[i:i + sequence_length])
    
    if len(sequences) == 0:
        logger.warning("Data too short for sequence generation.")
        return

    X_tensor = torch.FloatTensor(np.array(sequences)).to(device)

    # 4. 批量预测
    predictions = []
    batch_size = 128
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i+batch_size]
            output = model(batch)
            preds = (output > 0.5).cpu().numpy().flatten()
            predictions.extend(preds)
    
    # 5. 输出结果
    attack_count = sum(predictions)
    logger.info(f"Inference complete. Found {int(attack_count)} attacks in {len(predictions)} sequences.")
    return predictions

# ...existing code...

def main():
   #数据加载与预处理
   logger.info("Loading and preprocessing data...")
   columns = ['Timestamp', 'CAN_ID', 'DLC'] + [f'DATA{i}' for i in range(8)] + ['Flag']
   
   dfs = []
   for data_type in ['normal_run_data.txt'] + [f'{attack}_dataset.csv' for attack in ['DoS', 'Fuzzy', 'Gear', 'RPM']]:
       if data_type.endswith('.txt'):
           df = pd.read_csv(data_type, sep=r'\s+', names=columns, nrows=100000)
           df['Attack_Type'] = 'Normal'
       else:
           df = pd.read_csv(data_type, names=columns, nrows=100000)
           df['Attack_Type'] = data_type.split('_')[0]
       dfs.append(df)
       logger.info(f"Loaded {len(df)} records from {data_type}")
   
   # 数据合并与采样
   #混合数据集、为了打乱顺序，然后进行采样
   df = pd.concat(dfs, ignore_index=True)
   df = df.sample(frac=1, random_state=42).reset_index(drop=True)
   save_sample_data(df)#随机保存样本数据，各种100个
   
   logger.info(f"Total records: {len(df)}")
   
   #数据分割与类别权重
   X, y, scaler = process_data(df)

   joblib.dump(scaler, 'scaler.pkl')  # 保存scaler以便后续使用
   logger.info("Scaler saved to scaler.pkl")    

   num_normal = np.sum(y == 0)
   num_attack = np.sum(y == 1)
   class_weights = torch.tensor([1.0, num_normal/num_attack], dtype=torch.float32)
    #数据集分割
   X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
   X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.125, random_state=42, shuffle=True)
    
   logger.info(f"Split sizes: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
   
    #数据加载器与设备设置
   train_dataset = CANDataset(X_train, y_train)
   val_dataset = CANDataset(X_val, y_val)
   test_dataset = CANDataset(X_test, y_test)
    
   train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4)
   val_loader = DataLoader(val_dataset, batch_size=128, num_workers=4)
   test_loader = DataLoader(test_dataset, batch_size=128, num_workers=4)
    
   #改过
   device = torch.device("cuda" if torch.cuda.is_available() else 
                     "mps" if torch.backends.mps.is_available() else 
                     "cpu")
   
   logger.info(f"Using device: {device}")
   logger.info(f"MPS available: {torch.backends.mps.is_available()}")
   logger.info(f"MPS built: {torch.backends.mps.is_built()}")
    
   class_weights = class_weights.to(device)
   model = CANIDS(input_dim=10).to(device)
    
    # 训练模型
   train_losses, val_losses, metrics_history = train_model(model, train_loader, val_loader, class_weights, epochs=6, patience=3)
    # 测试集评估（最佳模型加载）
   logger.info("\nFinal Evaluation on Test Set:")
   checkpoint = torch.load('best_model.pth', map_location=device) 
   model.load_state_dict(checkpoint['model_state_dict']) 
   model.eval()
    # 测试集预测
   test_preds = []
   test_true = []
   with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            #最终检测
            output = model(X_batch)
            test_preds.extend((output > 0.5).cpu().numpy().flatten())
            test_true.extend(y_batch.numpy())
    #性能评估
   test_metrics = classification_report(test_true, test_preds, zero_division=1, output_dict=True)
   logger.info("\nTest Set Metrics:")
   logger.info(format_metrics(test_metrics))
    
   cm = confusion_matrix(test_true, test_preds)
   logger.info("\nConfusion Matrix:")
   logger.info(cm)
   plot_confusion_matrix(cm)

  # Save final plots
   plot_training_history(train_losses, val_losses, metrics_history)

if __name__ == "__main__":
    main()