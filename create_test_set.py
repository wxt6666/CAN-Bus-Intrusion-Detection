import pandas as pd
from sklearn.model_selection import train_test_split
import argparse
import logging
import os

# 配置日志
logging.basicConfig(
   level=logging.INFO,
   format='%(asctime)s - %(levelname)s - %(message)s',
   datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

def create_holdout_set(test_size=0.2, random_state=42):
    """
    从所有原始数据中加载数据，合并、打乱，并分割出一个独立的留出测试集。
    """
    logger.info("Starting to create a hold-out test set...")

    # 1. 定义文件和列名
    columns = ['Timestamp', 'CAN_ID', 'DLC'] + [f'DATA{i}' for i in range(8)] + ['Flag']
    source_files = ['normal_run_data.txt'] + [f'{attack}_dataset.csv' for attack in ['DoS', 'Fuzzy', 'Gear', 'RPM']]
    
    # 2. 加载所有数据
    all_dfs = []
    for file_path in source_files:
        if not os.path.exists(file_path):
            logger.error(f"Source file not found: {file_path}. Please make sure all data files are in the directory.")
            return
        
        logger.info(f"Loading data from {file_path}...")
        # 对 .txt 文件使用空格分隔符，对 .csv 使用默认逗号分隔符
        separator = r'\s+' if file_path.endswith('.txt') else ','
        df = pd.read_csv(file_path, sep=separator, names=columns, on_bad_lines='skip')
        all_dfs.append(df)
    
    # 3. 合并并打乱数据
    combined_df = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Total records loaded: {len(combined_df)}")
    
    # 4. 分割数据
    # 我们只需要根据索引来分割，因为数据已经是 DataFrame 格式
    train_val_df, test_df = train_test_split(combined_df, test_size=test_size, random_state=random_state, shuffle=True)
    
    logger.info(f"Splitting data: {len(train_val_df)} for training/validation, {len(test_df)} for hold-out test.")

    # 5. 保存分割后的文件
    # 保存留出测试集
    test_set_path = 'holdout_test_set.txt'
    # 使用制表符分隔，以保持与原始 txt 文件类似的格式，且更通用
    test_df.to_csv(test_set_path, sep='\t', header=False, index=False)
    logger.info(f"Hold-out test set saved to '{test_set_path}'")

    # 保存用于训练和验证的数据
    training_data_path = 'training_data_combined.csv'
    train_val_df.to_csv(training_data_path, header=False, index=False)
    logger.info(f"Combined data for training/validation saved to '{training_data_path}'")
    
    logger.info("Process complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a hold-out test set from raw CAN data.")
    parser.add_argument('--test_size', type=float, default=0.2,
                        help="The proportion of the dataset to allocate to the hold-out test set (e.g., 0.2 for 20%).")
    parser.add_argument('--random_state', type=int, default=42,
                        help="Seed for the random number generator to ensure reproducibility.")
    
    args = parser.parse_args()
    
    create_holdout_set(test_size=args.test_size, random_state=args.random_state)