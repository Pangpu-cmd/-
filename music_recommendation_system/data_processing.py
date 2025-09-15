"""
音乐推荐系统 - 数据处理脚本
姓名：张三
学号：202212400441
功能：处理原始音乐数据，构建用户-歌曲交互矩阵
"""

import pandas as pd
from scipy.sparse import csr_matrix


def load_and_preprocess_data(filepath):
    """
    加载并预处理音乐数据
    参数:
        filepath: 数据文件路径
    返回:
        user_item_matrix: 用户-物品交互矩阵
        song_id_mapping: 歌曲ID映射字典
        user_id_mapping: 用户ID映射字典
    """
    # 读取CSV文件
    columns = ['user_id', 'song_id', 'date', 'play_count', 'target', 'score']
    df = pd.read_csv(filepath, names=columns)

    # 数据清洗 - 移除播放次数为0的记录
    df = df[df['play_count'] > 0]

    # 创建映射字典
    unique_users = df['user_id'].unique()
    unique_songs = df['song_id'].unique()

    user_id_mapping = {user_id: idx for idx, user_id in enumerate(unique_users)}
    song_id_mapping = {song_id: idx for idx, song_id in enumerate(unique_songs)}

    # 构建用户-物品矩阵
    user_indices = [user_id_mapping[user] for user in df['user_id']]
    song_indices = [song_id_mapping[song] for song in df['song_id']]
    play_counts = df['play_count'].values

    user_item_matrix = csr_matrix(
        (play_counts, (user_indices, song_indices)),
        shape=(len(unique_users), len(unique_songs)))

    return user_item_matrix, song_id_mapping, user_id_mapping


def get_song_info(filepath):
    """
    获取歌曲信息
    参数:
        filepath: 数据文件路径
    返回:
        song_info: 包含歌曲信息的字典 {song_id: {'play_count': count}}
    """
    df = pd.read_csv(filepath, names=['user_id', 'song_id', 'date', 'play_count', 'target', 'score'])
    song_info = df.groupby('song_id')['play_count'].sum().to_dict()
    return {song_id: {'play_count': count} for song_id, count in song_info.items()}


if __name__ == "__main__":
    # 测试数据处理
    matrix, song_map, user_map = load_and_preprocess_data('mars_tianchi_songs.csv')
    print(f"用户-物品矩阵形状: {matrix.shape}")
    print(f"歌曲数量: {len(song_map)}")
    print(f"用户数量: {len(user_map)}")
