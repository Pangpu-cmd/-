"""
音乐推荐系统 - 推荐算法实现
姓名：钟逸汛
学号：202212400441
功能：实现基于内容的推荐和协同过滤推荐算法
"""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD


class MusicRecommender:
    def __init__(self, user_item_matrix, song_id_mapping):
        """
        初始化推荐系统
        参数:
            user_item_matrix: 用户-物品交互矩阵
            song_id_mapping: 歌曲ID映射字典
        """
        self.user_item_matrix = user_item_matrix
        self.song_id_mapping = song_id_mapping
        self.reverse_song_mapping = {v: k for k, v in song_id_mapping.items()}

        # 计算物品相似度矩阵
        self.item_similarity = self._calculate_item_similarity()

        # 使用SVD进行降维
        self.svd = TruncatedSVD(n_components=50)
        self.matrix_svd = self.svd.fit_transform(user_item_matrix)

    def _calculate_item_similarity(self):
        """计算物品相似度矩阵"""
        # 转置矩阵得到物品-用户矩阵
        item_user_matrix = self.user_item_matrix.T
        # 计算余弦相似度
        similarity = cosine_similarity(item_user_matrix)
        return similarity

    def content_based_recommendations(self, song_id, top_n=10):
        """
        基于内容的推荐
        参数:
            song_id: 种子歌曲ID
            top_n: 返回推荐数量
        返回:
            推荐歌曲ID列表
        """
        if song_id not in self.song_id_mapping:
            return []

        idx = self.song_id_mapping[song_id]
        sim_scores = list(enumerate(self.item_similarity[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n + 1]  # 排除自身

        song_indices = [i[0] for i in sim_scores]
        return [self.reverse_song_mapping[i] for i in song_indices]

    def collaborative_filtering_recommendations(self, user_id, user_id_mapping, top_n=10):
        """
        协同过滤推荐
        参数:
            user_id: 用户ID
            user_id_mapping: 用户ID映射字典
            top_n: 返回推荐数量
        返回:
            推荐歌曲ID列表
        """
        if user_id not in user_id_mapping:
            return []

        user_idx = user_id_mapping[user_id]

        # 使用KNN找到相似用户
        knn = NearestNeighbors(n_neighbors=5, metric='cosine')
        knn.fit(self.matrix_svd)

        _, indices = knn.kneighbors([self.matrix_svd[user_idx]])
        similar_users = indices[0][1:]  # 排除自己

        # 获取相似用户喜欢的歌曲
        recommended_songs = set()
        for sim_user in similar_users:
            # 获取用户播放过的歌曲
            user_vector = self.user_item_matrix[sim_user]
            played_songs = user_vector.indices

            # 推荐用户没有听过的歌曲
            current_user_vector = self.user_item_matrix[user_idx]
            current_played_songs = set(current_user_vector.indices)

            for song_idx in played_songs:
                if song_idx not in current_played_songs:
                    song_id = self.reverse_song_mapping[song_idx]
                    recommended_songs.add(song_id)
                    if len(recommended_songs) >= top_n:
                        break
            if len(recommended_songs) >= top_n:
                break

        return list(recommended_songs)[:top_n]

    def popular_recommendations(self, song_info, top_n=10):
        """
        热门推荐
        参数:
            song_info: 歌曲信息字典
            top_n: 返回推荐数量
        返回:
            热门歌曲ID列表
        """
        popular_songs = sorted(
            song_info.items(),
            key=lambda x: x[1]['play_count'],
            reverse=True
        )[:top_n]
        return [song[0] for song in popular_songs]
