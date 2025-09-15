"""
音乐推荐系统 - Flask后端
姓名：钟逸汛
学号：202212400441
功能：提供推荐系统API接口
"""

from flask import Flask, render_template, request, jsonify
from data_processing import load_and_preprocess_data, get_song_info
from recommender import MusicRecommender
import pandas as pd

app = Flask(__name__)

# 加载数据并初始化推荐系统
print("正在加载数据...")
user_item_matrix, song_id_mapping, user_id_mapping = load_and_preprocess_data('mars_tianchi_songs.csv')
song_info = get_song_info('mars_tianchi_songs.csv')
recommender = MusicRecommender(user_item_matrix, song_id_mapping)
print("推荐系统初始化完成!")


@app.route('/')
def index():
    """渲染首页"""
    # 获取热门歌曲
    popular_songs = recommender.popular_recommendations(song_info, top_n=10)
    popular_songs_info = [(song, song_info.get(song, {}).get('play_count', 0)) for song in popular_songs]

    return render_template(
        'index.html',
        popular_songs=popular_songs_info
    )


@app.route('/recommend', methods=['POST'])
def recommend():
    """处理推荐请求"""
    data = request.json
    recommendation_type = data.get('type')

    if recommendation_type == 'content':
        # 基于内容的推荐
        song_id = data.get('song_id')
        recommendations = recommender.content_based_recommendations(song_id)
    elif recommendation_type == 'collab':
        # 协同过滤推荐
        user_id = data.get('user_id')
        recommendations = recommender.collaborative_filtering_recommendations(user_id, user_id_mapping)
    else:
        # 默认热门推荐
        recommendations = recommender.popular_recommendations(song_info)

    # 获取推荐歌曲的播放次数
    recommendations_info = [
        (song, song_info.get(song, {}).get('play_count', 0))
        for song in recommendations
    ]

    return jsonify({
        'recommendations': recommendations_info
    })


@app.route('/search', methods=['GET'])
def search():
    """歌曲搜索功能"""
    query = request.args.get('q', '').lower()

    # 在实际应用中，这里应该有更高效的搜索方式
    all_songs = song_id_mapping.keys()
    results = [song for song in all_songs if query in song.lower()][:10]

    return jsonify({
        'results': results
    })


if __name__ == '__main__':
    app.run(debug=True)
