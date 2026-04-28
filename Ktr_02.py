import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import random
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# BÀI 1A: TÔ MÀU ĐỒ THỊ (GRAPH COLORING)
# ==========================================================
def solve_graph_coloring():
    print("\n--- Đang thực thi Bài 1A: Tô màu đồ thị ---")
    subjects = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
    conflicts = [('A', 'B'), ('A', 'C'), ('A', 'D'), ('B', 'C'), ('B', 'E'), 
                 ('C', 'D'), ('C', 'F'), ('D', 'G'), ('E', 'F'), ('E', 'H'), 
                 ('F', 'I'), ('G', 'H'), ('H', 'I'), ('I', 'J')]

    G = nx.Graph()
    G.add_nodes_from(subjects)
    G.add_edges_from(conflicts)

    # Thuật toán Greedy Coloring
    color_map = {}
    nodes = list(G.nodes())
    for node in nodes:
        neighbor_colors = {color_map[neighbor] for neighbor in G.neighbors(node) if neighbor in color_map}
        color = 0
        while color in neighbor_colors:
            color += 1
        color_map[node] = color

    num_exams = max(color_map.values()) + 1
    
    # Trực quan hóa theo yêu cầu (tọa độ ngẫu nhiên không trùng nhau)
    pos = {node: (random.random(), random.random()) for node in G.nodes()}
    colors_list = [color_map[node] for node in G.nodes()]

    plt.figure(figsize=(8, 5))
    nx.draw(G, pos, with_labels=True, node_color=colors_list, 
            cmap=plt.cm.rainbow, node_size=800, edge_color='black', width=1)
    plt.title(f"Bài 1A: Tô màu đồ thị (Số ca thi: {num_exams})")
    plt.show()

    print(f"Kết quả tô màu (Môn: Ca thi): {color_map}")
    print(f"Tổng số ca thi tối thiểu: {num_exams}")


# ==========================================================
# BÀI 1B: NGƯỜI GIAO HÀNG (TSP)
# ==========================================================
def solve_tsp():
    print("\n--- Đang thực thi Bài 1B: Người giao hàng (TSP) ---")
    cities = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
    dist_matrix = np.array([
        [0, 12, 18, 25, 30, 22, 17, 28, 35, 40],
        [12, 0, 10, 20, 26, 18, 15, 22, 30, 34],
        [18, 10, 0, 14, 22, 16, 12, 20, 28, 32],
        [25, 20, 14, 0, 12, 18, 20, 16, 24, 30],
        [30, 26, 22, 12, 0, 10, 18, 14, 20, 26],
        [22, 18, 16, 18, 10, 0, 12, 15, 18, 22],
        [17, 15, 12, 20, 18, 12, 0, 10, 15, 20],
        [28, 22, 20, 16, 14, 15, 10, 0, 12, 18],
        [35, 30, 28, 24, 20, 18, 15, 12, 0, 10],
        [40, 34, 32, 30, 26, 22, 20, 18, 10, 0],
    ])

    # Thuật toán Nearest Neighbor
    n = len(dist_matrix)
    visited = [False] * n
    path = [0] # Bắt đầu từ A (index 0)
    visited[0] = True
    total_dist = 0
    
    current = 0
    for _ in range(n - 1):
        nearest = -1
        min_d = float('inf')
        for neighbor in range(n):
            if not visited[neighbor] and dist_matrix[current][neighbor] < min_d:
                min_d = dist_matrix[current][neighbor]
                nearest = neighbor
        path.append(nearest)
        visited[nearest] = True
        total_dist += min_d
        current = nearest
    
    total_dist += dist_matrix[path[-1]][path[0]]
    path.append(path[0]) # Quay về xuất phát

    # Trực quan hóa (tọa độ ngẫu nhiên dạng vòng tròn như yêu cầu)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    pos = {cities[i]: (np.cos(angles[i]), np.sin(angles[i])) for i in range(n)}
    
    plt.figure(figsize=(8, 8))
    G_tsp = nx.complete_graph(cities)
    nx.draw_networkx_nodes(G_tsp, pos, node_color='yellow', node_size=700)
    nx.draw_networkx_labels(G_tsp, pos)
    
    # Vẽ các cạnh lộ trình đã chọn bằng màu hồng, nét đậm có mũi tên
    edge_list = [(cities[path[i]], cities[path[i+1]]) for i in range(len(path)-1)]
    nx.draw_networkx_edges(G_tsp, pos, edgelist=edge_list, edge_color='pink', width=3, arrows=True, arrowsize=20)
    
    # Vẽ các cạnh còn lại mờ hơn
    other_edges = [e for e in G_tsp.edges() if e not in edge_list and (e[1], e[0]) not in edge_list]
    nx.draw_networkx_edges(G_tsp, pos, edgelist=other_edges, edge_color='black', alpha=0.1)

    plt.title(f"Bài 1B: Lộ trình TSP (Tổng quãng đường: {total_dist})")
    plt.show()

    print(f"Thứ tự ghé thăm: {' -> '.join([cities[i] for i in path])}")
    print(f"Tổng quãng đường di chuyển: {total_dist}")


# ==========================================================
# BÀI 2A: PHÂN CỤM KHÁCH HÀNG (K-MEANS)
# ==========================================================
def solve_kmeans():
    print("\n--- Đang thực thi Bài 2A: Phân cụm khách hàng ---")
    try:
        df = pd.read_csv('retail_sales_dataset.csv')
        
        # Lấy 2 cột số để phân cụm (ví dụ Quantity và Price per Unit)
        # Lưu ý: Bạn có thể đổi tên cột cho đúng với file csv của bạn
        cols = ['Quantity', 'Price per Unit'] 
        X = df[cols].fillna(df[cols].mean())

        # Chuẩn hóa dữ liệu
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Cài đặt K-Means
        k = 4 # Số cụm tự chọn
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)

        # Trực quan hóa
        plt.figure(figsize=(10, 6))
        plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis', alpha=0.6)
        plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
                    s=250, c='red', marker='*', label='Tâm cụm (Centroids)')
        plt.xlabel(f'{cols[0]} (Đã chuẩn hóa)')
        plt.ylabel(f'{cols[1]} (Đã chuẩn hóa)')
        plt.title(f"Bài 2A: Phân cụm khách hàng bằng K-Means (K={k})")
        plt.legend()
        plt.show()
        
        print(f"Đã phân thành {k} cụm khách hàng dựa trên hành vi mua sắm.")
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file 'retail_sales_dataset.csv'. Hãy kiểm tra lại file.")

# ==========================================================
# HÀM CHÍNH ĐỂ CHẠY TOÀN BỘ
# ==========================================================
if __name__ == "__main__":
    # Bạn có thể comment bớt hàm nếu chỉ muốn chạy từng phần
    solve_graph_coloring()
    solve_tsp()
    solve_kmeans()