import numpy as np
from typing import Tuple, List
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class FeatureSelection:
    """特征选择"""
    
    @staticmethod
    def correlation_based_selection(X: np.ndarray, y: np.ndarray,
                                   threshold: float = 0.1) -> List[int]:
        """基于相关性的特征选择"""
        correlations = []
        
        for i in range(X.shape[1]):
            corr = np.corrcoef(X[:, i], y)[0, 1]
            correlations.append(abs(corr))
        
        selected_indices = [i for i, corr in enumerate(correlations) if corr > threshold]
        return selected_indices
    
    @staticmethod
    def mutual_information_selection(X: np.ndarray, y: np.ndarray,
                                    n_features: int = 10) -> List[int]:
        """基于互信息的特征选择"""
        from sklearn.feature_selection import mutual_info_regression
        
        mi_scores = mutual_info_regression(X, y, random_state=42)
        selected_indices = np.argsort(mi_scores)[-n_features:].tolist()
        
        return selected_indices
    
    @staticmethod
    def variance_based_selection(X: np.ndarray, threshold: float = 0.01) -> List[int]:
        """基于方差的特征选择"""
        variances = np.var(X, axis=0)
        selected_indices = [i for i, var in enumerate(variances) if var > threshold]
        
        return selected_indices
    
    @staticmethod
    def recursive_feature_elimination(X: np.ndarray, y: np.ndarray,
                                     n_features: int = 10) -> List[int]:
        """递归特征消除"""
        from sklearn.linear_model import LinearRegression
        from sklearn.feature_selection import RFE
        
        model = LinearRegression()
        rfe = RFE(model, n_features_to_select=n_features)
        rfe.fit(X, y)
        
        selected_indices = np.where(rfe.support_)[0].tolist()
        return selected_indices


class DimensionalityReduction:
    """降维"""
    
    @staticmethod
    def pca_reduction(X: np.ndarray, n_components: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """PCA 降维"""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        pca = PCA(n_components=n_components)
        X_reduced = pca.fit_transform(X_scaled)
        
        return X_reduced, pca.components_
    
    @staticmethod
    def autoencoder_reduction(X: np.ndarray, n_components: int = 10) -> np.ndarray:
        """自编码器降维"""
        import torch
        import torch.nn as nn
        
        class Autoencoder(nn.Module):
            def __init__(self, input_dim, latent_dim):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, 128),
                    nn.ReLU(),
                    nn.Linear(128, latent_dim)
                )
                self.decoder = nn.Sequential(
                    nn.Linear(latent_dim, 128),
                    nn.ReLU(),
                    nn.Linear(128, input_dim)
                )
            
            def forward(self, x):
                latent = self.encoder(x)
                reconstructed = self.decoder(latent)
                return latent, reconstructed
        
        # 训练自编码器
        X_tensor = torch.from_numpy(X).float()
        model = Autoencoder(X.shape[1], n_components)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        for epoch in range(100):
            latent, reconstructed = model(X_tensor)
            loss = nn.MSELoss()(reconstructed, X_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        with torch.no_grad():
            X_reduced, _ = model(X_tensor)
        
        return X_reduced.numpy()
    
    @staticmethod
    def tsne_reduction(X: np.ndarray, n_components: int = 2) -> np.ndarray:
        """t-SNE 降维"""
        from sklearn.manifold import TSNE
        
        tsne = TSNE(n_components=n_components, random_state=42)
        X_reduced = tsne.fit_transform(X)
        
        return X_reduced
    
    @staticmethod
    def umap_reduction(X: np.ndarray, n_components: int = 2) -> np.ndarray:
        """UMAP 降维"""
        try:
            import umap
            reducer = umap.UMAP(n_components=n_components)
            X_reduced = reducer.fit_transform(X)
            return X_reduced
        except ImportError:
            print("UMAP not installed, using PCA instead")
            return DimensionalityReduction.pca_reduction(X, n_components)[0]


class FeatureNormalization:
    """特征归一化"""
    
    @staticmethod
    def standardization(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """标准化"""
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        X_normalized = (X - mean) / (std + 1e-8)
        
        return X_normalized, mean, std
    
    @staticmethod
    def min_max_scaling(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """最小-最大缩放"""
        X_min = np.min(X, axis=0)
        X_max = np.max(X, axis=0)
        X_scaled = (X - X_min) / (X_max - X_min + 1e-8)
        
        return X_scaled, X_min, X_max
    
    @staticmethod
    def robust_scaling(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """鲁棒缩放"""
        Q1 = np.percentile(X, 25, axis=0)
        Q3 = np.percentile(X, 75, axis=0)
        IQR = Q3 - Q1
        
        X_scaled = (X - Q1) / (IQR + 1e-8)
        
        return X_scaled, Q1, IQR
    
    @staticmethod
    def log_transformation(X: np.ndarray) -> np.ndarray:
        """对数变换"""
        return np.log1p(np.abs(X)) * np.sign(X)
    
    @staticmethod
    def box_cox_transformation(X: np.ndarray) -> np.ndarray:
        """Box-Cox 变换"""
        from scipy.stats import boxcox
        
        X_transformed = np.zeros_like(X)
        for i in range(X.shape[1]):
            if np.all(X[:, i] > 0):
                X_transformed[:, i], _ = boxcox(X[:, i])
            else:
                X_transformed[:, i] = X[:, i]
        
        return X_transformed

