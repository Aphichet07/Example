import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from typing import Optional, List, Set, Union, Any, Dict
import shap
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import joblib
import xgboost as xgb

class BaseLineModel:
    def __init__(self, seed=42):
        np.random.seed(seed)
        self.model = xgb.XGBRegressor(
                                    n_estimators=2000,
                                    learning_rate=0.01,
                                    max_depth=3,
                                    subsample=0.8,
                                    colsample_bytree=0.8,
                                    reg_lambda=10,
                                    reg_alpha=1,
                                    random_state=42,
                                    eval_metric="rmse",
                                    callbacks=[xgb.callback.EarlyStopping(rounds=50, save_best=True)]
                            )
        self.is_fitted = False
        self.last_X = None
        self.last_y = None
        self.last_pred = None
        self.explainer = None
        self.shap_values = None
        self.base_values = None
        self.feature_importance = None


    def fit(self, x: pd.DataFrame, y: pd.Series, eval_set: list = None, verbose: bool = False):
        if isinstance(x, (np.ndarray, list)):
            x = pd.DataFrame(x)
        if isinstance(y, (np.ndarray, list)):
            y = pd.Series(y)

        if eval_set is not None:
            formatted = []
            for Xv, yv in eval_set:
                if isinstance(Xv, (np.ndarray, list)):
                    Xv = pd.DataFrame(Xv)
                if isinstance(yv, (np.ndarray, list)):
                    yv = pd.Series(yv)
                formatted.append((Xv, yv))
            self.model.fit(x, y, eval_set=formatted, verbose=verbose)
        else:
            self.model.fit(x, y, verbose=verbose)

        self.is_fitted = True
        self.last_X = x
        self.last_y = y
        return self

    def predict(self, x):
        if not self.is_fitted:
            raise RuntimeError("Model is not fitted. Call fit() first.")

        preds = self.model.predict(x)
        self.last_X = x
        self.last_pred = preds
        return preds

    def __call__(self, x):
        return self.model

    def r2(self,y_true, y_pred):
        return float(r2_score(y_true, y_pred))

    def MAE(self,y_true, y_pred):
        return float(mean_absolute_error(y_true, y_pred))

    def MSE(self,y_true, y_pred):

        return float(mean_squared_error(y_true, y_pred))
    
    def evaluate(self, x: Optional[Union[pd.DataFrame, np.ndarray]] = None, y: Optional[Union[pd.Series, np.ndarray]] = None) -> Dict[str, float]:

        if x is not None and y is not None:
            preds = self.predict(x)
            self.last_y = y
        else:
            if self.last_pred is None or self.last_y is None:
                raise RuntimeError("No predictions/targets found. Provide x and y or run predict() and set last_y.")
            preds = self.last_pred
            y = self.last_y

        return {
            "r2": self.r2(y, preds),
            "MAE": self.MAE(y, preds),
            "MSE": self.MSE(y, preds),
            "RMSE": float(np.sqrt(mean_squared_error(y, preds)))
        }

    def plot_predict(self, x1: pd.DataFrame, x2: pd.DataFrame):
        plt.figure(figsize=(15,5))

        plt.plot(x1.index, x1, color='blue')
        plt.plot(x1.index, x2, color='red')
        plt.title("y_True VS y_pred")
        plt.xlabel('Time')
        plt.ylabel('')
        plt.legend()
        plt.show()

    def model_explainer(self, X: pd.DataFrame, feature_names: List[str] = None):
        if feature_names is None:
            feature_names = X.columns.tolist()
        
        self.explainer = shap.TreeExplainer(self.model)

        # Calculate SHAP values
        self.shap_values = self.explainer.shap_values(X)
        
        # For multi-class, focus on positive class
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[1]
        
        # Calculate feature importance
        feature_importance = np.abs(self.shap_values).mean(axis=0)
        self.feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance,
            'normalized': feature_importance / feature_importance.sum()
        }).sort_values('importance', ascending=False)
        
        # Identify top causes
        top_causes = self.feature_importance.head(5)

        return self.feature_importance
        
    def plot_cause(self, top_k: int = 10):
        """Plot feature importance"""
        if self.feature_importance is None:
            raise ValueError("Run find_cause() first")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Bar plot
        top_features = self.feature_importance.head(top_k)
        ax1.barh(range(len(top_features)), top_features['importance'].values)
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels(top_features['feature'].values)
        ax1.set_xlabel('SHAP Importance')
        ax1.set_title(f'Top {top_k} Feature Importance')
        ax1.invert_yaxis()
        
        # Summary plot
        shap.summary_plot(self.shap_values, feature_names=self.feature_importance['feature'].tolist(),
                         show=False)
        
        plt.tight_layout()
        plt.show()

    def ExplainCause(self, sample_idx: int = 0) -> Dict:
        """Explain prediction for specific sample"""
        if self.shap_values is None:
            raise ValueError("Run find_cause() first")
        
        sample_shap = self.shap_values[sample_idx]
        
        # Get top contributing features for this sample
        feature_contributions = pd.DataFrame({
            'feature': self.feature_importance['feature'],
            'shap_value': sample_shap,
            'abs_shap': np.abs(sample_shap)
        }).sort_values('abs_shap', ascending=False)
        
        explanation = {
            'sample_index': sample_idx,
            'top_positive': feature_contributions[feature_contributions['shap_value'] > 0].head(5),
            'top_negative': feature_contributions[feature_contributions['shap_value'] < 0].head(5),
            'total_impact': sample_shap.sum()
        }
        
        return explanation


    
    def plot_feature(self,X: pd.DataFrame):
        xgb.plot_importance(self.model, max_num_features=20, importance_type='gain', height=0.5)
        plt.title("Top 20 Feature Importances")
        plt.show()

    def get_feature(self, X: pd.DataFrame) -> pd.DataFrame:
        # ดึงค่า importance ออกมา
        importance_dict = self.model.get_booster().get_score(importance_type='gain')

        # แปลงเป็น DataFrame
        importance_df = pd.DataFrame(
            list(importance_dict.items()),
            columns=['Feature', 'Importance']
        ).sort_values(by="Importance", ascending=False)

        # plot top 20
        xgb.plot_importance(self.model, max_num_features=20, importance_type='gain', height=0.5)
        plt.title("Top 20 Feature Importances")
        plt.show()

        return importance_df.reset_index(drop=True)

    def save(self, path: str):

        joblib.dump({
            "model": self.model,
            "is_fitted": self.is_fitted,
        }, path)

    def load(self, path: str):

        obj = joblib.load(path)
        self.model = obj.get("model", self.model)
        self.is_fitted = obj.get("is_fitted", getattr(self.model, "best_score", True))
        return self