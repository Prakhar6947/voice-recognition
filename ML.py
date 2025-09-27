import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score # type: ignore
import warnings
import os
import glob
warnings.filterwarnings('ignore')

class AudioProcessor:
    
    def __init__(self):
        self.normalizer = StandardScaler()
        self.encoder = LabelEncoder()
        self.forest_model = None
        self.vector_model = None
        self.attr_names = []
        
    def get_audio_data(self, file_path, freq=22050):
        try:
            signal, rate = librosa.load(file_path, sr=freq)
            
            characteristics = {}
            
            harmonic_part, percussive_part = librosa.effects.hpss(signal)
            tone_data, strength_data = librosa.piptrack(y=harmonic_part, sr=rate)
            
            tone_values = []
            for t in range(tone_data.shape[1]):
                idx = strength_data[:, t].argmax()
                tone = tone_data[idx, t]
                if tone > 0:
                    tone_values.append(tone)
            
            if tone_values:
                characteristics['avg_tone'] = np.mean(tone_values)
                characteristics['dev_tone'] = np.std(tone_values)
                characteristics['low_tone'] = np.min(tone_values)
                characteristics['high_tone'] = np.max(tone_values)
                characteristics['span_tone'] = characteristics['high_tone'] - characteristics['low_tone']
            else:
                characteristics['avg_tone'] = 0
                characteristics['dev_tone'] = 0
                characteristics['low_tone'] = 0
                characteristics['high_tone'] = 0
                characteristics['span_tone'] = 0
            
            center_vals = librosa.feature.spectral_centroid(y=signal, sr=rate)[0]
            characteristics['center_avg'] = np.mean(center_vals)
            characteristics['center_dev'] = np.std(center_vals)
            
            rolloff_vals = librosa.feature.spectral_rolloff(y=signal, sr=rate)[0]
            characteristics['rolloff_avg'] = np.mean(rolloff_vals)
            characteristics['rolloff_dev'] = np.std(rolloff_vals)
            
            width_vals = librosa.feature.spectral_bandwidth(y=signal, sr=rate)[0]
            characteristics['width_avg'] = np.mean(width_vals)
            characteristics['width_dev'] = np.std(width_vals)
            
            crossing_vals = librosa.feature.zero_crossing_rate(signal)[0]
            characteristics['crossing_avg'] = np.mean(crossing_vals)
            characteristics['crossing_dev'] = np.std(crossing_vals)
            
            mel_vals = librosa.feature.mfcc(y=signal, sr=rate, n_mfcc=13)
            for i in range(13):
                characteristics[f'mel_{i}_avg'] = np.mean(mel_vals[i])
                characteristics[f'mel_{i}_dev'] = np.std(mel_vals[i])
            
            chroma_vals = librosa.feature.chroma_stft(y=signal, sr=rate)
            characteristics['chroma_avg'] = np.mean(chroma_vals)
            characteristics['chroma_dev'] = np.std(chroma_vals)
            
            contrast_vals = librosa.feature.spectral_contrast(y=signal, sr=rate)
            characteristics['contrast_avg'] = np.mean(contrast_vals)
            characteristics['contrast_dev'] = np.std(contrast_vals)
            
            tonnetz_vals = librosa.feature.tonnetz(y=librosa.effects.harmonic(signal), sr=rate)
            characteristics['tonnetz_avg'] = np.mean(tonnetz_vals)
            characteristics['tonnetz_dev'] = np.std(tonnetz_vals)
            
            characteristics['energy_avg'] = np.mean(librosa.feature.rms(y=signal)[0])
            characteristics['energy_dev'] = np.std(librosa.feature.rms(y=signal)[0])
            
            return characteristics
            
        except Exception as e:
            print(f"Error with {file_path}: {str(e)}")
            return None
    
    def load_data(self, path):
        data_list = []
        categories = []
        
        male_files = glob.glob(os.path.join(path, 'male', '*.wav'))
        female_files = glob.glob(os.path.join(path, 'female', '*.wav'))
        
        print("Loading male samples...")
        for f in male_files:
            features = self.get_audio_data(f)
            if features:
                data_list.append(features)
                categories.append('male')
        
        print("Loading female samples...")
        for f in female_files:
            features = self.get_audio_data(f)
            if features:
                data_list.append(features)
                categories.append('female')
        
        dataset = pd.DataFrame(data_list)
        dataset['gender'] = categories
        
        print(f"Total samples: {len(dataset)}")
        print(f"Male count: {len(dataset[dataset['gender'] == 'male'])}")
        print(f"Female count: {len(dataset[dataset['gender'] == 'female'])}")
        
        return dataset
    
    def setup_data(self, dataset):
        clean_data = dataset.fillna(0)
        X = clean_data.drop('gender', axis=1)
        y = clean_data['gender']
        
        self.attr_names = X.columns.tolist()
        encoded_y = self.encoder.fit_transform(y)
        
        return X.values, encoded_y
    
    def build_models(self, X, y, split=0.2, seed=42):
        train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=split, random_state=seed, stratify=y)
        
        scaled_train_X = self.normalizer.fit_transform(train_X)
        scaled_test_X = self.normalizer.transform(test_X)
        
        outcomes = {}
        
        print("Building forest model...")
        forest_params = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        forest_search = GridSearchCV(RandomForestClassifier(random_state=seed), forest_params, cv=5, scoring='accuracy', n_jobs=-1)
        forest_search.fit(scaled_train_X, train_y)
        
        self.forest_model = forest_search.best_estimator_
        forest_pred = self.forest_model.predict(scaled_test_X)
        
        outcomes['forest'] = {
            'params': forest_search.best_params_,
            'cv_score': forest_search.best_score_,
            'accuracy': accuracy_score(test_y, forest_pred),
            'report': classification_report(test_y, forest_pred, target_names=self.encoder.classes_),
            'matrix': confusion_matrix(test_y, forest_pred)
        }
        
        print("Building vector model...")
        vector_params = {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
            'kernel': ['rbf', 'poly', 'sigmoid']
        }
        
        vector_search = GridSearchCV(SVC(random_state=seed), vector_params, cv=5, scoring='accuracy', n_jobs=-1)
        vector_search.fit(scaled_train_X, train_y)
        
        self.vector_model = vector_search.best_estimator_
        vector_pred = self.vector_model.predict(scaled_test_X)
        
        outcomes['vector'] = {
            'params': vector_search.best_params_,
            'cv_score': vector_search.best_score_,
            'accuracy': accuracy_score(test_y, vector_pred),
            'report': classification_report(test_y, vector_pred, target_names=self.encoder.classes_),
            'matrix': confusion_matrix(test_y, vector_pred)
        }
        
        self.test_X = scaled_test_X
        self.test_y = test_y
        
        return outcomes
    
    def show_importance(self):
        if self.forest_model is None:
            print("Forest model not ready.")
            return
        
        importance = self.forest_model.feature_importances_
        sorted_idx = np.argsort(importance)[::-1]
        
        plt.figure(figsize=(12, 8))
        plt.title("Feature Importance")
        plt.bar(range(min(20, len(importance))), importance[sorted_idx[:20]])
        plt.xticks(range(min(20, len(importance))), [self.attr_names[i] for i in sorted_idx[:20]], rotation=45, ha='right')
        plt.tight_layout()
        plt.show()
    
    def show_matrices(self, outcomes):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        sns.heatmap(outcomes['forest']['matrix'], annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.encoder.classes_, yticklabels=self.encoder.classes_, ax=axes[0])
        axes[0].set_title('Forest Model Results')
        axes[0].set_ylabel('Actual')
        axes[0].set_xlabel('Predicted')
        
        sns.heatmap(outcomes['vector']['matrix'], annot=True, fmt='d', cmap='Reds',
                   xticklabels=self.encoder.classes_, yticklabels=self.encoder.classes_, ax=axes[1])
        axes[1].set_title('Vector Model Results')
        axes[1].set_ylabel('Actual')
        axes[1].set_xlabel('Predicted')
        
        plt.tight_layout()
        plt.show()
    
    def classify_audio(self, file_path, method='forest'):
        features = self.get_audio_data(file_path)
        if features is None:
            return None, None
        
        feature_df = pd.DataFrame([features])
        
        for attr in self.attr_names:
            if attr not in feature_df.columns:
                feature_df[attr] = 0
        
        feature_df = feature_df[self.attr_names]
        scaled_features = self.normalizer.transform(feature_df.values)
        
        model = self.forest_model if method == 'forest' else self.vector_model
        prediction = model.predict(scaled_features)[0]
        
        if method == 'forest':
            confidence = np.max(model.predict_proba(scaled_features))
        else:
            decision = model.decision_function(scaled_features)[0]
            confidence = 1 / (1 + np.exp(-abs(decision)))
        
        result = self.encoder.inverse_transform([prediction])[0]
        return result, confidence

def run_demo():
    processor = AudioProcessor()
    
    print("Creating demo dataset...")
    
    np.random.seed(42)
    sample_count = 1000
    
    male_data = []
    for _ in range(sample_count // 2):
        item = {}
        item['avg_tone'] = np.random.normal(120, 20)
        item['dev_tone'] = np.random.normal(15, 5)
        item['low_tone'] = item['avg_tone'] - np.random.uniform(20, 40)
        item['high_tone'] = item['avg_tone'] + np.random.uniform(20, 40)
        item['span_tone'] = item['high_tone'] - item['low_tone']
        
        item['center_avg'] = np.random.normal(1800, 300)
        item['center_dev'] = np.random.normal(200, 50)
        item['rolloff_avg'] = np.random.normal(3500, 500)
        item['rolloff_dev'] = np.random.normal(300, 100)
        item['width_avg'] = np.random.normal(1200, 200)
        item['width_dev'] = np.random.normal(100, 30)
        item['crossing_avg'] = np.random.normal(0.08, 0.02)
        item['crossing_dev'] = np.random.normal(0.03, 0.01)
        
        for i in range(13):
            item[f'mel_{i}_avg'] = np.random.normal(0, 10)
            item[f'mel_{i}_dev'] = np.random.normal(5, 2)
        
        item['chroma_avg'] = np.random.normal(0.3, 0.1)
        item['chroma_dev'] = np.random.normal(0.15, 0.05)
        item['contrast_avg'] = np.random.normal(20, 5)
        item['contrast_dev'] = np.random.normal(8, 2)
        item['tonnetz_avg'] = np.random.normal(0.1, 0.05)
        item['tonnetz_dev'] = np.random.normal(0.08, 0.02)
        item['energy_avg'] = np.random.normal(0.02, 0.01)
        item['energy_dev'] = np.random.normal(0.01, 0.005)
        
        male_data.append(item)
    
    female_data = []
    for _ in range(sample_count // 2):
        item = {}
        item['avg_tone'] = np.random.normal(220, 30)
        item['dev_tone'] = np.random.normal(25, 8)
        item['low_tone'] = item['avg_tone'] - np.random.uniform(30, 50)
        item['high_tone'] = item['avg_tone'] + np.random.uniform(30, 50)
        item['span_tone'] = item['high_tone'] - item['low_tone']
        
        item['center_avg'] = np.random.normal(2200, 400)
        item['center_dev'] = np.random.normal(250, 60)
        item['rolloff_avg'] = np.random.normal(4000, 600)
        item['rolloff_dev'] = np.random.normal(350, 120)
        item['width_avg'] = np.random.normal(1400, 250)
        item['width_dev'] = np.random.normal(120, 40)
        item['crossing_avg'] = np.random.normal(0.10, 0.025)
        item['crossing_dev'] = np.random.normal(0.035, 0.012)
        
        for i in range(13):
            item[f'mel_{i}_avg'] = np.random.normal(0, 12)
            item[f'mel_{i}_dev'] = np.random.normal(6, 2.5)
        
        item['chroma_avg'] = np.random.normal(0.35, 0.12)
        item['chroma_dev'] = np.random.normal(0.18, 0.06)
        item['contrast_avg'] = np.random.normal(22, 6)
        item['contrast_dev'] = np.random.normal(9, 2.5)
        item['tonnetz_avg'] = np.random.normal(0.12, 0.06)
        item['tonnetz_dev'] = np.random.normal(0.09, 0.025)
        item['energy_avg'] = np.random.normal(0.018, 0.008)
        item['energy_dev'] = np.random.normal(0.008, 0.003)
        
        female_data.append(item)
    
    all_data = male_data + female_data
    labels = ['male'] * (sample_count // 2) + ['female'] * (sample_count // 2)
    
    dataset = pd.DataFrame(all_data)
    dataset['gender'] = labels
    
    X, y = processor.setup_data(dataset)
    
    print("\nTraining models...")
    results = processor.build_models(X, y)
    
    print("\n" + "="*50)
    print("RESULTS")
    print("="*50)
    
    print("\nFOREST MODEL:")
    print(f"Best settings: {results['forest']['params']}")
    print(f"CV score: {results['forest']['cv_score']:.4f}")
    print(f"Test accuracy: {results['forest']['accuracy']:.4f}")
    print("\nReport:")
    print(results['forest']['report'])
    
    print("\nVECTOR MODEL:")
    print(f"Best settings: {results['vector']['params']}")
    print(f"CV score: {results['vector']['cv_score']:.4f}")
    print(f"Test accuracy: {results['vector']['accuracy']:.4f}")
    print("\nReport:")
    print(results['vector']['report'])
    
    processor.show_matrices(results)
    processor.show_importance()
    
    print("\n" + "="*50)
    print("System Ready!")
    print("="*50)

if __name__ == "__main__":
    run_demo()