import os
import io
import base64
import random
import numpy as np
import pandas as pd
from flask import Flask, render_template, url_for, send_file
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import ks_2samp # 분포 비교를 위한 Kolmogorov-Smirnov 테스트

# Flask에서 GUI 문제 방지를 위해 'Agg' 백엔드 사용
matplotlib.use('Agg')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_super_secret_key_here' # 운영 환경에서는 반드시 변경하세요!

# --- 모의 데이터 및 드리프트 계산 (개념 증명을 위해 간소화) ---

# 모델 학습 데이터 시뮬레이션
def generate_training_data(num_samples=1000):
    np.random.seed(42)
    data = {
        'feature_A': np.random.normal(loc=50, scale=10, size=num_samples),
        'feature_B': np.random.uniform(low=0, high=100, size=num_samples),
        'feature_C': np.random.choice(['cat1', 'cat2', 'cat3'], size=num_samples, p=[0.4, 0.3, 0.3]),
    }
    return pd.DataFrame(data)

# 잠재적 드리프트가 있는 운영 데이터 시뮬레이션
def generate_production_data(num_samples=1000, drift_severity=0):
    np.random.seed(random.randint(0, 10000)) # 실행 시마다 시드 변경
    data = {
        'feature_A': np.random.normal(loc=50 + drift_severity * 5, scale=10 + drift_severity * 2, size=num_samples),
        'feature_B': np.random.uniform(low=0 + drift_severity * 5, high=100 - drift_severity * 5, size=num_samples),
        'feature_C': np.random.choice(['cat1', 'cat2', 'cat3', 'cat4'], size=num_samples, p=[0.3, 0.3, 0.2, 0.2] if drift_severity > 0 else [0.4, 0.3, 0.3, 0.0]),
    }
    return pd.DataFrame(data)

# 모의 모델 데이터 저장
MODELS_DATA = {
    'churn_prediction_v1': {
        'name': '고객 이탈 예측 (v1)',
        'description': '사용 패턴에 기반하여 고객 이탈 가능성을 예측합니다.',
        'training_data': generate_training_data(),
        'drift_severity': 0 # 초기에는 드리프트 없음
    },
    'fraud_detection_v2': {
        'name': '사기 감지 (v2)',
        'description': '사기성 거래를 식별합니다.',
        'training_data': generate_training_data(num_samples=1200),
        'drift_severity': 0 # 초기에는 드리프트 없음
    },
    'image_classifier_v3': {
        'name': '이미지 분류기 (v3)',
        'description': '이미지를 미리 정의된 카테고리로 분류합니다.',
        'training_data': generate_training_data(num_samples=800),
        'drift_severity': 0 # 초기에는 드리프트 없음
    }
}

# 시연을 위해 한 모델에 약간의 드리프트 발생 시뮬레이션
MODELS_DATA['churn_prediction_v1']['drift_severity'] = 0.8
MODELS_DATA['fraud_detection_v2']['drift_severity'] = 0.2
MODELS_DATA['image_classifier_v3']['drift_severity'] = 0.1

def calculate_drift_metrics(model_id):
    """지정된 모델의 드리프트 메트릭을 계산합니다."""
    model_info = MODELS_DATA[model_id]
    training_df = model_info['training_data']
    production_df = generate_production_data(num_samples=1000, drift_severity=model_info['drift_severity'])

    drift_results = []
    overall_drift_score = 0

    for col in training_df.columns:
        feature_drift = {
            'name': col,
            'type': str(training_df[col].dtype),
            'drift_score': 0,
            'status': 'No Drift',
            'training_dist': None,
            'production_dist': None
        }

        if pd.api.types.is_numeric_dtype(training_df[col]):
            # 숫자 특성에는 Kolmogorov-Smirnov 테스트 사용
            ks_stat, p_value = ks_2samp(training_df[col], production_df[col])
            # 낮은 p-값은 분포가 다르다는 것을 나타냄 (드리프트)
            feature_drift['drift_score'] = 1 - p_value # 점수가 높을수록 드리프트가 심함
            feature_drift['status'] = 'Drift Detected' if p_value < 0.05 else 'No Drift'
            feature_drift['training_dist'] = training_df[col].tolist()
            feature_drift['production_dist'] = production_df[col].tolist()
        elif pd.api.types.is_object_dtype(training_df[col]) or pd.api.types.is_string_dtype(training_df[col]):
            # 범주형의 경우 빈도 분포 비교 (예: 카이제곱 또는 단순 차이 사용)
            # 간단하게 새 범주가 나타나거나 비율이 크게 변경되었는지 확인합니다.
            train_counts = training_df[col].value_counts(normalize=True)
            prod_counts = production_df[col].value_counts(normalize=True)

            # 범주형에 대한 간단한 드리프트 점수: 비율의 절대값 차이 합계
            categories = list(set(train_counts.index).union(set(prod_counts.index)))
            diff_sum = 0
            for cat in categories:
                prop_train = train_counts.get(cat, 0)
                prop_prod = prod_counts.get(cat, 0)
                diff_sum += abs(prop_train - prop_prod)
            feature_drift['drift_score'] = diff_sum
            feature_drift['status'] = 'Drift Detected' if diff_sum > 0.2 else 'No Drift' # 임의의 임계값
            feature_drift['training_dist'] = train_counts.to_dict()
            feature_drift['production_dist'] = prod_counts.to_dict()

        overall_drift_score += feature_drift['drift_score']
        drift_results.append(feature_drift)

    return {
        'features': drift_results,
        'overall_drift_score': overall_drift_score / len(training_df.columns), # 평균 점수
        'overall_status': 'Severe' if overall_drift_score / len(training_df.columns) > 0.5 else ('Moderate' if overall_drift_score / len(training_df.columns) > 0.2 else 'No Significant Drift')
    }

# --- 대시보드 라우트 ---

@app.route('/')
def index():
    """전체 대시보드 개요를 렌더링합니다."""
    models_status = []
    for model_id, model_info in MODELS_DATA.items():
        drift_data = calculate_drift_metrics(model_id)
        models_status.append({
            'id': model_id,
            'name': model_info['name'],
            'overall_status': drift_data['overall_status'],
            'overall_drift_score': f"{drift_data['overall_drift_score']:.2f}"
        })

    # 빠르게 개요를 볼 수 있도록 드리프트 심각도에 따라 모델 정렬
    models_status.sort(key=lambda x: float(x['overall_drift_score']), reverse=True)

    # 전체 대시보드 상태 결정
    dashboard_status = 'Green'
    if any(m['overall_status'] == 'Severe' for m in models_status):
        dashboard_status = 'Red'
    elif any(m['overall_status'] == 'Moderate' for m in models_status):
        dashboard_status = 'Yellow'

    return render_template('index.html',
                           models=models_status,
                           dashboard_status=dashboard_status,
                           num_models=len(models_status),
                           models_with_alerts=sum(1 for m in models_status if m['overall_status'] != 'No Significant Drift'))

@app.route('/model/<model_id>')
def model_detail(model_id):
    """특정 모델의 세부 정보를 렌더링하고, 특성별 드리프트를 포함합니다."""
    if model_id not in MODELS_DATA:
        return "모델을 찾을 수 없습니다", 404

    model_info = MODELS_DATA[model_id]
    drift_data = calculate_drift_metrics(model_id)

    # 표시를 위한 특성 준비
    features_display = []
    for feature in drift_data['features']:
        features_display.append({
            'name': feature['name'],
            'type': feature['type'],
            'drift_score': f"{feature['drift_score']:.3f}",
            'status': feature['status']
        })
    
    # 드리프트 점수에 따라 특성 정렬
    features_display.sort(key=lambda x: float(x['drift_score']), reverse=True)


    return render_template('model_detail.html',
                           model_id=model_id,
                           model_name=model_info['name'],
                           description=model_info['description'],
                           overall_status=drift_data['overall_status'],
                           overall_drift_score=f"{drift_data['overall_drift_score']:.2f}",
                           features=features_display)

@app.route('/plot/<model_id>/<feature_name>')
def plot_feature_distribution(model_id, feature_name):
    """학습 및 운영 특성 분포를 비교하는 플롯을 생성하고 제공합니다."""
    if model_id not in MODELS_DATA:
        return "모델을 찾을 수 없습니다", 404

    drift_data = calculate_drift_metrics(model_id)
    feature_data = next((f for f in drift_data['features'] if f['name'] == feature_name), None)

    if not feature_data:
        return "특성을 찾을 수 없습니다", 404

    plt.figure(figsize=(10, 6))

    if feature_data['type'] == 'float64' or feature_data['type'] == 'int64':
        plt.hist(feature_data['training_dist'], bins=30, alpha=0.5, label='학습 데이터', density=True)
        plt.hist(feature_data['production_dist'], bins=30, alpha=0.5, label='운영 데이터', density=True)
        plt.title(f'{feature_name} (수치형) 분포 비교')
        plt.xlabel(feature_name)
        plt.ylabel('밀도')
    elif feature_data['type'] == 'object' or feature_data['type'] == 'string':
        train_counts = pd.Series(feature_data['training_dist']).sort_index()
        prod_counts = pd.Series(feature_data['production_dist']).sort_index()
        
        # 일관된 플로팅을 위한 모든 고유 범주 가져오기
        all_categories = sorted(list(set(train_counts.keys()).union(set(prod_counts.keys()))))
        
        train_values = [train_counts.get(cat, 0) for cat in all_categories]
        prod_values = [prod_counts.get(cat, 0) for cat in all_categories]

        x = np.arange(len(all_categories))
        width = 0.35

        plt.bar(x - width/2, train_values, width, label='학습 데이터')
        plt.bar(x + width/2, prod_values, width, label='운영 데이터')
        plt.xticks(x, all_categories, rotation=45, ha='right')
        plt.title(f'{feature_name} (범주형) 분포 비교')
        plt.xlabel('범주')
        plt.ylabel('비율')
        plt.tight_layout()
    else:
        plt.text(0.5, 0.5, '이 특성 유형에는 플롯을 사용할 수 없습니다.', horizontalalignment='center', verticalalignment='center', transform=plt.gca().transAxes)


    plt.legend()
    plt.grid(axis='y', alpha=0.75)

    # 플롯을 BytesIO 객체에 저장하고 HTML에 임베딩하기 위해 인코딩
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close() # 메모리 해제를 위해 플롯 닫기
    buf.seek(0)
    return send_file(buf, mimetype='image/png')

if __name__ == '__main__':
    app.run(debug=True) # 개발용으로 debug=True, 운영에서는 끄세요.
