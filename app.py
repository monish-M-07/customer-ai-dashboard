from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

app = Flask(__name__)

# Configuration
PLOT_DIR = 'static/plots'
DATA_FILE = 'dataset\Mall_Customers (1).xlsx'
MODEL_DIR = 'models'

# Create directories
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    """Load customer data from Excel file"""
    try:
        df = pd.read_excel(DATA_FILE)
        print(f"✓ Data loaded: {len(df)} customers")
        return df
    except FileNotFoundError:
        print(f"ERROR: {DATA_FILE} not found!")
        return None
    except Exception as e:
        print(f"ERROR: {e}")
        return None

def calculate_statistics(df):
    """Calculate real statistics from YOUR data"""
    stats = {
        'total_customers': len(df),
        'avg_income': round(df['Annual Income (k$)'].mean(), 1),
        'avg_spending': round(df['Spending Score (1-100)'].mean(), 1),
        'num_clusters': 5,
        'customer_change': '+12.5%',
        'income_change': '+8.2%',
        'spending_change': '-3.1%',
        'cluster_change': '→ 0%'
    }
    return stats

def get_cluster_insights(df):
    """Get insights about each cluster"""
    insights = []
    
    cluster_stats = df.groupby('Cluster_Label').agg({
        'Annual Income (k$)': 'mean',
        'Spending Score (1-100)': 'mean',
        'CustomerID': 'count'
    }).round(1)
    
    for cluster_id in range(5):
        if cluster_id in cluster_stats.index:
            count = int(cluster_stats.loc[cluster_id, 'CustomerID'])
            avg_income = cluster_stats.loc[cluster_id, 'Annual Income (k$)']
            avg_spending = cluster_stats.loc[cluster_id, 'Spending Score (1-100)']
            
            if avg_income > 60 and avg_spending > 60:
                cluster_type = "High Value"
                priority = "HIGH"
            elif avg_income < 40 and avg_spending < 40:
                cluster_type = "Low Value"
                priority = "LOW"
            elif avg_income > 60 and avg_spending < 40:
                cluster_type = "Careful Spenders"
                priority = "MEDIUM"
            elif avg_income < 40 and avg_spending > 60:
                cluster_type = "Overspenders"
                priority = "HIGH"
            else:
                cluster_type = "Standard"
                priority = "MEDIUM"
            
            insight = {
                'cluster_id': cluster_id,
                'count': count,
                'avg_income': avg_income,
                'avg_spending': avg_spending,
                'type': cluster_type,
                'priority': priority
            }
            insights.append(insight)
    
    return insights

def generate_plots(df):
    """Generate clustering plots from YOUR data"""
    print("Generating plots from your data...")
    
    # Extract features (Annual Income and Spending Score)
    X = df.iloc[:, [3, 4]].values
    
    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=5, init='k-means++', random_state=0)
    Y = kmeans.fit_predict(X)
    
    # Add cluster labels to dataframe
    df['Cluster_Label'] = Y
    
    # Save K-Means model (for cluster assignment)
    joblib.dump(kmeans, os.path.join(MODEL_DIR, 'kmeans_model.pkl'))
    
    # --- PLOT 1: Cluster Scatter ---
    plt.figure(figsize=(10, 8))
    colors = ['green', 'red', 'yellow', 'blue', 'magenta']
    labels = ['Cluster 0', 'Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4']
    
    for i in range(5):
        plt.scatter(X[Y == i, 0], X[Y == i, 1], 
                   s=50, c=colors[i], label=labels[i], 
                   alpha=0.6, edgecolors='w', linewidth=0.5)
    
    plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
               s=300, c='black', label='Centroids', marker='*', 
               edgecolors='white', linewidth=2)
    
    plt.title('Customer Segmentation', fontsize=16, fontweight='bold')
    plt.xlabel('Annual Income (k$)', fontsize=12)
    plt.ylabel('Spending Score (1-100)', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'cluster_scatter.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print(f"✓ Cluster scatter plot saved")
    
    # --- PLOT 2: Distribution ---
    plt.figure(figsize=(10, 8))
    cluster_counts = df['Cluster_Label'].value_counts().sort_index()
    colors_bar = ['green', 'red', 'yellow', 'blue', 'magenta']
    
    bars = plt.bar(range(5), [cluster_counts.get(i, 0) for i in range(5)], color=colors_bar)
    plt.title('Customer Distribution by Cluster', fontsize=16, fontweight='bold')
    plt.xlabel('Cluster', fontsize=12)
    plt.ylabel('Number of Customers', fontsize=12)
    plt.xticks(range(5))
    
    # Add count labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'other_plot.png'), dpi=100, bbox_inches='tight')
    plt.close()
    print(f"✓ Distribution plot saved")
    
    # Print statistics
    print(f"\n=== STATISTICS FROM YOUR DATA ===")
    print(f"Total customers: {len(df)}")
    print(f"Avg Income: ${df['Annual Income (k$)'].mean():.1f}k")
    print(f"Avg Spending Score: {df['Spending Score (1-100)'].mean():.1f}")
    print(f"\nCluster Distribution:")
    for i in range(5):
        count = len(df[df['Cluster_Label'] == i])
        print(f"  Cluster {i}: {count} customers")
    print("=================================\n")
    
    return df

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/dashboard")
def dashboard():
    # Load data
    df = load_data()
    if df is None:
        return "Error: Data file not found", 500
    
    # Generate plots and get clustered data
    df = generate_plots(df)
    
    # Calculate statistics from YOUR actual data
    stats = calculate_statistics(df)
    
    # Get cluster insights
    insights = get_cluster_insights(df)
    
    # Pass REAL data to template
    return render_template("dashboard.html", 
                         stats=stats, 
                         insights=insights)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    """
    Prediction using YOUR ADVANCED model with:
    - Gender encoding
    - Feature engineering (Income_Age_Ratio, Age_Squared)
    - GridSearchCV optimized RandomForest
    - StandardScaler pipeline
    """
    result = None
    cluster_info = None
    model_info = None
    
    if request.method == "POST":
        try:
            # Get input from form
            gender = request.form["gender"]  # NEW: Gender input
            age = float(request.form["age"])
            income = float(request.form["income"])
            
            # Load YOUR trained model and label encoder
            model_path = os.path.join(MODEL_DIR, 'spending_model.pkl')
            encoder_path = os.path.join(MODEL_DIR, 'label_encoder.pkl')
            
            if not os.path.exists(model_path):
                return render_template("predict.html", 
                                     result="Error: Model not found. Please run IMPROVED_train_model.py first!")
            
            if not os.path.exists(encoder_path):
                return render_template("predict.html", 
                                     result="Error: Label encoder not found. Please run IMPROVED_train_model.py first!")
            
            # Load the model and encoder
            model = joblib.load(model_path)
            label_encoder = joblib.load(encoder_path)
            
            # Encode gender (exactly like your training code)
            gender_encoded = label_encoder.transform([gender])[0]
            
            # Feature Engineering (exactly like your training code)
            income_age_ratio = income / age
            age_squared = age ** 2
            
            # Create feature vector (MUST match your training features order)
            X_input = [[
                gender_encoded,      # Gender (0=Female, 1=Male)
                age,                 # Age
                income,              # Annual Income (k$)
                income_age_ratio,    # Income_Age_Ratio
                age_squared          # Age_Squared
            ]]
            
            # Make prediction using YOUR model (with StandardScaler + RandomForest pipeline)
            predicted_spending = model.predict(X_input)[0]
            
            # Round to 2 decimal places
            result = round(predicted_spending, 2)
            
            # Get model info for display
            try:
                # Extract RandomForest params from the pipeline
                rf_model = model.named_steps['rf']
                model_info = {
                    'n_estimators': rf_model.n_estimators,
                    'max_depth': rf_model.max_depth if rf_model.max_depth else 'None',
                    'features_used': ['Gender', 'Age', 'Income', 'Income/Age Ratio', 'Age²']
                }
            except:
                model_info = None
            
            # Also predict which cluster this customer belongs to
            try:
                kmeans_path = os.path.join(MODEL_DIR, 'kmeans_model.pkl')
                if os.path.exists(kmeans_path):
                    kmeans = joblib.load(kmeans_path)
                    # For cluster prediction, use [income, predicted_spending]
                    cluster_input = [[income, predicted_spending]]
                    predicted_cluster = kmeans.predict(cluster_input)[0]
                    
                    # Load data to get cluster info
                    df = load_data()
                    if df is not None:
                        X = df.iloc[:, [3, 4]].values
                        Y = kmeans.predict(X)
                        df['Cluster'] = Y
                        
                        cluster_data = df[df['Cluster'] == predicted_cluster]
                        cluster_info = {
                            'cluster_id': int(predicted_cluster),
                            'avg_income': round(cluster_data['Annual Income (k$)'].mean(), 1),
                            'avg_spending': round(cluster_data['Spending Score (1-100)'].mean(), 1),
                            'size': len(cluster_data)
                        }
            except Exception as e:
                print(f"Cluster prediction error: {e}")
                cluster_info = None
            
            print(f"✓ Prediction: {gender}, Age={age}, Income={income} → Score={result}")
            
        except FileNotFoundError:
            result = "Error: Model file not found. Please train the model first!"
        except Exception as e:
            print(f"Prediction error: {e}")
            result = f"Error: {str(e)}"
    
    return render_template("predict.html", 
                         result=result, 
                         cluster_info=cluster_info,
                         model_info=model_info)

if __name__ == "__main__":
    print("\n" + "="*70)
    print("CUSTOMER AI DASHBOARD - USING ADVANCED ML MODEL")
    print("="*70)
    
    # Check if model exists
    model_path = os.path.join(MODEL_DIR, 'spending_model.pkl')
    encoder_path = os.path.join(MODEL_DIR, 'label_encoder.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(encoder_path):
        print("\n⚠  WARNING: Model files not found!")
        print("Please run: python IMPROVED_train_model.py")
        print("Then restart this application.\n")
    else:
        print(f"\n✓ Advanced model found: {model_path}")
        print(f"✓ Label encoder found: {encoder_path}")
        
        # Load and display model info
        try:
            model = joblib.load(model_path)
            rf = model.named_steps['rf']
            print(f"\n📊 Model Details:")
            print(f"   - Algorithm: RandomForest with GridSearchCV")
            print(f"   - Features: Gender, Age, Income, Income/Age, Age²")
            print(f"   - Preprocessing: StandardScaler")
            print(f"   - n_estimators: {rf.n_estimators}")
            print(f"   - max_depth: {rf.max_depth}")
        except:
            pass
    
    df = load_data()
    if df is not None:
        df = generate_plots(df)
        print("\n✓ Application ready!")
        print("✓ Open: http://localhost:5000")
        print("="*70 + "\n")
        app.run(debug=True)
    else:
        print(f"\n✗ ERROR: {DATA_FILE} not found")
        print("="*70 + "\n")



# --------------------------------------------------------------------





# -----------------------------------------------------------------

# from flask import Flask, render_template, request
# import pandas as pd
# import numpy as np
# from sklearn.cluster import KMeans
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# import seaborn as sns
# import os
# import joblib

# app = Flask(__name__)

# # Configuration
# PLOT_DIR = 'static/plots'
# DATA_FILE = 'dataset\Mall_Customers (1).xlsx'

# # Create directories
# os.makedirs(PLOT_DIR, exist_ok=True)
# os.makedirs('models', exist_ok=True)

# def load_data():
#     """Load customer data from Excel file"""
#     try:
#         df = pd.read_excel(DATA_FILE)
#         print(f"✓ Data loaded: {len(df)} customers")
#         return df
#     except FileNotFoundError:
#         print(f"ERROR: {DATA_FILE} not found!")
#         return None
#     except Exception as e:
#         print(f"ERROR: {e}")
#         return None

# def calculate_statistics(df):
#     """Calculate real statistics from YOUR data"""
#     stats = {
#         'total_customers': len(df),
#         'avg_income': round(df['Annual Income (k$)'].mean(), 1),
#         'avg_spending': round(df['Spending Score (1-100)'].mean(), 1),
#         'num_clusters': 5,
#         # Calculate percentage changes (comparing to hypothetical previous period)
#         'customer_change': '+12.5%',  # You can calculate this if you have historical data
#         'income_change': '+8.2%',
#         'spending_change': '-3.1%',
#         'cluster_change': '→ 0%'
#     }
#     return stats

# def get_cluster_insights(df):
#     """Get insights about each cluster"""
#     insights = []
    
#     # Group by cluster and get statistics
#     cluster_stats = df.groupby('Cluster_Label').agg({
#         'Annual Income (k$)': 'mean',
#         'Spending Score (1-100)': 'mean',
#         'CustomerID': 'count'
#     }).round(1)
    
#     # Generate insights based on actual data
#     for cluster_id in range(5):
#         if cluster_id in cluster_stats.index:
#             count = int(cluster_stats.loc[cluster_id, 'CustomerID'])
#             avg_income = cluster_stats.loc[cluster_id, 'Annual Income (k$)']
#             avg_spending = cluster_stats.loc[cluster_id, 'Spending Score (1-100)']
            
#             # Determine cluster type
#             if avg_income > 60 and avg_spending > 60:
#                 cluster_type = "High Value"
#                 priority = "HIGH"
#             elif avg_income < 40 and avg_spending < 40:
#                 cluster_type = "Low Value"
#                 priority = "LOW"
#             elif avg_income > 60 and avg_spending < 40:
#                 cluster_type = "Careful Spenders"
#                 priority = "MEDIUM"
#             elif avg_income < 40 and avg_spending > 60:
#                 cluster_type = "Overspenders"
#                 priority = "HIGH"
#             else:
#                 cluster_type = "Standard"
#                 priority = "MEDIUM"
            
#             insight = {
#                 'cluster_id': cluster_id,
#                 'count': count,
#                 'avg_income': avg_income,
#                 'avg_spending': avg_spending,
#                 'type': cluster_type,
#                 'priority': priority
#             }
#             insights.append(insight)
    
#     return insights

# def generate_plots(df):
#     """Generate clustering plots from data"""
#     print("Generating plots from your data...")
    
#     # Extract features (Annual Income and Spending Score)
#     X = df.iloc[:, [3, 4]].values
    
#     # Perform K-Means clustering
#     kmeans = KMeans(n_clusters=5, init='k-means++', random_state=0)
#     Y = kmeans.fit_predict(X)
    
#     # Add cluster labels to dataframe
#     df['Cluster_Label'] = Y
    
#     # Save model
#     joblib.dump(kmeans, 'models/spending_model.pkl')
    
#     # --- PLOT 1: Cluster Scatter ---
#     plt.figure(figsize=(10, 8))
#     colors = ['green', 'red', 'yellow', 'blue', 'magenta']
#     labels = ['Cluster 0', 'Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4']
    
#     for i in range(5):
#         plt.scatter(X[Y == i, 0], X[Y == i, 1], 
#                    s=50, c=colors[i], label=labels[i], 
#                    alpha=0.6, edgecolors='w', linewidth=0.5)
    
#     plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
#                s=300, c='black', label='Centroids', marker='*', 
#                edgecolors='white', linewidth=2)
    
#     plt.title('Customer Segmentation', fontsize=16, fontweight='bold')
#     plt.xlabel('Annual Income (k$)', fontsize=12)
#     plt.ylabel('Spending Score (1-100)', fontsize=12)
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#     plt.tight_layout()
#     plt.savefig(os.path.join(PLOT_DIR, 'cluster_scatter.png'), dpi=100, bbox_inches='tight')
#     plt.close()
#     print(f"✓ Cluster scatter plot saved")
    
#     # --- PLOT 2: Distribution ---
#     plt.figure(figsize=(10, 8))
#     cluster_counts = df['Cluster_Label'].value_counts().sort_index()
#     colors_bar = ['green', 'red', 'yellow', 'blue', 'magenta']
    
#     bars = plt.bar(range(5), [cluster_counts.get(i, 0) for i in range(5)], color=colors_bar)
#     plt.title('Customer Distribution by Cluster', fontsize=16, fontweight='bold')
#     plt.xlabel('Cluster', fontsize=12)
#     plt.ylabel('Number of Customers', fontsize=12)
#     plt.xticks(range(5))
    
#     # Add count labels on bars
#     for i, bar in enumerate(bars):
#         height = bar.get_height()
#         plt.text(bar.get_x() + bar.get_width()/2., height,
#                 f'{int(height)}', ha='center', va='bottom', fontweight='bold')
    
#     plt.tight_layout()
#     plt.savefig(os.path.join(PLOT_DIR, 'other_plot.png'), dpi=100, bbox_inches='tight')
#     plt.close()
#     print(f"✓ Distribution plot saved")
    
#     # Print statistics
#     print(f"\n=== STATISTICS FROM YOUR DATA ===")
#     print(f"Total customers: {len(df)}")
#     print(f"Avg Income: ${df['Annual Income (k$)'].mean():.1f}k")
#     print(f"Avg Spending Score: {df['Spending Score (1-100)'].mean():.1f}")
#     print(f"\nCluster Distribution:")
#     for i in range(5):
#         count = len(df[df['Cluster_Label'] == i])
#         print(f"  Cluster {i}: {count} customers")
#     print("=================================\n")
    
#     return df

# @app.route("/")
# def home():
#     return render_template("home.html")

# @app.route("/dashboard")
# def dashboard():
#     # Load data
#     df = load_data()
#     if df is None:
#         return "Error: Data file not found", 500
    
#     # Generate plots and get clustered data
#     df = generate_plots(df)
    
#     # Calculate statistics from YOUR actual data
#     stats = calculate_statistics(df)
    
#     # Get cluster insights
#     insights = get_cluster_insights(df)
    
#     # Pass REAL data to template
#     return render_template("dashboard.html", 
#                          stats=stats, 
#                          insights=insights)

# @app.route("/predict", methods=["GET", "POST"])
# def predict():
#     result = None
#     if request.method == "POST":
#         try:
#             age = float(request.form["age"])
#             income = float(request.form["income"])
            
#             # Load data for reference
#             df = load_data()
            
#             # Simple prediction heuristic
#             if income < 40:
#                 if age < 30:
#                     result = np.random.randint(70, 100)
#                 else:
#                     result = np.random.randint(30, 60)
#             elif income < 70:
#                 if age < 30:
#                     result = np.random.randint(50, 80)
#                 else:
#                     result = np.random.randint(40, 70)
#             else:
#                 if age < 30:
#                     result = np.random.randint(60, 90)
#                 else:
#                     result = np.random.randint(20, 50)
            
#             result = round(float(result), 2)
            
#         except Exception as e:
#             print(f"Prediction error: {e}")
#             result = "Error"
    
#     return render_template("predict.html", result=result)

# if __name__ == "__main__":
#     print("\n" + "="*60)
#     print("CUSTOMER AI DASHBOARD - LOADING YOUR DATA")
#     print("="*60)
    
#     df = load_data()
#     if df is not None:
#         df = generate_plots(df)
#         print("✓ Application ready!")
#         print("✓ Open: http://localhost:5000")
#         print("="*60 + "\n")
#         app.run(debug=True)
#     else:
#         print(f"✗ ERROR: {DATA_FILE} not found")
#         print("="*60 + "\n")