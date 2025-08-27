from src.data_loader import load_data
from src.preprocess import preprocess
from src.train import train_model
from src.evaluate import evaluate_model

def main():
    print("📥 Loading data...")
    df = load_data()
    
    print("🛠️ Preprocessing data...")
    X_train, X_test, y_train, y_test = preprocess(df)
    
    print("🤖 Training model...")
    model = train_model(X_train, y_train)
    
    print("📊 Evaluating model...")
    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()
