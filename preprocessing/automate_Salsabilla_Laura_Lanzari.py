import pandas as pd

from sklearn.preprocessing import StandardScaler


def preprocess_data(input_path, output_path):
    # Load dataset
    df = pd.read_csv(input_path)

    # Drop kolom high cardinality
    df = df.drop(columns=['item_name'])

    # Pisahkan feature dan target
    X = df.drop(columns=['is_bestseller'])
    y = df['is_bestseller']

    # Encoding categorical feature
    categorical_cols = X.select_dtypes(include='object').columns

    X = pd.get_dummies(
        X,
        columns=categorical_cols,
        drop_first=True
    )

    # Numerical columns
    numerical_cols = [
        'price_usd_normalized',
        'serving_size_g',
        'calories',
        'protein_g',
        'total_fat_g',
        'total_carbs_g',
        'sodium_mg',
        'sugars_g',
        'avg_rating'
    ]

    # Scaling
    scaler = StandardScaler()
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    # Gabungkan kembali
    processed_df = X.copy()
    processed_df['is_bestseller'] = y

    # Save hasil preprocessing
    processed_df.to_csv(output_path,index=False)

    print("Preprocessing selesai")


if __name__ == "__main__":

    preprocess_data(
        input_path="food_menu_nutrition_dataset.csv",
        output_path="preprocessing/food_menu_nutrition_dataset_preprocessing.csv"
    )