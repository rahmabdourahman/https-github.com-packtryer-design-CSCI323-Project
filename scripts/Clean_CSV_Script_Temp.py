import pandas as pd

filename = 'Metro_Ridership_2026-01-10_00-00-00.csv'
input_file = 'src/' + filename
output_file = 'results/' + filename.replace('.csv', '_cleaned.csv')

def cleancsv(input_file, output_file):
    df=pd.read_csv(input_file)
    df_cleaned=df.dropna()
    if output_file:
        df_cleaned.to_csv(output_file, index=False)
        print(f"Cleaned data saved to {output_file}")
    return df_cleaned

cleancsv(input_file, output_file)