from pathlib import Path

import pymysql
import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "inputs" / "terminology"

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db = pymysql.connect(
        host='',
        port=3307,
        user='test_user',
        password='cccc123!@#',
        database='dify',
        charset='utf8mb4'
    )
    for table in ['app_dify_transport_terminology',
                  'app_dify_transport_standard',
                  'app_dify_transport_indicators']:
        df = pd.read_sql(f'SELECT * FROM {table}', db)
        df.to_csv(OUT_DIR / f'{table}.csv', index=False, encoding='utf-8-sig')
        print(f'{table}: {len(df)} 行')

if __name__ == "__main__":
    main()